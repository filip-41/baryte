//! `"sty.cst"` file-level lossless CST slab & columnar `PageKind::CstSlab` 64-byte-aligned POD
//! dual-slab codec with O(N) non-recursive DAG/span/coverage verifier
//! (`no_std + alloc`, `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]
#![allow(dead_code)]

use core::fmt;

use crate::io::checksum::{crc32c, mask_crc32c, unmask_crc32c};
use crate::io::compress::{Codec, CompressError};

/// Magic bytes heading every `"sty.cst"` and `PageKind::CstSlab` frame (`b"STYC"`).
pub(crate) const CST_SLAB_MAGIC: [u8; 4] = *b"STYC";
/// Locked wire format version (`1`).
pub(crate) const CST_SLAB_VERSION: u16 = 1;
/// Fixed 64-byte header length (`0 mod 64` aligned).
pub(crate) const CST_SLAB_HEADER_LEN: usize = 64;
/// `CstSlabHeader::slab_flags` bit 0: skippable file-level `"sty.cst"` provenance slab.
pub(crate) const CST_SLAB_FLAG_ANCILLARY: u16 = 1 << 0;
/// Hard memory ceiling for decompressed CST slabs (`128 MiB`, Paper E).
pub(crate) const MAX_CST_SLAB_UNCOMPRESSED_BYTES: usize = 128 * 1024 * 1024;

const DECOMPRESS_RATIO_FLOOR_BYTES: usize = 65_536;
const MAX_DECOMPRESS_RATIO: usize = 256;
const TREE_POD_LEN: usize = 16;
const NODE_POD_LEN: usize = 16;
const TOKEN_POD_LEN: usize = 24;
const CHILD_POD_LEN: usize = 8;
const TRIVIA_POD_LEN: usize = 12;

/// Permitted Stage-1 block compression codecs for `CstSlabHeader::block_codec`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub(crate) enum CstSlabCodec {
    /// Uncompressed 64-byte-aligned sections for zero-copy slice access (`0`).
    None = 0,
    /// Pure-Rust `LZ4_RAW` block compression (`2`).
    Lz4Raw = 2,
    /// RFC 8878 Zstandard compression (`3`, requires `io-zstd` / `io-zstd-c`).
    Zstd = 3,
}

impl CstSlabCodec {
    #[inline]
    pub(crate) const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::None),
            2 => Some(Self::Lz4Raw),
            3 => Some(Self::Zstd),
            _ => None,
        }
    }

    #[inline]
    const fn to_io_codec(self) -> Codec {
        match self {
            Self::None => Codec::Uncompressed,
            Self::Lz4Raw => Codec::Lz4Raw,
            Self::Zstd => Codec::Zstd,
        }
    }
}

/// Error returned when encoding, verifying, or decoding a `"sty.cst"` / `PageKind::CstSlab` blob.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum CstSlabError {
    /// Input buffer ended before the declared header or payload completed.
    Truncated(&'static str),
    /// Header CRC32C or payload CRC32C did not match.
    ChecksumMismatch(&'static str),
    /// Declared uncompressed size exceeded the hard cap or 256x decompression ratio ceiling.
    DecompressionBomb,
    /// Structural invariant violated (bad magic/version/reserved, cycle, diamond, OOB span, gap).
    Corrupt(&'static str),
    /// Allocation failed or length overflowed `usize` / `u32`.
    OutOfMemory,
    /// Unsupported block codec or disabled Cargo feature.
    Unsupported(&'static str),
}

impl fmt::Display for CstSlabError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated(msg) => write!(f, "truncated CST slab: {msg}"),
            Self::ChecksumMismatch(which) => write!(f, "CST slab CRC32C mismatch ({which})"),
            Self::DecompressionBomb => {
                f.write_str("CST slab exceeded decompression safety ceiling")
            }
            Self::Corrupt(msg) => write!(f, "corrupt CST slab: {msg}"),
            Self::OutOfMemory => f.write_str("CST slab memory or index limit exceeded"),
            Self::Unsupported(msg) => write!(f, "unsupported CST slab option: {msg}"),
        }
    }
}

impl core::error::Error for CstSlabError {}

impl From<CompressError> for CstSlabError {
    fn from(e: CompressError) -> Self {
        match e {
            CompressError::Corrupt(m) => Self::Corrupt(m),
            CompressError::Unsupported(m) => Self::Unsupported(m),
            CompressError::OutOfMemory => Self::OutOfMemory,
        }
    }
}

/// Parsed 64-byte `CstSlabHeader` verified before any payload allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CstSlabHeader {
    pub slab_flags: u16,
    pub tree_count: u32,
    pub node_count: u32,
    pub token_count: u32,
    pub child_count: u32,
    pub trivia_count: u32,
    pub source_utf8_byte_len: u64,
    pub uncompressed_total_len: u64,
    pub block_codec: CstSlabCodec,
    pub payload_crc32c_masked: u32,
}

#[inline(always)]
const fn align64(n: usize) -> Option<usize> {
    match n.checked_add(63) {
        Some(v) => Some(v & !63),
        None => None,
    }
}

#[inline]
fn rd_arr<const N: usize>(b: &[u8], off: usize) -> Result<[u8; N], CstSlabError> {
    let end = off.checked_add(N).ok_or(CstSlabError::Truncated("field"))?;
    b.get(off..end)
        .ok_or(CstSlabError::Truncated("field"))?
        .try_into()
        .map_err(|_| CstSlabError::Truncated("field"))
}
#[inline]
fn rd_u16(b: &[u8], off: usize) -> Result<u16, CstSlabError> {
    Ok(u16::from_le_bytes(rd_arr(b, off)?))
}
#[inline]
fn rd_u32(b: &[u8], off: usize) -> Result<u32, CstSlabError> {
    Ok(u32::from_le_bytes(rd_arr(b, off)?))
}
#[inline]
fn rd_u64(b: &[u8], off: usize) -> Result<u64, CstSlabError> {
    Ok(u64::from_le_bytes(rd_arr(b, off)?))
}

impl CstSlabHeader {
    /// Serializes this header into an exact 64-byte stack frame with masked header CRC32C.
    #[must_use]
    pub(crate) fn to_bytes(self) -> [u8; CST_SLAB_HEADER_LEN] {
        let mut h = [0u8; CST_SLAB_HEADER_LEN];
        h[0x00..0x04].copy_from_slice(&CST_SLAB_MAGIC);
        h[0x04..0x06].copy_from_slice(&CST_SLAB_VERSION.to_le_bytes());
        h[0x06..0x08].copy_from_slice(&self.slab_flags.to_le_bytes());
        h[0x08..0x0C].copy_from_slice(&self.tree_count.to_le_bytes());
        h[0x0C..0x10].copy_from_slice(&self.node_count.to_le_bytes());
        h[0x10..0x14].copy_from_slice(&self.token_count.to_le_bytes());
        h[0x14..0x18].copy_from_slice(&self.child_count.to_le_bytes());
        h[0x18..0x1C].copy_from_slice(&self.trivia_count.to_le_bytes());
        h[0x20..0x28].copy_from_slice(&self.source_utf8_byte_len.to_le_bytes());
        h[0x28..0x30].copy_from_slice(&self.uncompressed_total_len.to_le_bytes());
        h[0x30] = self.block_codec as u8;
        h[0x38..0x3C].copy_from_slice(&self.payload_crc32c_masked.to_le_bytes());
        let hdr_crc = mask_crc32c(crc32c(&h[0x00..0x3C]));
        h[0x3C..0x40].copy_from_slice(&hdr_crc.to_le_bytes());
        h
    }

    /// Parses and validates a 64-byte `CstSlabHeader`, checking header CRC32C BEFORE trusting any
    /// length or allocating memory.
    pub(crate) fn parse_and_verify(src: &[u8]) -> Result<Self, CstSlabError> {
        let h = src
            .get(..CST_SLAB_HEADER_LEN)
            .ok_or(CstSlabError::Truncated("CstSlabHeader"))?;
        if unmask_crc32c(rd_u32(h, 0x3C)?) != crc32c(&h[0x00..0x3C]) {
            return Err(CstSlabError::ChecksumMismatch("CstSlabHeader"));
        }
        if h[0x00..0x04] != CST_SLAB_MAGIC {
            return Err(CstSlabError::Corrupt("invalid CstSlab magic"));
        }
        if rd_u16(h, 0x04)? != CST_SLAB_VERSION {
            return Err(CstSlabError::Unsupported("unsupported CstSlab version"));
        }
        let slab_flags = rd_u16(h, 0x06)?;
        if (slab_flags & !CST_SLAB_FLAG_ANCILLARY) != 0
            || rd_u32(h, 0x1C)? != 0
            || h[0x31..0x38] != [0u8; 7]
        {
            return Err(CstSlabError::Corrupt("invalid CstSlab flags or reserved"));
        }
        let block_codec = CstSlabCodec::from_u8(h[0x30])
            .ok_or(CstSlabError::Unsupported("unsupported CstSlab block_codec"))?;
        let uncompressed_total_len = rd_u64(h, 0x28)?;
        if usize::try_from(uncompressed_total_len).map_err(|_| CstSlabError::OutOfMemory)?
            > MAX_CST_SLAB_UNCOMPRESSED_BYTES
        {
            return Err(CstSlabError::DecompressionBomb);
        }
        Ok(Self {
            slab_flags,
            tree_count: rd_u32(h, 0x08)?,
            node_count: rd_u32(h, 0x0C)?,
            token_count: rd_u32(h, 0x10)?,
            child_count: rd_u32(h, 0x14)?,
            trivia_count: rd_u32(h, 0x18)?,
            source_utf8_byte_len: rd_u64(h, 0x20)?,
            uncompressed_total_len,
            block_codec,
            payload_crc32c_masked: rd_u32(h, 0x38)?,
        })
    }
}

#[cfg(feature = "cst")]
mod cst_impl {
    use alloc::borrow::Cow;
    use alloc::vec::Vec;

    use super::{
        CHILD_POD_LEN, CST_SLAB_FLAG_ANCILLARY, CST_SLAB_HEADER_LEN, CstSlabCodec, CstSlabError,
        CstSlabHeader, DECOMPRESS_RATIO_FLOOR_BYTES, MAX_CST_SLAB_UNCOMPRESSED_BYTES,
        MAX_DECOMPRESS_RATIO, NODE_POD_LEN, TOKEN_POD_LEN, TREE_POD_LEN, TRIVIA_POD_LEN, align64,
        rd_u32,
    };
    use crate::io::checksum::{crc32c, mask_crc32c, unmask_crc32c};
    use crate::io::compress::{compress_block, decompress_block};
    use crate::model::DEFAULT_MAX_DEPTH;
    use crate::model::cst::{
        ChildId, CstBuilder, CstLimitError, CstTree, FormatId, NodeId, SourceBuf, SourceEncoding,
        SpanRef, SyntaxKind, TokenId, TokenKind, TriviaKind, TriviaPiece, node_flags, token_flags,
    };

    const PERSISTED_NODE_FLAGS: u16 = !(node_flags::DIRTY | node_flags::SUBTREE_DIRTY);
    const PERSISTED_TOKEN_FLAGS: u8 = !token_flags::DIRTY;

    const ALL_FORMATS: [FormatId; 22] = [
        FormatId::Json,
        FormatId::Jsonc,
        FormatId::Json5,
        FormatId::Yaml,
        FormatId::Xml,
        FormatId::Ndjson,
        FormatId::Rfc7464,
        FormatId::Csv,
        FormatId::Tsv,
        FormatId::Parquet,
        FormatId::Toml,
        FormatId::Html,
        FormatId::Cbor,
        FormatId::MsgPack,
        FormatId::Ini,
        FormatId::Dotenv,
        FormatId::Hcl,
        FormatId::Properties,
        FormatId::Lua,
        FormatId::Xlsx,
        FormatId::Ods,
        FormatId::ArrowIpc,
    ];
    const ALL_ENCODINGS: [SourceEncoding; 6] = [
        SourceEncoding::Utf8 { has_bom: false },
        SourceEncoding::Utf8 { has_bom: true },
        SourceEncoding::Utf16Le { has_bom: false },
        SourceEncoding::Utf16Le { has_bom: true },
        SourceEncoding::Utf16Be { has_bom: false },
        SourceEncoding::Utf16Be { has_bom: true },
    ];
    const WIRE_TRIVIA: [TriviaKind; 8] = [
        TriviaKind::Space,
        TriviaKind::Newline,
        TriviaKind::LineComment,
        TriviaKind::BlockComment,
        TriviaKind::Directive,
        TriviaKind::Indent,
        TriviaKind::Tab,
        TriviaKind::Other,
    ];

    const fn pack_tree_flags(fmt: FormatId, enc: SourceEncoding) -> u32 {
        let etag = match enc {
            SourceEncoding::Utf8 { has_bom: false } => 0u32,
            SourceEncoding::Utf8 { has_bom: true } => 1,
            SourceEncoding::Utf16Le { has_bom: false } => 2,
            SourceEncoding::Utf16Le { has_bom: true } => 3,
            SourceEncoding::Utf16Be { has_bom: false } => 4,
            SourceEncoding::Utf16Be { has_bom: true } => 5,
        };
        (fmt as u8 as u32) | (etag << 8)
    }

    const fn unpack_tree_flags(flags: u32) -> Option<(FormatId, SourceEncoding)> {
        if (flags >> 11) != 0 {
            return None;
        }
        let (f, e) = ((flags & 0xFF) as usize, ((flags >> 8) & 0x07) as usize);
        if f < ALL_FORMATS.len() && e < ALL_ENCODINGS.len() {
            Some((ALL_FORMATS[f], ALL_ENCODINGS[e]))
        } else {
            None
        }
    }

    const TRIVIA_TO_WIRE: [u16; 8] = [1, 7, 2, 3, 4, 6, 5, 8];

    const fn trivia_to_wire(k: TriviaKind) -> u16 {
        TRIVIA_TO_WIRE[k as usize]
    }

    const fn trivia_from_wire(w: u16) -> Option<TriviaKind> {
        if w >= 1 && (w as usize) <= WIRE_TRIVIA.len() {
            Some(WIRE_TRIVIA[(w - 1) as usize])
        } else {
            None
        }
    }

    #[inline]
    fn to_u32(n: usize) -> Result<u32, CstSlabError> {
        u32::try_from(n).map_err(|_| CstSlabError::OutOfMemory)
    }

    #[inline]
    fn pad_to_64(out: &mut Vec<u8>) {
        let rem = out.len() & 63;
        if rem != 0 {
            out.resize(out.len() + (64 - rem), 0);
        }
    }

    #[inline]
    fn push_le_u16s(out: &mut Vec<u8>, vals: &[u16]) {
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }

    #[inline]
    fn push_le_u32s(out: &mut Vec<u8>, vals: &[u32]) {
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }

    #[derive(Default)]
    struct EncState {
        trees: Vec<[u32; 4]>,
        nodes: Vec<(u16, u16, [u32; 3])>,
        tokens: Vec<(u16, u16, [u32; 5])>,
        children: Vec<[u32; 2]>,
        trivia: Vec<(u16, u32, u32)>,
        source: Vec<u8>,
        stack: Vec<(NodeId, u32, usize, u32, u32)>,
    }

    impl EncState {
        fn push_node(&mut self, tree: &CstTree, nid: NodeId, sb: u32) -> Result<u32, CstSlabError> {
            if self.stack.len() >= DEFAULT_MAX_DEPTH {
                return Err(CstSlabError::Corrupt("CST depth exceeded limit"));
            }
            let n = tree
                .node(nid)
                .ok_or(CstSlabError::Corrupt("missing CST node"))?;
            let new_id = to_u32(self.nodes.len())?;
            if new_id >= ChildId::IS_TOKEN {
                return Err(CstSlabError::OutOfMemory);
            }
            let klen = tree.children_of(nid).len();
            let edge_start = to_u32(self.children.len())?;
            let new_clen = self
                .children
                .len()
                .checked_add(klen)
                .ok_or(CstSlabError::OutOfMemory)?;
            self.children.resize(new_clen, [0, 0]);
            self.nodes.push((
                n.kind,
                n.flags & PERSISTED_NODE_FLAGS,
                [edge_start, to_u32(klen)?, 0],
            ));
            self.stack.push((nid, new_id, 0, edge_start, sb));
            Ok(new_id)
        }

        fn emit_trivia(
            &mut self,
            tree: &CstTree,
            slice: &[TriviaPiece],
        ) -> Result<u32, CstSlabError> {
            for &p in slice {
                let b = tree.trivia_bytes(p);
                let (off, len) = (to_u32(self.source.len())?, to_u32(b.len())?);
                self.source.extend_from_slice(b);
                self.trivia.push((trivia_to_wire(p.kind()), off, len));
            }
            to_u32(slice.len())
        }

        fn emit_token(&mut self, tree: &CstTree, tid: TokenId) -> Result<u32, CstSlabError> {
            let tok = tree
                .token(tid)
                .ok_or(CstSlabError::Corrupt("missing CST token"))?;
            let tidx = to_u32(self.tokens.len())?;
            if tidx >= ChildId::IS_TOKEN {
                return Err(CstSlabError::OutOfMemory);
            }
            let triv_start = to_u32(self.trivia.len())?;
            let lead = self.emit_trivia(tree, tree.leading_trivia(tid))?;
            let tb = tree.token_bytes(tid);
            let (off, len) = (to_u32(self.source.len())?, to_u32(tb.len())?);
            self.source.extend_from_slice(tb);
            let trail = self.emit_trivia(tree, tree.trailing_trivia(tid))?;
            self.tokens.push((
                u16::from(tok.kind),
                u16::from(tok.flags & PERSISTED_TOKEN_FLAGS),
                [off, len, triv_start, lead, trail],
            ));
            Ok(tidx)
        }
    }

    /// Encodes a single `CstTree` as an ancillary `"sty.cst"` file-level lossless slab.
    pub(crate) fn encode_ancillary_cst_tree(
        tree: &CstTree,
        codec: CstSlabCodec,
        out: &mut Vec<u8>,
    ) -> Result<(), CstSlabError> {
        encode_cst_slab(&[tree], codec, CST_SLAB_FLAG_ANCILLARY, out)
    }

    /// Encodes one or more `CstTree`s into Paper E's 64-byte-aligned POD dual-slab wire format
    /// in strict topological pre-order (`child > parent`) with zero recursion.
    pub(crate) fn encode_cst_slab(
        trees: &[&CstTree],
        codec: CstSlabCodec,
        slab_flags: u16,
        out: &mut Vec<u8>,
    ) -> Result<(), CstSlabError> {
        if (slab_flags & !CST_SLAB_FLAG_ANCILLARY) != 0 {
            return Err(CstSlabError::Corrupt("unknown CstSlab flags"));
        }
        let mut st = EncState::default();
        for &tree in trees {
            let src_start = to_u32(st.source.len())?;
            let tflags = pack_tree_flags(tree.format(), tree.source().encoding());
            if tree.root().is_none() || tree.node(tree.root()).is_none() {
                st.trees.push([u32::MAX, src_start, 0, tflags]);
                continue;
            }
            let root_new = st.push_node(tree, tree.root(), src_start)?;
            while let Some(top) = st.stack.last_mut() {
                let kids = tree.children_of(top.0);
                if top.2 < kids.len() {
                    let (idx, slot) = (top.2, (top.3 as usize) + top.2);
                    top.2 += 1;
                    let cid = kids[idx];
                    if let Some(cnid) = cid.as_node() {
                        let meta = tree.node(cnid).map_or(0, |n| n.meta);
                        let sb = to_u32(st.source.len())?;
                        let cnew = st.push_node(tree, cnid, sb)?;
                        st.children[slot] = [cnew, meta];
                    } else if let Some(ctid) = cid.as_token() {
                        let tnew = st.emit_token(tree, ctid)?;
                        st.children[slot] = [tnew | ChildId::IS_TOKEN, 0];
                    }
                } else if let Some((_, nid, _, _, start_byte)) = st.stack.pop() {
                    st.nodes[nid as usize].2[2] =
                        to_u32(st.source.len())?.saturating_sub(start_byte);
                }
            }
            let src_len = to_u32(st.source.len())?.saturating_sub(src_start);
            st.trees.push([root_new, src_start, src_len, tflags]);
        }

        let mut raw = Vec::new();
        for t in &st.trees {
            push_le_u32s(&mut raw, t);
        }
        pad_to_64(&mut raw);
        for &(sk, nf, w) in &st.nodes {
            push_le_u16s(&mut raw, &[sk, nf]);
            push_le_u32s(&mut raw, &w);
        }
        pad_to_64(&mut raw);
        for &(tk, tf, w) in &st.tokens {
            push_le_u16s(&mut raw, &[tk, tf]);
            push_le_u32s(&mut raw, &w);
        }
        pad_to_64(&mut raw);
        for c in &st.children {
            push_le_u32s(&mut raw, c);
        }
        pad_to_64(&mut raw);
        for &(k, off, len) in &st.trivia {
            push_le_u16s(&mut raw, &[k, 0]);
            push_le_u32s(&mut raw, &[off, len]);
        }
        pad_to_64(&mut raw);
        raw.extend_from_slice(&st.source);
        pad_to_64(&mut raw);

        if raw.len() > MAX_CST_SLAB_UNCOMPRESSED_BYTES {
            return Err(CstSlabError::OutOfMemory);
        }
        let mut compressed = Vec::new();
        let payload: &[u8] = match codec {
            CstSlabCodec::None => &raw,
            CstSlabCodec::Lz4Raw | CstSlabCodec::Zstd => {
                compress_block(codec.to_io_codec(), &raw, &mut compressed)?;
                &compressed
            }
        };
        let header = CstSlabHeader {
            slab_flags,
            tree_count: to_u32(st.trees.len())?,
            node_count: to_u32(st.nodes.len())?,
            token_count: to_u32(st.tokens.len())?,
            child_count: to_u32(st.children.len())?,
            trivia_count: to_u32(st.trivia.len())?,
            source_utf8_byte_len: st.source.len() as u64,
            uncompressed_total_len: raw.len() as u64,
            block_codec: codec,
            payload_crc32c_masked: mask_crc32c(crc32c(payload)),
        };
        out.clear();
        let total_out = CST_SLAB_HEADER_LEN
            .checked_add(payload.len())
            .ok_or(CstSlabError::OutOfMemory)?;
        out.try_reserve_exact(total_out)
            .map_err(|_| CstSlabError::OutOfMemory)?;
        out.extend_from_slice(&header.to_bytes());
        out.extend_from_slice(payload);
        Ok(())
    }

    fn slice_sections<'a>(
        hdr: &CstSlabHeader,
        buf: &'a [u8],
    ) -> Result<[&'a [u8]; 6], CstSlabError> {
        let mul = |cnt: u32, stride: usize| -> Result<usize, CstSlabError> {
            usize::try_from(cnt)
                .map_err(|_| CstSlabError::OutOfMemory)?
                .checked_mul(stride)
                .ok_or(CstSlabError::Corrupt("section size overflow"))
        };
        let sizes = [
            mul(hdr.tree_count, TREE_POD_LEN)?,
            mul(hdr.node_count, NODE_POD_LEN)?,
            mul(hdr.token_count, TOKEN_POD_LEN)?,
            mul(hdr.child_count, CHILD_POD_LEN)?,
            mul(hdr.trivia_count, TRIVIA_POD_LEN)?,
            usize::try_from(hdr.source_utf8_byte_len).map_err(|_| CstSlabError::OutOfMemory)?,
        ];
        let (mut off, mut out) = (0usize, [&b""[..]; 6]);
        for (i, &raw) in sizes.iter().enumerate() {
            let end = off
                .checked_add(raw)
                .ok_or(CstSlabError::Corrupt("section offset"))?;
            let pad = align64(raw).ok_or(CstSlabError::Corrupt("section pad"))?;
            out[i] = buf
                .get(off..end)
                .ok_or(CstSlabError::Truncated("section"))?;
            off = off
                .checked_add(pad)
                .ok_or(CstSlabError::Corrupt("section next"))?;
        }
        if (off as u64) != hdr.uncompressed_total_len || off != buf.len() {
            return Err(CstSlabError::Corrupt(
                "uncompressed_total_len section sum mismatch",
            ));
        }
        Ok(out)
    }

    #[inline]
    fn le16(c: &[u8], o: usize) -> u16 {
        u16::from_le_bytes([c[o], c[o + 1]])
    }
    #[inline]
    fn le32(c: &[u8], o: usize) -> u32 {
        u32::from_le_bytes([c[o], c[o + 1], c[o + 2], c[o + 3]])
    }

    /// Zero-copy POD accessors over the 64B-aligned uncompressed sections.
    struct SlabView<'a> {
        nodes: &'a [[u8; NODE_POD_LEN]],
        tokens: &'a [[u8; TOKEN_POD_LEN]],
        children: &'a [[u8; CHILD_POD_LEN]],
        trivia: &'a [[u8; TRIVIA_POD_LEN]],
    }

    impl SlabView<'_> {
        #[inline]
        fn node(&self, i: usize) -> (u16, u16, usize, usize, usize) {
            let c = &self.nodes[i];
            (
                le16(c, 0),
                le16(c, 2),
                le32(c, 4) as usize,
                le32(c, 8) as usize,
                le32(c, 12) as usize,
            )
        }
        #[inline]
        fn edge(&self, i: usize) -> (u32, u32) {
            let c = &self.children[i];
            (le32(c, 0), le32(c, 4))
        }
        #[inline]
        fn token(&self, i: usize) -> (u16, u16, u32, u32, usize, usize, usize) {
            let c = &self.tokens[i];
            (
                le16(c, 0),
                le16(c, 2),
                le32(c, 4),
                le32(c, 8),
                le32(c, 12) as usize,
                le32(c, 16) as usize,
                le32(c, 20) as usize,
            )
        }
        #[inline]
        fn triv(&self, i: usize) -> (u16, u16, u32, u32) {
            let c = &self.trivia[i];
            (le16(c, 0), le16(c, 2), le32(c, 4), le32(c, 8))
        }
    }

    /// Decodes, verifies in O(N) non-recursive time, and reconstructs every `CstTree` in a
    /// `"sty.cst"` or `PageKind::CstSlab` frame.
    pub(crate) fn decode_cst_slab(
        src: &[u8],
    ) -> Result<(CstSlabHeader, Vec<CstTree>), CstSlabError> {
        let hdr = CstSlabHeader::parse_and_verify(src)?;
        let expected_len =
            usize::try_from(hdr.uncompressed_total_len).map_err(|_| CstSlabError::OutOfMemory)?;
        let stored = src
            .get(CST_SLAB_HEADER_LEN..)
            .ok_or(CstSlabError::Truncated("payload"))?;
        if unmask_crc32c(hdr.payload_crc32c_masked) != crc32c(stored) {
            return Err(CstSlabError::ChecksumMismatch("CstSlab payload"));
        }

        let payload: Cow<'_, [u8]> = match hdr.block_codec {
            CstSlabCodec::None => {
                if stored.len() != expected_len {
                    return Err(CstSlabError::Corrupt(
                        "uncompressed CST slab length mismatch",
                    ));
                }
                Cow::Borrowed(stored)
            }
            CstSlabCodec::Lz4Raw | CstSlabCodec::Zstd => {
                let cap = stored
                    .len()
                    .saturating_mul(MAX_DECOMPRESS_RATIO)
                    .max(DECOMPRESS_RATIO_FLOOR_BYTES);
                if expected_len > cap || expected_len > MAX_CST_SLAB_UNCOMPRESSED_BYTES {
                    return Err(CstSlabError::DecompressionBomb);
                }
                let mut decompressed = Vec::new();
                decompress_block(
                    hdr.block_codec.to_io_codec(),
                    stored,
                    expected_len,
                    &mut decompressed,
                    MAX_CST_SLAB_UNCOMPRESSED_BYTES,
                )?;
                if decompressed.len() != expected_len {
                    return Err(CstSlabError::DecompressionBomb);
                }
                Cow::Owned(decompressed)
            }
        };

        let [trees_b, nodes_b, tokens_b, children_b, trivia_b, source_b] =
            slice_sections(&hdr, payload.as_ref())?;
        let source_str =
            core::str::from_utf8(source_b).map_err(|_| CstSlabError::Corrupt("invalid UTF-8"))?;
        let view = SlabView {
            nodes: nodes_b.as_chunks::<NODE_POD_LEN>().0,
            tokens: tokens_b.as_chunks::<TOKEN_POD_LEN>().0,
            children: children_b.as_chunks::<CHILD_POD_LEN>().0,
            trivia: trivia_b.as_chunks::<TRIVIA_POD_LEN>().0,
        };
        let (nc, tc, cc, vc) = (
            view.nodes.len(),
            view.tokens.len(),
            view.children.len(),
            view.trivia.len(),
        );

        for i in 0..tc {
            let (tk, tf, off, len, ts, lead, trail) = view.token(i);
            if tk > u16::from(u8::MAX) || tf > u16::from(u8::MAX) {
                return Err(CstSlabError::Corrupt("token kind/flags > u8::MAX"));
            }
            validate_utf8_span(source_str, off, len)?;
            if lead
                .checked_add(trail)
                .and_then(|s| ts.checked_add(s))
                .is_none_or(|e| e > vc)
            {
                return Err(CstSlabError::Corrupt("token trivia OOB"));
            }
        }
        for i in 0..vc {
            let (k, flags, off, len) = view.triv(i);
            if trivia_from_wire(k).is_none() || flags != 0 {
                return Err(CstSlabError::Corrupt("invalid trivia kind/flags"));
            }
            validate_utf8_span(source_str, off, len)?;
        }

        // O(N) non-recursive strict topological pre-order (c > p) & single-parent verification.
        let mut node_claimed = try_vec(nc)?;
        node_claimed.resize(nc, false);
        let mut tok_claimed = try_vec(tc)?;
        tok_claimed.resize(tc, false);
        for p in 0..nc {
            let (_, _, s, cl, _) = view.node(p);
            let e = s
                .checked_add(cl)
                .ok_or(CstSlabError::Corrupt("child overflow"))?;
            if e > cc {
                return Err(CstSlabError::Corrupt("node child slice OOB"));
            }
            for ei in s..e {
                let (target, _) = view.edge(ei);
                if (target & ChildId::IS_TOKEN) == 0 {
                    let c = target as usize;
                    if c <= p || c >= nc || core::mem::replace(&mut node_claimed[c], true) {
                        return Err(CstSlabError::Corrupt("child cycle, OOB, or shared node"));
                    }
                } else {
                    let t = (target & !ChildId::IS_TOKEN) as usize;
                    if t >= tc || core::mem::replace(&mut tok_claimed[t], true) {
                        return Err(CstSlabError::Corrupt("token OOB or shared"));
                    }
                }
            }
        }

        // Iterative reconstruction & exact contiguous byte-range coverage check.
        let mut out_trees = try_vec(hdr.tree_count as usize)?;
        let mut stack: Vec<(usize, usize, usize)> = Vec::new();
        for c in trees_b.as_chunks::<TREE_POD_LEN>().0 {
            let (root_raw, src_off_u, src_len_u, tflags) =
                (rd_u32(c, 0)?, rd_u32(c, 4)?, rd_u32(c, 8)?, rd_u32(c, 12)?);
            let (fmt, enc) =
                unpack_tree_flags(tflags).ok_or(CstSlabError::Corrupt("invalid tree_flags"))?;
            let (src_off, src_end) = validate_utf8_span(source_str, src_off_u, src_len_u)?;
            let mut builder =
                CstBuilder::new(fmt, build_source_buf(&source_b[src_off..src_end], enc)?);
            if root_raw == u32::MAX {
                if src_len_u != 0 {
                    return Err(CstSlabError::Corrupt(
                        "empty CST root has non-zero source len",
                    ));
                }
                out_trees.push(builder.finish().map_err(map_cst_limit)?);
                continue;
            }
            let ridx = root_raw as usize;
            if ridx >= nc || core::mem::replace(&mut node_claimed[ridx], true) {
                return Err(CstSlabError::Corrupt(
                    "root_node_idx OOB or already claimed",
                ));
            }
            let mut cursor = src_off;
            stack.clear();
            let (rsk, rnf, _, _, _) = view.node(ridx);
            builder
                .start_node(SyntaxKind(rsk), rnf, 0)
                .map_err(map_cst_limit)?;
            stack.push((ridx, 0, cursor));

            while let Some(top) = stack.last_mut() {
                let (_, _, fc, cl, span_len) = view.node(top.0);
                if top.1 < cl {
                    let (target, slot_meta) = view.edge(fc + top.1);
                    top.1 += 1;
                    if (target & ChildId::IS_TOKEN) == 0 {
                        if stack.len() >= DEFAULT_MAX_DEPTH {
                            return Err(CstSlabError::Corrupt(
                                "CST depth exceeds DEFAULT_MAX_DEPTH",
                            ));
                        }
                        let ci = target as usize;
                        let (csk, cnf, _, _, _) = view.node(ci);
                        builder
                            .start_node(SyntaxKind(csk), cnf, slot_meta)
                            .map_err(map_cst_limit)?;
                        stack.push((ci, 0, cursor));
                    } else {
                        let (tk, tf, toff, tlen, ts, lead, trail) =
                            view.token((target & !ChildId::IS_TOKEN) as usize);
                        let (le, te) = (ts + lead, ts + lead + trail);
                        let l0 = builder.mark_trivia();
                        for ti in ts..le {
                            cursor = push_dec_trivia(
                                &mut builder,
                                view.triv(ti),
                                cursor,
                                src_off,
                                src_end,
                            )?;
                        }
                        let l1 = builder.mark_trivia();
                        cursor = consume_contiguous(cursor, src_off, src_end, toff, tlen)?;
                        let span = SpanRef::source((toff as usize) - src_off, tlen as usize)
                            .map_err(map_cst_limit)?;
                        for ti in le..te {
                            cursor = push_dec_trivia(
                                &mut builder,
                                view.triv(ti),
                                cursor,
                                src_off,
                                src_end,
                            )?;
                        }
                        let t1 = builder.mark_trivia();
                        builder
                            .push_token_marked(TokenKind(tk as u8), tf as u8, span, l0, l1, t1)
                            .map_err(map_cst_limit)?;
                    }
                } else if let Some((_, _, start_cursor)) = stack.pop() {
                    if cursor - start_cursor != span_len {
                        return Err(CstSlabError::Corrupt("CST node span_byte_len mismatch"));
                    }
                    builder.finish_node().map_err(map_cst_limit)?;
                }
            }
            if cursor != src_end {
                return Err(CstSlabError::Corrupt(
                    "CST tokens/trivia did not cover tree source range",
                ));
            }
            out_trees.push(builder.finish().map_err(map_cst_limit)?);
        }
        Ok((hdr, out_trees))
    }

    /// Decodes a single ancillary `"sty.cst"` tree, validating `tree_count == 1`.
    pub(crate) fn decode_ancillary_cst_tree(src: &[u8]) -> Result<CstTree, CstSlabError> {
        let (_, mut trees) = decode_cst_slab(src)?;
        if trees.len() != 1 {
            return Err(CstSlabError::Corrupt(
                "ancillary sty.cst slab must contain exactly one tree",
            ));
        }
        trees
            .pop()
            .ok_or(CstSlabError::Corrupt("missing ancillary CST tree"))
    }

    fn try_vec<T>(cap: usize) -> Result<Vec<T>, CstSlabError> {
        let mut v = Vec::new();
        v.try_reserve_exact(cap)
            .map_err(|_| CstSlabError::OutOfMemory)?;
        Ok(v)
    }

    fn push_dec_trivia(
        builder: &mut CstBuilder,
        (k, _, off, len): (u16, u16, u32, u32),
        cursor: usize,
        src_off: usize,
        src_end: usize,
    ) -> Result<usize, CstSlabError> {
        let next = consume_contiguous(cursor, src_off, src_end, off, len)?;
        let kind = trivia_from_wire(k).ok_or(CstSlabError::Corrupt("invalid trivia_kind"))?;
        let piece = TriviaPiece::new(kind, false, (off as usize) - src_off, len as usize)
            .map_err(map_cst_limit)?;
        builder.push_trivia(piece).map_err(map_cst_limit)?;
        Ok(next)
    }

    #[inline]
    fn validate_utf8_span(s: &str, offset: u32, len: u32) -> Result<(usize, usize), CstSlabError> {
        let start = offset as usize;
        let end = start
            .checked_add(len as usize)
            .ok_or(CstSlabError::Corrupt("span overflow"))?;
        if end > s.len() || !s.is_char_boundary(start) || !s.is_char_boundary(end) {
            return Err(CstSlabError::Corrupt("span OOB or splits UTF-8 codepoint"));
        }
        Ok((start, end))
    }

    #[inline]
    fn consume_contiguous(
        cursor: usize,
        src_off: usize,
        src_end: usize,
        off: u32,
        len: u32,
    ) -> Result<usize, CstSlabError> {
        let o = off as usize;
        let e = o
            .checked_add(len as usize)
            .ok_or(CstSlabError::Corrupt("span end overflow"))?;
        if o != cursor || o < src_off || e > src_end {
            return Err(CstSlabError::Corrupt(
                "CST span gap, overlap, or out-of-tree range",
            ));
        }
        Ok(e)
    }

    fn build_source_buf(utf8: &[u8], enc: SourceEncoding) -> Result<SourceBuf, CstSlabError> {
        if enc == (SourceEncoding::Utf8 { has_bom: false }) {
            let mut copy = try_vec(utf8.len())?;
            copy.extend_from_slice(utf8);
            SourceBuf::from_utf8(copy).map_err(map_cst_limit)
        } else {
            let encoded = SourceBuf::encode_from_utf8(utf8, enc).map_err(map_cst_limit)?;
            SourceBuf::from_encoded(&encoded, enc).map_err(map_cst_limit)
        }
    }

    fn map_cst_limit(e: CstLimitError) -> CstSlabError {
        match e {
            CstLimitError::InvalidUtf8 | CstLimitError::InvalidUtf16 => {
                CstSlabError::Corrupt("invalid CST UTF encoding")
            }
            CstLimitError::UnbalancedTree => CstSlabError::Corrupt("unbalanced CST tree"),
            _ => CstSlabError::OutOfMemory,
        }
    }
}

#[cfg(feature = "cst")]
#[allow(unused_imports)]
pub(crate) use cst_impl::*;

#[cfg(all(test, feature = "cst"))]
mod tests {
    use alloc::vec::Vec;

    use super::*;
    use crate::formats::dispatch::cst_driver;
    use crate::model::cst::{FormatId, SourceBuf, SourceEncoding};

    fn roundtrip_format(fmt: FormatId, input: &[u8], enc: SourceEncoding) {
        let Some(driver) = cst_driver(fmt) else {
            return;
        };
        let encoded_in = SourceBuf::encode_from_utf8(input, enc).unwrap();
        let src = SourceBuf::from_encoded(&encoded_in, enc).unwrap();
        let tree = driver.parse(src).expect("parse CST");
        let expected_bytes = tree.render();
        assert_eq!(expected_bytes.as_slice(), input);

        for codec in [CstSlabCodec::None, CstSlabCodec::Lz4Raw] {
            let mut wire = Vec::new();
            encode_ancillary_cst_tree(&tree, codec, &mut wire).unwrap();
            let decoded = decode_ancillary_cst_tree(&wire).unwrap();
            assert_eq!(decoded.format(), fmt);
            assert_eq!(decoded.source().encoding(), enc);
            assert_eq!(decoded.render(), expected_bytes);
            assert_eq!(decoded.nodes().len(), tree.nodes().len());
            assert_eq!(decoded.tokens().len(), tree.tokens().len());
        }

        #[cfg(all(feature = "io-zstd-c", not(target_family = "wasm"), not(miri)))]
        {
            let mut wire = Vec::new();
            encode_ancillary_cst_tree(&tree, CstSlabCodec::Zstd, &mut wire).unwrap();
            let decoded = decode_ancillary_cst_tree(&wire).unwrap();
            assert_eq!(decoded.render(), expected_bytes);
        }
    }

    #[cfg(feature = "fmt-json")]
    #[test]
    fn jsonc_lossless_roundtrip_and_encodings() {
        let jsonc = b"// leading comment\n{\n  /* block */\n  \"a\": [1, 2, 3,], // trailing comma\n  \"b\": \"caf\xC3\xA9\",\n}\n";
        roundtrip_format(
            FormatId::Jsonc,
            jsonc,
            SourceEncoding::Utf8 { has_bom: false },
        );
        roundtrip_format(
            FormatId::Jsonc,
            jsonc,
            SourceEncoding::Utf8 { has_bom: true },
        );
        roundtrip_format(
            FormatId::Jsonc,
            jsonc,
            SourceEncoding::Utf16Le { has_bom: true },
        );
    }

    #[cfg(feature = "fmt-yaml")]
    #[test]
    fn yaml_anchors_and_comments_lossless_roundtrip() {
        let yaml = b"# config header\ndefaults: &def\n  retries: 3 # inline\nservice:\n  <<: *def\n  name: api\n";
        roundtrip_format(
            FormatId::Yaml,
            yaml,
            SourceEncoding::Utf8 { has_bom: false },
        );
    }

    #[cfg(feature = "fmt-xml")]
    #[test]
    fn xml_namespaces_pi_and_cdata_lossless_roundtrip() {
        let xml = b"<?xml version=\"1.0\"?>\n<?app-pi target?>\n<!-- note -->\n<ns:root xmlns:ns=\"urn:x\"><![CDATA[<raw>&]]></ns:root>\n";
        roundtrip_format(FormatId::Xml, xml, SourceEncoding::Utf8 { has_bom: false });
    }

    #[cfg(feature = "fmt-config")]
    #[test]
    fn toml_and_hcl_lossless_roundtrip() {
        let toml = b"# toml comment\n[server]\nhost = \"localhost\" # inline\nports = [80, 443]\n";
        roundtrip_format(
            FormatId::Toml,
            toml,
            SourceEncoding::Utf8 { has_bom: false },
        );
        let hcl = b"# hcl comment\nresource \"aws_s3\" \"b\" {\n  bucket = \"logs\" // slash\n}\n";
        roundtrip_format(FormatId::Hcl, hcl, SourceEncoding::Utf8 { has_bom: false });
    }

    #[cfg(feature = "fmt-json")]
    #[test]
    fn multi_tree_columnar_cst_slab_roundtrip() {
        let driver = cst_driver(FormatId::Jsonc).unwrap();
        let t1 = driver
            .parse(SourceBuf::from_utf8(b"/* t1 */ {\"x\": 1}".to_vec()).unwrap())
            .unwrap();
        let t2 = driver
            .parse(SourceBuf::from_utf8(b"{\"y\": [true, false]} // t2\n".to_vec()).unwrap())
            .unwrap();
        let mut wire = Vec::new();
        encode_cst_slab(&[&t1, &t2], CstSlabCodec::Lz4Raw, 0, &mut wire).unwrap();
        let (hdr, decoded) = decode_cst_slab(&wire).unwrap();
        assert_eq!(hdr.tree_count, 2);
        assert_eq!(hdr.slab_flags, 0);
        assert_eq!(decoded.len(), 2);
        assert_eq!(decoded[0].render(), t1.render());
        assert_eq!(decoded[1].render(), t2.render());
    }

    fn resign_uncompressed_slab(wire: &mut [u8]) {
        let payload_crc = mask_crc32c(crc32c(&wire[CST_SLAB_HEADER_LEN..]));
        wire[0x38..0x3C].copy_from_slice(&payload_crc.to_le_bytes());
        let hdr_crc = mask_crc32c(crc32c(&wire[0x00..0x3C]));
        wire[0x3C..0x40].copy_from_slice(&hdr_crc.to_le_bytes());
    }

    #[cfg(feature = "fmt-json")]
    #[test]
    fn corrupt_cyclic_oob_bad_crc_and_bomb_rejected() {
        let driver = cst_driver(FormatId::Jsonc).unwrap();
        let tree = driver
            .parse(SourceBuf::from_utf8(b"{\"a\": [1, 2]}".to_vec()).unwrap())
            .unwrap();
        let mut wire = Vec::new();
        encode_ancillary_cst_tree(&tree, CstSlabCodec::None, &mut wire).unwrap();

        let mut bad_hdr = wire.clone();
        bad_hdr[0x3C] ^= 0x01;
        assert_eq!(
            decode_cst_slab(&bad_hdr).unwrap_err(),
            CstSlabError::ChecksumMismatch("CstSlabHeader")
        );

        let mut bad_pay = wire.clone();
        bad_pay[CST_SLAB_HEADER_LEN] ^= 0xFF;
        assert_eq!(
            decode_cst_slab(&bad_pay).unwrap_err(),
            CstSlabError::ChecksumMismatch("CstSlab payload")
        );

        for cut in [0usize, 1, 32, 63, 64, wire.len() - 1] {
            assert!(decode_cst_slab(&wire[..cut]).is_err());
        }

        let hdr = CstSlabHeader::parse_and_verify(&wire).unwrap();
        let t_pad = align64(hdr.tree_count as usize * TREE_POD_LEN).unwrap();
        let n_pad = align64(hdr.node_count as usize * NODE_POD_LEN).unwrap();
        let k_pad = align64(hdr.token_count as usize * TOKEN_POD_LEN).unwrap();
        let children_off = CST_SLAB_HEADER_LEN + t_pad + n_pad + k_pad;

        let mut cyclic = wire.clone();
        cyclic[children_off..children_off + 4].copy_from_slice(&0u32.to_le_bytes());
        resign_uncompressed_slab(&mut cyclic);
        assert!(matches!(
            decode_cst_slab(&cyclic).unwrap_err(),
            CstSlabError::Corrupt(_)
        ));

        let tokens_off = CST_SLAB_HEADER_LEN + t_pad + n_pad;
        let mut oob_tok = wire.clone();
        oob_tok[tokens_off + 4..tokens_off + 8].copy_from_slice(&999_999u32.to_le_bytes());
        resign_uncompressed_slab(&mut oob_tok);
        assert!(matches!(
            decode_cst_slab(&oob_tok).unwrap_err(),
            CstSlabError::Corrupt(_)
        ));

        let mut bomb = wire;
        let huge = (MAX_CST_SLAB_UNCOMPRESSED_BYTES as u64) + 64;
        bomb[0x28..0x30].copy_from_slice(&huge.to_le_bytes());
        resign_uncompressed_slab(&mut bomb);
        assert_eq!(
            decode_cst_slab(&bomb).unwrap_err(),
            CstSlabError::DecompressionBomb
        );
    }
}
