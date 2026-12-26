//! `"sty.cst"` file-level lossless CST slab & columnar `PageKind::CstSlab` 64-byte-aligned POD
//! dual-slab codec with O(N) non-recursive DAG/span/coverage verifier (`#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use super::StyError;
use super::wire::{
    BlockCodec, LeCursor, MAX_CST_SLAB_UNCOMPRESSED_BYTES, compute_masked_crc, push_le,
    read_u32_le, verify_masked_crc, wire_len_to_usize,
};

pub(crate) const CST_SLAB_MAGIC: [u8; 4] = *b"STYC";
pub(crate) const CST_SLAB_VERSION: u16 = 1;
pub(crate) const CST_SLAB_HEADER_LEN: usize = 64;
pub(crate) const CST_SLAB_FLAG_ANCILLARY: u16 = 1 << 0;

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
    pub block_codec: BlockCodec,
    pub payload_crc32c_masked: u32,
}

impl CstSlabHeader {
    #[allow(dead_code)]
    #[must_use]
    pub(crate) fn to_bytes(self) -> [u8; CST_SLAB_HEADER_LEN] {
        let mut v = Vec::with_capacity(CST_SLAB_HEADER_LEN);
        v.extend_from_slice(&CST_SLAB_MAGIC);
        push_le!(
            v,
            CST_SLAB_VERSION,
            self.slab_flags,
            self.tree_count,
            self.node_count,
            self.token_count,
            self.child_count,
            self.trivia_count,
            0u32,
            self.source_utf8_byte_len,
            self.uncompressed_total_len
        );
        v.extend_from_slice(&[self.block_codec as u8, 0, 0, 0, 0, 0, 0, 0]);
        push_le!(v, self.payload_crc32c_masked);
        push_le!(v, compute_masked_crc(&v));
        v.as_chunks::<CST_SLAB_HEADER_LEN>().0[0]
    }

    pub(crate) fn parse_and_verify(src: &[u8]) -> Result<Self, StyError> {
        let h = src
            .get(..CST_SLAB_HEADER_LEN)
            .ok_or(StyError::CorruptFormat("trunc CstSlabHeader"))?;
        verify_masked_crc(&h[..0x3C], read_u32_le(h, 0x3C)?, "CstSlabHeader")?;
        let mut c = LeCursor::new(h);
        if c.arr::<4>()? != CST_SLAB_MAGIC {
            return Err(StyError::CorruptFormat("bad CstSlab magic"));
        }
        if c.u16()? != CST_SLAB_VERSION {
            return Err(StyError::UnsupportedCapability("bad CstSlab ver"));
        }
        let slab_flags = c.u16()?;
        if (slab_flags & !CST_SLAB_FLAG_ANCILLARY) != 0 {
            return Err(StyError::InvalidReservedBytes("CstSlab flags"));
        }
        let s = Self {
            slab_flags,
            tree_count: c.u32()?,
            node_count: c.u32()?,
            token_count: c.u32()?,
            child_count: c.u32()?,
            trivia_count: c.u32()?,
            source_utf8_byte_len: {
                c.check_zeros(4, "CstSlabHeader res0")?;
                c.u64()?
            },
            uncompressed_total_len: c.u64()?,
            block_codec: BlockCodec::from_footer_u8(c.u8()?)?,
            payload_crc32c_masked: {
                c.check_zeros(7, "CstSlabHeader res1")?;
                c.u32()?
            },
        };
        if wire_len_to_usize(s.uncompressed_total_len)? > MAX_CST_SLAB_UNCOMPRESSED_BYTES {
            return Err(StyError::DecompressionBombOrMismatch("CST slab cap"));
        }
        Ok(s)
    }
}

#[cfg(feature = "cst")]
mod cst_impl {
    use alloc::vec::Vec;

    use super::{CST_SLAB_FLAG_ANCILLARY, CST_SLAB_HEADER_LEN, CstSlabHeader};
    use crate::io::compress::compress_block;
    use crate::model::DEFAULT_MAX_DEPTH;
    use crate::model::cst::{
        ChildId, CstBuilder, CstLimitError, CstTree, FormatId, NodeId, SourceBuf, SourceEncoding,
        SpanRef, SyntaxKind, TokenId, TokenKind, TriviaKind, TriviaPiece, node_flags, token_flags,
    };

    use super::super::StyError;
    use super::super::wire::{
        BlockCodec, MAX_CST_SLAB_UNCOMPRESSED_BYTES, align_up_usize, check_all_zero,
        compute_masked_crc, decompress_checked, pad_to_align, push_le, try_alloc_vec,
        try_reserve_bytes, try_vec, verify_masked_crc, wire_len_to_usize,
    };

    const TREE_POD_LEN: usize = 16;
    const NODE_POD_LEN: usize = 20;
    const TOKEN_POD_LEN: usize = 24;
    const CHILD_POD_LEN: usize = 4;
    const TRIVIA_POD_LEN: usize = 12;
    const PERSISTED_NODE_FLAGS: u16 =
        node_flags::FLOW | node_flags::XML_SPACE_PRESERVE | node_flags::MERGED_MAP;
    const PERSISTED_TOKEN_FLAGS: u8 = token_flags::SINGLE_QUOTED
        | token_flags::DOUBLE_QUOTED
        | token_flags::BLOCK_SCALAR
        | token_flags::HAS_COMMENT;

    const ALL_FORMATS: [FormatId; 23] = [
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
        FormatId::Sty,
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
    const TRIVIA_TO_WIRE: [u16; 8] = [1, 7, 2, 3, 4, 6, 5, 8];

    const fn pack_tree_flags(fmt: FormatId, enc: SourceEncoding) -> u32 {
        let etag = match enc {
            SourceEncoding::Utf8 { has_bom: false } => 0u32,
            SourceEncoding::Utf8 { has_bom: true } => 1,
            SourceEncoding::Utf16Le { has_bom: false } => 2,
            SourceEncoding::Utf16Le { has_bom: true } => 3,
            SourceEncoding::Utf16Be { has_bom: false } => 4,
            SourceEncoding::Utf16Be { has_bom: true } => 5,
        };
        (fmt as u32) | (etag << 8)
    }

    const fn unpack_tree_flags(flags: u32) -> Option<(FormatId, SourceEncoding)> {
        let (f, e) = ((flags & 0xFF) as usize, ((flags >> 8) & 0x07) as usize);
        if (flags >> 11) == 0 && f < ALL_FORMATS.len() && e < ALL_ENCODINGS.len() {
            Some((ALL_FORMATS[f], ALL_ENCODINGS[e]))
        } else {
            None
        }
    }

    const fn trivia_from_wire(w: u16) -> Option<TriviaKind> {
        if w >= 1 && (w as usize) <= WIRE_TRIVIA.len() {
            Some(WIRE_TRIVIA[(w - 1) as usize])
        } else {
            None
        }
    }

    #[inline]
    fn to_u32(n: usize) -> Result<u32, StyError> {
        u32::try_from(n).map_err(|_| StyError::OutOfMemory)
    }
    #[inline]
    fn le16(c: &[u8], o: usize) -> u16 {
        u16::from_le_bytes([c[o], c[o + 1]])
    }
    #[inline]
    fn le32(c: &[u8], o: usize) -> u32 {
        u32::from_le_bytes([c[o], c[o + 1], c[o + 2], c[o + 3]])
    }

    #[derive(Default)]
    struct EncState {
        trees: Vec<[u32; 4]>,
        nodes: Vec<(u16, u16, [u32; 4])>,
        tokens: Vec<(u16, u16, [u32; 5])>,
        children: Vec<u32>,
        trivia: Vec<(u16, u32, u32)>,
        source: Vec<u8>,
        stack: Vec<(NodeId, u32, usize, u32, u32)>,
    }

    impl EncState {
        fn push_node(&mut self, tree: &CstTree, nid: NodeId, sb: u32) -> Result<u32, StyError> {
            if self.stack.len() >= DEFAULT_MAX_DEPTH {
                return Err(StyError::CorruptFormat("CST depth limit"));
            }
            let n = tree
                .node(nid)
                .ok_or(StyError::CorruptFormat("missing CST node"))?;
            let new_id = to_u32(self.nodes.len())?;
            if new_id >= ChildId::IS_TOKEN {
                return Err(StyError::OutOfMemory);
            }
            let (klen, edge_start) = (tree.children_of(nid).len(), to_u32(self.children.len())?);
            let new_clen = self
                .children
                .len()
                .checked_add(klen)
                .ok_or(StyError::OutOfMemory)?;
            self.children.resize(new_clen, 0);
            self.nodes.push((
                n.kind,
                n.flags & PERSISTED_NODE_FLAGS,
                [edge_start, to_u32(klen)?, 0, n.meta],
            ));
            self.stack.push((nid, new_id, 0, edge_start, sb));
            Ok(new_id)
        }

        fn emit_trivia(&mut self, tree: &CstTree, slice: &[TriviaPiece]) -> Result<u32, StyError> {
            for &p in slice {
                let b = tree.trivia_bytes(p);
                let (off, len) = (to_u32(self.source.len())?, to_u32(b.len())?);
                self.source.extend_from_slice(b);
                self.trivia
                    .push((TRIVIA_TO_WIRE[p.kind() as usize], off, len));
            }
            to_u32(slice.len())
        }

        fn emit_token(&mut self, tree: &CstTree, tid: TokenId) -> Result<u32, StyError> {
            let tok = tree
                .token(tid)
                .ok_or(StyError::CorruptFormat("missing CST token"))?;
            let tidx = to_u32(self.tokens.len())?;
            if tidx >= ChildId::IS_TOKEN {
                return Err(StyError::OutOfMemory);
            }
            let (triv_start, lead) = (
                to_u32(self.trivia.len())?,
                self.emit_trivia(tree, tree.leading_trivia(tid))?,
            );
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

    pub(crate) fn encode_ancillary_cst_tree(
        tree: &CstTree,
        codec: BlockCodec,
        out: &mut Vec<u8>,
    ) -> Result<(), StyError> {
        encode_cst_slab(&[tree], codec, CST_SLAB_FLAG_ANCILLARY, out)
    }

    pub(crate) fn encode_cst_slab(
        trees: &[&CstTree],
        codec: BlockCodec,
        slab_flags: u16,
        out: &mut Vec<u8>,
    ) -> Result<(), StyError> {
        if (slab_flags & !CST_SLAB_FLAG_ANCILLARY) != 0 {
            return Err(StyError::InvalidReservedBytes("CstSlab flags"));
        }
        let codec = BlockCodec::from_footer_u8(codec as u8)?;
        let mut st = EncState::default();
        for &tree in trees {
            let (src_start, tflags) = (
                to_u32(st.source.len())?,
                pack_tree_flags(tree.format(), tree.source().encoding()),
            );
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
                    if let Some(cnid) = kids[idx].as_node() {
                        let sb = to_u32(st.source.len())?;
                        st.children[slot] = st.push_node(tree, cnid, sb)?;
                    } else if let Some(ctid) = kids[idx].as_token() {
                        st.children[slot] = st.emit_token(tree, ctid)? | ChildId::IS_TOKEN;
                    }
                } else if let Some((_, nid, _, _, start_byte)) = st.stack.pop() {
                    st.nodes[nid as usize].2[2] =
                        to_u32(st.source.len())?.saturating_sub(start_byte);
                }
            }
            st.trees.push([
                root_new,
                src_start,
                to_u32(st.source.len())?.saturating_sub(src_start),
                tflags,
            ]);
        }

        let mut raw = Vec::new();
        st.trees
            .iter()
            .for_each(|t| push_le!(raw, t[0], t[1], t[2], t[3]));
        pad_to_align(&mut raw, 64)?;
        st.nodes
            .iter()
            .for_each(|&(sk, nf, w)| push_le!(raw, sk, nf, w[0], w[1], w[2], w[3]));
        pad_to_align(&mut raw, 64)?;
        st.tokens
            .iter()
            .for_each(|&(tk, tf, w)| push_le!(raw, tk, tf, w[0], w[1], w[2], w[3], w[4]));
        pad_to_align(&mut raw, 64)?;
        st.children.iter().for_each(|&ch| push_le!(raw, ch));
        pad_to_align(&mut raw, 64)?;
        st.trivia
            .iter()
            .for_each(|&(k, off, len)| push_le!(raw, k, 0u16, off, len));
        pad_to_align(&mut raw, 64)?;
        raw.extend_from_slice(&st.source);
        pad_to_align(&mut raw, 64)?;

        if raw.len() > MAX_CST_SLAB_UNCOMPRESSED_BYTES {
            return Err(StyError::OutOfMemory);
        }
        let mut comp = Vec::new();
        let payload: &[u8] = if codec == BlockCodec::None {
            &raw
        } else {
            compress_block(codec.to_io_codec(), &raw, &mut comp)?;
            &comp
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
            payload_crc32c_masked: compute_masked_crc(payload),
        };
        out.clear();
        try_reserve_bytes(
            out,
            CST_SLAB_HEADER_LEN
                .checked_add(payload.len())
                .ok_or(StyError::AddressSpaceOverflow)?,
        )?;
        out.extend_from_slice(&header.to_bytes());
        out.extend_from_slice(payload);
        Ok(())
    }

    fn slice_sections<'a>(hdr: &CstSlabHeader, buf: &'a [u8]) -> Result<[&'a [u8]; 6], StyError> {
        let mul = |cnt: u32, s: usize| {
            wire_len_to_usize(u64::from(cnt))?
                .checked_mul(s)
                .ok_or(StyError::CorruptFormat("CST section overflow"))
        };
        let sizes = [
            mul(hdr.tree_count, TREE_POD_LEN)?,
            mul(hdr.node_count, NODE_POD_LEN)?,
            mul(hdr.token_count, TOKEN_POD_LEN)?,
            mul(hdr.child_count, CHILD_POD_LEN)?,
            mul(hdr.trivia_count, TRIVIA_POD_LEN)?,
            wire_len_to_usize(hdr.source_utf8_byte_len)?,
        ];
        let (mut off, mut out) = (0usize, [&b""[..]; 6]);
        for (i, &raw) in sizes.iter().enumerate() {
            let end = off
                .checked_add(raw)
                .ok_or(StyError::CorruptFormat("CST section off"))?;
            let next = off
                .checked_add(align_up_usize(raw, 64)?)
                .ok_or(StyError::CorruptFormat("CST pad"))?;
            out[i] = buf
                .get(off..end)
                .ok_or(StyError::CorruptFormat("trunc CST section"))?;
            check_all_zero(
                buf.get(end..next)
                    .ok_or(StyError::CorruptFormat("trunc CST pad"))?,
                "CST pad",
            )?;
            off = next;
        }
        if (off as u64) != hdr.uncompressed_total_len || off != buf.len() {
            return Err(StyError::CorruptFormat("CST slab total len mismatch"));
        }
        Ok(out)
    }

    pub(crate) fn decode_cst_slab(src: &[u8]) -> Result<(CstSlabHeader, Vec<CstTree>), StyError> {
        let hdr = CstSlabHeader::parse_and_verify(src)?;
        let expected_len = wire_len_to_usize(hdr.uncompressed_total_len)?;
        let stored = src
            .get(CST_SLAB_HEADER_LEN..)
            .ok_or(StyError::CorruptFormat("trunc CST payload"))?;
        verify_masked_crc(stored, hdr.payload_crc32c_masked, "CstSlab payload")?;
        let (mut dec, mut scratch) = (crate::io::compress::BlockDecompressor::new(), Vec::new());
        let payload = decompress_checked(
            hdr.block_codec,
            stored,
            expected_len,
            MAX_CST_SLAB_UNCOMPRESSED_BYTES,
            &mut dec,
            &mut scratch,
            "CST slab",
        )?;
        let [trees_b, nodes_b, tokens_b, children_b, trivia_b, source_b] =
            slice_sections(&hdr, payload)?;
        let source_str =
            core::str::from_utf8(source_b).map_err(|_| StyError::CorruptFormat("CST UTF-8"))?;
        let (nodes, tokens, children, trivia) = (
            nodes_b.as_chunks::<NODE_POD_LEN>().0,
            tokens_b.as_chunks::<TOKEN_POD_LEN>().0,
            children_b.as_chunks::<CHILD_POD_LEN>().0,
            trivia_b.as_chunks::<TRIVIA_POD_LEN>().0,
        );
        let (nc, tc, cc, vc) = (nodes.len(), tokens.len(), children.len(), trivia.len());

        for t in tokens {
            if le16(t, 0) > u16::from(u8::MAX)
                || (le16(t, 2) & !u16::from(PERSISTED_TOKEN_FLAGS)) != 0
            {
                return Err(StyError::CorruptFormat("invalid CST token kind/flags"));
            }
            validate_utf8_span(source_str, le32(t, 4), le32(t, 8))?;
            if (le32(t, 16) as usize)
                .checked_add(le32(t, 20) as usize)
                .and_then(|s| (le32(t, 12) as usize).checked_add(s))
                .is_none_or(|e| e > vc)
            {
                return Err(StyError::CorruptFormat("CST token trivia OOB"));
            }
        }
        for tr in trivia {
            if trivia_from_wire(le16(tr, 0)).is_none() || le16(tr, 2) != 0 {
                return Err(StyError::CorruptFormat("invalid CST trivia"));
            }
            validate_utf8_span(source_str, le32(tr, 4), le32(tr, 8))?;
        }

        let (mut node_claimed, mut tok_claimed, mut triv_claimed) = (
            try_alloc_vec(nc, false)?,
            try_alloc_vec(tc, false)?,
            try_alloc_vec(vc, false)?,
        );
        for (p, nd) in nodes.iter().enumerate() {
            if (le16(nd, 2) & !PERSISTED_NODE_FLAGS) != 0 {
                return Err(StyError::CorruptFormat("invalid CST node flags"));
            }
            let (s, cl) = (le32(nd, 4) as usize, le32(nd, 8) as usize);
            let e = s
                .checked_add(cl)
                .ok_or(StyError::CorruptFormat("CST child overflow"))?;
            if e > cc {
                return Err(StyError::CorruptFormat("CST node child slice OOB"));
            }
            for ch in &children[s..e] {
                let target = le32(ch, 0);
                if (target & ChildId::IS_TOKEN) == 0 {
                    let c = target as usize;
                    if c <= p || c >= nc || core::mem::replace(&mut node_claimed[c], true) {
                        return Err(StyError::CorruptFormat("CST cycle/shared node"));
                    }
                } else {
                    let t = (target & !ChildId::IS_TOKEN) as usize;
                    if t >= tc || core::mem::replace(&mut tok_claimed[t], true) {
                        return Err(StyError::CorruptFormat("CST token OOB/shared"));
                    }
                }
            }
        }

        let (mut out_trees, mut stack, mut prev_tree_end) = (
            try_vec(hdr.tree_count as usize)?,
            Vec::<(usize, usize, usize)>::new(),
            0usize,
        );
        for c in trees_b.as_chunks::<TREE_POD_LEN>().0 {
            let (root_raw, src_off_u, src_len_u, tflags) =
                (le32(c, 0), le32(c, 4), le32(c, 8), le32(c, 12));
            let (fmt, enc) =
                unpack_tree_flags(tflags).ok_or(StyError::CorruptFormat("bad tree_flags"))?;
            let (src_off, src_end) = validate_utf8_span(source_str, src_off_u, src_len_u)?;
            if src_off < prev_tree_end {
                return Err(StyError::CorruptFormat("overlapping CST trees"));
            }
            prev_tree_end = src_end;
            let mut builder =
                CstBuilder::new(fmt, build_source_buf(&source_b[src_off..src_end], enc)?);
            if root_raw == u32::MAX {
                if src_len_u != 0 {
                    return Err(StyError::CorruptFormat("empty CST root len != 0"));
                }
                out_trees.push(builder.finish().map_err(map_cst_limit)?);
                continue;
            }
            let ridx = root_raw as usize;
            if ridx >= nc || core::mem::replace(&mut node_claimed[ridx], true) {
                return Err(StyError::CorruptFormat("CST root OOB/claimed"));
            }
            let mut cursor = src_off;
            stack.clear();
            builder
                .start_node(
                    SyntaxKind(le16(&nodes[ridx], 0)),
                    le16(&nodes[ridx], 2),
                    le32(&nodes[ridx], 16),
                )
                .map_err(map_cst_limit)?;
            stack.push((ridx, 0, cursor));

            while let Some(top) = stack.last_mut() {
                let nd = &nodes[top.0];
                let (fc, cl, span_len) = (
                    le32(nd, 4) as usize,
                    le32(nd, 8) as usize,
                    le32(nd, 12) as usize,
                );
                if top.1 < cl {
                    let target = le32(&children[fc + top.1], 0);
                    top.1 += 1;
                    if (target & ChildId::IS_TOKEN) == 0 {
                        if stack.len() >= DEFAULT_MAX_DEPTH {
                            return Err(StyError::CorruptFormat("CST depth"));
                        }
                        let ci = target as usize;
                        builder
                            .start_node(
                                SyntaxKind(le16(&nodes[ci], 0)),
                                le16(&nodes[ci], 2),
                                le32(&nodes[ci], 16),
                            )
                            .map_err(map_cst_limit)?;
                        stack.push((ci, 0, cursor));
                    } else {
                        let tok = &tokens[(target & !ChildId::IS_TOKEN) as usize];
                        let (ts, lead, trail) = (
                            le32(tok, 12) as usize,
                            le32(tok, 16) as usize,
                            le32(tok, 20) as usize,
                        );
                        let (le, te, l0) = (ts + lead, ts + lead + trail, builder.mark_trivia());
                        for ti in ts..le {
                            cursor = push_dec_trivia(
                                &mut builder,
                                &mut triv_claimed,
                                trivia,
                                ti,
                                cursor,
                                src_off,
                                src_end,
                            )?;
                        }
                        let l1 = builder.mark_trivia();
                        let (toff, tlen) = (le32(tok, 4), le32(tok, 8));
                        cursor = consume_contiguous(cursor, src_off, src_end, toff, tlen)?;
                        let span = SpanRef::source((toff as usize) - src_off, tlen as usize)
                            .map_err(map_cst_limit)?;
                        for ti in le..te {
                            cursor = push_dec_trivia(
                                &mut builder,
                                &mut triv_claimed,
                                trivia,
                                ti,
                                cursor,
                                src_off,
                                src_end,
                            )?;
                        }
                        let t1 = builder.mark_trivia();
                        builder
                            .push_token_marked(
                                TokenKind(le16(tok, 0) as u8),
                                le16(tok, 2) as u8,
                                span,
                                l0,
                                l1,
                                t1,
                            )
                            .map_err(map_cst_limit)?;
                    }
                } else if let Some((_, _, start_cursor)) = stack.pop() {
                    if cursor - start_cursor != span_len {
                        return Err(StyError::CorruptFormat("CST span len"));
                    }
                    builder.finish_node().map_err(map_cst_limit)?;
                }
            }
            if cursor != src_end {
                return Err(StyError::CorruptFormat("CST spans gap"));
            }
            out_trees.push(builder.finish().map_err(map_cst_limit)?);
        }
        Ok((hdr, out_trees))
    }

    pub(crate) fn decode_ancillary_cst_tree(src: &[u8]) -> Result<CstTree, StyError> {
        let (_, mut trees) = decode_cst_slab(src)?;
        if trees.len() != 1 {
            return Err(StyError::CorruptFormat("ancillary sty.cst != 1 tree"));
        }
        trees
            .pop()
            .ok_or(StyError::CorruptFormat("missing CST tree"))
    }

    fn push_dec_trivia(
        builder: &mut CstBuilder,
        triv_claimed: &mut [bool],
        trivia: &[[u8; TRIVIA_POD_LEN]],
        ti: usize,
        cursor: usize,
        src_off: usize,
        src_end: usize,
    ) -> Result<usize, StyError> {
        if core::mem::replace(&mut triv_claimed[ti], true) {
            return Err(StyError::CorruptFormat("shared CST trivia piece"));
        }
        let tr = &trivia[ti];
        let (k, off, len) = (le16(tr, 0), le32(tr, 4), le32(tr, 8));
        let next = consume_contiguous(cursor, src_off, src_end, off, len)?;
        let kind = trivia_from_wire(k).ok_or(StyError::CorruptFormat("bad trivia_kind"))?;
        let piece = TriviaPiece::new(kind, false, (off as usize) - src_off, len as usize)
            .map_err(map_cst_limit)?;
        builder.push_trivia(piece).map_err(map_cst_limit)?;
        Ok(next)
    }

    #[inline]
    fn validate_utf8_span(s: &str, offset: u32, len: u32) -> Result<(usize, usize), StyError> {
        let start = offset as usize;
        let end = start
            .checked_add(len as usize)
            .ok_or(StyError::CorruptFormat("CST span overflow"))?;
        if end > s.len() || !s.is_char_boundary(start) || !s.is_char_boundary(end) {
            return Err(StyError::CorruptFormat("CST span OOB/UTF-8"));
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
    ) -> Result<usize, StyError> {
        let o = off as usize;
        let e = o
            .checked_add(len as usize)
            .ok_or(StyError::CorruptFormat("CST span overflow"))?;
        if o != cursor || o < src_off || e > src_end {
            return Err(StyError::CorruptFormat("CST span gap"));
        }
        Ok(e)
    }

    fn build_source_buf(utf8: &[u8], enc: SourceEncoding) -> Result<SourceBuf, StyError> {
        match enc {
            SourceEncoding::Utf8 { has_bom: false } => {
                let mut copy = try_vec(utf8.len())?;
                copy.extend_from_slice(utf8);
                SourceBuf::from_utf8(copy).map_err(map_cst_limit)
            }
            SourceEncoding::Utf8 { has_bom: true } => {
                let mut out = try_vec(utf8.len().checked_add(3).ok_or(StyError::OutOfMemory)?)?;
                out.extend_from_slice(&[0xEF, 0xBB, 0xBF]);
                out.extend_from_slice(utf8);
                SourceBuf::from_encoded(&out, enc).map_err(map_cst_limit)
            }
            SourceEncoding::Utf16Le { has_bom } | SourceEncoding::Utf16Be { has_bom } => {
                let s =
                    core::str::from_utf8(utf8).map_err(|_| StyError::CorruptFormat("CST UTF-8"))?;
                let cap = utf8
                    .len()
                    .checked_mul(2)
                    .and_then(|n| n.checked_add(usize::from(has_bom) * 2))
                    .ok_or(StyError::OutOfMemory)?;
                let mut out = try_vec(cap)?;
                let is_le = matches!(enc, SourceEncoding::Utf16Le { .. });
                if has_bom {
                    out.extend_from_slice(if is_le { &[0xFF, 0xFE] } else { &[0xFE, 0xFF] });
                }
                let mut buf = [0u16; 2];
                for ch in s.chars() {
                    for u in ch.encode_utf16(&mut buf) {
                        out.extend_from_slice(&if is_le {
                            u.to_le_bytes()
                        } else {
                            u.to_be_bytes()
                        });
                    }
                }
                SourceBuf::from_encoded(&out, enc).map_err(map_cst_limit)
            }
        }
    }

    fn map_cst_limit(e: CstLimitError) -> StyError {
        match e {
            CstLimitError::InvalidUtf8 | CstLimitError::InvalidUtf16 => {
                StyError::CorruptFormat("bad CST UTF")
            }
            CstLimitError::UnbalancedTree => StyError::CorruptFormat("unbalanced CST"),
            _ => StyError::OutOfMemory,
        }
    }
}

#[cfg(feature = "cst")]
#[allow(unused_imports)]
pub(crate) use cst_impl::*;

#[cfg(all(test, feature = "cst"))]
mod tests {
    use super::*;
    use crate::model::cst::{
        CstBuilder, CstTree, FormatId, SourceBuf, SourceEncoding, SpanRef, SyntaxKind, TokenKind,
        TriviaKind, TriviaPiece, node_flags, token_flags,
    };
    use alloc::vec::Vec;

    fn sample_tree(src: &str, fmt: FormatId, enc: SourceEncoding) -> CstTree {
        let sb = if enc == (SourceEncoding::Utf8 { has_bom: false }) {
            SourceBuf::from_utf8(src.as_bytes().to_vec()).unwrap()
        } else {
            let e = SourceBuf::encode_from_utf8(src.as_bytes(), enc).unwrap();
            SourceBuf::from_encoded(&e, enc).unwrap()
        };
        let mut b = CstBuilder::new(fmt, sb);
        b.start_node(SyntaxKind(1), node_flags::FLOW, 0xBEEF)
            .unwrap();
        let l0 = b.mark_trivia();
        b.push_trivia(TriviaPiece::new(TriviaKind::Space, false, 0, 1).unwrap())
            .unwrap();
        let l1 = b.mark_trivia();
        b.push_trivia(TriviaPiece::new(TriviaKind::Newline, false, src.len() - 1, 1).unwrap())
            .unwrap();
        let t1 = b.mark_trivia();
        b.push_token_marked(
            TokenKind(2),
            token_flags::DOUBLE_QUOTED,
            SpanRef::source(1, src.len() - 2).unwrap(),
            l0,
            l1,
            t1,
        )
        .unwrap();
        b.finish_node().unwrap();
        b.finish().unwrap()
    }

    #[test]
    fn cst_slab_roundtrip_codecs_and_encodings() {
        for codec in [BlockCodec::None, BlockCodec::Lz4Raw] {
            for enc in [
                SourceEncoding::Utf8 { has_bom: false },
                SourceEncoding::Utf8 { has_bom: true },
                SourceEncoding::Utf16Le { has_bom: true },
                SourceEncoding::Utf16Be { has_bom: false },
            ] {
                let t = sample_tree(" \"hello\"\n", FormatId::Json, enc);
                let mut slab = Vec::new();
                encode_ancillary_cst_tree(&t, codec, &mut slab).unwrap();
                let dec = decode_ancillary_cst_tree(&slab).unwrap();
                assert_eq!(dec.render(), t.render());
                assert_eq!(dec.format(), t.format());
                assert_eq!(dec.source().encoding(), enc);
                assert_eq!(dec.node(dec.root()).unwrap().meta, 0xBEEF);
            }
        }
    }

    #[test]
    fn cst_slab_multi_tree_and_corruption_rejected() {
        let t1 = sample_tree(
            " \"a\"\n",
            FormatId::Json,
            SourceEncoding::Utf8 { has_bom: false },
        );
        let t2 = sample_tree(
            " \"b\"\n",
            FormatId::Yaml,
            SourceEncoding::Utf8 { has_bom: false },
        );
        let mut slab = Vec::new();
        encode_cst_slab(&[&t1, &t2], BlockCodec::None, 0, &mut slab).unwrap();
        let (_, dec) = decode_cst_slab(&slab).unwrap();
        assert_eq!(dec.len(), 2);
        assert_eq!(dec[0].render(), t1.render());
        assert_eq!(dec[1].render(), t2.render());
        let mut bad = slab.clone();
        bad[CST_SLAB_HEADER_LEN] ^= 1;
        assert!(matches!(
            decode_cst_slab(&bad),
            Err(StyError::ChecksumMismatch(_))
        ));
        let mut overlap = slab.clone();
        let tree2_off = CST_SLAB_HEADER_LEN + 16 + 4;
        overlap[tree2_off..tree2_off + 4].copy_from_slice(&0u32.to_le_bytes());
        let pay_crc = compute_masked_crc(&overlap[CST_SLAB_HEADER_LEN..]);
        overlap[0x38..0x3C].copy_from_slice(&pay_crc.to_le_bytes());
        let hdr_crc = compute_masked_crc(&overlap[..0x3C]);
        overlap[0x3C..0x40].copy_from_slice(&hdr_crc.to_le_bytes());
        assert!(decode_cst_slab(&overlap).is_err());
    }
}
