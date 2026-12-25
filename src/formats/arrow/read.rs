//! Zero-copy Apache Arrow IPC File (parallel `ReadAt`) & Stream (`ByteRead`) readers
//! (`#![forbid(unsafe_code)]`, `no_std + alloc`).

#![forbid(unsafe_code)]

use alloc::boxed::Box;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicUsize, Ordering};

use crate::host::{ByteRead, CancelToken, Executor, IoError, ReadAt};
use crate::io::compress::BlockDecompressor;
use crate::kern::utf8::validate_utf8;
use crate::model::SourceError;
use crate::model::columnar::{
    BudgetAccount, BufferBacking, BufferBackingList, ColumnData, ColumnVector, DictKeys,
    DynMorselSource, LogicalType, MAX_BUFFER_CHUNK_BYTES, MorselSource, OwnedBatch, ScalarValue,
    StringView, TrackedBuf, ValidityBitmap, VectorBatch,
};

use super::compress::decode_compressed_buffer;
use super::schema::{IpcBlock, MessagePayload, RecordBatchMeta, decode_footer, decode_message};
use super::{
    ARROW_MAGIC, ArrowCompression, ArrowError, ArrowField, ArrowSchema, ArrowType,
    DEFAULT_MAX_BUFFER_BYTES, IPC_CONTINUATION, ensure,
};

#[inline]
fn bad(m: &'static str) -> ArrowError {
    ArrowError::Corrupt(m)
}
#[inline]
fn reserve_exact<T>(v: &mut Vec<T>, n: usize) -> Result<(), ArrowError> {
    v.try_reserve_exact(n).map_err(|_| ArrowError::OutOfMemory)
}
#[inline]
fn to_usize(v: i64, m: &'static str) -> Result<usize, ArrowError> {
    usize::try_from(v).map_err(|_| bad(m))
}

/// Options configuring Arrow IPC reading and parallel scanning.
#[derive(Clone)]
pub struct ArrowReadOptions {
    /// Optional 0-based column projection indices (`None` = read all columns).
    pub projection: Option<Vec<usize>>,
    /// Maximum allowed byte length of any single decompressed buffer or message body.
    pub max_buffer_bytes: usize,
    /// Optional memory budget accounting hook attached to owned decoded buffers.
    pub budget: Option<Arc<dyn BudgetAccount>>,
}

impl Default for ArrowReadOptions {
    #[inline]
    fn default() -> Self {
        Self {
            projection: None,
            max_buffer_bytes: DEFAULT_MAX_BUFFER_BYTES,
            budget: None,
        }
    }
}

/// Claimed parallel work unit for [`ArrowFileSource`] (one RecordBatch block).
#[derive(Debug, Clone, Copy)]
pub struct ArrowMorsel(Option<usize>);

/// Reusable worker-local scratch state for [`ArrowFileSource`].
#[derive(Debug, Default)]
pub struct ArrowWorkerState {
    decomp: BlockDecompressor,
}

fn validate_proj(
    schema: &ArrowSchema,
    proj: Option<&[usize]>,
) -> Result<Vec<LogicalType>, ArrowError> {
    match proj {
        Some(p) => p
            .iter()
            .map(|&i| {
                schema
                    .fields
                    .get(i)
                    .map(ArrowField::logical_type)
                    .ok_or(ArrowError::InvalidArgument("proj OOB"))
            })
            .collect(),
        None => Ok(schema.logical_types()),
    }
}

/// Lock-free parallel Arrow IPC File reader over [`ReadAt`] with zero-copy
/// [`TrackedBuf::from_shared`] buffer slicing when backed by shared in-memory bytes.
pub struct ArrowFileSource {
    reader: Arc<dyn ReadAt>,
    shared: Option<Arc<TrackedBuf>>,
    schema: ArrowSchema,
    batches: Vec<IpcBlock>,
    dicts: BTreeMap<i64, Arc<ColumnVector<'static>>>,
    opts: ArrowReadOptions,
    proj_schema: Vec<LogicalType>,
    next: AtomicUsize,
}

impl ArrowFileSource {
    /// Opens an Arrow IPC File from any random-access [`ReadAt`] reader.
    pub fn new(reader: Arc<dyn ReadAt>, opts: ArrowReadOptions) -> Result<Self, ArrowError> {
        Self::open(reader, None, opts)
    }

    /// Opens an Arrow IPC File from a shared `Arc<[u8]>`, enabling zero-copy
    /// [`TrackedBuf::from_shared`] buffer slicing for all uncompressed columns.
    pub fn from_shared(bytes: Arc<[u8]>, opts: ArrowReadOptions) -> Result<Self, ArrowError> {
        let sh = Arc::new(TrackedBuf::from_shared(Arc::clone(&bytes)));
        Self::open(
            Arc::new(crate::host::OwnedReadAt::new(bytes)),
            Some(sh),
            opts,
        )
    }

    fn open(
        rd: Arc<dyn ReadAt>,
        sh: Option<Arc<TrackedBuf>>,
        opts: ArrowReadOptions,
    ) -> Result<Self, ArrowError> {
        let total = rd.len();
        ensure(total >= 18, "file too small")?;
        let (mut head, mut tail) = ([0u8; 8], [0u8; 10]);
        rd.read_exact_at(0, &mut head)?;
        rd.read_exact_at(total - 10, &mut tail)?;
        ensure(
            &head == b"ARROW1\0\0" && &tail[4..10] == ARROW_MAGIC,
            "ARROW1 magic",
        )?;
        let flen = i32::from_le_bytes(tail[0..4].try_into().unwrap());
        ensure(
            flen > 0 && (flen as u64) <= total - 18 && (flen as usize) <= opts.max_buffer_bytes,
            "Footer",
        )?;
        let mut fbuf = vec![0u8; flen as usize];
        rd.read_exact_at(total - 10 - flen as u64, &mut fbuf)?;
        let (schema, dictionaries, batches) = decode_footer(&fbuf)?;
        validate_dict_schema(&schema)?;
        validate_blocks_non_overlapping(&dictionaries, &batches, total)?;
        let proj_schema = validate_proj(&schema, opts.projection.as_deref())?;
        let (mut dicts, mut dict_bytes, mut dict_clone_bytes, mut decomp) =
            (BTreeMap::new(), 0usize, 0usize, BlockDecompressor::new());
        for blk in &dictionaries {
            let (MessagePayload::DictionaryBatch { id, data, is_delta }, body) =
                read_block(rd.as_ref(), sh.as_ref(), *blk, &opts)?
            else {
                return Err(bad("expected Dict"));
            };
            apply_dict(
                &schema,
                &data,
                id,
                is_delta,
                &body,
                &mut dicts,
                &mut dict_bytes,
                &mut dict_clone_bytes,
                &opts,
                &mut decomp,
            )?;
        }
        Ok(Self {
            reader: rd,
            shared: sh,
            schema,
            batches,
            dicts,
            opts,
            proj_schema,
            next: AtomicUsize::new(0),
        })
    }

    /// Returns the parsed Arrow schema.
    #[inline]
    #[must_use]
    pub fn arrow_schema(&self) -> &ArrowSchema {
        &self.schema
    }
    /// Returns the projected columnar [`LogicalType`]s.
    #[inline]
    #[must_use]
    pub fn projected_schema(&self) -> &[LogicalType] {
        &self.proj_schema
    }
    /// Returns the number of RecordBatch blocks in this Arrow IPC File.
    #[inline]
    #[must_use]
    pub fn num_batches(&self) -> usize {
        self.batches.len()
    }

    /// Decodes the claimed RecordBatch block into `out`.
    pub fn read_morsel(
        &self,
        m: &mut ArrowMorsel,
        st: &mut ArrowWorkerState,
        out: &mut VectorBatch<'static>,
    ) -> Result<bool, ArrowError> {
        let Some(idx) = m.0.take() else {
            return Ok(false);
        };
        let (MessagePayload::RecordBatch(rb), body) = read_block(
            self.reader.as_ref(),
            self.shared.as_ref(),
            self.batches[idx],
            &self.opts,
        )?
        else {
            return Err(bad("expected RB"));
        };
        *out = decode_rb(
            &self.schema,
            &rb,
            &body,
            &self.dicts,
            &self.opts,
            &mut st.decomp,
            idx as u64,
        )?;
        Ok(true)
    }
}

impl MorselSource<'static> for ArrowFileSource {
    type Morsel = ArrowMorsel;
    type WorkerState = ArrowWorkerState;
    #[inline]
    fn schema(&self) -> &[LogicalType] {
        &self.proj_schema
    }
    #[inline]
    fn suggested_parallelism(&self) -> usize {
        self.batches.len().max(1)
    }
    #[inline]
    fn claim_morsel(&self) -> Option<Self::Morsel> {
        let idx = self.next.fetch_add(1, Ordering::Relaxed);
        (idx < self.batches.len()).then_some(ArrowMorsel(Some(idx)))
    }
    #[inline]
    fn new_worker_state(&self) -> Self::WorkerState {
        ArrowWorkerState::default()
    }
    #[inline]
    fn next_batch(
        &self,
        m: &mut Self::Morsel,
        st: &mut Self::WorkerState,
        out: &mut VectorBatch<'static>,
        cancel: &dyn CancelToken,
    ) -> Result<bool, SourceError> {
        if cancel.is_cancelled() {
            return Err(ArrowError::Cancelled.into());
        }
        self.read_morsel(m, st, out).map_err(Into::into)
    }
}

/// Convenience helper reading an entire Arrow IPC File in parallel via [`Executor`].
pub fn read_arrow_file(
    rd: Arc<dyn ReadAt>,
    opts: ArrowReadOptions,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<(ArrowSchema, Vec<OwnedBatch>), ArrowError> {
    let s = ArrowFileSource::new(rd, opts)?;
    let bs = <dyn DynMorselSource<'static>>::drain_parallel(
        &s.proj_schema,
        s.num_batches().max(1),
        exec,
        cancel,
        || ArrowError::Cancelled,
        || s.new_worker_state(),
        || s.claim_morsel().and_then(|m| Some((m.0?, m))),
        |m, st, out| s.read_morsel(m, st, out),
    )?;
    Ok((s.schema, bs))
}

/// Sequential Arrow IPC Stream reader over [`ByteRead`] operating in `O(batch)` RAM.
pub struct ArrowStreamReader<R: ByteRead> {
    reader: R,
    schema: ArrowSchema,
    dicts: BTreeMap<i64, Arc<ColumnVector<'static>>>,
    dict_bytes: usize,
    dict_clone_bytes: usize,
    opts: ArrowReadOptions,
    decomp: BlockDecompressor,
    seq: u64,
    done: bool,
}

impl<R: ByteRead> ArrowStreamReader<R> {
    /// Opens an Arrow IPC Stream by reading its initial encapsulated Schema message.
    pub fn try_new(mut reader: R, opts: ArrowReadOptions) -> Result<Self, ArrowError> {
        let Some((MessagePayload::Schema(schema), _)) = read_stream_msg(&mut reader, &opts)? else {
            return Err(bad("need Schema"));
        };
        validate_dict_schema(&schema)?;
        let _ = validate_proj(&schema, opts.projection.as_deref())?;
        Ok(Self {
            reader,
            schema,
            dicts: BTreeMap::new(),
            dict_bytes: 0,
            dict_clone_bytes: 0,
            opts,
            decomp: BlockDecompressor::new(),
            seq: 0,
            done: false,
        })
    }
    /// Returns the stream's [`ArrowSchema`].
    #[inline]
    #[must_use]
    pub const fn schema(&self) -> &ArrowSchema {
        &self.schema
    }
    /// Reads the next [`OwnedBatch`], applying any intervening `DictionaryBatch`es.
    pub fn next_batch(&mut self) -> Result<Option<OwnedBatch>, ArrowError> {
        while !self.done {
            let Some((payload, body)) = read_stream_msg(&mut self.reader, &self.opts)? else {
                self.done = true;
                return Ok(None);
            };
            match payload {
                MessagePayload::DictionaryBatch { id, data, is_delta } => {
                    apply_dict(
                        &self.schema,
                        &data,
                        id,
                        is_delta,
                        &body,
                        &mut self.dicts,
                        &mut self.dict_bytes,
                        &mut self.dict_clone_bytes,
                        &self.opts,
                        &mut self.decomp,
                    )?;
                }
                MessagePayload::RecordBatch(rb) => {
                    let s = self.seq;
                    self.seq += 1;
                    return Ok(Some(decode_rb(
                        &self.schema,
                        &rb,
                        &body,
                        &self.dicts,
                        &self.opts,
                        &mut self.decomp,
                        s,
                    )?));
                }
                MessagePayload::Schema(_) => return Err(bad("duplicate Schema")),
            }
        }
        Ok(None)
    }
}

/// Convenience helper reading all batches from an Arrow IPC Stream into memory.
pub fn read_arrow_stream<R: ByteRead>(
    r: R,
    opts: ArrowReadOptions,
) -> Result<(ArrowSchema, Vec<OwnedBatch>), ArrowError> {
    let mut s = ArrowStreamReader::try_new(r, opts)?;
    let (schema, mut out) = (s.schema.clone(), Vec::new());
    while let Some(b) = s.next_batch()? {
        out.push(b);
    }
    Ok((schema, out))
}

struct Body {
    buf: Arc<TrackedBuf>,
    base: usize,
    len: usize,
}
impl Body {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        &self.buf.as_slice()[self.base..self.base + self.len]
    }
    #[inline]
    fn backing(&self, o: usize, l: usize) -> BufferBacking<'static> {
        BufferBacking::from_tracked(Arc::clone(&self.buf)).slice(self.base + o..self.base + o + l)
    }
    fn owned(data: Vec<u8>, opts: &ArrowReadOptions) -> Result<Self, ArrowError> {
        let len = data.len();
        let buf = if let Some(a) = &opts.budget
            && len > 0
        {
            if !a.try_reserve(len) {
                return Err(ArrowError::OutOfMemory);
            }
            Arc::new(TrackedBuf::with_budget(data, len, Arc::clone(a)))
        } else {
            Arc::new(TrackedBuf::new(data))
        };
        Ok(Self { buf, base: 0, len })
    }
}

#[inline]
fn ipc_meta_len(
    first: u32,
    next: impl FnOnce() -> Result<i32, ArrowError>,
) -> Result<(usize, i32), ArrowError> {
    if first == IPC_CONTINUATION {
        Ok((8, next()?))
    } else {
        Ok((4, first as i32))
    }
}

fn read_block(
    rd: &dyn ReadAt,
    sh: Option<&Arc<TrackedBuf>>,
    blk: IpcBlock,
    opts: &ArrowReadOptions,
) -> Result<(MessagePayload, Body), ArrowError> {
    let (off, mlen, blen_blk) = (blk.0 as u64, blk.1 as u64, blk.2 as u64);
    let body_off = off.checked_add(mlen).ok_or(bad("block"))?;
    let end = body_off.checked_add(blen_blk).ok_or(bad("block"))?;
    ensure(
        end <= rd.len() && mlen >= 8 && (mlen as usize) <= opts.max_buffer_bytes,
        "block OOB",
    )?;
    let mut mb = vec![0u8; mlen as usize];
    rd.read_exact_at(off, &mut mb)?;
    let f0 = u32::from_le_bytes(mb[0..4].try_into().unwrap());
    let (fo, sz) = ipc_meta_len(f0, || Ok(i32::from_le_bytes(mb[4..8].try_into().unwrap())))?;
    ensure(
        sz > 0 && fo.checked_add(sz as usize).is_some_and(|e| e <= mb.len()),
        "bad meta",
    )?;
    let (payload, body_length) = decode_message(&mb[fo..fo + sz as usize])?;
    ensure(body_length <= blen_blk, "bodyLength exceeds Block")?;
    let blen = usize::try_from(body_length)
        .ok()
        .filter(|&n| n <= opts.max_buffer_bytes)
        .ok_or(ArrowError::OutOfMemory)?;
    let body = if let Some(s) = sh {
        let base = usize::try_from(body_off).map_err(|_| ArrowError::OutOfMemory)?;
        ensure(
            base.checked_add(blen).is_some_and(|e| e <= s.len()),
            "body OOB",
        )?;
        Body {
            buf: Arc::clone(s),
            base,
            len: blen,
        }
    } else {
        let mut raw = Vec::new();
        reserve_exact(&mut raw, blen)?;
        raw.resize(blen, 0);
        if blen > 0 {
            rd.read_exact_at(body_off, &mut raw)?;
        }
        Body::owned(raw, opts)?
    };
    Ok((payload, body))
}

fn read_chunked<R: ByteRead>(
    r: &mut R,
    mut rem: usize,
    max: usize,
    eof_ok: bool,
) -> Result<Option<Vec<u8>>, ArrowError> {
    if rem > max {
        return Err(ArrowError::OutOfMemory);
    }
    let (mut out, mut tmp) = (Vec::new(), [0u8; 8192]);
    while rem > 0 {
        let n = r.read(&mut tmp[..rem.min(8192)])?;
        if n == 0 {
            return if eof_ok && out.is_empty() {
                Ok(None)
            } else {
                Err(ArrowError::Io(IoError::UnexpectedEof))
            };
        }
        out.try_reserve(n).map_err(|_| ArrowError::OutOfMemory)?;
        out.extend_from_slice(&tmp[..n]);
        rem -= n;
    }
    Ok(Some(out))
}

fn read_stream_msg<R: ByteRead>(
    r: &mut R,
    opts: &ArrowReadOptions,
) -> Result<Option<(MessagePayload, Body)>, ArrowError> {
    let Some(f4) = read_chunked(r, 4, 4, true)? else {
        return Ok(None);
    };
    let f0 = u32::from_le_bytes(f4.try_into().unwrap());
    let (_, mlen) = ipc_meta_len(f0, || {
        Ok(i32::from_le_bytes(
            read_chunked(r, 4, 4, false)?.unwrap().try_into().unwrap(),
        ))
    })?;
    if mlen == 0 {
        return Ok(None);
    }
    ensure(mlen > 0, "negative meta len")?;
    let meta = read_chunked(r, mlen as usize, opts.max_buffer_bytes, false)?.unwrap();
    let (payload, body_length) = decode_message(&meta)?;
    let blen = usize::try_from(body_length).map_err(|_| ArrowError::OutOfMemory)?;
    let raw = read_chunked(r, blen, opts.max_buffer_bytes, false)?.unwrap();
    Ok(Some((payload, Body::owned(raw, opts)?)))
}

struct Ctx<'a> {
    rb: &'a RecordBatchMeta,
    be: bool,
    body: &'a Body,
    dicts: &'a BTreeMap<i64, Arc<ColumnVector<'static>>>,
    opts: &'a ArrowReadOptions,
    decomp: &'a mut BlockDecompressor,
    ni: usize,
    bi: usize,
    vi: usize,
    depth: u8,
    mat_bytes: usize,
}

macro_rules! end_int {
    ($c:expr, $ty:ty, $be:expr) => {{
        let a = $c.try_into().unwrap();
        if $be {
            <$ty>::from_be_bytes(a)
        } else {
            <$ty>::from_le_bytes(a)
        }
    }};
}

impl<'a> Ctx<'a> {
    fn new(
        rb: &'a RecordBatchMeta,
        be: bool,
        body: &'a Body,
        dicts: &'a BTreeMap<i64, Arc<ColumnVector<'static>>>,
        opts: &'a ArrowReadOptions,
        decomp: &'a mut BlockDecompressor,
    ) -> Self {
        Self {
            rb,
            be,
            body,
            dicts,
            opts,
            decomp,
            ni: 0,
            bi: 0,
            vi: 0,
            depth: 0,
            mat_bytes: 0,
        }
    }

    #[inline]
    fn charge(&mut self, bytes: usize) -> Result<(), ArrowError> {
        let next = self
            .mat_bytes
            .checked_add(bytes)
            .ok_or(ArrowError::OutOfMemory)?;
        if next > self.opts.max_buffer_bytes {
            return Err(ArrowError::OutOfMemory);
        }
        self.mat_bytes = next;
        Ok(())
    }

    fn next_bk(&mut self) -> Result<Option<BufferBacking<'static>>, ArrowError> {
        let (doff, dlen) = *self
            .rb
            .buffers
            .get(self.bi)
            .ok_or(bad("Buffer underflow"))?;
        self.bi += 1;
        if dlen == 0 {
            return Ok(None);
        }
        let (off, len) = (to_usize(doff, "off")?, to_usize(dlen, "len")?);
        let raw = off
            .checked_add(len)
            .and_then(|e| self.body.as_slice().get(off..e))
            .ok_or(bad("buf OOB"))?;
        match self.rb.compression {
            ArrowCompression::None => Ok(Some(self.body.backing(off, len))),
            c => {
                let rem = self.opts.max_buffer_bytes.saturating_sub(self.mat_bytes);
                match decode_compressed_buffer(c, raw, rem, self.decomp)? {
                    None => Ok(Some(self.body.backing(off + 8, len - 8))),
                    Some(u) => {
                        self.charge(u.len())?;
                        Ok(Some(
                            BufferBacking::from_vec_with_budget(u, self.opts.budget.as_ref())
                                .ok_or(ArrowError::OutOfMemory)?,
                        ))
                    }
                }
            }
        }
    }

    fn skip(&mut self, f: &ArrowField) -> Result<(), ArrowError> {
        ensure(self.depth < 64 && self.ni < self.rb.nodes.len(), "skip OOB")?;
        self.depth += 1;
        self.ni += 1;
        let nb = if f.dictionary.is_some() {
            2
        } else {
            match &f.data_type {
                ArrowType::Null => 0,
                ArrowType::Struct(_) => 1,
                ArrowType::Utf8
                | ArrowType::LargeUtf8
                | ArrowType::Binary
                | ArrowType::LargeBinary => 3,
                ArrowType::Utf8View | ArrowType::BinaryView => {
                    let k = *self.rb.variadic_counts.get(self.vi).ok_or(bad("var"))?;
                    self.vi += 1;
                    2 + k
                }
                _ => 2,
            }
        };
        ensure(
            self.bi
                .checked_add(nb)
                .is_some_and(|e| e <= self.rb.buffers.len()),
            "buf",
        )?;
        self.bi += nb;
        if f.dictionary.is_none() {
            match &f.data_type {
                ArrowType::List(c) => self.skip(c)?,
                ArrowType::Struct(cs) => cs.iter().try_for_each(|c| self.skip(c))?,
                _ => {}
            }
        }
        self.depth -= 1;
        Ok(())
    }

    fn validity(&mut self, rows: usize, nulls: i64) -> Result<Option<ValidityBitmap>, ArrowError> {
        let Some(bk) = self.next_bk()? else {
            ensure(nulls <= 0 || rows == 0, "missing validity")?;
            return Ok(None);
        };
        if nulls == 0 || rows == 0 {
            return Ok(None);
        }
        let (need, raw) = (rows.div_ceil(8), bk.as_slice());
        ensure(raw.len() >= need, "truncated validity")?;
        let n_words = rows.div_ceil(64);
        self.charge(n_words.checked_mul(8).ok_or(ArrowError::OutOfMemory)?)?;
        let mut words = Vec::new();
        reserve_exact(&mut words, n_words)?;
        words.extend(raw[..need].chunks(8).map(|c| {
            let mut b = [0u8; 8];
            b[..c.len()].copy_from_slice(c);
            u64::from_le_bytes(b)
        }));
        let bm = ValidityBitmap::from_words(words, rows);
        Ok((!bm.all_are_valid()).then_some(bm))
    }

    fn field(
        &mut self,
        f: &ArrowField,
        allow_dict: bool,
    ) -> Result<ColumnVector<'static>, ArrowError> {
        ensure(self.depth < 64, "depth exceeded")?;
        self.depth += 1;
        let r = self.field_inner(f, allow_dict);
        self.depth -= 1;
        r
    }

    fn field_inner(
        &mut self,
        f: &ArrowField,
        allow_dict: bool,
    ) -> Result<ColumnVector<'static>, ArrowError> {
        let (flen, ncnt) = *self.rb.nodes.get(self.ni).ok_or(bad("FieldNode"))?;
        self.ni += 1;
        let rows = usize::try_from(flen).map_err(|_| ArrowError::OutOfMemory)?;
        if matches!(f.data_type, ArrowType::Null) && (!allow_dict || f.dictionary.is_none()) {
            if ncnt != flen {
                return Err(bad("Null FieldNode null_count"));
            }
            if rows.div_ceil(64).saturating_mul(8) > self.opts.max_buffer_bytes {
                return Err(ArrowError::OutOfMemory);
            }
            let d = ColumnData::Constant {
                value: ScalarValue::Null,
                len: rows,
            };
            return Ok(ColumnVector::new(LogicalType::Null, d));
        }
        let val = self.validity(rows, ncnt)?;
        if allow_dict && let Some(de) = &f.dictionary {
            let ib = self.next_bk()?;
            let dv = self.dicts.get(&de.id).ok_or(bad("missing Dict"))?;
            let keys = self.dict_keys(ib.as_ref(), rows, de, val.as_ref(), dv.len())?;
            let dk = DictKeys::from_u32_vec(keys, dv.len());
            let lt = LogicalType::Dict {
                key_bits: dk.key_bits(),
                value_type: Box::new(dv.logical_type.clone()),
            };
            let data = ColumnData::Dictionary {
                keys: dk,
                values: Arc::clone(dv),
            };
            return Ok(ColumnVector::with_validity(lt, data, val));
        }
        if let ArrowType::Struct(cs) = &f.data_type {
            let (mut fields, mut sf) = (Vec::with_capacity(cs.len()), Vec::with_capacity(cs.len()));
            for c in cs {
                let col = self.field(c, true)?;
                ensure(col.len() == rows, "Struct len")?;
                let nm = c.name.clone().into_boxed_str();
                sf.push((nm.clone(), col.logical_type.clone()));
                fields.push((nm, col));
            }
            let data = ColumnData::Struct { fields, len: rows };
            return Ok(ColumnVector::with_validity(
                LogicalType::Struct(Arc::from(sf)),
                data,
                val,
            ));
        }
        let bk = self.next_bk()?;
        match &f.data_type {
            ArrowType::Null | ArrowType::Struct(_) => unreachable!(),
            ArrowType::Utf8 | ArrowType::LargeUtf8 | ArrowType::Binary | ArrowType::LargeBinary => {
                let data = self.next_bk()?;
                let lg = matches!(f.data_type, ArrowType::LargeUtf8 | ArrowType::LargeBinary);
                let u8 = matches!(f.data_type, ArrowType::Utf8 | ArrowType::LargeUtf8);
                self.offset_bytes(rows, lg, u8, val, bk, data)
            }
            ArrowType::Utf8View | ArrowType::BinaryView => {
                self.view(rows, val, bk, matches!(f.data_type, ArrowType::Utf8View))
            }
            ArrowType::List(child) => {
                let cc = self.field(child, true)?;
                let mut offs = Vec::new();
                if rows == 0 {
                    offs.push(0u32);
                } else {
                    let rp1 = rows.checked_add(1).ok_or(ArrowError::OutOfMemory)?;
                    let (raw, mut prev) = (check_fixed(bk.as_ref(), rp1, 4)?, 0i32);
                    self.charge(rp1.checked_mul(4).ok_or(ArrowError::OutOfMemory)?)?;
                    reserve_exact(&mut offs, rp1)?;
                    for (i, &c) in raw[..rp1 * 4].as_chunks::<4>().0.iter().enumerate() {
                        let v = if self.be {
                            i32::from_be_bytes(c)
                        } else {
                            i32::from_le_bytes(c)
                        };
                        ensure(
                            v >= 0 && (i == 0 || v >= prev) && (v as usize) <= cc.len(),
                            "List",
                        )?;
                        prev = v;
                        offs.push(v as u32);
                    }
                }
                let lt = LogicalType::List(Box::new(cc.logical_type.clone()));
                let data = ColumnData::List {
                    offsets: offs,
                    values: Box::new(cc),
                };
                Ok(ColumnVector::with_validity(lt, data, val))
            }
            ty => Ok(ColumnVector::with_validity(
                ty.logical_type(),
                self.prim(ty, bk.as_ref(), rows)?,
                val,
            )),
        }
    }

    fn view(
        &mut self,
        rows: usize,
        val: Option<ValidityBitmap>,
        vbk: Option<BufferBacking<'static>>,
        is_utf8: bool,
    ) -> Result<ColumnVector<'static>, ArrowError> {
        let k = *self.rb.variadic_counts.get(self.vi).ok_or(bad("var"))?;
        self.vi += 1;
        let mut buffers = BufferBackingList::new();
        let mut total_var_bytes = 0usize;
        for _ in 0..k {
            let bk = self
                .next_bk()?
                .unwrap_or_else(|| BufferBacking::from_vec(Vec::new()));
            total_var_bytes = total_var_bytes.saturating_add(bk.as_slice().len());
            let _ = buffers.push(bk);
        }
        let max_utf8_scan = total_var_bytes
            .min(self.body.len.saturating_add(self.mat_bytes))
            .saturating_mul(3)
            .max(65_536);
        let raw = check_fixed(vbk.as_ref(), rows, 16)?;
        self.charge(
            rows.checked_mul(core::mem::size_of::<StringView>())
                .ok_or(ArrowError::OutOfMemory)?,
        )?;
        let mut views = Vec::new();
        reserve_exact(&mut views, rows)?;
        let mut buf_utf8 = Vec::new();
        if is_utf8 {
            reserve_exact(&mut buf_utf8, buffers.as_slice().len())?;
            buf_utf8.resize(buffers.as_slice().len(), None);
        }
        let mut slice_utf8 = BTreeMap::<(usize, usize), bool>::new();
        let mut validated_ranges = BTreeSet::<(usize, usize)>::new();
        let mut utf8_scanned = 0usize;
        for (row, c) in raw[..rows * 16].as_chunks::<16>().0.iter().enumerate() {
            if val.as_ref().is_some_and(|bm| !bm.is_valid(row)) {
                views.push(StringView::EMPTY);
                continue;
            }
            let len = to_usize(i64::from(end_int!(&c[0..4], i32, self.be)), "ByteView")?;
            let sv = if len <= 12 {
                ensure(!is_utf8 || validate_utf8(&c[4..4 + len]), "invalid UTF-8")?;
                StringView::new_inline(&c[4..4 + len])
            } else {
                let bi = to_usize(i64::from(end_int!(&c[8..12], i32, self.be)), "View OOB")?;
                let off = to_usize(i64::from(end_int!(&c[12..16], i32, self.be)), "View OOB")?;
                let b = buffers.as_slice().get(bi).ok_or(bad("View OOB"))?;
                let b_raw = b.as_slice();
                let end = off
                    .checked_add(len)
                    .filter(|&e| e <= b_raw.len())
                    .ok_or(bad("View OOB"))?;
                let sl = &b_raw[off..end];
                ensure(sl[..4] == c[4..8], "ByteView")?;
                if is_utf8 {
                    let whole_ok = match buf_utf8[bi] {
                        Some(ok) => ok,
                        None => {
                            let key = (b_raw.as_ptr() as usize, b_raw.len());
                            let ok = match slice_utf8.get(&key) {
                                Some(&ok) => ok,
                                None => {
                                    utf8_scanned = utf8_scanned.saturating_add(b_raw.len());
                                    if utf8_scanned > max_utf8_scan {
                                        return Err(ArrowError::OutOfMemory);
                                    }
                                    let ok = validate_utf8(b_raw);
                                    slice_utf8.insert(key, ok);
                                    ok
                                }
                            };
                            buf_utf8[bi] = Some(ok);
                            ok
                        }
                    };
                    if whole_ok {
                        let start_boundary = off == 0 || (b_raw[off] & 0xC0) != 0x80;
                        let end_boundary = end == b_raw.len() || (b_raw[end] & 0xC0) != 0x80;
                        ensure(start_boundary && end_boundary, "ByteView")?;
                    } else if validated_ranges.insert((sl.as_ptr() as usize, len)) {
                        utf8_scanned = utf8_scanned.saturating_add(len);
                        if utf8_scanned > max_utf8_scan {
                            return Err(ArrowError::OutOfMemory);
                        }
                        ensure(validate_utf8(sl), "ByteView")?;
                    }
                }
                StringView::try_new_outline(sl, bi as u32, off as u32).ok_or(bad("ByteView"))?
            };
            views.push(sv);
        }
        let lt = if is_utf8 {
            LogicalType::Utf8
        } else {
            LogicalType::Binary
        };
        Ok(ColumnVector::with_validity(
            lt,
            ColumnData::StringView { views, buffers },
            val,
        ))
    }

    fn prim(
        &mut self,
        ty: &ArrowType,
        bk: Option<&BufferBacking<'static>>,
        rows: usize,
    ) -> Result<ColumnData<'static>, ArrowError> {
        let be = self.be;
        macro_rules! p {
            ($sz:expr, $out_ty:ty, $var:ident, $f:expr) => {{
                let raw = check_fixed(bk, rows, $sz)?;
                self.charge(
                    rows.checked_mul(core::mem::size_of::<$out_ty>())
                        .ok_or(ArrowError::OutOfMemory)?,
                )?;
                let mut out = Vec::new();
                reserve_exact(&mut out, rows)?;
                out.extend(raw[..rows * $sz].chunks_exact($sz).map($f));
                Ok(ColumnData::$var(out))
            }};
        }
        match ty {
            ArrowType::Bool => {
                let raw = check_fixed(bk, rows.div_ceil(8), 1)?;
                self.charge(rows)?;
                let mut out = Vec::new();
                reserve_exact(&mut out, rows)?;
                out.extend((0..rows).map(|i| (raw[i >> 3] >> (i & 7)) & 1));
                Ok(ColumnData::FlatBool(out))
            }
            ArrowType::Int8 => p!(1, i32, FlatI32, |c: &[u8]| i32::from(c[0] as i8)),
            ArrowType::Int16 => p!(2, i32, FlatI32, |c: &[u8]| i32::from(end_int!(c, i16, be))),
            ArrowType::Int32 | ArrowType::Date32 => {
                p!(4, i32, FlatI32, |c: &[u8]| end_int!(c, i32, be))
            }
            ArrowType::Int64 | ArrowType::Timestamp { .. } => {
                p!(8, i64, FlatI64, |c: &[u8]| end_int!(c, i64, be))
            }
            ArrowType::UInt8 => p!(1, u64, FlatU64, |c: &[u8]| u64::from(c[0])),
            ArrowType::UInt16 => p!(2, u64, FlatU64, |c: &[u8]| u64::from(end_int!(c, u16, be))),
            ArrowType::UInt32 => p!(4, u64, FlatU64, |c: &[u8]| u64::from(end_int!(c, u32, be))),
            ArrowType::UInt64 => p!(8, u64, FlatU64, |c: &[u8]| end_int!(c, u64, be)),
            ArrowType::Float32 => p!(4, f64, FlatF64, |c: &[u8]| f64::from(f32::from_bits(
                end_int!(c, u32, be)
            ))),
            ArrowType::Float64 => {
                p!(8, f64, FlatF64, |c: &[u8]| f64::from_bits(end_int!(
                    c, u64, be
                )))
            }
            ArrowType::Decimal128 { .. } => {
                p!(16, i128, FlatI128, |c: &[u8]| end_int!(c, i128, be))
            }
            _ => unreachable!(),
        }
    }

    fn dict_keys(
        &mut self,
        ib: Option<&BufferBacking<'static>>,
        rows: usize,
        de: &super::ArrowDictEncoding,
        val: Option<&ValidityBitmap>,
        dlen: usize,
    ) -> Result<Vec<u32>, ArrowError> {
        ensure(matches!(de.index_bit_width, 8 | 16 | 32 | 64), "dict width")?;
        let (elem, be) = ((de.index_bit_width / 8) as usize, self.be);
        let raw = check_fixed(ib, rows, elem)?;
        self.charge(rows.checked_mul(4).ok_or(ArrowError::OutOfMemory)?)?;
        let mut out = Vec::new();
        reserve_exact(&mut out, rows)?;
        for (i, c) in raw[..rows * elem].chunks_exact(elem).enumerate() {
            if val.is_some_and(|bm| !bm.is_valid(i)) {
                out.push(0);
                continue;
            }
            let k: i64 = match (elem, de.index_signed) {
                (1, true) => i64::from(c[0] as i8),
                (1, false) => i64::from(c[0]),
                (2, true) => i64::from(end_int!(c, i16, be)),
                (2, false) => i64::from(end_int!(c, u16, be)),
                (4, true) => i64::from(end_int!(c, i32, be)),
                (4, false) => i64::from(end_int!(c, u32, be)),
                (8, false) => {
                    i64::try_from(end_int!(c, u64, be)).map_err(|_| bad("dict key OOB"))?
                }
                _ => end_int!(c, i64, be),
            };
            ensure(k >= 0 && (k as usize) < dlen, "dict key OOB")?;
            out.push(k as u32);
        }
        Ok(out)
    }

    fn offset_bytes(
        &mut self,
        rows: usize,
        lg: bool,
        u8: bool,
        val: Option<ValidityBitmap>,
        obk: Option<BufferBacking<'static>>,
        dbk: Option<BufferBacking<'static>>,
    ) -> Result<ColumnVector<'static>, ArrowError> {
        let lt = if u8 {
            LogicalType::Utf8
        } else {
            LogicalType::Binary
        };
        let (mut views, mut buffers) = (Vec::new(), BufferBackingList::new());
        if rows > 0 {
            let (w, rp1, be) = (
                4 << usize::from(lg),
                rows.checked_add(1).ok_or(ArrowError::OutOfMemory)?,
                self.be,
            );
            let oraw = check_fixed(obk.as_ref(), rp1, w)?;
            let rd = |i: usize| {
                let s = &oraw[i * w..(i + 1) * w];
                to_usize(
                    if lg {
                        end_int!(s, i64, be)
                    } else {
                        i64::from(end_int!(s, i32, be))
                    },
                    "neg off",
                )
            };
            let db = dbk.unwrap_or_else(|| BufferBacking::from_vec(Vec::new()));
            let data = db.as_slice();
            let (mut prev, last) = (rd(0)?, rd(rows)?);
            ensure(
                last <= data.len() && prev <= last && (!u8 || validate_utf8(&data[prev..last])),
                "offs",
            )?;
            self.charge(
                rows.checked_mul(core::mem::size_of::<StringView>())
                    .ok_or(ArrowError::OutOfMemory)?,
            )?;
            reserve_exact(&mut views, rows)?;
            let (single, mut attached) = (data.len() <= MAX_BUFFER_CHUNK_BYTES, false);
            for r in 0..rows {
                let next = rd(r + 1)?;
                ensure(
                    next >= prev
                        && next <= last
                        && (!u8 || next == last || (data[next] & 0xC0) != 0x80),
                    "offs",
                )?;
                let s = &data[prev..next];
                let sv = if s.len() <= 12 {
                    StringView::new_inline(s)
                } else if single {
                    if !attached {
                        let _ = buffers.push(db.clone());
                        attached = true;
                    }
                    StringView::try_new_outline(s, 0, prev as u32).ok_or(bad("View"))?
                } else {
                    let bi = buffers.push(db.slice(prev..next));
                    StringView::try_new_outline(s, bi, 0).ok_or(bad("View"))?
                };
                views.push(sv);
                prev = next;
            }
        }
        Ok(ColumnVector::with_validity(
            lt,
            ColumnData::StringView { views, buffers },
            val,
        ))
    }
}

#[inline]
fn check_fixed<'a>(
    bk: Option<&'a BufferBacking<'static>>,
    count: usize,
    elem: usize,
) -> Result<&'a [u8], ArrowError> {
    if count == 0 {
        return Ok(&[]);
    }
    let need = count.checked_mul(elem).ok_or(ArrowError::OutOfMemory)?;
    let raw = bk.map(BufferBacking::as_slice).ok_or(bad("missing data"))?;
    ensure(raw.len() >= need, "truncated fixed")?;
    Ok(raw)
}

#[allow(clippy::too_many_arguments)]
fn decode_rb(
    schema: &ArrowSchema,
    rb: &RecordBatchMeta,
    body: &Body,
    dicts: &BTreeMap<i64, Arc<ColumnVector<'static>>>,
    opts: &ArrowReadOptions,
    decomp: &mut BlockDecompressor,
    batch_seq: u64,
) -> Result<OwnedBatch, ArrowError> {
    let proj = opts.projection.as_deref();
    let mut ctx = Ctx::new(rb, schema.big_endian, body, dicts, opts, decomp);
    let mut dec = Vec::with_capacity(schema.fields.len());
    for (i, f) in schema.fields.iter().enumerate() {
        if proj.is_none_or(|p| p.contains(&i)) {
            let col = ctx.field(f, true)?;
            ensure(col.len() == rb.length, "FieldNode length mismatch")?;
            dec.push(Some(col));
        } else {
            let flen = rb.nodes.get(ctx.ni).ok_or(bad("FieldNode"))?.0;
            ensure(
                usize::try_from(flen) == Ok(rb.length),
                "FieldNode length mismatch",
            )?;
            ctx.skip(f)?;
            dec.push(None);
        }
    }
    let columns = match proj {
        Some(p) => p.iter().map(|&ci| dec[ci].clone().unwrap()).collect(),
        None => dec.into_iter().map(Option::unwrap).collect(),
    };
    Ok(OwnedBatch {
        columns,
        sel: None,
        raw_len: rb.length,
        batch_seq,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    })
}

fn validate_blocks_non_overlapping(
    dicts: &[IpcBlock],
    batches: &[IpcBlock],
    file_len: u64,
) -> Result<(), ArrowError> {
    let total = dicts
        .len()
        .checked_add(batches.len())
        .ok_or(ArrowError::OutOfMemory)?;
    if total == 0 {
        return Ok(());
    }
    let mut spans = Vec::new();
    reserve_exact(&mut spans, total)?;
    for blk in dicts.iter().chain(batches.iter()) {
        let start = blk.0 as u64;
        let end = start
            .checked_add(blk.1 as u64)
            .and_then(|o| o.checked_add(blk.2 as u64))
            .filter(|&e| e <= file_len && e > start)
            .ok_or(bad("block OOB"))?;
        spans.push((start, end));
    }
    spans.sort_unstable();
    for w in spans.windows(2) {
        ensure(w[0].1 <= w[1].0, "overlapping IPC blocks")?;
    }
    Ok(())
}

fn validate_dict_fields<'a>(
    fields: &'a [ArrowField],
    seen: &mut BTreeMap<i64, &'a ArrowType>,
    depth: u8,
) -> Result<(), ArrowError> {
    ensure(depth < 64, "schema depth exceeded")?;
    for f in fields {
        if let Some(d) = &f.dictionary {
            if let Some(&prev) = seen.get(&d.id) {
                ensure(prev == &f.data_type, "conflicting dict_id data_type")?;
            } else {
                seen.insert(d.id, &f.data_type);
            }
        }
        match &f.data_type {
            ArrowType::List(c) => {
                validate_dict_fields(core::slice::from_ref(c.as_ref()), seen, depth + 1)?
            }
            ArrowType::Struct(cs) => validate_dict_fields(cs, seen, depth + 1)?,
            _ => {}
        }
    }
    Ok(())
}

fn validate_dict_schema(schema: &ArrowSchema) -> Result<(), ArrowError> {
    let mut seen = BTreeMap::new();
    validate_dict_fields(&schema.fields, &mut seen, 0)
}

fn col_mem_bytes(col: &ColumnVector<'_>) -> usize {
    let data_bytes = match &col.data {
        ColumnData::FlatBool(v) => v.len(),
        ColumnData::FlatI32(v) => v.len().saturating_mul(4),
        ColumnData::FlatI64(v) => v.len().saturating_mul(8),
        ColumnData::FlatU64(v) => v.len().saturating_mul(8),
        ColumnData::FlatF64(v) => v.len().saturating_mul(8),
        ColumnData::FlatI128(v) => v.len().saturating_mul(16),
        ColumnData::StringView { views, buffers } => {
            let vb = views
                .len()
                .saturating_mul(core::mem::size_of::<StringView>());
            let bb: usize = buffers
                .as_slice()
                .iter()
                .map(|b| b.as_slice().len())
                .fold(0, usize::saturating_add);
            vb.saturating_add(bb)
        }
        ColumnData::List { offsets, values } => offsets
            .len()
            .saturating_mul(4)
            .saturating_add(col_mem_bytes(values)),
        ColumnData::Struct { fields, .. } => fields
            .iter()
            .map(|(_, c)| col_mem_bytes(c))
            .fold(0, usize::saturating_add),
        ColumnData::Dictionary { keys, values } => keys
            .len()
            .saturating_mul(4)
            .saturating_add(col_mem_bytes(values)),
        ColumnData::Constant { .. } | ColumnData::Variant(_) => 0,
    };
    let val_bytes = col
        .validity()
        .map_or(0, |bm| bm.words().len().saturating_mul(8));
    data_bytes.saturating_add(val_bytes)
}

fn find_dict_field(fields: &[ArrowField], id: i64) -> Option<&ArrowField> {
    fields.iter().find_map(|f| {
        if f.dictionary.as_ref().is_some_and(|d| d.id == id) {
            return Some(f);
        }
        match &f.data_type {
            ArrowType::List(c) => find_dict_field(core::slice::from_ref(c.as_ref()), id),
            ArrowType::Struct(cs) => find_dict_field(cs, id),
            _ => None,
        }
    })
}

#[allow(clippy::too_many_arguments)]
fn apply_dict(
    schema: &ArrowSchema,
    rb: &RecordBatchMeta,
    id: i64,
    is_delta: bool,
    body: &Body,
    dicts: &mut BTreeMap<i64, Arc<ColumnVector<'static>>>,
    dict_bytes: &mut usize,
    dict_clone_bytes: &mut usize,
    opts: &ArrowReadOptions,
    decomp: &mut BlockDecompressor,
) -> Result<(), ArrowError> {
    let f = find_dict_field(&schema.fields, id).ok_or(bad("unknown dict ID"))?;
    let delta = Ctx::new(rb, schema.big_endian, body, dicts, opts, decomp).field(f, false)?;
    ensure(delta.len() == rb.length, "Dict FieldNode length mismatch")?;
    let delta_bytes = col_mem_bytes(&delta);
    if is_delta && let Some(prev) = dicts.get_mut(&id) {
        let old_bytes = col_mem_bytes(prev);
        let old_val_bytes = prev
            .validity()
            .map_or(0, |bm| bm.words().len().saturating_mul(8));
        let delta_val_bytes = delta
            .validity()
            .map_or(0, |bm| bm.words().len().saturating_mul(8));
        let total_len = prev
            .len()
            .checked_add(delta.len())
            .ok_or(ArrowError::OutOfMemory)?;
        let needs_val =
            prev.validity().is_some() || delta.validity().is_some_and(|bm| !bm.all_are_valid());
        let new_val_bytes = if needs_val {
            total_len
                .div_ceil(64)
                .checked_mul(8)
                .ok_or(ArrowError::OutOfMemory)?
        } else {
            0
        };
        let est_growth = delta_bytes
            .saturating_sub(delta_val_bytes)
            .checked_add(new_val_bytes.saturating_sub(old_val_bytes))
            .ok_or(ArrowError::OutOfMemory)?;
        let clone_cost = if Arc::strong_count(prev) > 1 {
            old_bytes
        } else {
            0
        };
        let next_clone_bytes = dict_clone_bytes
            .checked_add(clone_cost)
            .ok_or(ArrowError::OutOfMemory)?;
        let est_total = dict_bytes
            .checked_add(est_growth)
            .and_then(|n| n.checked_add(next_clone_bytes))
            .ok_or(ArrowError::OutOfMemory)?;
        if est_total > opts.max_buffer_bytes {
            return Err(ArrowError::OutOfMemory);
        }
        let dst = Arc::make_mut(prev);
        append_cols_in_place(dst, &delta)?;
        let new_bytes = col_mem_bytes(dst);
        let exact_dict_bytes = dict_bytes
            .saturating_sub(old_bytes)
            .checked_add(new_bytes)
            .ok_or(ArrowError::OutOfMemory)?;
        *dict_bytes = exact_dict_bytes;
        *dict_clone_bytes = next_clone_bytes;
        if exact_dict_bytes
            .checked_add(next_clone_bytes)
            .is_none_or(|t| t > opts.max_buffer_bytes)
        {
            return Err(ArrowError::OutOfMemory);
        }
    } else {
        let old_bytes = dicts.get(&id).map_or(0, |p| col_mem_bytes(p));
        let next_dict_bytes = dict_bytes
            .saturating_sub(old_bytes)
            .checked_add(delta_bytes)
            .ok_or(ArrowError::OutOfMemory)?;
        if next_dict_bytes
            .checked_add(*dict_clone_bytes)
            .is_none_or(|t| t > opts.max_buffer_bytes)
        {
            return Err(ArrowError::OutOfMemory);
        }
        dicts.insert(id, Arc::new(delta));
        *dict_bytes = next_dict_bytes;
    }
    Ok(())
}

pub(crate) fn append_cols_in_place(
    dst: &mut ColumnVector<'static>,
    rhs: &ColumnVector<'static>,
) -> Result<(), ArrowError> {
    let lhs_len = dst.len();
    let rhs_len = rhs.len();
    let total_len = lhs_len
        .checked_add(rhs_len)
        .ok_or(ArrowError::OutOfMemory)?;
    let rhs_has_null = rhs.validity().is_some_and(|bm| !bm.all_are_valid());
    let (dst_data, dst_val) = dst.data_and_arrow_validity_mut();
    let mut new_val_words = if dst_val.is_none() && rhs_has_null {
        let mut w = Vec::<u64>::new();
        w.try_reserve(total_len.div_ceil(64))
            .map_err(|_| ArrowError::OutOfMemory)?;
        Some(w)
    } else {
        None
    };
    macro_rules! flat {
        ($($v:ident),+) => {
            match (dst_data, &rhs.data) {
                $((ColumnData::$v(a), ColumnData::$v(b)) => {
                    a.try_reserve(b.len()).map_err(|_| ArrowError::OutOfMemory)?;
                    a.extend_from_slice(b);
                })+
                (
                    ColumnData::StringView { views: va, buffers: ba },
                    ColumnData::StringView { views: vb, buffers: bb },
                ) => {
                    va.try_reserve(vb.len()).map_err(|_| ArrowError::OutOfMemory)?;
                    StringView::append_shifted_views(va, ba, vb, bb);
                }
                _ => return Err(ArrowError::Unsupported("delta dict append")),
            }
        };
    }
    flat!(FlatI32, FlatI64, FlatU64, FlatI128, FlatF64, FlatBool);
    if let Some(bm) = dst_val.as_mut() {
        for i in 0..rhs_len {
            bm.push(rhs.is_valid(i));
        }
    } else if let Some(words) = new_val_words.take() {
        let mut bm = ValidityBitmap::from_words(words, 0);
        bm.clear_and_resize(lhs_len, true);
        for i in 0..rhs_len {
            bm.push(rhs.is_valid(i));
        }
        *dst_val = Some(bm);
    }
    Ok(())
}

pub(crate) fn append_cols(
    lhs: &ColumnVector<'static>,
    rhs: &ColumnVector<'static>,
) -> Result<ColumnVector<'static>, ArrowError> {
    let mut out = lhs.clone();
    append_cols_in_place(&mut out, rhs)?;
    Ok(out)
}
