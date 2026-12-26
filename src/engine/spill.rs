//! Shared 256 KiB block-buffered spill reader/writer for [`VectorBatch`]es and framed records.
//!
//! Batches all small writes and reads into large sequential [`SPILL_BLOCK_BYTES`] positional
//! transfers against lock-free per-handle [`SpillFile`]s, and supports multiplexing many
//! partitions or sorted runs into one [`SpillFile`] via [`SpillSegment`].

use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt;
use core::sync::atomic::{AtomicU64, Ordering};

use crate::host::{IoError, SpillFile};
use crate::model::columnar::{
    BudgetAccount, BufferBacking, BufferBackingList, ColumnData, ColumnVector, DictKeys,
    LogicalType, OutlierRows, OwnedBatch, ScalarValue, StringView, TimeUnit, ValidityBitmap,
    VariantColumn, VariantMeta, VariantMetadata, VectorBatch,
};

use super::EngineError;
use super::budget::{MemoryReservation, estimate_batch_untracked_bytes};

/// Default block buffer size (`256 KiB`) for sequential spill reads and writes.
pub(crate) const SPILL_BLOCK_BYTES: usize = 256 * 1024;

/// Maximum nesting depth accepted when decoding spilled columns or logical types.
const MAX_NEST_DEPTH: usize = 32;

/// Hard structural ceilings preventing corrupt spill headers from triggering giant allocations.
const MAX_SPILL_ROWS: usize = 64 * 1024 * 1024;
const MAX_SPILL_COLS: usize = 65_536;
const MAX_SPILL_BUFS: usize = 65_536;
const MAX_SPILL_ALLOC_BYTES: usize = 512 * 1024 * 1024;

#[inline]
const fn invalid_io() -> EngineError {
    EngineError::Io(IoError::InvalidInput)
}

macro_rules! ensure_valid {
    ($cond:expr) => {
        if !($cond) {
            return Err(invalid_io());
        }
    };
}

#[inline]
pub(crate) fn to_u32(n: usize) -> Result<u32, EngineError> {
    u32::try_from(n).map_err(|_| invalid_io())
}

#[inline]
fn try_vec_checked<T>(
    len: usize,
    min_wire_bytes_per_elem: usize,
    remaining: u64,
) -> Result<Vec<T>, EngineError> {
    let wire_needed = (len as u64)
        .checked_mul(min_wire_bytes_per_elem as u64)
        .ok_or_else(invalid_io)?;
    let alloc_bytes = len
        .checked_mul(core::mem::size_of::<T>())
        .ok_or_else(invalid_io)?;
    ensure_valid!(wire_needed <= remaining && alloc_bytes <= MAX_SPILL_ALLOC_BYTES);
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| EngineError::OutOfMemory)?;
    Ok(v)
}

/// Byte range (`offset..offset + len`) inside a shared multiplexed [`SpillFile`].
///
/// Multiple partitions or sorted runs written in a single flush share one `Arc<dyn SpillFile>`
/// (one OS file descriptor per flush), and the underlying spill file is reclaimed automatically
/// once the last referencing segment is dropped.
#[derive(Clone)]
pub(crate) struct SpillSegment {
    /// Underlying shared spill file.
    pub file: Arc<dyn SpillFile>,
    /// Starting byte offset within [`Self::file`].
    pub offset: u64,
    /// Byte length of this segment.
    pub len: u64,
}

impl fmt::Debug for SpillSegment {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SpillSegment")
            .field("offset", &self.offset)
            .field("len", &self.len)
            .finish()
    }
}

#[allow(dead_code)]
impl SpillSegment {
    /// Creates a segment covering the full contents of `file`.
    #[inline]
    #[must_use]
    pub(crate) fn whole(file: Arc<dyn SpillFile>) -> Self {
        let len = file.len();
        Self {
            file,
            offset: 0,
            len,
        }
    }
}

/// Block-buffered sequential writer over a lock-free [`SpillFile`].
pub(crate) struct BufferedSpillWriter {
    file: Arc<dyn SpillFile>,
    offset: u64,
    start_offset: u64,
    buf: Vec<u8>,
    block_size: usize,
}

impl BufferedSpillWriter {
    /// Creates a new writer backed by `file` using the default [`SPILL_BLOCK_BYTES`] block size.
    #[inline]
    #[must_use]
    pub(crate) fn new(file: Box<dyn SpillFile>) -> Self {
        Self::with_block_size(file, SPILL_BLOCK_BYTES)
    }

    /// Creates a new writer backed by `file` using an explicit `block_size` (`>= 1024`).
    #[inline]
    #[must_use]
    pub(crate) fn with_block_size(file: Box<dyn SpillFile>, block_size: usize) -> Self {
        Self::from_shared(Arc::from(file), 0, block_size)
    }

    /// Creates a new writer appending to a shared `Arc<dyn SpillFile>` starting at `start_offset`.
    #[inline]
    #[must_use]
    pub(crate) fn from_shared(
        file: Arc<dyn SpillFile>,
        start_offset: u64,
        block_size: usize,
    ) -> Self {
        Self {
            file,
            offset: start_offset,
            start_offset,
            buf: Vec::new(),
            block_size: block_size.max(1024),
        }
    }

    /// Returns total logical byte position in the file (including buffered bytes not yet flushed).
    #[inline]
    #[must_use]
    pub(crate) fn bytes_written(&self) -> u64 {
        self.offset + self.buf.len() as u64
    }

    /// Appends `data` into the block buffer, flushing full blocks to the underlying [`SpillFile`].
    pub(crate) fn write_all(&mut self, mut data: &[u8]) -> Result<(), EngineError> {
        if data.is_empty() {
            return Ok(());
        }
        if !self.buf.is_empty() && self.buf.len().saturating_add(data.len()) >= self.block_size {
            let space = self.block_size.saturating_sub(self.buf.len());
            if space > 0 && space <= data.len() {
                self.buf.extend_from_slice(&data[..space]);
                data = &data[space..];
            }
            self.flush()?;
        }
        if self.buf.is_empty() && data.len() >= self.block_size {
            let aligned = (data.len() / self.block_size) * self.block_size;
            self.file.write_at(self.offset, &data[..aligned])?;
            self.offset += aligned as u64;
            data = &data[aligned..];
        }
        if !data.is_empty() {
            self.buf.extend_from_slice(data);
        }
        Ok(())
    }

    /// Writes a single byte.
    #[inline]
    pub(crate) fn write_u8(&mut self, v: u8) -> Result<(), EngineError> {
        self.write_all(&[v])
    }
    /// Writes a little-endian `u16`.
    #[inline]
    pub(crate) fn write_u16(&mut self, v: u16) -> Result<(), EngineError> {
        self.write_all(&v.to_le_bytes())
    }
    /// Writes a little-endian `u32`.
    #[inline]
    pub(crate) fn write_u32(&mut self, v: u32) -> Result<(), EngineError> {
        self.write_all(&v.to_le_bytes())
    }
    /// Writes a little-endian `u64`.
    #[inline]
    pub(crate) fn write_u64(&mut self, v: u64) -> Result<(), EngineError> {
        self.write_all(&v.to_le_bytes())
    }

    #[inline]
    pub(crate) fn write_len_bytes(&mut self, bytes: &[u8]) -> Result<(), EngineError> {
        self.write_u32(to_u32(bytes.len())?)?;
        self.write_all(bytes)
    }

    #[inline]
    fn write_le_slice<T: Copy, const N: usize>(
        &mut self,
        vals: &[T],
        to_le: fn(T) -> [u8; N],
    ) -> Result<(), EngineError> {
        self.write_u32(to_u32(vals.len())?)?;
        for &v in vals {
            self.write_all(&to_le(v))?;
        }
        Ok(())
    }

    /// Flushes all buffered bytes to the underlying [`SpillFile`].
    pub(crate) fn flush(&mut self) -> Result<(), EngineError> {
        if !self.buf.is_empty() {
            self.file.write_at(self.offset, &self.buf)?;
            self.offset += self.buf.len() as u64;
            self.buf.clear();
        }
        Ok(())
    }

    /// Flushes remaining buffered bytes, optionally increments `spilled_counter` by bytes written
    /// since this writer was created, and returns the finalized shared [`SpillFile`].
    pub(crate) fn finish(
        self,
        spilled_counter: Option<&AtomicU64>,
    ) -> Result<Arc<dyn SpillFile>, EngineError> {
        Ok(self.finish_shared(spilled_counter)?.0)
    }

    /// Flushes remaining buffered bytes, updates `spilled_counter`, and returns `(file, end_offset)`.
    pub(crate) fn finish_shared(
        mut self,
        spilled_counter: Option<&AtomicU64>,
    ) -> Result<(Arc<dyn SpillFile>, u64), EngineError> {
        self.flush()?;
        if let Some(counter) = spilled_counter {
            counter.fetch_add(
                self.offset.saturating_sub(self.start_offset),
                Ordering::Relaxed,
            );
        }
        Ok((self.file, self.offset))
    }
}

/// Block-buffered sequential reader borrowing a lock-free [`SpillFile`].
pub(crate) struct BufferedSpillReader<'a> {
    file: &'a dyn SpillFile,
    file_len: u64,
    file_pos: u64,
    buf: Vec<u8>,
    buf_pos: usize,
    buf_len: usize,
    block_size: usize,
}

#[allow(dead_code)]
impl<'a> BufferedSpillReader<'a> {
    /// Creates a new reader over `file` using the default [`SPILL_BLOCK_BYTES`] block size.
    #[inline]
    #[must_use]
    pub(crate) fn new(file: &'a dyn SpillFile) -> Self {
        Self::with_block_size(file, SPILL_BLOCK_BYTES)
    }

    /// Creates a new reader over `file` using an explicit `block_size` (`>= 1024`).
    #[inline]
    #[must_use]
    pub(crate) fn with_block_size(file: &'a dyn SpillFile, block_size: usize) -> Self {
        let len = file.len();
        Self {
            file,
            file_len: len,
            file_pos: 0,
            buf: Vec::new(),
            buf_pos: 0,
            buf_len: 0,
            block_size: block_size.max(256),
        }
    }

    /// Creates a new reader bounded to the byte range `offset..offset + len` of `file`, returning
    /// [`IoError::UnexpectedEof`] if `offset + len` overflows or exceeds `file.len()`.
    #[inline]
    pub(crate) fn from_segment(
        file: &'a dyn SpillFile,
        offset: u64,
        len: u64,
        block_size: usize,
    ) -> Result<Self, EngineError> {
        let end = offset
            .checked_add(len)
            .ok_or(EngineError::Io(IoError::UnexpectedEof))?;
        if end > file.len() {
            return Err(EngineError::Io(IoError::UnexpectedEof));
        }
        Ok(Self {
            file,
            file_len: end,
            file_pos: offset,
            buf: Vec::new(),
            buf_pos: 0,
            buf_len: 0,
            block_size: block_size.max(256),
        })
    }

    /// Returns remaining unread bytes in this reader (buffered + underlying segment).
    #[inline]
    #[must_use]
    pub(crate) const fn remaining(&self) -> u64 {
        (self.buf_len - self.buf_pos) as u64 + self.file_len.saturating_sub(self.file_pos)
    }

    /// Returns `true` when every byte of the underlying spill segment has been consumed.
    #[inline]
    #[must_use]
    pub(crate) const fn is_eof(&self) -> bool {
        self.buf_pos == self.buf_len && self.file_pos >= self.file_len
    }

    fn refill(&mut self) -> Result<usize, EngineError> {
        let rem = self.file_len.saturating_sub(self.file_pos);
        if rem == 0 {
            self.buf_pos = 0;
            self.buf_len = 0;
            return Ok(0);
        }
        let to_read = rem.min(self.block_size as u64) as usize;
        if self.buf.len() < to_read {
            self.buf
                .try_reserve_exact(to_read - self.buf.len())
                .map_err(|_| EngineError::OutOfMemory)?;
            self.buf.resize(to_read, 0);
        }
        self.file
            .read_exact_at(self.file_pos, &mut self.buf[..to_read])?;
        self.file_pos += to_read as u64;
        self.buf_pos = 0;
        self.buf_len = to_read;
        Ok(to_read)
    }

    /// Reads exactly `dst.len()` bytes, serving from the internal block buffer and refilling in
    /// [`SPILL_BLOCK_BYTES`] transfers.
    pub(crate) fn read_exact(&mut self, mut dst: &mut [u8]) -> Result<(), EngineError> {
        while !dst.is_empty() {
            let avail = self.buf_len - self.buf_pos;
            if avail > 0 {
                let take = avail.min(dst.len());
                dst[..take].copy_from_slice(&self.buf[self.buf_pos..self.buf_pos + take]);
                self.buf_pos += take;
                dst = &mut dst[take..];
                continue;
            }
            if dst.len() >= self.block_size {
                let rem = self.file_len.saturating_sub(self.file_pos);
                if (dst.len() as u64) > rem {
                    return Err(EngineError::Io(IoError::UnexpectedEof));
                }
                self.file.read_exact_at(self.file_pos, dst)?;
                self.file_pos += dst.len() as u64;
                return Ok(());
            }
            if self.refill()? == 0 {
                return Err(EngineError::Io(IoError::UnexpectedEof));
            }
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn read_arr<const N: usize>(&mut self) -> Result<[u8; N], EngineError> {
        let mut b = [0u8; N];
        self.read_exact(&mut b)?;
        Ok(b)
    }

    /// Reads a single byte.
    #[inline]
    pub(crate) fn read_u8(&mut self) -> Result<u8, EngineError> {
        if self.buf_pos < self.buf_len {
            let b = self.buf[self.buf_pos];
            self.buf_pos += 1;
            return Ok(b);
        }
        Ok(self.read_arr::<1>()?[0])
    }
    /// Reads a little-endian `u16`.
    #[inline]
    pub(crate) fn read_u16(&mut self) -> Result<u16, EngineError> {
        Ok(u16::from_le_bytes(self.read_arr()?))
    }
    /// Reads a little-endian `u32`.
    #[inline]
    pub(crate) fn read_u32(&mut self) -> Result<u32, EngineError> {
        Ok(u32::from_le_bytes(self.read_arr()?))
    }
    /// Reads a little-endian `u64`.
    #[inline]
    pub(crate) fn read_u64(&mut self) -> Result<u64, EngineError> {
        Ok(u64::from_le_bytes(self.read_arr()?))
    }

    /// Reads `len` bytes into a freshly allocated `Vec<u8>`.
    pub(crate) fn read_vec(&mut self, len: usize) -> Result<Vec<u8>, EngineError> {
        ensure_valid!((len as u64) <= self.remaining() && len <= MAX_SPILL_ALLOC_BYTES);
        let mut out = Vec::new();
        out.try_reserve_exact(len)
            .map_err(|_| EngineError::OutOfMemory)?;
        out.resize(len, 0);
        self.read_exact(&mut out)?;
        Ok(out)
    }

    #[inline]
    pub(crate) fn read_len_bytes(&mut self) -> Result<Vec<u8>, EngineError> {
        let len = self.read_u32()? as usize;
        self.read_vec(len)
    }

    #[inline]
    fn read_le_vec<T, const N: usize>(
        &mut self,
        from_le: fn([u8; N]) -> T,
    ) -> Result<Vec<T>, EngineError> {
        let len = self.read_u32()? as usize;
        ensure_valid!(len <= MAX_SPILL_ROWS);
        let mut v = try_vec_checked::<T>(len, N, self.remaining())?;
        for _ in 0..len {
            v.push(from_le(self.read_arr::<N>()?));
        }
        Ok(v)
    }

    #[inline]
    fn read_time_unit(&mut self) -> Result<TimeUnit, EngineError> {
        decode_time_unit(self.read_u8()?)
    }
}

/// Block-buffered writer serializing a sequence of [`VectorBatch`]es (all [`ColumnData`] variants
/// including `Variant` + metadata, `Dictionary`, `Constant`, `validity`, `absent`, `sel`,
/// `outlier_mask`, `outlier_rows`, and `buffers`) into a single lock-free [`SpillFile`].
pub(crate) struct SpillBatchWriter {
    writer: BufferedSpillWriter,
    batches_written: u64,
}

#[allow(dead_code)]
impl SpillBatchWriter {
    /// Creates a new [`SpillBatchWriter`] backed by `file`.
    #[inline]
    #[must_use]
    pub(crate) fn new(file: Box<dyn SpillFile>) -> Self {
        Self {
            writer: BufferedSpillWriter::new(file),
            batches_written: 0,
        }
    }

    /// Creates a [`SpillBatchWriter`] appending into a shared [`SpillFile`] at `start_offset`.
    #[inline]
    #[must_use]
    pub(crate) fn from_shared(file: Arc<dyn SpillFile>, start_offset: u64) -> Self {
        Self {
            writer: BufferedSpillWriter::from_shared(file, start_offset, SPILL_BLOCK_BYTES),
            batches_written: 0,
        }
    }

    /// Returns the number of batches written so far.
    #[inline]
    #[must_use]
    pub(crate) const fn batches_written(&self) -> u64 {
        self.batches_written
    }

    /// Returns total bytes written so far (including buffered bytes).
    #[inline]
    #[must_use]
    pub(crate) fn bytes_written(&self) -> u64 {
        self.writer.bytes_written()
    }

    /// Serializes `batch` into the block-buffered spill stream.
    pub(crate) fn write_batch(&mut self, batch: &VectorBatch<'_>) -> Result<(), EngineError> {
        self.writer.write_u32(to_u32(batch.raw_len)?)?;
        self.writer.write_u64(batch.batch_seq)?;
        self.writer.write_u32(batch.batch_sub_seq)?;
        self.writer.write_u32(to_u32(batch.columns.len())?)?;

        match &batch.sel {
            None => self.writer.write_u8(0)?,
            Some(sel) => {
                self.writer.write_u8(1)?;
                self.writer.write_le_slice(sel, u32::to_le_bytes)?;
            }
        }

        for col in &batch.columns {
            write_column(&mut self.writer, col)?;
        }

        write_bitmap(&mut self.writer, batch.outlier_mask.as_ref())?;
        match &batch.outlier_rows {
            None => self.writer.write_u8(0)?,
            Some(orows) => {
                self.writer.write_u8(1)?;
                write_buffer_list(&mut self.writer, &orows.buffers)?;
                self.writer.write_u32(to_u32(orows.entries.len())?)?;
                for &(row_idx, sv) in &orows.entries {
                    self.writer.write_u32(row_idx)?;
                    let (lo, hi) = sv.words_u64();
                    self.writer.write_u64(lo)?;
                    self.writer.write_u64(hi)?;
                }
            }
        }

        self.batches_written += 1;
        Ok(())
    }

    /// Flushes and returns the completed shared [`SpillFile`].
    pub(crate) fn finish(
        self,
        spilled_counter: Option<&AtomicU64>,
    ) -> Result<Arc<dyn SpillFile>, EngineError> {
        self.writer.finish(spilled_counter)
    }

    /// Flushes and returns `(shared_file, end_offset)`.
    pub(crate) fn finish_shared(
        self,
        spilled_counter: Option<&AtomicU64>,
    ) -> Result<(Arc<dyn SpillFile>, u64), EngineError> {
        self.writer.finish_shared(spilled_counter)
    }
}

/// Block-buffered reader deserializing [`OwnedBatch`]es written by [`SpillBatchWriter`].
pub(crate) struct SpillBatchReader<'a> {
    reader: BufferedSpillReader<'a>,
    budget: Option<Arc<dyn BudgetAccount>>,
}

#[allow(dead_code)]
impl<'a> SpillBatchReader<'a> {
    /// Creates a new [`SpillBatchReader`] over `file`.
    #[inline]
    #[must_use]
    pub(crate) fn new(file: &'a dyn SpillFile) -> Self {
        Self {
            reader: BufferedSpillReader::new(file),
            budget: None,
        }
    }

    /// Creates a new [`SpillBatchReader`] over a [`SpillSegment`] using default block size.
    #[inline]
    pub(crate) fn from_segment(seg: &'a SpillSegment) -> Result<Self, EngineError> {
        Self::from_segment_with_block_size(seg, SPILL_BLOCK_BYTES)
    }

    /// Creates a new [`SpillBatchReader`] over a [`SpillSegment`] with an explicit `block_size`.
    #[inline]
    pub(crate) fn from_segment_with_block_size(
        seg: &'a SpillSegment,
        block_size: usize,
    ) -> Result<Self, EngineError> {
        Ok(Self {
            reader: BufferedSpillReader::from_segment(
                seg.file.as_ref(),
                seg.offset,
                seg.len,
                block_size,
            )?,
            budget: None,
        })
    }

    /// Attaches an optional [`BudgetAccount`] for tracking deserialized backing buffers.
    #[inline]
    #[must_use]
    pub(crate) fn with_budget(mut self, budget: Option<Arc<dyn BudgetAccount>>) -> Self {
        self.budget = budget;
        self
    }

    /// Reads the next [`OwnedBatch`] from the spill stream and charges its untracked column-vector
    /// bytes to `reservation`, returning `Ok(None)` at EOF.
    pub(crate) fn next_batch_reserved(
        &mut self,
        reservation: &mut MemoryReservation,
    ) -> Result<Option<OwnedBatch>, EngineError> {
        let Some(batch) = self.next_batch()? else {
            return Ok(None);
        };
        let col_bytes = estimate_batch_untracked_bytes(&batch);
        reservation.track_add(col_bytes)?;
        Ok(Some(batch))
    }

    /// Reads the next [`OwnedBatch`] from the spill stream, or `Ok(None)` at EOF.
    pub(crate) fn next_batch(&mut self) -> Result<Option<OwnedBatch>, EngineError> {
        if self.reader.is_eof() {
            return Ok(None);
        }
        let raw_len = self.reader.read_u32()? as usize;
        let batch_seq = self.reader.read_u64()?;
        let batch_sub_seq = self.reader.read_u32()?;
        let num_cols = self.reader.read_u32()? as usize;
        ensure_valid!(raw_len <= MAX_SPILL_ROWS && num_cols <= MAX_SPILL_COLS);

        let sel = match self.reader.read_u8()? {
            0 => None,
            1 => {
                let v = self.reader.read_le_vec(u32::from_le_bytes)?;
                ensure_valid!(v.iter().all(|&idx| (idx as usize) < raw_len));
                Some(v)
            }
            _ => return Err(invalid_io()),
        };

        let mut columns =
            try_vec_checked::<ColumnVector<'static>>(num_cols, 4, self.reader.remaining())?;
        for _ in 0..num_cols {
            let col = read_column_depth(&mut self.reader, self.budget.as_ref(), 0)?;
            ensure_valid!(col.len() == raw_len);
            columns.push(col);
        }

        let outlier_mask = read_bitmap(&mut self.reader, Some(raw_len))?;
        let outlier_rows = match self.reader.read_u8()? {
            0 => None,
            1 => {
                let buffers = read_buffer_list(&mut self.reader, self.budget.as_ref())?;
                let n_rows = self.reader.read_u32()? as usize;
                let mut entries =
                    try_vec_checked::<(u32, StringView)>(n_rows, 20, self.reader.remaining())?;
                for _ in 0..n_rows {
                    let row_idx = self.reader.read_u32()?;
                    ensure_valid!((row_idx as usize) < raw_len);
                    let (lo, hi) = (self.reader.read_u64()?, self.reader.read_u64()?);
                    entries.push((row_idx, validate_string_view(lo, hi, buffers.as_slice())?));
                }
                Some(OutlierRows { entries, buffers })
            }
            _ => return Err(invalid_io()),
        };

        Ok(Some(VectorBatch {
            columns,
            sel,
            raw_len,
            batch_seq,
            batch_sub_seq,
            outlier_mask,
            outlier_rows,
        }))
    }
}

fn write_buffer_list(
    w: &mut BufferedSpillWriter,
    bufs: &BufferBackingList<'_>,
) -> Result<(), EngineError> {
    let slice = bufs.as_slice();
    w.write_u32(to_u32(slice.len())?)?;
    for buf in slice {
        w.write_len_bytes(buf.as_slice())?;
    }
    Ok(())
}

fn read_buffer_list(
    r: &mut BufferedSpillReader<'_>,
    budget: Option<&Arc<dyn BudgetAccount>>,
) -> Result<BufferBackingList<'static>, EngineError> {
    let num_bufs = r.read_u32()? as usize;
    ensure_valid!(num_bufs <= MAX_SPILL_BUFS);
    let mut out = BufferBackingList::Empty;
    for _ in 0..num_bufs {
        let blen = r.read_u32()? as usize;
        ensure_valid!((blen as u64) <= r.remaining() && blen <= MAX_SPILL_ALLOC_BYTES);
        let backing = BufferBacking::from_vec_with_budget(r.read_vec(blen)?, budget)
            .ok_or(EngineError::OutOfMemory)?;
        let _ = out.push(backing);
    }
    Ok(out)
}

macro_rules! simple_logical_tags {
    ($($tag:literal => $var:ident),+ $(,)?) => {
        fn write_logical_type(w: &mut BufferedSpillWriter, ty: &LogicalType) -> Result<(), EngineError> {
            match ty {
                $(LogicalType::$var => w.write_u8($tag),)+
                LogicalType::Decimal { precision, scale } => {
                    w.write_all(&[5, *precision, *scale as u8])
                }
                LogicalType::Timestamp64 { unit, tz_id } => {
                    w.write_all(&[7, *unit as u8])?;
                    w.write_u16(*tz_id)
                }
                LogicalType::Dict { key_bits, value_type } => {
                    w.write_all(&[10, *key_bits])?;
                    write_logical_type(w, value_type)
                }
                LogicalType::Struct(fields) => {
                    w.write_u8(13)?;
                    w.write_u32(to_u32(fields.len())?)?;
                    for (name, fty) in fields.iter() {
                        w.write_len_bytes(name.as_bytes())?;
                        write_logical_type(w, fty)?;
                    }
                    Ok(())
                }
                LogicalType::List(elem) => {
                    w.write_u8(14)?;
                    write_logical_type(w, elem)
                }
            }
        }

        fn read_logical_type_depth(
            r: &mut BufferedSpillReader<'_>,
            depth: usize,
        ) -> Result<LogicalType, EngineError> {
            ensure_valid!(depth <= MAX_NEST_DEPTH);
            match r.read_u8()? {
                $($tag => Ok(LogicalType::$var),)+
                5 => Ok(LogicalType::Decimal {
                    precision: r.read_u8()?,
                    scale: r.read_u8()? as i8,
                }),
                7 => Ok(LogicalType::Timestamp64 {
                    unit: r.read_time_unit()?,
                    tz_id: r.read_u16()?,
                }),
                10 => Ok(LogicalType::Dict {
                    key_bits: r.read_u8()?,
                    value_type: Box::new(read_logical_type_depth(r, depth + 1)?),
                }),
                13 => {
                    let n = r.read_u32()? as usize;
                    ensure_valid!(n <= MAX_SPILL_COLS);
                    let mut fields =
                        try_vec_checked::<(Box<str>, LogicalType)>(n, 5, r.remaining())?;
                    for _ in 0..n {
                        fields.push((r.read_boxed_str()?, read_logical_type_depth(r, depth + 1)?));
                    }
                    Ok(LogicalType::Struct(Arc::from(fields)))
                }
                14 => Ok(LogicalType::List(Box::new(read_logical_type_depth(
                    r,
                    depth + 1,
                )?))),
                _ => Err(invalid_io()),
            }
        }
    };
}

simple_logical_tags!(
    0 => Null, 1 => Bool, 2 => Int32, 3 => Int64, 4 => Float64,
    6 => Date32, 8 => Utf8, 9 => Binary, 11 => Variant, 12 => UInt64,
);

fn write_bitmap(
    w: &mut BufferedSpillWriter,
    bm: Option<&ValidityBitmap>,
) -> Result<(), EngineError> {
    match bm {
        None => w.write_u8(0),
        Some(b) => {
            w.write_u8(1)?;
            w.write_u32(to_u32(b.len())?)?;
            w.write_le_slice(b.words(), u64::to_le_bytes)
        }
    }
}

fn read_bitmap(
    r: &mut BufferedSpillReader<'_>,
    expected_len: Option<usize>,
) -> Result<Option<ValidityBitmap>, EngineError> {
    match r.read_u8()? {
        0 => Ok(None),
        1 => {
            let len = r.read_u32()? as usize;
            ensure_valid!(len <= MAX_SPILL_ROWS && expected_len.is_none_or(|exp| len == exp));
            let words = r.read_le_vec(u64::from_le_bytes)?;
            ensure_valid!(words.len() >= len.div_ceil(64));
            Ok(Some(ValidityBitmap::from_words(words, len)))
        }
        _ => Err(invalid_io()),
    }
}

trait ScalarSource {
    fn remaining(&self) -> u64;
    fn read_bytes(&mut self, dst: &mut [u8]) -> Result<(), EngineError>;
    fn read_len_bytes(&mut self) -> Result<Vec<u8>, EngineError>;
    #[inline]
    fn read_u8(&mut self) -> Result<u8, EngineError> {
        let mut b = [0u8; 1];
        self.read_bytes(&mut b)?;
        Ok(b[0])
    }
    #[inline]
    fn read_arr<const N: usize>(&mut self) -> Result<[u8; N], EngineError> {
        let mut b = [0u8; N];
        self.read_bytes(&mut b)?;
        Ok(b)
    }
    #[inline]
    fn read_boxed_str(&mut self) -> Result<Box<str>, EngineError> {
        Ok(String::from_utf8(self.read_len_bytes()?)
            .map_err(|_| invalid_io())?
            .into_boxed_str())
    }
}

impl ScalarSource for BufferedSpillReader<'_> {
    #[inline]
    fn remaining(&self) -> u64 {
        BufferedSpillReader::remaining(self)
    }
    #[inline]
    fn read_bytes(&mut self, dst: &mut [u8]) -> Result<(), EngineError> {
        self.read_exact(dst)
    }
    #[inline]
    fn read_len_bytes(&mut self) -> Result<Vec<u8>, EngineError> {
        BufferedSpillReader::read_len_bytes(self)
    }
}

impl ScalarSource for &[u8] {
    #[inline]
    fn remaining(&self) -> u64 {
        self.len() as u64
    }
    #[inline]
    fn read_bytes(&mut self, dst: &mut [u8]) -> Result<(), EngineError> {
        ensure_valid!(dst.len() <= self.len());
        let (head, rest) = self.split_at(dst.len());
        dst.copy_from_slice(head);
        *self = rest;
        Ok(())
    }
    #[inline]
    fn read_len_bytes(&mut self) -> Result<Vec<u8>, EngineError> {
        let len = u32::from_le_bytes(self.read_arr()?) as usize;
        ensure_valid!(len <= self.len() && len <= MAX_SPILL_ALLOC_BYTES);
        let (head, rest) = self.split_at(len);
        *self = rest;
        Ok(head.to_vec())
    }
}

/// Encodes a [`ScalarValue`] directly into a [`BufferedSpillWriter`].
pub(crate) fn write_scalar(
    w: &mut BufferedSpillWriter,
    val: &ScalarValue,
) -> Result<(), EngineError> {
    let mut buf = Vec::with_capacity(24);
    encode_scalar_into(&mut buf, val)?;
    w.write_all(&buf)
}

#[inline]
fn decode_time_unit(b: u8) -> Result<TimeUnit, EngineError> {
    match b {
        0 => Ok(TimeUnit::Second),
        1 => Ok(TimeUnit::Millisecond),
        2 => Ok(TimeUnit::Microsecond),
        3 => Ok(TimeUnit::Nanosecond),
        _ => Err(invalid_io()),
    }
}

macro_rules! prim_scalar_codec {
    ($($tag:literal => $var:ident($ty:ty, $enc:expr, $dec:expr)),+ $(,)?) => {
        /// Encodes a [`ScalarValue`] directly into a reusable byte buffer without spill I/O wrappers.
        pub(crate) fn encode_scalar_into(out: &mut Vec<u8>, val: &ScalarValue) -> Result<(), EngineError> {
            let push_len = |out: &mut Vec<u8>, b: &[u8]| -> Result<(), EngineError> {
                out.extend_from_slice(&to_u32(b.len())?.to_le_bytes());
                out.extend_from_slice(b);
                Ok(())
            };
            match val {
                $(ScalarValue::$var(v) => {
                    out.push($tag);
                    out.extend_from_slice(&($enc)(*v));
                })+
                ScalarValue::Null => out.push(0),
                ScalarValue::Absent => out.push(1),
                ScalarValue::Bool(b) => out.extend_from_slice(&[2, u8::from(*b)]),
                ScalarValue::Utf8(s) => { out.push(7); push_len(out, s.as_bytes())?; }
                ScalarValue::Binary(b) => { out.push(8); push_len(out, b)?; }
                ScalarValue::Timestamp64 { ticks, tz_id, unit } => {
                    out.push(10);
                    out.extend_from_slice(&ticks.to_le_bytes());
                    out.extend_from_slice(&tz_id.to_le_bytes());
                    out.push(*unit as u8);
                }
                ScalarValue::Decimal128 { value, precision, scale } => {
                    out.push(11);
                    out.extend_from_slice(&value.to_le_bytes());
                    out.extend_from_slice(&[*precision, *scale as u8]);
                }
                ScalarValue::Variant(b) => { out.push(12); push_len(out, b)?; }
                ScalarValue::Struct(fields) => {
                    out.push(14);
                    out.extend_from_slice(&to_u32(fields.len())?.to_le_bytes());
                    for (n, v) in fields {
                        push_len(out, n.as_bytes())?;
                        encode_scalar_into(out, v)?;
                    }
                }
                ScalarValue::List(items) => {
                    out.push(15);
                    out.extend_from_slice(&to_u32(items.len())?.to_le_bytes());
                    for it in items {
                        encode_scalar_into(out, it)?;
                    }
                }
            }
            Ok(())
        }

        fn read_scalar_depth(r: &mut impl ScalarSource, depth: usize) -> Result<ScalarValue, EngineError> {
            ensure_valid!(depth <= MAX_NEST_DEPTH);
            match r.read_u8()? {
                0 => Ok(ScalarValue::Null),
                1 => Ok(ScalarValue::Absent),
                2 => Ok(ScalarValue::Bool(r.read_u8()? != 0)),
                $($tag => Ok(ScalarValue::$var(($dec)(r.read_arr()?))),)+
                7 => String::from_utf8(r.read_len_bytes()?).map(ScalarValue::Utf8).map_err(|_| invalid_io()),
                8 => Ok(ScalarValue::Binary(r.read_len_bytes()?)),
                10 => Ok(ScalarValue::Timestamp64 {
                    ticks: i64::from_le_bytes(r.read_arr()?),
                    tz_id: u16::from_le_bytes(r.read_arr()?),
                    unit: decode_time_unit(r.read_u8()?)?,
                }),
                11 => Ok(ScalarValue::Decimal128 {
                    value: i128::from_le_bytes(r.read_arr()?),
                    precision: r.read_u8()?,
                    scale: r.read_u8()? as i8,
                }),
                12 => Ok(ScalarValue::Variant(r.read_len_bytes()?)),
                14 => {
                    let n = u32::from_le_bytes(r.read_arr()?) as usize;
                    ensure_valid!(n <= MAX_SPILL_COLS);
                    let mut fields =
                        try_vec_checked::<(Box<str>, ScalarValue)>(n, 5, r.remaining())?;
                    for _ in 0..n {
                        fields.push((r.read_boxed_str()?, read_scalar_depth(r, depth + 1)?));
                    }
                    Ok(ScalarValue::Struct(fields))
                }
                15 => {
                    let n = u32::from_le_bytes(r.read_arr()?) as usize;
                    ensure_valid!(n <= MAX_SPILL_ROWS);
                    let mut items = try_vec_checked::<ScalarValue>(n, 1, r.remaining())?;
                    for _ in 0..n {
                        items.push(read_scalar_depth(r, depth + 1)?);
                    }
                    Ok(ScalarValue::List(items))
                }
                _ => Err(invalid_io()),
            }
        }
    };
}

prim_scalar_codec!(
    3 => Int32(i32, i32::to_le_bytes, i32::from_le_bytes),
    4 => Int64(i64, i64::to_le_bytes, i64::from_le_bytes),
    5 => Int128(i128, i128::to_le_bytes, i128::from_le_bytes),
    6 => Float64(f64, |v: f64| v.to_bits().to_le_bytes(), |b| f64::from_bits(u64::from_le_bytes(b))),
    9 => Date32(i32, i32::to_le_bytes, i32::from_le_bytes),
    13 => UInt64(u64, u64::to_le_bytes, u64::from_le_bytes),
);

/// Decodes a [`ScalarValue`] from a [`BufferedSpillReader`].
pub(crate) fn read_scalar(r: &mut BufferedSpillReader<'_>) -> Result<ScalarValue, EngineError> {
    read_scalar_depth(r, 0)
}

/// Decodes a [`ScalarValue`] directly from an in-memory byte slice.
pub(crate) fn decode_scalar_slice(mut bytes: &[u8]) -> Result<ScalarValue, EngineError> {
    read_scalar_depth(&mut bytes, 0)
}

fn write_views_with_bufs(
    w: &mut BufferedSpillWriter,
    views: &[StringView],
    buffers: &BufferBackingList<'_>,
) -> Result<(), EngineError> {
    write_buffer_list(w, buffers)?;
    w.write_u32(to_u32(views.len())?)?;
    for &sv in views {
        let (lo, hi) = sv.words_u64();
        w.write_u64(lo)?;
        w.write_u64(hi)?;
    }
    Ok(())
}

fn validate_string_view(
    lo: u64,
    hi: u64,
    buffers: &[BufferBacking<'static>],
) -> Result<StringView, EngineError> {
    let sv = StringView::from_words_u64(lo, hi).ok_or_else(invalid_io)?;
    if let (Some(bidx), Some(off)) = (sv.buf_idx(), sv.offset()) {
        let buf = buffers.get(bidx as usize).ok_or_else(invalid_io)?;
        let end = (off as usize)
            .checked_add(sv.len())
            .ok_or_else(invalid_io)?;
        ensure_valid!(end <= buf.len());
    }
    Ok(sv)
}

fn read_views_with_bufs(
    r: &mut BufferedSpillReader<'_>,
    budget: Option<&Arc<dyn BudgetAccount>>,
) -> Result<(Vec<StringView>, BufferBackingList<'static>), EngineError> {
    let buffers = read_buffer_list(r, budget)?;
    let len = r.read_u32()? as usize;
    ensure_valid!(len <= MAX_SPILL_ROWS);
    let mut views = try_vec_checked::<StringView>(len, 16, r.remaining())?;
    for _ in 0..len {
        let (lo, hi) = (r.read_u64()?, r.read_u64()?);
        views.push(validate_string_view(lo, hi, buffers.as_slice())?);
    }
    Ok((views, buffers))
}

macro_rules! flat_col_codec {
    ($($tag:literal => $var:ident($ty:ty)),+ $(,)?) => {
        fn write_column(w: &mut BufferedSpillWriter, col: &ColumnVector<'_>) -> Result<(), EngineError> {
            write_logical_type(w, &col.logical_type)?;
            write_bitmap(w, col.validity())?;
            write_bitmap(w, col.absent())?;
            match &col.data {
                $(ColumnData::$var(v) => {
                    w.write_u8($tag)?;
                    w.write_le_slice(v, <$ty>::to_le_bytes)?;
                })+
                ColumnData::FlatBool(v) => {
                    w.write_u8(4)?;
                    w.write_len_bytes(v)?;
                }
                ColumnData::StringView { views, buffers } => {
                    w.write_u8(5)?;
                    write_views_with_bufs(w, views, buffers)?;
                }
                ColumnData::Constant { value, len } => {
                    w.write_u8(6)?;
                    w.write_u32(to_u32(*len)?)?;
                    write_scalar(w, value)?;
                }
                ColumnData::Dictionary { keys, values } => {
                    w.write_u8(7)?;
                    match keys {
                        DictKeys::U16(k) => { w.write_u8(16)?; w.write_le_slice(k, u16::to_le_bytes)?; }
                        DictKeys::U32(k) => { w.write_u8(32)?; w.write_le_slice(k, u32::to_le_bytes)?; }
                    }
                    write_column(w, values)?;
                }
                ColumnData::Variant(vc) => {
                    w.write_u8(8)?;
                    match &vc.metadata {
                        VariantMeta::Shared(m) => { w.write_u8(0)?; w.write_len_bytes(m)?; }
                        VariantMeta::PerRow { views, buffers } => {
                            w.write_u8(1)?;
                            write_views_with_bufs(w, views, buffers)?;
                        }
                    }
                    write_views_with_bufs(w, &vc.values, &vc.buffers)?;
                }
                ColumnData::Struct { fields, len } => {
                    w.write_u8(10)?;
                    w.write_u32(to_u32(*len)?)?;
                    w.write_u32(to_u32(fields.len())?)?;
                    for (name, fcol) in fields {
                        w.write_len_bytes(name.as_bytes())?;
                        write_column(w, fcol)?;
                    }
                }
                ColumnData::List { offsets, values } => {
                    w.write_u8(11)?;
                    w.write_le_slice(offsets, u32::to_le_bytes)?;
                    write_column(w, values)?;
                }
            }
            Ok(())
        }

        fn read_column_depth(
            r: &mut BufferedSpillReader<'_>,
            budget: Option<&Arc<dyn BudgetAccount>>,
            depth: usize,
        ) -> Result<ColumnVector<'static>, EngineError> {
            ensure_valid!(depth <= MAX_NEST_DEPTH);
            let logical_type = read_logical_type_depth(r, 0)?;
            let validity = read_bitmap(r, None)?;
            let absent = read_bitmap(r, None)?.map(Box::new);
            let data = match r.read_u8()? {
                $($tag => ColumnData::$var(r.read_le_vec(<$ty>::from_le_bytes)?),)+
                4 => {
                    let len = r.read_u32()? as usize;
                    ensure_valid!(len <= MAX_SPILL_ROWS);
                    let bytes = r.read_vec(len)?;
                    ensure_valid!(bytes.iter().all(|&b| b <= 1));
                    ColumnData::FlatBool(bytes)
                }
                5 => {
                    let (views, buffers) = read_views_with_bufs(r, budget)?;
                    ensure_valid!(
                        !matches!(logical_type, LogicalType::Utf8)
                            || views.iter().enumerate().all(|(i, sv)| {
                                validity
                                    .as_ref()
                                    .is_some_and(|bm| i >= bm.len() || !bm.is_valid(i))
                                    || core::str::from_utf8(sv.as_bytes(buffers.as_slice())).is_ok()
                            })
                    );
                    ColumnData::StringView { views, buffers }
                }
                6 => {
                    let len = r.read_u32()? as usize;
                    ensure_valid!(len <= MAX_SPILL_ROWS);
                    ColumnData::Constant { value: read_scalar(r)?, len }
                }
                7 => {
                    let keys = match r.read_u8()? {
                        16 => DictKeys::U16(r.read_le_vec(u16::from_le_bytes)?),
                        32 => DictKeys::U32(r.read_le_vec(u32::from_le_bytes)?),
                        _ => return Err(invalid_io()),
                    };
                    let values = Arc::new(read_column_depth(r, budget, depth + 1)?);
                    ensure_valid!((0..keys.len()).all(|i| keys.get(i) < values.len()));
                    ColumnData::Dictionary { keys, values }
                }
                8 => {
                    let meta = match r.read_u8()? {
                        0 => {
                            let metadata = r.read_len_bytes()?;
                            ensure_valid!(VariantMetadata::parse(&metadata).is_some());
                            VariantMeta::from_shared(metadata)
                        }
                        1 => {
                            let (views, buffers) = read_views_with_bufs(r, budget)?;
                            ensure_valid!(views.iter().all(|sv| {
                                VariantMetadata::parse(sv.as_bytes(buffers.as_slice())).is_some()
                            }));
                            VariantMeta::PerRow { views, buffers }
                        }
                        _ => return Err(invalid_io()),
                    };
                    let (vviews, vbufs) = read_views_with_bufs(r, budget)?;
                    if let VariantMeta::PerRow { views: ref mv, .. } = meta {
                        ensure_valid!(mv.len() == vviews.len());
                    }
                    ColumnData::Variant(Box::new(VariantColumn::from_meta_parts(meta, vviews, vbufs)))
                }
                10 => {
                    let (len, n_fields) = (r.read_u32()? as usize, r.read_u32()? as usize);
                    ensure_valid!(len <= MAX_SPILL_ROWS && n_fields <= MAX_SPILL_COLS);
                    let mut fields =
                        try_vec_checked::<(Box<str>, ColumnVector<'static>)>(n_fields, 8, r.remaining())?;
                    for _ in 0..n_fields {
                        let (name, fcol) = (r.read_boxed_str()?, read_column_depth(r, budget, depth + 1)?);
                        ensure_valid!(fcol.len() == len);
                        fields.push((name, fcol));
                    }
                    ColumnData::Struct { fields, len }
                }
                11 => {
                    let offsets = r.read_le_vec(u32::from_le_bytes)?;
                    ensure_valid!(!offsets.is_empty());
                    let values = Box::new(read_column_depth(r, budget, depth + 1)?);
                    ensure_valid!(
                        offsets[0] == 0
                            && offsets.windows(2).all(|w| w[0] <= w[1])
                            && (*offsets.last().unwrap() as usize) <= values.len()
                    );
                    ColumnData::List { offsets, values }
                }
                _ => return Err(invalid_io()),
            };
            super::row_store::validate_column_type_parity(&logical_type, &data)?;
            let mut col = ColumnVector::new(logical_type, data);
            let col_len = col.len();
            ensure_valid!(
                validity.as_ref().is_none_or(|bm| bm.len() == col_len)
                    && absent.as_ref().is_none_or(|ab| ab.len() == col_len)
            );
            col.set_validity_and_absent(validity, absent);
            Ok(col)
        }
    };
}

flat_col_codec!(
    0 => FlatI32(i32), 1 => FlatI64(i64), 2 => FlatI128(i128), 3 => FlatF64(f64), 9 => FlatU64(u64),
);

/// Chooses a bounded per-reader spill block size for a `fanin`-way merge and reserves its
/// aggregate buffer footprint against `pool`.
pub(crate) fn reserve_merge_block_size(
    pool: &super::budget::BudgetPool,
    fanin: usize,
) -> (MemoryReservation, usize) {
    let reader_res = pool.register_reservation(0);
    let max_reader_budget = (pool.limit() / 2).max(1);
    let mut block_size = ((pool.limit() / 4).max(256) / fanin).clamp(256, SPILL_BLOCK_BYTES);
    while block_size > 256
        && (fanin.saturating_mul(block_size) > max_reader_budget
            || reader_res
                .try_reserve(fanin.saturating_mul(block_size))
                .is_err())
    {
        block_size = (block_size / 2).max(256);
    }
    if reader_res.used() == 0 {
        let want = fanin.saturating_mul(block_size).min(max_reader_budget);
        let _ = reader_res.try_reserve(want);
    }
    (reader_res, block_size)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::{MemSpillIo, SpillIo};
    use crate::model::columnar::{VariantMetadataBuilder, variant_enc};
    use alloc::vec;

    #[test]
    fn block_buffered_spill_batch_roundtrip_all_column_kinds() {
        let spill = MemSpillIo::new(16 << 20);
        let file = spill.create_file().unwrap();

        let mut arena = Vec::new();
        let long_str = b"spill_roundtrip_long_outline_string_payload";
        let s_off = arena.len() as u32;
        arena.extend_from_slice(long_str);

        let mut mb = VariantMetadataBuilder::with_seed(7);
        let k_a = mb.intern(b"alpha");
        let (meta, remap) = mb.finish();
        let mut v_int = Vec::new();
        variant_enc::encode_i64(&mut v_int, 42);
        let mut v_obj = Vec::new();
        variant_enc::encode_object(&mut v_obj, &[(remap[k_a as usize], &v_int)]);
        let v_off = arena.len() as u32;
        arena.extend_from_slice(&v_obj);

        let mut c_int = ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![10, 20, 0]));
        let mut bm = ValidityBitmap::all_valid(3);
        bm.set_null(2);
        let mut ab = ValidityBitmap::all_null(3);
        ab.set_valid(2);
        c_int.set_validity_and_absent(Some(bm), Some(Box::new(ab)));

        let c_str = ColumnVector::new(
            LogicalType::Utf8,
            ColumnData::StringView {
                views: vec![
                    StringView::new_inline(b"hi"),
                    StringView::new_outline(long_str, 0, s_off),
                    StringView::EMPTY,
                ],
                buffers: BufferBackingList::One(BufferBacking::from_vec(arena.clone())),
            },
        );
        let c_const = ColumnVector::new(
            LogicalType::Bool,
            ColumnData::Constant {
                value: ScalarValue::Bool(true),
                len: 3,
            },
        );
        let dict_vals = Arc::new(ColumnVector::new(
            LogicalType::Int32,
            ColumnData::FlatI32(vec![100, 200]),
        ));
        let c_dict = ColumnVector::new(
            LogicalType::Dict {
                key_bits: 16,
                value_type: Box::new(LogicalType::Int32),
            },
            ColumnData::Dictionary {
                keys: DictKeys::U16(vec![0, 1, 0]),
                values: dict_vals,
            },
        );
        let c_var = ColumnVector::new(
            LogicalType::Variant,
            ColumnData::Variant(Box::new(VariantColumn::from_parts(
                meta,
                vec![
                    StringView::new_inline(&v_int),
                    StringView::try_from_slice(&v_obj, 0, v_off).unwrap(),
                    VariantColumn::null_view(),
                ],
                BufferBackingList::One(BufferBacking::from_vec(arena)),
            ))),
        );
        let c_u64 = ColumnVector::new(
            LogicalType::UInt64,
            ColumnData::FlatU64(vec![1, u64::MAX, 42]),
        );
        let c_struct = ColumnVector::new(
            LogicalType::Struct(Arc::from([
                (Box::from("x"), LogicalType::Int32),
                (Box::from("u"), LogicalType::UInt64),
            ])),
            ColumnData::Struct {
                fields: vec![
                    (
                        Box::from("x"),
                        ColumnVector::new(LogicalType::Int32, ColumnData::FlatI32(vec![1, 2, 3])),
                    ),
                    (
                        Box::from("u"),
                        ColumnVector::new(
                            LogicalType::UInt64,
                            ColumnData::FlatU64(vec![10, 20, u64::MAX]),
                        ),
                    ),
                ],
                len: 3,
            },
        );
        let c_list = ColumnVector::new(
            LogicalType::List(Box::new(LogicalType::Int64)),
            ColumnData::List {
                offsets: vec![0, 2, 2, 3],
                values: Box::new(ColumnVector::new(
                    LogicalType::Int64,
                    ColumnData::FlatI64(vec![7, 8, 9]),
                )),
            },
        );

        let batch = VectorBatch {
            columns: vec![
                c_int, c_str, c_const, c_dict, c_var, c_u64, c_struct, c_list,
            ],
            sel: Some(vec![0, 1, 2]),
            raw_len: 3,
            batch_seq: 99,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };

        let spilled_counter = AtomicU64::new(0);
        let mut writer = SpillBatchWriter::new(file);
        writer.write_batch(&batch).unwrap();
        writer.write_batch(&batch).unwrap();
        let written_file = writer.finish(Some(&spilled_counter)).unwrap();
        assert!(spilled_counter.load(Ordering::Relaxed) > 0);
        assert_eq!(spill.spill_bytes(), written_file.len());

        let mut reader = SpillBatchReader::new(written_file.as_ref());
        let mut count = 0;
        while let Some(got) = reader.next_batch().unwrap() {
            assert_eq!(got.batch_seq, 99);
            assert_eq!(got.len(), 3);
            assert!(got.columns[0].is_absent(2));
            assert_eq!(
                got.columns[1].slice_row_scalar(1),
                ScalarValue::Utf8(String::from("spill_roundtrip_long_outline_string_payload"))
            );
            assert_eq!(got.columns[2].slice_row_scalar(0), ScalarValue::Bool(true));
            assert_eq!(got.columns[3].slice_row_scalar(1), ScalarValue::Int32(200));
            assert_eq!(
                got.columns[4].slice_row_scalar(0),
                batch.columns[4].slice_row_scalar(0)
            );
            assert_eq!(
                got.columns[4].slice_row_scalar(1),
                batch.columns[4].slice_row_scalar(1)
            );
            assert_eq!(
                got.columns[5].slice_row_scalar(1),
                ScalarValue::UInt64(u64::MAX)
            );
            assert_eq!(
                got.columns[6].slice_row_scalar(2),
                ScalarValue::Struct(vec![
                    (Box::from("x"), ScalarValue::Int32(3)),
                    (Box::from("u"), ScalarValue::UInt64(u64::MAX)),
                ])
            );
            assert_eq!(
                got.columns[7].slice_row_scalar(0),
                ScalarValue::List(vec![ScalarValue::Int64(7), ScalarValue::Int64(8)])
            );
            assert_eq!(
                got.columns[7].slice_row_scalar(1),
                ScalarValue::List(vec![])
            );
            count += 1;
        }
        assert_eq!(count, 2);

        drop(reader);
        drop(written_file);
        assert_eq!(spill.spill_bytes(), 0);
    }

    #[test]
    fn buffered_spill_writer_batches_large_writes_into_256k_blocks() {
        use core::sync::atomic::AtomicUsize;

        struct CountingFile {
            inner: Box<dyn SpillFile>,
            writes: Arc<AtomicUsize>,
            reads: Arc<AtomicUsize>,
        }
        impl SpillFile for CountingFile {
            fn write_at(&self, offset: u64, data: &[u8]) -> Result<(), IoError> {
                self.writes.fetch_add(1, Ordering::Relaxed);
                self.inner.write_at(offset, data)
            }
            fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> Result<(), IoError> {
                self.reads.fetch_add(1, Ordering::Relaxed);
                self.inner.read_exact_at(offset, dst)
            }
            fn len(&self) -> u64 {
                self.inner.len()
            }
        }

        let spill = MemSpillIo::new(4 << 20);
        let writes = Arc::new(AtomicUsize::new(0));
        let reads = Arc::new(AtomicUsize::new(0));
        let cf = Box::new(CountingFile {
            inner: spill.create_file().unwrap(),
            writes: Arc::clone(&writes),
            reads: Arc::clone(&reads),
        });

        let n_recs = if cfg!(miri) { 256u32 } else { 10_000u32 };
        let mut w = BufferedSpillWriter::new(cf);
        for i in 0..n_recs {
            w.write_u32(i).unwrap();
            w.write_u64(u64::from(i) * 7).unwrap();
        }
        let file = w.finish(None).unwrap();
        // 10,000 * 12 = 120 KiB -> fits in ONE 256 KiB flush syscall!
        assert!(
            writes.load(Ordering::Relaxed) <= 2,
            "expected <= 2 writes, got {}",
            writes.load(Ordering::Relaxed)
        );

        let mut r = BufferedSpillReader::new(file.as_ref());
        for i in 0..n_recs {
            assert_eq!(r.read_u32().unwrap(), i);
            assert_eq!(r.read_u64().unwrap(), u64::from(i) * 7);
        }
        assert!(r.is_eof());
        assert!(
            reads.load(Ordering::Relaxed) <= 2,
            "expected <= 2 reads, got {}",
            reads.load(Ordering::Relaxed)
        );
    }

    #[test]
    fn spill_batch_roundtrips_outlier_mask_and_rows_and_rejects_corrupt_streams() {
        let spill = MemSpillIo::new(4 << 20);
        let file = spill.create_file().unwrap();

        let raw_outlier = b"{\"unparsed_long_outlier_payload\":true}";
        let mut mask = ValidityBitmap::all_null(3);
        mask.set_valid(1);
        let batch = VectorBatch {
            columns: vec![ColumnVector::new(
                LogicalType::Int64,
                ColumnData::FlatI64(vec![1, 0, 3]),
            )],
            sel: None,
            raw_len: 3,
            batch_seq: 7,
            batch_sub_seq: 0,
            outlier_mask: Some(mask),
            outlier_rows: Some(OutlierRows {
                entries: vec![(1, StringView::new_outline(raw_outlier, 0, 0))],
                buffers: BufferBackingList::One(BufferBacking::from_vec(raw_outlier.to_vec())),
            }),
        };

        let mut writer = SpillBatchWriter::new(file);
        writer.write_batch(&batch).unwrap();
        let written = writer.finish(None).unwrap();

        let mut reader = SpillBatchReader::new(written.as_ref());
        let got = reader.next_batch().unwrap().unwrap();
        assert!(reader.next_batch().unwrap().is_none());
        let got_mask = got.outlier_mask.as_ref().unwrap();
        assert!(!got_mask.is_valid(0));
        assert!(got_mask.is_valid(1));
        assert!(!got_mask.is_valid(2));
        let got_rows = got.outlier_rows.as_ref().unwrap();
        assert_eq!(got_rows.len(), 1);
        assert_eq!(got_rows.entries[0].0, 1);
        assert_eq!(
            got_rows.entries[0].1.as_bytes(&got_rows.buffers),
            raw_outlier
        );

        // Corrupt header with giant buffer/column counts must fail cleanly with InvalidInput (no OOM).
        let bad_file = spill.create_file().unwrap();
        let mut bad = Vec::new();
        bad.extend_from_slice(&4u32.to_le_bytes()); // raw_len = 4
        bad.extend_from_slice(&0u64.to_le_bytes()); // batch_seq
        bad.extend_from_slice(&0u32.to_le_bytes()); // batch_sub_seq
        bad.extend_from_slice(&1u32.to_le_bytes()); // num_cols = 1
        bad.extend_from_slice(&1u32.to_le_bytes()); // num_bufs = 1
        bad.push(0); // sel = None
        bad.extend_from_slice(&0x7FFF_FFFFu32.to_le_bytes()); // absurd buffer len
        bad_file.write_at(0, &bad).unwrap();
        let mut bad_reader = SpillBatchReader::new(bad_file.as_ref());
        assert_eq!(
            bad_reader.next_batch().unwrap_err(),
            EngineError::Io(IoError::InvalidInput)
        );

        // Corrupt UTF-8 payload in a Utf8 column must be rejected.
        let bad_utf8_file = spill.create_file().unwrap();
        let mut bw = BufferedSpillWriter::new(bad_utf8_file);
        bw.write_u32(1).unwrap(); // raw_len
        bw.write_u64(0).unwrap(); // seq
        bw.write_u32(0).unwrap(); // sub_seq
        bw.write_u32(1).unwrap(); // num_cols
        bw.write_u32(0).unwrap(); // num_bufs
        bw.write_u8(0).unwrap(); // sel = None
        bw.write_u8(8).unwrap(); // LogicalType::Utf8
        bw.write_u8(0).unwrap(); // validity = None
        bw.write_u8(0).unwrap(); // absent = None
        bw.write_u8(5).unwrap(); // ColumnData::StringView
        bw.write_u32(1).unwrap(); // 1 view
        let invalid_sv = StringView::new_inline(&[0xFF, 0xFE, 0xFD]);
        let (lo, hi) = invalid_sv.words_u64();
        bw.write_u64(lo).unwrap();
        bw.write_u64(hi).unwrap();
        bw.write_u8(0).unwrap(); // outlier_mask = None
        bw.write_u8(0).unwrap(); // outlier_rows = None
        let bad_utf8 = bw.finish(None).unwrap();
        let mut ur = SpillBatchReader::new(bad_utf8.as_ref());
        assert_eq!(
            ur.next_batch().unwrap_err(),
            EngineError::Io(IoError::InvalidInput)
        );

        // Excessive dictionary nesting depth (> MAX_DICT_DEPTH) must be rejected.
        let deep_file = spill.create_file().unwrap();
        let mut dw = BufferedSpillWriter::new(deep_file);
        dw.write_u32(1).unwrap(); // raw_len
        dw.write_u64(0).unwrap(); // seq
        dw.write_u32(0).unwrap(); // sub_seq
        dw.write_u32(1).unwrap(); // num_cols
        dw.write_u32(0).unwrap(); // num_bufs
        dw.write_u8(0).unwrap(); // sel = None
        for _ in 0..8 {
            dw.write_u8(10).unwrap(); // LogicalType::Dict
            dw.write_u8(32).unwrap(); // key_bits
        }
        dw.write_u8(3).unwrap(); // Int64
        let deep = dw.finish(None).unwrap();
        let mut dr = SpillBatchReader::new(deep.as_ref());
        assert_eq!(
            dr.next_batch().unwrap_err(),
            EngineError::Io(IoError::InvalidInput)
        );
    }

    #[test]
    fn spill_reader_rejects_eof_segment_bad_bool_and_type_mismatch_and_tracks_reservation() {
        use crate::engine::BudgetPool;

        let spill = MemSpillIo::new(4 << 20);
        let f = spill.create_file().unwrap();
        f.write_at(0, &[1, 2, 3, 4]).unwrap();
        let shared: Arc<dyn SpillFile> = Arc::from(f);

        // Out-of-bounds SpillSegment must fail with UnexpectedEof instead of silently clamping.
        let bad_seg = SpillSegment {
            file: Arc::clone(&shared),
            offset: 2,
            len: 10,
        };
        assert_eq!(
            BufferedSpillReader::from_segment(
                bad_seg.file.as_ref(),
                bad_seg.offset,
                bad_seg.len,
                64
            )
            .err(),
            Some(EngineError::Io(IoError::UnexpectedEof))
        );

        // Invalid FlatBool byte (> 1) must be rejected.
        let bad_bool_file = spill.create_file().unwrap();
        let mut bw = BufferedSpillWriter::new(bad_bool_file);
        bw.write_u32(1).unwrap();
        bw.write_u64(0).unwrap();
        bw.write_u32(1).unwrap();
        bw.write_u32(0).unwrap();
        bw.write_u8(0).unwrap();
        bw.write_u8(1).unwrap(); // LogicalType::Bool
        bw.write_u8(0).unwrap();
        bw.write_u8(0).unwrap();
        bw.write_u8(4).unwrap(); // FlatBool
        bw.write_u32(1).unwrap();
        bw.write_u8(2).unwrap(); // invalid bool byte
        bw.write_u8(0).unwrap();
        bw.write_u8(0).unwrap();
        let bad_bool = bw.finish(None).unwrap();
        assert_eq!(
            SpillBatchReader::new(bad_bool.as_ref())
                .next_batch()
                .unwrap_err(),
            EngineError::Io(IoError::InvalidInput)
        );

        // LogicalType vs ColumnData tag mismatch (Int64 declared, FlatI32 stored) must be rejected.
        let bad_ty_file = spill.create_file().unwrap();
        let mut tw = BufferedSpillWriter::new(bad_ty_file);
        tw.write_u32(1).unwrap();
        tw.write_u64(0).unwrap();
        tw.write_u32(1).unwrap();
        tw.write_u32(0).unwrap();
        tw.write_u8(0).unwrap();
        tw.write_u8(3).unwrap(); // LogicalType::Int64
        tw.write_u8(0).unwrap();
        tw.write_u8(0).unwrap();
        tw.write_u8(0).unwrap(); // FlatI32 tag (mismatch!)
        tw.write_u32(1).unwrap();
        tw.write_all(&42i32.to_le_bytes()).unwrap();
        tw.write_u8(0).unwrap();
        tw.write_u8(0).unwrap();
        let bad_ty = tw.finish(None).unwrap();
        assert_eq!(
            SpillBatchReader::new(bad_ty.as_ref())
                .next_batch()
                .unwrap_err(),
            EngineError::Io(IoError::InvalidInput)
        );

        // next_batch_reserved must charge untracked column-vector bytes to MemoryReservation.
        let ok_file = spill.create_file().unwrap();
        let mut sw = SpillBatchWriter::new(ok_file);
        let batch = VectorBatch {
            columns: vec![ColumnVector::new(
                LogicalType::Int64,
                ColumnData::FlatI64((0..128i64).collect()),
            )],
            sel: None,
            raw_len: 128,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };
        sw.write_batch(&batch).unwrap();
        let written = sw.finish(None).unwrap();
        let pool = BudgetPool::new(1 << 20, None);
        let mut res = pool.register_reservation(0);
        let mut rdr = SpillBatchReader::new(written.as_ref());
        let got = rdr.next_batch_reserved(&mut res).unwrap().unwrap();
        assert_eq!(got.len(), 128);
        assert!(res.used() >= 128 * 8);
        drop(res);
        assert_eq!(pool.used(), 0);

        // Corrupt huge ScalarValue::List / Struct headers must fail with InvalidInput (never OOM).
        let huge_list = [15u8, 0x00, 0x00, 0x00, 0x04]; // tag=List, n=67_108_864
        assert_eq!(
            decode_scalar_slice(&huge_list).unwrap_err(),
            EngineError::Io(IoError::InvalidInput)
        );
        let huge_struct = [14u8, 0x00, 0x00, 0x01, 0x00]; // tag=Struct, n=65_536
        assert_eq!(
            decode_scalar_slice(&huge_struct).unwrap_err(),
            EngineError::Io(IoError::InvalidInput)
        );
    }
}
