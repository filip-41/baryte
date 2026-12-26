//! Apache Arrow C Data Interface (`ArrowSchema` + `ArrowArray`) importer into `OwnedBatch`.

use std::ffi::{CStr, c_char, c_void};
use std::ptr;
use std::sync::Arc;

use stury::model::columnar::{
    BufferBacking, BufferBackingList, ColumnData, ColumnVector, DictKeys, LogicalType, OwnedBatch,
    ScalarValue, StringView, TimeUnit, TimezoneTable, VARIANT_EMPTY_METADATA, ValidityBitmap,
    VariantColumn, VariantMeta,
};

use super::{ArrowArray, ArrowFfiError, ArrowSchema};

const VARIANT_EXT_NAME_KEY: &str = "ARROW:extension:name";
const VARIANT_EXT_NAME_VAL: &str = "arrow.parquet.variant";

/// Maximum schema/array nesting depth (`+l`/`+L`/`+s`/dictionary) guarding against stack overflow.
pub const MAX_ARROW_DEPTH: usize = 128;

/// Cap on total Arrow C Data binary metadata bytes parsed from untrusted schemas.
const MAX_ARROW_METADATA_BYTES: usize = 16 * 1024 * 1024;

/// RAII guard guaranteeing `ArrowSchema::release_in_place` runs even on early error returns.
pub struct ArrowSchemaGuard<'a>(pub &'a mut ArrowSchema);
impl Drop for ArrowSchemaGuard<'_> {
    fn drop(&mut self) {
        self.0.release_in_place();
    }
}

/// RAII guard guaranteeing `ArrowArray::release_in_place` runs even on early error returns.
pub struct ArrowArrayGuard<'a>(pub &'a mut ArrowArray);
impl Drop for ArrowArrayGuard<'_> {
    fn drop(&mut self) {
        self.0.release_in_place();
    }
}

/// Heap-owned Arrow C Data `ArrowArray` whose `release` callback fires once the last
/// zero-copy [`BufferBacking::from_foreign`] reference drops.
struct OwnedArrowArray(ArrowArray);
// SAFETY: Exported Arrow arrays are immutable once transferred and `release` is thread-safe.
unsafe impl Send for OwnedArrowArray {}
// SAFETY: Shared read-only access to immutable Arrow buffers across threads is sound.
unsafe impl Sync for OwnedArrowArray {}
impl Drop for OwnedArrowArray {
    fn drop(&mut self) {
        self.0.release_in_place();
    }
}

/// Zero-copy foreign byte slice referencing a live buffer inside an [`OwnedArrowArray`].
struct ForeignArrowBuf {
    ptr: *const u8,
    len: usize,
    _owner: Arc<OwnedArrowArray>,
}
// SAFETY: `ptr..ptr+len` is an immutable byte slice kept alive by `_owner`.
unsafe impl Send for ForeignArrowBuf {}
// SAFETY: Immutable byte slice reads are thread-safe.
unsafe impl Sync for ForeignArrowBuf {}
impl AsRef<[u8]> for ForeignArrowBuf {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: Validated non-NULL, `<= isize::MAX`, and kept live by `_owner`.
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }
}

#[inline]
fn check_byte_len(len: usize, label: &str) -> Result<usize, ArrowFfiError> {
    if len > isize::MAX as usize {
        return Err(ArrowFfiError::InvalidArgument(format!(
            "`{label}` byte length {len} exceeds isize::MAX"
        )));
    }
    Ok(len)
}

/// Wraps a validated non-NULL `ptr[..len]` zero-copy via [`BufferBacking::from_foreign`] when
/// `owner` is present, or copies it into an owned `Vec<u8>` otherwise.
///
/// # Safety
/// `ptr` must be non-NULL and valid for `len <= isize::MAX` readable bytes.
unsafe fn wrap_arrow_buf(
    ptr: *const u8,
    len: usize,
    owner: Option<&Arc<OwnedArrowArray>>,
) -> Result<BufferBacking<'static>, ArrowFfiError> {
    if let Some(arr_owner) = owner {
        let foreign = Arc::new(ForeignArrowBuf {
            ptr,
            len,
            _owner: Arc::clone(arr_owner),
        });
        BufferBacking::from_foreign(foreign, None)
            .ok_or_else(|| ArrowFfiError::Runtime("foreign buffer budget denied".into()))
    } else {
        // SAFETY: Caller guarantees `ptr` is valid for `len <= isize::MAX` readable bytes.
        Ok(BufferBacking::from_vec(
            unsafe { std::slice::from_raw_parts(ptr, len) }.to_vec(),
        ))
    }
}

/// Slices `col` to `start..end` using checked `u32` selection indices.
fn slice_column_range(
    col: &mut ColumnVector<'static>,
    start: usize,
    end: usize,
    label: &str,
) -> Result<(), ArrowFfiError> {
    if start == 0 && end == col.len() {
        return Ok(());
    }
    if start > end || end > col.len() {
        return Err(ArrowFfiError::InvalidArgument(format!(
            "`{label}` slice {start}..{end} out of bounds (len={})",
            col.len()
        )));
    }
    let sel: Vec<u32> = (start..end)
        .map(|i| {
            u32::try_from(i).map_err(|_| {
                ArrowFfiError::InvalidArgument(format!("`{label}` index {i} exceeds u32::MAX"))
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    col.compact_by_sel(&sel);
    Ok(())
}

/// Parses an Arrow C Data Interface binary metadata buffer into `(key, value)` pairs.
///
/// # Safety
/// If `ptr` is non-NULL, it must point to a valid Arrow C Data Interface metadata block.
unsafe fn parse_arrow_metadata(ptr: *const c_char) -> Result<Vec<(String, String)>, ArrowFfiError> {
    if ptr.is_null() {
        return Ok(Vec::new());
    }
    let base = ptr.cast::<u8>();
    // SAFETY: Non-NULL `metadata` begins with a little-endian `i32` pair count per Arrow spec.
    let n_pairs = unsafe { read_i32_le(base) };
    if !(0..=16_384).contains(&n_pairs) {
        return Err(ArrowFfiError::InvalidArgument(format!(
            "invalid Arrow metadata pair count: {n_pairs}"
        )));
    }
    let mut off = 4usize;
    let mut read_len_prefixed = |what: &str| -> Result<&[u8], ArrowFfiError> {
        let len_end = off
            .checked_add(4)
            .filter(|&e| e <= MAX_ARROW_METADATA_BYTES && e <= isize::MAX as usize)
            .ok_or_else(|| {
                ArrowFfiError::InvalidArgument("Arrow metadata exceeds size limit".into())
            })?;
        // SAFETY: `off + 4 <= MAX_ARROW_METADATA_BYTES <= isize::MAX`.
        let n = usize::try_from(unsafe { read_i32_le(base.add(off)) }).map_err(|_| {
            ArrowFfiError::InvalidArgument(format!("negative Arrow metadata {what} length"))
        })?;
        let data_end = len_end
            .checked_add(n)
            .filter(|&e| e <= MAX_ARROW_METADATA_BYTES && e <= isize::MAX as usize)
            .ok_or_else(|| {
                ArrowFfiError::InvalidArgument("Arrow metadata exceeds size limit".into())
            })?;
        off = data_end;
        // SAFETY: `len_end + n <= MAX_ARROW_METADATA_BYTES <= isize::MAX`.
        Ok(unsafe { std::slice::from_raw_parts(base.add(len_end), n) })
    };
    let mut out = Vec::with_capacity(n_pairs as usize);
    for _ in 0..n_pairs {
        let k = std::str::from_utf8(read_len_prefixed("key")?)
            .map_err(|_| ArrowFfiError::InvalidArgument("non-UTF-8 Arrow metadata key".into()))?
            .to_owned();
        let v = String::from_utf8_lossy(read_len_prefixed("value")?).into_owned();
        out.push((k, v));
    }
    Ok(out)
}

#[inline]
unsafe fn read_i32_le(ptr: *const u8) -> i32 {
    // SAFETY: Caller guarantees `ptr` is valid for 4 readable bytes.
    let b = unsafe { std::slice::from_raw_parts(ptr, 4) };
    i32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

unsafe fn read_cstr<'a>(ptr: *const c_char, what: &str) -> Result<&'a str, ArrowFfiError> {
    if ptr.is_null() {
        return Err(ArrowFfiError::InvalidArgument(format!(
            "ArrowSchema `{what}` is NULL"
        )));
    }
    // SAFETY: Caller guarantees non-NULL `ptr` is a valid NUL-terminated C string.
    unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .map_err(|_| ArrowFfiError::InvalidArgument(format!("ArrowSchema `{what}` is not UTF-8")))
}

unsafe fn read_opt_cstr(ptr: *const c_char) -> Result<String, ArrowFfiError> {
    if ptr.is_null() {
        Ok(String::new())
    } else {
        // SAFETY: Non-NULL pointer validity is guaranteed by caller.
        unsafe { read_cstr(ptr, "name") }.map(str::to_owned)
    }
}

#[inline]
unsafe fn get_buffer(array: &ArrowArray, idx: usize) -> Result<*const c_void, ArrowFfiError> {
    if array.n_buffers < 0 || idx >= array.n_buffers as usize {
        return Err(ArrowFfiError::InvalidArgument(format!(
            "ArrowArray missing buffer {idx} (n_buffers={})",
            array.n_buffers
        )));
    }
    if array.buffers.is_null() {
        return Err(ArrowFfiError::InvalidArgument(
            "ArrowArray.buffers is NULL with n_buffers > 0".into(),
        ));
    }
    // SAFETY: `idx < array.n_buffers` and `array.buffers` is a valid array of pointers.
    Ok(unsafe { *array.buffers.add(idx) })
}

#[inline]
unsafe fn read_validity(
    array: &ArrowArray,
    len: usize,
    offset: usize,
) -> Result<Option<ValidityBitmap>, ArrowFfiError> {
    if array.null_count < -1 || (array.null_count >= 0 && (array.null_count as usize) > len) {
        return Err(ArrowFfiError::InvalidArgument(format!(
            "invalid ArrowArray.null_count {} for length {len}",
            array.null_count
        )));
    }
    if len == 0 || array.n_buffers == 0 {
        return Ok(None);
    }
    // SAFETY: `array.n_buffers > 0` checked above.
    let ptr = unsafe { get_buffer(array, 0)? };
    if ptr.is_null() {
        return if array.null_count > 0 {
            Err(ArrowFfiError::InvalidArgument(format!(
                "NULL validity buffer with null_count={} > 0",
                array.null_count
            )))
        } else {
            Ok(None)
        };
    }
    if array.null_count == 0 {
        return Ok(None);
    }
    let total_bits = offset
        .checked_add(len)
        .ok_or_else(|| ArrowFfiError::InvalidArgument("validity offset + len overflow".into()))?;
    let n_bytes = check_byte_len(total_bits.div_ceil(8), "validity")?;
    // SAFETY: Non-NULL validity bitmap holds at least `n_bytes <= isize::MAX` readable bytes.
    let bytes = unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), n_bytes) };
    let mut bm = ValidityBitmap::with_capacity(len);
    for i in 0..len {
        let bit_idx = offset + i;
        bm.push(((bytes[bit_idx >> 3] >> (bit_idx & 7)) & 1) != 0);
    }
    Ok((!bm.all_are_valid()).then_some(bm))
}

#[inline]
unsafe fn read_typed_slice<T: Copy>(
    ptr: *const c_void,
    offset: usize,
    len: usize,
    label: &str,
) -> Result<Vec<T>, ArrowFfiError> {
    if len == 0 {
        return Ok(Vec::new());
    }
    if ptr.is_null() {
        return Err(ArrowFfiError::InvalidArgument(format!(
            "NULL data buffer for `{label}` with len {len}"
        )));
    }
    let end = offset
        .checked_add(len)
        .ok_or_else(|| ArrowFfiError::InvalidArgument("offset + len overflow".into()))?;
    let elem_size = std::mem::size_of::<T>();
    let byte_len = check_byte_len(
        end.checked_mul(elem_size)
            .ok_or_else(|| ArrowFfiError::InvalidArgument("buffer byte length overflow".into()))?,
        label,
    )?;
    // SAFETY: Non-NULL buffer holds at least `byte_len <= isize::MAX` readable bytes.
    let raw = unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), byte_len) };
    let mut out = Vec::with_capacity(len);
    for i in offset..end {
        // SAFETY: `i * elem_size + elem_size <= byte_len`; `read_unaligned` tolerates unaligned FFI buffers.
        out.push(unsafe { raw.as_ptr().add(i * elem_size).cast::<T>().read_unaligned() });
    }
    Ok(out)
}

/// Reads `len + 1` signed 32-bit (`!large`) or 64-bit (`large`) Arrow offsets starting at `offset`.
unsafe fn read_offsets(
    array: &ArrowArray,
    offset: usize,
    len: usize,
    large: bool,
    label: &str,
) -> Result<Vec<usize>, ArrowFfiError> {
    // SAFETY: Offset-based Arrow arrays carry offsets in buffer 1.
    let off_ptr = unsafe { get_buffer(array, 1)? };
    let count = len
        .checked_add(1)
        .ok_or_else(|| ArrowFfiError::InvalidArgument(format!("{label} offsets len overflow")))?;
    if large {
        // SAFETY: `off_ptr` holds `offset + len + 1` `i64` offsets.
        let v: Vec<i64> = unsafe { read_typed_slice(off_ptr, offset, count, label)? };
        v.into_iter()
            .map(|x| {
                usize::try_from(x)
                    .map_err(|_| ArrowFfiError::InvalidArgument(format!("negative {label} offset")))
            })
            .collect()
    } else {
        // SAFETY: `off_ptr` holds `offset + len + 1` `i32` offsets.
        let v: Vec<i32> = unsafe { read_typed_slice(off_ptr, offset, count, label)? };
        v.into_iter()
            .map(|x| {
                usize::try_from(x)
                    .map_err(|_| ArrowFfiError::InvalidArgument(format!("negative {label} offset")))
            })
            .collect()
    }
}

unsafe fn read_dict_keys<T: Copy>(
    ptr: *const c_void,
    offset: usize,
    len: usize,
    validity: Option<&ValidityBitmap>,
    label: &str,
) -> Result<Vec<u32>, ArrowFfiError>
where
    u32: TryFrom<T>,
{
    // SAFETY: Caller guarantees `ptr` holds `offset + len` elements of `T`.
    let raw: Vec<T> = unsafe { read_typed_slice(ptr, offset, len, label)? };
    raw.into_iter()
        .enumerate()
        .map(|(r, x)| {
            if validity.is_some_and(|bm| !bm.is_valid(r)) {
                Ok(0)
            } else {
                u32::try_from(x).map_err(|_| {
                    ArrowFfiError::InvalidArgument(format!("invalid `{label}` dict index"))
                })
            }
        })
        .collect()
}

fn parse_decimal_format(fmt: &str) -> Result<(u8, i8), ArrowFfiError> {
    let rest = fmt
        .strip_prefix("d:")
        .ok_or_else(|| ArrowFfiError::InvalidArgument(format!("bad decimal format `{fmt}`")))?;
    let mut parts = rest.split(',');
    let prec: u8 = parts
        .next()
        .ok_or_else(|| ArrowFfiError::InvalidArgument("missing decimal precision".into()))?
        .parse()
        .map_err(|_| ArrowFfiError::InvalidArgument("invalid decimal precision".into()))?;
    let scale: i8 = parts
        .next()
        .ok_or_else(|| ArrowFfiError::InvalidArgument("missing decimal scale".into()))?
        .parse()
        .map_err(|_| ArrowFfiError::InvalidArgument("invalid decimal scale".into()))?;
    if let Some(bw) = parts.next()
        && bw != "128"
    {
        return Err(ArrowFfiError::Unsupported(format!(
            "unsupported decimal bit-width `{bw}` (only 128-bit supported)"
        )));
    }
    if prec == 0 || prec > 38 {
        return Err(ArrowFfiError::InvalidArgument(format!(
            "decimal precision {prec} out of range 1..=38"
        )));
    }
    Ok((prec, scale))
}

fn parse_timestamp_format(
    fmt: &str,
    tz_table: &mut TimezoneTable,
) -> Result<(TimeUnit, u16), ArrowFfiError> {
    let rest = fmt
        .strip_prefix("ts")
        .ok_or_else(|| ArrowFfiError::InvalidArgument(format!("bad timestamp format `{fmt}`")))?;
    let mut chars = rest.chars();
    let unit = match chars.next() {
        Some('s') => TimeUnit::Second,
        Some('m') => TimeUnit::Millisecond,
        Some('u') => TimeUnit::Microsecond,
        Some('n') => TimeUnit::Nanosecond,
        _ => {
            return Err(ArrowFfiError::InvalidArgument(format!(
                "invalid timestamp unit in `{fmt}`"
            )));
        }
    };
    if chars.next() != Some(':') {
        return Err(ArrowFfiError::InvalidArgument(format!(
            "missing ':' in timestamp format `{fmt}`"
        )));
    }
    let tz = chars.as_str();
    let tz_id = tz_table
        .try_intern((!tz.is_empty()).then_some(tz))
        .map_err(|e| ArrowFfiError::InvalidArgument(e.to_string()))?;
    Ok((unit, tz_id))
}

unsafe fn import_var_bytes(
    array: &ArrowArray,
    len: usize,
    offset: usize,
    validity: Option<ValidityBitmap>,
    large: bool,
    utf8: bool,
    owner: Option<&Arc<OwnedArrowArray>>,
) -> Result<ColumnVector<'static>, ArrowFfiError> {
    let lt = if utf8 {
        LogicalType::Utf8
    } else {
        LogicalType::Binary
    };
    if len == 0 {
        return Ok(ColumnVector::with_validity(
            lt,
            ColumnData::StringView {
                views: Vec::new(),
                buffers: BufferBackingList::Empty,
            },
            validity,
        ));
    }
    // SAFETY: Variable-length Arrow arrays have `[validity, offsets, data]`.
    let offsets = unsafe { read_offsets(array, offset, len, large, "var_bytes")? };
    // SAFETY: Buffer 2 holds the concatenated payload bytes.
    let data_ptr = unsafe { get_buffer(array, 2)? };

    let base_off = offsets[0];
    let total_end = *offsets.last().unwrap_or(&0);
    if total_end < base_off {
        return Err(ArrowFfiError::InvalidArgument(
            "non-monotonic Arrow offsets".into(),
        ));
    }
    let span_len = total_end - base_off;
    let backing_opt = if span_len == 0 {
        None
    } else {
        if data_ptr.is_null() {
            return Err(ArrowFfiError::InvalidArgument(
                "NULL data buffer for non-empty var-bytes array".into(),
            ));
        }
        check_byte_len(base_off, "var_bytes_base_off")?;
        check_byte_len(total_end, "var_bytes_total_end")?;
        check_byte_len(span_len, "var_bytes_span")?;
        // SAFETY: `base_off <= isize::MAX` and buffer covers `base_off..total_end`.
        let start_ptr = unsafe { data_ptr.cast::<u8>().add(base_off) };
        // SAFETY: `start_ptr` covers `span_len <= isize::MAX` readable bytes.
        Some(unsafe { wrap_arrow_buf(start_ptr, span_len, owner)? })
    };
    let payload: &[u8] = backing_opt.as_ref().map_or(&[], BufferBacking::as_slice);

    let mut views = Vec::with_capacity(len);
    let mut needs_buf = false;
    for row in 0..len {
        let (s, e) = (offsets[row], offsets[row + 1]);
        if e < s || s < base_off || e > total_end {
            return Err(ArrowFfiError::InvalidArgument(
                "out-of-bounds or non-monotonic Arrow offsets".into(),
            ));
        }
        if validity.as_ref().is_some_and(|bm| !bm.is_valid(row)) {
            views.push(StringView::EMPTY);
            continue;
        }
        let slice = &payload[s - base_off..e - base_off];
        if utf8 && std::str::from_utf8(slice).is_err() {
            return Err(ArrowFfiError::InvalidArgument(
                "invalid UTF-8 in Arrow Utf8 array".into(),
            ));
        }
        if let Some(inline) = StringView::try_new_inline(slice) {
            views.push(inline);
        } else {
            let rel_u32 = u32::try_from(s - base_off).map_err(|_| {
                ArrowFfiError::InvalidArgument("string view offset exceeds u32::MAX".into())
            })?;
            let sv = StringView::try_new_outline(slice, 0, rel_u32).ok_or_else(|| {
                ArrowFfiError::InvalidArgument("string view exceeds i32::MAX".into())
            })?;
            needs_buf = true;
            views.push(sv);
        }
    }

    let mut buffers = BufferBackingList::Empty;
    if needs_buf && let Some(backing) = backing_opt {
        let _ = buffers.push(backing);
    }
    Ok(ColumnVector::with_validity(
        lt,
        ColumnData::StringView { views, buffers },
        validity,
    ))
}

unsafe fn import_view_bytes(
    array: &ArrowArray,
    len: usize,
    offset: usize,
    validity: Option<ValidityBitmap>,
    utf8: bool,
    owner: Option<&Arc<OwnedArrowArray>>,
) -> Result<ColumnVector<'static>, ArrowFfiError> {
    let lt = if utf8 {
        LogicalType::Utf8
    } else {
        LogicalType::Binary
    };
    if array.n_buffers < 3 {
        return Err(ArrowFfiError::InvalidArgument(format!(
            "Arrow view array requires >= 3 buffers, got {}",
            array.n_buffers
        )));
    }
    let n_data_bufs = (array.n_buffers - 3) as usize;
    // SAFETY: Buffer `2 + n_data_bufs` holds the `i64[n_data_bufs]` variadic buffer sizes.
    let sizes_ptr = unsafe { get_buffer(array, 2 + n_data_bufs)? };
    let mut buffers = BufferBackingList::Empty;
    if n_data_bufs > 0 {
        // SAFETY: `sizes_ptr` holds `n_data_bufs` `i64` lengths.
        let sizes: Vec<i64> =
            unsafe { read_typed_slice(sizes_ptr, 0, n_data_bufs, "variadic_sizes")? };
        for (bi, &sz) in sizes.iter().enumerate() {
            let sz_u = usize::try_from(sz).map_err(|_| {
                ArrowFfiError::InvalidArgument(format!("negative variadic buffer size {sz}"))
            })?;
            // SAFETY: Buffer `2 + bi` is the `bi`-th variadic data buffer.
            let bptr = unsafe { get_buffer(array, 2 + bi)? };
            let backing = if sz_u == 0 {
                BufferBacking::from_vec(Vec::new())
            } else {
                if bptr.is_null() {
                    return Err(ArrowFfiError::InvalidArgument(format!(
                        "NULL variadic buffer {bi} with size {sz_u}"
                    )));
                }
                check_byte_len(sz_u, "variadic_buffer")?;
                // SAFETY: Non-NULL variadic buffer holds `sz_u <= isize::MAX` readable bytes.
                unsafe { wrap_arrow_buf(bptr.cast::<u8>(), sz_u, owner)? }
            };
            let _ = buffers.push(backing);
        }
    }
    if len == 0 {
        return Ok(ColumnVector::with_validity(
            lt,
            ColumnData::StringView {
                views: Vec::new(),
                buffers,
            },
            validity,
        ));
    }

    // SAFETY: Buffer 1 holds the contiguous 16-byte view structs.
    let views_ptr = unsafe { get_buffer(array, 1)? };
    // SAFETY: Reading `len` 16-byte raw view blocks starting at `offset`.
    let raw_views: Vec<[u8; 16]> = unsafe { read_typed_slice(views_ptr, offset, len, "views")? };
    let buf_slice = buffers.as_slice();
    let mut views = Vec::with_capacity(len);
    for (row, raw) in raw_views.into_iter().enumerate() {
        if validity.as_ref().is_some_and(|bm| !bm.is_valid(row)) {
            views.push(StringView::EMPTY);
            continue;
        }
        let lo = u64::from_le_bytes(raw[0..8].try_into().unwrap());
        let hi = u64::from_le_bytes(raw[8..16].try_into().unwrap());
        let sv = StringView::from_words_u64(lo, hi).ok_or_else(|| {
            ArrowFfiError::InvalidArgument("invalid Arrow StringView entry".into())
        })?;
        if let (Some(bidx), Some(boff)) = (sv.buf_idx(), sv.offset()) {
            let buf = buf_slice.get(bidx as usize).ok_or_else(|| {
                ArrowFfiError::InvalidArgument(format!(
                    "StringView buf_idx {bidx} out of range (n={n_data_bufs})"
                ))
            })?;
            let boff_u = boff as usize;
            let end = boff_u.checked_add(sv.len()).ok_or_else(|| {
                ArrowFfiError::InvalidArgument("StringView offset overflow".into())
            })?;
            if end > buf.len() {
                return Err(ArrowFfiError::InvalidArgument(
                    "StringView slice out of bounds".into(),
                ));
            }
            if raw[4..8] != buf.as_slice()[boff_u..boff_u + 4] {
                return Err(ArrowFfiError::InvalidArgument(
                    "Arrow StringView outline prefix does not match variadic buffer bytes".into(),
                ));
            }
        }
        if utf8 && std::str::from_utf8(sv.as_bytes(buf_slice)).is_err() {
            return Err(ArrowFfiError::InvalidArgument(
                "invalid UTF-8 in Arrow Utf8View array".into(),
            ));
        }
        views.push(sv);
    }
    Ok(ColumnVector::with_validity(
        lt,
        ColumnData::StringView { views, buffers },
        validity,
    ))
}

/// Shared mutable context threaded through recursive Arrow C Data column imports.
struct ImportCtx<'a> {
    tz_table: &'a mut TimezoneTable,
    owner: Option<&'a Arc<OwnedArrowArray>>,
    depth: usize,
}

impl ImportCtx<'_> {
    fn child(&mut self) -> ImportCtx<'_> {
        ImportCtx {
            tz_table: self.tz_table,
            owner: self.owner,
            depth: self.depth + 1,
        }
    }
}

/// Shared child importer + range slicer for both nested `"+s"` Struct columns and top-level batches.
unsafe fn import_struct_children(
    schema: &ArrowSchema,
    array: &ArrowArray,
    len: usize,
    offset: usize,
    ctx: &mut ImportCtx<'_>,
) -> Result<Vec<(Box<str>, ColumnVector<'static>)>, ArrowFfiError> {
    if schema.n_children < 0 || array.n_children != schema.n_children {
        return Err(ArrowFfiError::InvalidArgument(format!(
            "Struct schema children ({}) != array children ({})",
            schema.n_children, array.n_children
        )));
    }
    let n_ch = schema.n_children as usize;
    if n_ch > 0 && (schema.children.is_null() || array.children.is_null()) {
        return Err(ArrowFfiError::InvalidArgument(
            "NULL Struct children pointer with n_children > 0".into(),
        ));
    }
    let slice_end = offset
        .checked_add(len)
        .ok_or_else(|| ArrowFfiError::InvalidArgument("Struct offset + len overflow".into()))?;
    let mut fields = Vec::with_capacity(n_ch);
    for i in 0..n_ch {
        // SAFETY: `i < n_ch` and both child pointer tables are validated non-NULL.
        let (cs, ca) = unsafe { (*schema.children.add(i), *array.children.add(i)) };
        if cs.is_null() || ca.is_null() {
            return Err(ArrowFfiError::InvalidArgument(format!(
                "NULL Struct child {i}"
            )));
        }
        // SAFETY: `cs` is a valid ArrowSchema with optional UTF-8 `name`.
        let fname = unsafe { read_opt_cstr((*cs).name)? };
        // SAFETY: `cs` and `ca` are valid child schema/array pairs.
        let mut fcol = unsafe { import_column_inner(&*cs, &*ca, &mut ctx.child())? };
        slice_column_range(&mut fcol, offset, slice_end, &fname)?;
        fields.push((fname.into_boxed_str(), fcol));
    }
    Ok(fields)
}

#[inline(never)]
unsafe fn import_dict_column(
    schema: &ArrowSchema,
    array: &ArrowArray,
    fmt: &str,
    len: usize,
    offset: usize,
    validity: Option<ValidityBitmap>,
    ctx: &mut ImportCtx<'_>,
) -> Result<ColumnVector<'static>, ArrowFfiError> {
    if array.dictionary.is_null() {
        return Err(ArrowFfiError::InvalidArgument(
            "dictionary schema present but array.dictionary is NULL".into(),
        ));
    }
    // SAFETY: Both dictionary pointers are validated non-NULL.
    let dict_vals =
        unsafe { import_column_inner(&*schema.dictionary, &*array.dictionary, &mut ctx.child())? };
    // SAFETY: Dictionary index array has `[validity, indices]`.
    let idx_ptr = unsafe { get_buffer(array, 1)? };
    let val_ref = validity.as_ref();
    let u32_keys: Vec<u32> = match fmt {
        // SAFETY: Index buffer element type matches `fmt` per Arrow C Data Interface spec.
        "c" => unsafe { read_dict_keys::<i8>(idx_ptr, offset, len, val_ref, "dict_i8")? },
        // SAFETY: Same as above.
        "C" => unsafe { read_dict_keys::<u8>(idx_ptr, offset, len, val_ref, "dict_u8")? },
        // SAFETY: Same as above.
        "s" => unsafe { read_dict_keys::<i16>(idx_ptr, offset, len, val_ref, "dict_i16")? },
        // SAFETY: Same as above.
        "S" => unsafe { read_dict_keys::<u16>(idx_ptr, offset, len, val_ref, "dict_u16")? },
        // SAFETY: Same as above.
        "i" => unsafe { read_dict_keys::<i32>(idx_ptr, offset, len, val_ref, "dict_i32")? },
        // SAFETY: Same as above.
        "I" => unsafe { read_dict_keys::<u32>(idx_ptr, offset, len, val_ref, "dict_u32")? },
        // SAFETY: Same as above.
        "l" => unsafe { read_dict_keys::<i64>(idx_ptr, offset, len, val_ref, "dict_i64")? },
        // SAFETY: Same as above.
        "L" => unsafe { read_dict_keys::<u64>(idx_ptr, offset, len, val_ref, "dict_u64")? },
        other => {
            return Err(ArrowFfiError::Unsupported(format!(
                "unsupported dictionary index format `{other}`"
            )));
        }
    };
    for (r, &k) in u32_keys.iter().enumerate() {
        if validity.as_ref().is_none_or(|bm| bm.is_valid(r)) && (k as usize) >= dict_vals.len() {
            return Err(ArrowFfiError::InvalidArgument(format!(
                "dictionary key {k} out of bounds for len {}",
                dict_vals.len()
            )));
        }
    }
    let dkeys = DictKeys::from_u32_vec(u32_keys, dict_vals.len());
    let lt = LogicalType::Dict {
        key_bits: dkeys.key_bits(),
        value_type: Box::new(dict_vals.logical_type.clone()),
    };
    Ok(ColumnVector::with_validity(
        lt,
        ColumnData::Dictionary {
            keys: dkeys,
            values: Arc::new(dict_vals),
        },
        validity,
    ))
}

#[inline(never)]
unsafe fn import_list_column(
    schema: &ArrowSchema,
    array: &ArrowArray,
    large: bool,
    len: usize,
    offset: usize,
    validity: Option<ValidityBitmap>,
    ctx: &mut ImportCtx<'_>,
) -> Result<ColumnVector<'static>, ArrowFfiError> {
    if schema.n_children != 1
        || array.n_children != 1
        || schema.children.is_null()
        || array.children.is_null()
    {
        return Err(ArrowFfiError::InvalidArgument(
            "Arrow List requires exactly 1 child".into(),
        ));
    }
    // SAFETY: Validated `n_children == 1` and non-NULL child arrays.
    let (child_schema, child_array) = unsafe { (*schema.children, *array.children) };
    if child_schema.is_null() || child_array.is_null() {
        return Err(ArrowFfiError::InvalidArgument("NULL List child".into()));
    }
    // SAFETY: Validated non-NULL child pointers.
    let mut child_col =
        unsafe { import_column_inner(&*child_schema, &*child_array, &mut ctx.child())? };
    let u32_offs = if len == 0 {
        // Zero-length Arrow lists may have `buffers[1] == NULL` or 0-byte buffer.
        slice_column_range(&mut child_col, 0, 0, "list_child")?;
        vec![0u32]
    } else {
        // SAFETY: Non-empty List carries offsets in buffer 1.
        let raw_offs = unsafe { read_offsets(array, offset, len, large, "list")? };
        let (base, end) = (raw_offs[0], *raw_offs.last().unwrap_or(&0));
        if end < base {
            return Err(ArrowFfiError::InvalidArgument(
                "non-monotonic List offsets".into(),
            ));
        }
        let mut rel_offs = Vec::with_capacity(raw_offs.len());
        for (i, &o) in raw_offs.iter().enumerate() {
            if i > 0 && o < raw_offs[i - 1] {
                return Err(ArrowFfiError::InvalidArgument(
                    "non-monotonic List offsets".into(),
                ));
            }
            rel_offs.push(u32::try_from(o - base).map_err(|_| {
                ArrowFfiError::InvalidArgument("List offset exceeds u32::MAX".into())
            })?);
        }
        slice_column_range(&mut child_col, base, end, "list_child")?;
        rel_offs
    };
    let elem_ty = child_col.logical_type.clone();
    Ok(ColumnVector::with_validity(
        LogicalType::List(Box::new(elem_ty)),
        ColumnData::List {
            offsets: u32_offs,
            values: Box::new(child_col),
        },
        validity,
    ))
}

#[inline(never)]
unsafe fn import_struct_column(
    schema: &ArrowSchema,
    array: &ArrowArray,
    len: usize,
    offset: usize,
    validity: Option<ValidityBitmap>,
    ctx: &mut ImportCtx<'_>,
) -> Result<ColumnVector<'static>, ArrowFfiError> {
    // SAFETY: `schema.metadata` conforms to Arrow C Data metadata layout if non-NULL.
    let meta = unsafe { parse_arrow_metadata(schema.metadata)? };
    let is_variant = meta
        .iter()
        .any(|(k, v)| k == VARIANT_EXT_NAME_KEY && v == VARIANT_EXT_NAME_VAL);
    // SAFETY: Forwarding Struct schema/array validity invariants.
    let fields = unsafe { import_struct_children(schema, array, len, offset, ctx)? };
    if is_variant {
        let meta_col = fields
            .iter()
            .find(|(n, _)| n.as_ref() == "metadata")
            .map(|(_, c)| c);
        let val_col = fields
            .iter()
            .find(|(n, _)| n.as_ref() == "value")
            .map(|(_, c)| c);
        let (Some(meta_col), Some(val_col)) = (meta_col, val_col) else {
            return Err(ArrowFfiError::InvalidArgument(
                "arrow.parquet.variant struct must contain `metadata` and `value` fields".into(),
            ));
        };
        if let (
            ColumnData::StringView {
                views: m_views,
                buffers: m_bufs,
            },
            ColumnData::StringView {
                views: v_views,
                buffers: v_bufs,
            },
        ) = (&meta_col.data, &val_col.data)
        {
            let mut vmeta = VariantMeta::empty();
            let m_slice = m_bufs.as_slice();
            for (row, sv) in m_views.iter().enumerate() {
                let mb = if validity.as_ref().is_some_and(|bm| !bm.is_valid(row)) {
                    &VARIANT_EMPTY_METADATA[..]
                } else {
                    sv.as_bytes(m_slice)
                };
                vmeta.push_row_meta(row, mb);
            }
            let vc = VariantColumn::from_meta_parts(vmeta, v_views.clone(), v_bufs.clone());
            return Ok(ColumnVector::with_validity(
                LogicalType::Variant,
                ColumnData::Variant(Box::new(vc)),
                validity,
            ));
        }
        return Err(ArrowFfiError::InvalidArgument(
            "arrow.parquet.variant `metadata` and `value` fields must be binary".into(),
        ));
    }
    let lt_fields: Arc<[(Box<str>, LogicalType)]> = fields
        .iter()
        .map(|(n, c)| (n.clone(), c.logical_type.clone()))
        .collect();
    Ok(ColumnVector::with_validity(
        LogicalType::Struct(lt_fields),
        ColumnData::Struct { fields, len },
        validity,
    ))
}

#[inline(never)]
unsafe fn import_leaf_column(
    array: &ArrowArray,
    fmt: &str,
    len: usize,
    offset: usize,
    validity: Option<ValidityBitmap>,
    ctx: &mut ImportCtx<'_>,
) -> Result<ColumnVector<'static>, ArrowFfiError> {
    macro_rules! import_prim {
        ($src:ty, $lt:expr, $var:ident, $label:literal) => {{
            // SAFETY: Primitive array has `[validity, values]` matching `$src`.
            let p = unsafe { get_buffer(array, 1)? };
            // SAFETY: Reading `$src` values starting at `offset`.
            let v: Vec<$src> = unsafe { read_typed_slice(p, offset, len, $label)? };
            Ok(ColumnVector::with_validity(
                $lt,
                ColumnData::$var(v),
                validity,
            ))
        }};
        ($src:ty => $dst:ty, $lt:expr, $var:ident, $label:literal) => {{
            // SAFETY: Primitive array has `[validity, values]` matching `$src`.
            let p = unsafe { get_buffer(array, 1)? };
            // SAFETY: Reading `$src` values starting at `offset`.
            let v: Vec<$src> = unsafe { read_typed_slice(p, offset, len, $label)? };
            Ok(ColumnVector::with_validity(
                $lt,
                ColumnData::$var(v.into_iter().map(<$dst>::from).collect()),
                validity,
            ))
        }};
    }

    match fmt {
        "n" => Ok(ColumnVector::new(
            LogicalType::Null,
            ColumnData::Constant {
                value: ScalarValue::Null,
                len,
            },
        )),
        "b" => {
            // SAFETY: Boolean array has `[validity, bit_packed_values]`.
            let data_ptr = unsafe { get_buffer(array, 1)? };
            let mut flags = Vec::with_capacity(len);
            if len > 0 {
                if data_ptr.is_null() {
                    return Err(ArrowFfiError::InvalidArgument(
                        "NULL data buffer for non-empty Bool array".into(),
                    ));
                }
                let total_bits = offset.checked_add(len).ok_or_else(|| {
                    ArrowFfiError::InvalidArgument("bool offset + len overflow".into())
                })?;
                let n_bytes = check_byte_len(total_bits.div_ceil(8), "bool_bitmap")?;
                // SAFETY: Non-NULL boolean bitmap holds `n_bytes <= isize::MAX` readable bytes.
                let bytes = unsafe { std::slice::from_raw_parts(data_ptr.cast::<u8>(), n_bytes) };
                for i in 0..len {
                    let bit_idx = offset + i;
                    flags.push((bytes[bit_idx >> 3] >> (bit_idx & 7)) & 1);
                }
            }
            Ok(ColumnVector::with_validity(
                LogicalType::Bool,
                ColumnData::FlatBool(flags),
                validity,
            ))
        }
        "c" => import_prim!(i8 => i32, LogicalType::Int32, FlatI32, "i8"),
        "s" => import_prim!(i16 => i32, LogicalType::Int32, FlatI32, "i16"),
        "i" => import_prim!(i32, LogicalType::Int32, FlatI32, "i32"),
        "l" => import_prim!(i64, LogicalType::Int64, FlatI64, "i64"),
        "C" => import_prim!(u8 => u64, LogicalType::UInt64, FlatU64, "u8"),
        "S" => import_prim!(u16 => u64, LogicalType::UInt64, FlatU64, "u16"),
        "I" => import_prim!(u32 => u64, LogicalType::UInt64, FlatU64, "u32"),
        "L" => import_prim!(u64, LogicalType::UInt64, FlatU64, "u64"),
        "f" => import_prim!(f32 => f64, LogicalType::Float64, FlatF64, "f32"),
        "g" => import_prim!(f64, LogicalType::Float64, FlatF64, "f64"),
        "tdD" => import_prim!(i32, LogicalType::Date32, FlatI32, "date32"),
        // SAFETY: Variable-length / view arrays validated inside helpers.
        "u" => unsafe { import_var_bytes(array, len, offset, validity, false, true, ctx.owner) },
        // SAFETY: Same as above.
        "U" => unsafe { import_var_bytes(array, len, offset, validity, true, true, ctx.owner) },
        // SAFETY: Same as above.
        "z" => unsafe { import_var_bytes(array, len, offset, validity, false, false, ctx.owner) },
        // SAFETY: Same as above.
        "Z" => unsafe { import_var_bytes(array, len, offset, validity, true, false, ctx.owner) },
        // SAFETY: Same as above.
        "vu" => unsafe { import_view_bytes(array, len, offset, validity, true, ctx.owner) },
        // SAFETY: Same as above.
        "vz" => unsafe { import_view_bytes(array, len, offset, validity, false, ctx.owner) },
        other if other.starts_with("d:") => {
            let (precision, scale) = parse_decimal_format(other)?;
            import_prim!(
                i128,
                LogicalType::Decimal { precision, scale },
                FlatI128,
                "decimal128"
            )
        }
        other if other.starts_with("ts") => {
            let (unit, tz_id) = parse_timestamp_format(other, ctx.tz_table)?;
            import_prim!(
                i64,
                LogicalType::Timestamp64 { unit, tz_id },
                FlatI64,
                "timestamp"
            )
        }
        other => Err(ArrowFfiError::Unsupported(format!(
            "unsupported Arrow C Data format string `{other}`"
        ))),
    }
}

unsafe fn import_column_inner(
    schema: &ArrowSchema,
    array: &ArrowArray,
    ctx: &mut ImportCtx<'_>,
) -> Result<ColumnVector<'static>, ArrowFfiError> {
    if ctx.depth >= MAX_ARROW_DEPTH {
        return Err(ArrowFfiError::InvalidArgument(format!(
            "Arrow schema nesting depth exceeds limit ({MAX_ARROW_DEPTH})"
        )));
    }
    let len = usize::try_from(array.length)
        .map_err(|_| ArrowFfiError::InvalidArgument("negative ArrowArray.length".into()))?;
    let offset = usize::try_from(array.offset)
        .map_err(|_| ArrowFfiError::InvalidArgument("negative ArrowArray.offset".into()))?;
    // SAFETY: Caller guarantees `schema.format` is a valid NUL-terminated C string.
    let fmt = unsafe { read_cstr(schema.format, "format")? };
    // SAFETY: Caller guarantees `array`'s validity buffer conforms to Arrow spec.
    let validity = unsafe { read_validity(array, len, offset)? };

    if !schema.dictionary.is_null() {
        // SAFETY: Forwarding validated schema/array invariants.
        return unsafe { import_dict_column(schema, array, fmt, len, offset, validity, ctx) };
    }
    match fmt {
        // SAFETY: Forwarding validated schema/array invariants.
        "+l" | "+L" => unsafe {
            import_list_column(schema, array, fmt == "+L", len, offset, validity, ctx)
        },
        // SAFETY: Forwarding validated schema/array invariants.
        "+s" => unsafe { import_struct_column(schema, array, len, offset, validity, ctx) },
        // SAFETY: Forwarding validated schema/array invariants.
        _ => unsafe { import_leaf_column(array, fmt, len, offset, validity, ctx) },
    }
}

/// Imports a single column (`ArrowSchema` + `ArrowArray`) into a [`ColumnVector<'static>`],
/// interning any named timestamp timezones into `tz_table`.
///
/// # Safety
/// `schema` and `array` must be valid matching Arrow C Data Interface structures.
pub unsafe fn import_column_with_tz(
    schema: &ArrowSchema,
    array: &ArrowArray,
    tz_table: &mut TimezoneTable,
) -> Result<ColumnVector<'static>, ArrowFfiError> {
    let mut ctx = ImportCtx {
        tz_table,
        owner: None,
        depth: 0,
    };
    // SAFETY: Forwarding caller's Arrow C Data invariants.
    unsafe { import_column_inner(schema, array, &mut ctx) }
}

/// Imports a single column (`ArrowSchema` + `ArrowArray`) into a [`ColumnVector<'static>`].
///
/// # Safety
/// `schema` and `array` must be valid matching Arrow C Data Interface structures.
pub unsafe fn import_column(
    schema: &ArrowSchema,
    array: &ArrowArray,
) -> Result<ColumnVector<'static>, ArrowFfiError> {
    // SAFETY: Forwarding caller's Arrow C Data invariants.
    unsafe { import_column_with_tz(schema, array, &mut TimezoneTable::new()) }
}

unsafe fn import_batch_inner(
    schema: &ArrowSchema,
    array: &ArrowArray,
    tz_table: &mut TimezoneTable,
    owner: Option<&Arc<OwnedArrowArray>>,
) -> Result<(Vec<String>, OwnedBatch), ArrowFfiError> {
    // SAFETY: Caller guarantees `schema.format` is a valid NUL-terminated C string.
    let fmt = unsafe { read_cstr(schema.format, "format")? };
    if fmt != "+s" {
        return Err(ArrowFfiError::InvalidArgument(format!(
            "top-level Arrow batch must be Struct (`+s`), got `{fmt}`"
        )));
    }
    let len = usize::try_from(array.length)
        .map_err(|_| ArrowFfiError::InvalidArgument("negative ArrowArray.length".into()))?;
    let offset = usize::try_from(array.offset)
        .map_err(|_| ArrowFfiError::InvalidArgument("negative ArrowArray.offset".into()))?;
    let mut ctx = ImportCtx {
        tz_table,
        owner,
        depth: 0,
    };
    // SAFETY: Forwarding caller's Arrow C Data invariants.
    let fields = unsafe { import_struct_children(schema, array, len, offset, &mut ctx)? };
    let mut names = Vec::with_capacity(fields.len());
    let mut cols = Vec::with_capacity(fields.len());
    for (i, (name, col)) in fields.into_iter().enumerate() {
        names.push(if name.is_empty() {
            format!("col_{i}")
        } else {
            name.into_string()
        });
        cols.push(col);
    }
    Ok((names, OwnedBatch::dense(cols, len, 0)))
}

/// Imports a top-level `"+s"` Struct `ArrowSchema` + `ArrowArray` into `(column_names, OwnedBatch)`
/// without releasing the caller's structures, interning named timezones into `tz_table`.
///
/// # Safety
/// `schema` and `array` must be valid Arrow C Data Interface structures.
pub unsafe fn import_batch_with_tz(
    schema: &ArrowSchema,
    array: &ArrowArray,
    tz_table: &mut TimezoneTable,
) -> Result<(Vec<String>, OwnedBatch), ArrowFfiError> {
    // SAFETY: Forwarding caller's Arrow C Data invariants.
    unsafe { import_batch_inner(schema, array, tz_table, None) }
}

/// Imports a top-level `"+s"` Struct `ArrowSchema` + `ArrowArray` without releasing them.
///
/// # Safety
/// `schema` and `array` must be valid Arrow C Data Interface structures.
pub unsafe fn import_batch(
    schema: &ArrowSchema,
    array: &ArrowArray,
) -> Result<(Vec<String>, OwnedBatch), ArrowFfiError> {
    // SAFETY: Forwarding caller's Arrow C Data invariants.
    unsafe { import_batch_with_tz(schema, array, &mut TimezoneTable::new()) }
}

/// Consuming zero-copy variant of [`import_batch_with_tz`]: transfers `*array` into an
/// `Arc<ArrowArray>` release guard shared by zero-copy [`BufferBacking::from_foreign`] string,
/// binary, and view buffers, and always marks `*schema` and `*array` released (`release == NULL`).
///
/// # Safety
/// `schema` and `array` must be valid non-NULL mutable pointers to Arrow C Data structures.
pub unsafe fn import_batch_consuming_with_tz(
    schema: *mut ArrowSchema,
    array: *mut ArrowArray,
    tz_table: &mut TimezoneTable,
) -> Result<(Vec<String>, OwnedBatch), ArrowFfiError> {
    if schema.is_null() || array.is_null() {
        return Err(ArrowFfiError::InvalidArgument(
            "NULL ArrowSchema or ArrowArray passed to import_batch_consuming".into(),
        ));
    }
    // SAFETY: Caller guarantees non-NULL `schema` is a valid mutable `ArrowSchema`.
    let _sg = ArrowSchemaGuard(unsafe { &mut *schema });
    // SAFETY: Caller transfers ownership of `*array`; replacing with `empty()` marks it released.
    let owned_arr = Arc::new(OwnedArrowArray(unsafe {
        ptr::replace(array, ArrowArray::empty())
    }));
    // SAFETY: `_sg.0` and `&owned_arr.0` are valid Arrow C Data structures.
    unsafe { import_batch_inner(_sg.0, &owned_arr.0, tz_table, Some(&owned_arr)) }
}

/// Consuming zero-copy variant of [`import_batch`].
///
/// # Safety
/// `schema` and `array` must be valid non-NULL mutable pointers to Arrow C Data structures.
pub unsafe fn import_batch_consuming(
    schema: *mut ArrowSchema,
    array: *mut ArrowArray,
) -> Result<(Vec<String>, OwnedBatch), ArrowFfiError> {
    // SAFETY: Forwarding caller's Arrow C Data invariants.
    unsafe { import_batch_consuming_with_tz(schema, array, &mut TimezoneTable::new()) }
}
