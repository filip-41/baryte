//! Zero-copy export of `stury::model::columnar::OwnedBatch` (`VectorBatch<'static>`) to
//! Apache Arrow C Data Interface (`ArrowSchema` + `ArrowArray`).

use std::ffi::{CString, c_void};
use std::ptr;
use std::sync::Arc;

use stury::model::columnar::{
    BufferBackingList, ColumnData, ColumnVector, DictKeys, LogicalType, OwnedBatch, ScalarValue,
    StringView, TimeUnit, TimezoneTable, ValidityBitmap, VariantMeta,
};

use super::{ARROW_FLAG_NULLABLE, ArrowArray, ArrowFfiError, ArrowSchema};
use crate::error::to_cstring_lossy;
use crate::ffi_guard;

const VARIANT_EXT_NAME_KEY: &str = "ARROW:extension:name";
const VARIANT_EXT_NAME_VAL: &str = "arrow.parquet.variant";
const VARIANT_EXT_META_KEY: &str = "ARROW:extension:metadata";
const VARIANT_EXT_META_VAL: &str = "";

/// Aligned non-null dummy buffer for zero-length Arrow variadic sizes buffers.
static EMPTY_I64_SLICE: [i64; 1] = [0];

macro_rules! drop_arrow_children {
    ($children:expr, $dict:expr) => {
        for &ch in &$children {
            if !ch.is_null() {
                // SAFETY: Each child pointer was created with `Box::into_raw` and is uniquely owned.
                unsafe {
                    (*ch).release_in_place();
                    drop(Box::from_raw(ch));
                }
            }
        }
        if !$dict.is_null() {
            // SAFETY: Dictionary pointer was created with `Box::into_raw` and is uniquely owned.
            unsafe {
                (*$dict).release_in_place();
                drop(Box::from_raw($dict));
            }
        }
    };
}

/// Heap-owned backing storage kept alive by `ArrowSchema.private_data` until `release`.
struct ExportedSchemaState {
    _format: CString,
    _name: CString,
    _metadata: Option<Vec<u8>>,
    children: Vec<*mut ArrowSchema>,
    dictionary: *mut ArrowSchema,
}

// SAFETY: All owned buffers inside `ExportedSchemaState` are immutable after export and
// exclusively owned until `release_schema` drops them.
unsafe impl Send for ExportedSchemaState {}
// SAFETY: Shared reads of immutable schema metadata across threads are safe.
unsafe impl Sync for ExportedSchemaState {}

impl Drop for ExportedSchemaState {
    fn drop(&mut self) {
        drop_arrow_children!(self.children, self.dictionary);
    }
}

/// Official Arrow C Data Interface `ArrowSchema.release` callback.
///
/// # Safety
/// Must be called by an Arrow consumer with a valid pointer to a schema produced by this module.
unsafe extern "C" fn release_schema(schema: *mut ArrowSchema) {
    ffi_guard!(ret: (), {
        if schema.is_null() {
            return;
        }
        // SAFETY: Caller guarantees non-NULL `schema` points to a live `ArrowSchema`.
        let s = unsafe { &mut *schema };
        if s.release.is_none() {
            return;
        }
        let priv_ptr = s.private_data.cast::<ExportedSchemaState>();
        *s = ArrowSchema::empty();
        if !priv_ptr.is_null() {
            // SAFETY: `priv_ptr` was allocated via `Box::into_raw` in `build_schema_node`.
            unsafe { drop(Box::from_raw(priv_ptr)) };
        }
    })
}

/// Encodes `(key, value)` metadata pairs in the Arrow C Data Interface binary format:
/// `[n_pairs: i32 LE] ([k_len: i32 LE][k_bytes][v_len: i32 LE][v_bytes])*`.
fn encode_arrow_metadata(pairs: &[(&str, &str)]) -> Vec<u8> {
    let total: usize = 4 + pairs
        .iter()
        .map(|(k, v)| 8 + k.len() + v.len())
        .sum::<usize>();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&(pairs.len() as i32).to_le_bytes());
    for &(k, v) in pairs {
        out.extend_from_slice(&(k.len() as i32).to_le_bytes());
        out.extend_from_slice(k.as_bytes());
        out.extend_from_slice(&(v.len() as i32).to_le_bytes());
        out.extend_from_slice(v.as_bytes());
    }
    out
}

fn build_schema_node(
    name: &str,
    format: &str,
    metadata: Option<Vec<u8>>,
    flags: i64,
    children: Vec<ArrowSchema>,
    dictionary: Option<ArrowSchema>,
) -> ArrowSchema {
    let child_ptrs: Vec<*mut ArrowSchema> = children
        .into_iter()
        .map(|c| Box::into_raw(Box::new(c)))
        .collect();
    let dict_ptr = dictionary.map_or(ptr::null_mut(), |d| Box::into_raw(Box::new(d)));
    let mut state = Box::new(ExportedSchemaState {
        _format: to_cstring_lossy(format),
        _name: to_cstring_lossy(name),
        _metadata: metadata,
        children: child_ptrs,
        dictionary: dict_ptr,
    });
    let format_ptr = state._format.as_ptr();
    let name_ptr = state._name.as_ptr();
    let meta_ptr = state
        ._metadata
        .as_ref()
        .map_or(ptr::null(), |m| m.as_ptr().cast());
    let n_children = state.children.len() as i64;
    let children_ptr = if state.children.is_empty() {
        ptr::null_mut()
    } else {
        state.children.as_mut_ptr()
    };
    ArrowSchema {
        format: format_ptr,
        name: name_ptr,
        metadata: meta_ptr,
        flags,
        n_children,
        children: children_ptr,
        dictionary: dict_ptr,
        release: Some(release_schema),
        private_data: Box::into_raw(state).cast::<c_void>(),
    }
}

/// Guard releasing partially-built `ArrowSchema`s on early `?` error returns.
struct SchemaVec(Vec<ArrowSchema>);
impl SchemaVec {
    fn into_vec(mut self) -> Vec<ArrowSchema> {
        std::mem::take(&mut self.0)
    }
}
impl Drop for SchemaVec {
    fn drop(&mut self) {
        for s in &mut self.0 {
            s.release_in_place();
        }
    }
}

/// Guard releasing partially-built `ArrowArray`s on early `?` error returns.
struct ArrayVec(Vec<ArrowArray>);
impl ArrayVec {
    fn into_vec(mut self) -> Vec<ArrowArray> {
        std::mem::take(&mut self.0)
    }
}
impl Drop for ArrayVec {
    fn drop(&mut self) {
        for a in &mut self.0 {
            a.release_in_place();
        }
    }
}

/// Exports a single named [`LogicalType`] column to an [`ArrowSchema`], resolving named timezones
/// through `tz_table`.
pub fn export_field_schema_with_tz(
    name: &str,
    ty: &LogicalType,
    nullable: bool,
    tz_table: &TimezoneTable,
) -> Result<ArrowSchema, ArrowFfiError> {
    let flags = if nullable { ARROW_FLAG_NULLABLE } else { 0 };
    let leaf = |fmt: &str| Ok(build_schema_node(name, fmt, None, flags, Vec::new(), None));
    match ty {
        LogicalType::Null => leaf("n"),
        LogicalType::Bool => leaf("b"),
        LogicalType::Int32 => leaf("i"),
        LogicalType::Int64 => leaf("l"),
        LogicalType::UInt64 => leaf("L"),
        LogicalType::Float64 => leaf("g"),
        LogicalType::Date32 => leaf("tdD"),
        LogicalType::Utf8 => leaf("vu"),
        LogicalType::Binary => leaf("vz"),
        LogicalType::Timestamp64 { unit, tz_id } => {
            let u = match unit {
                TimeUnit::Second => 's',
                TimeUnit::Millisecond => 'm',
                TimeUnit::Microsecond => 'u',
                TimeUnit::Nanosecond => 'n',
            };
            let tz = match *tz_id {
                TimezoneTable::NAIVE => "",
                TimezoneTable::UTC => "UTC",
                id => tz_table.resolve(id).ok_or_else(|| {
                    ArrowFfiError::InvalidArgument(format!(
                        "unknown timezone id {id} in TimezoneTable"
                    ))
                })?,
            };
            leaf(&format!("ts{u}:{tz}"))
        }
        LogicalType::Decimal { precision, scale } => {
            if *precision == 0 || *precision > 38 {
                return Err(ArrowFfiError::InvalidArgument(format!(
                    "decimal precision {precision} out of range 1..=38"
                )));
            }
            leaf(&format!("d:{precision},{scale}"))
        }
        LogicalType::Dict {
            key_bits,
            value_type,
        } => {
            // Arrow C Data Interface requires signed dictionary index formats ("c"/"s"/"i"/"l").
            let idx_fmt = if *key_bits <= 15 { "s" } else { "i" };
            let dict_schema = export_field_schema_with_tz("", value_type, true, tz_table)?;
            Ok(build_schema_node(
                name,
                idx_fmt,
                None,
                flags,
                Vec::new(),
                Some(dict_schema),
            ))
        }
        LogicalType::List(elem_ty) => {
            let item = export_field_schema_with_tz("item", elem_ty, true, tz_table)?;
            Ok(build_schema_node(name, "+l", None, flags, vec![item], None))
        }
        LogicalType::Struct(fields) => {
            let mut children = SchemaVec(Vec::with_capacity(fields.len()));
            for (fname, fty) in fields.iter() {
                children
                    .0
                    .push(export_field_schema_with_tz(fname, fty, true, tz_table)?);
            }
            Ok(build_schema_node(
                name,
                "+s",
                None,
                flags,
                children.into_vec(),
                None,
            ))
        }
        LogicalType::Variant => {
            let meta = encode_arrow_metadata(&[
                (VARIANT_EXT_NAME_KEY, VARIANT_EXT_NAME_VAL),
                (VARIANT_EXT_META_KEY, VARIANT_EXT_META_VAL),
            ]);
            let meta_field = build_schema_node("metadata", "vz", None, 0, Vec::new(), None);
            let val_field = build_schema_node("value", "vz", None, 0, Vec::new(), None);
            Ok(build_schema_node(
                name,
                "+s",
                Some(meta),
                flags,
                vec![meta_field, val_field],
                None,
            ))
        }
        other => Err(ArrowFfiError::Unsupported(format!(
            "unsupported LogicalType for Arrow schema export: {other:?}"
        ))),
    }
}

/// Exports a single named [`LogicalType`] column using the default [`TimezoneTable`].
pub fn export_field_schema(
    name: &str,
    ty: &LogicalType,
    nullable: bool,
) -> Result<ArrowSchema, ArrowFfiError> {
    export_field_schema_with_tz(name, ty, nullable, &TimezoneTable::new())
}

/// Exports a top-level table schema (`names`, `types`) as an Arrow `"+s"` Struct [`ArrowSchema`],
/// resolving named timezones through `tz_table`.
pub fn export_batch_schema_with_tz(
    names: &[String],
    types: &[LogicalType],
    tz_table: &TimezoneTable,
) -> Result<ArrowSchema, ArrowFfiError> {
    if names.len() != types.len() {
        return Err(ArrowFfiError::InvalidArgument(format!(
            "column names len ({}) != types len ({})",
            names.len(),
            types.len()
        )));
    }
    let mut children = SchemaVec(Vec::with_capacity(names.len()));
    for (n, ty) in names.iter().zip(types.iter()) {
        children
            .0
            .push(export_field_schema_with_tz(n, ty, true, tz_table)?);
    }
    Ok(build_schema_node(
        "",
        "+s",
        None,
        0,
        children.into_vec(),
        None,
    ))
}

/// Exports a top-level table schema (`names`, `types`) as an Arrow `"+s"` Struct [`ArrowSchema`].
pub fn export_batch_schema(
    names: &[String],
    types: &[LogicalType],
) -> Result<ArrowSchema, ArrowFfiError> {
    export_batch_schema_with_tz(names, types, &TimezoneTable::new())
}

#[allow(dead_code)]
enum AuxBuf {
    U8(Vec<u8>),
    I32(Vec<i32>),
    I64(Vec<i64>),
    I128(Vec<i128>),
}

/// Owned payload backing an exported `ArrowArray` (`Send + Sync`, dropped from any thread on release).
#[allow(dead_code)]
enum ArrayOwner {
    Column(Arc<ColumnVector<'static>>),
    ColumnWithAux {
        _col: Arc<ColumnVector<'static>>,
        _aux: AuxBuf,
    },
    SharedVariantMeta {
        _views: Vec<StringView>,
        _shared_buf: Option<Arc<[u8]>>,
        _variadic_sizes: Vec<i64>,
    },
    ViewChild {
        _col: Arc<ColumnVector<'static>>,
        _variadic_sizes: Vec<i64>,
    },
    BatchRoot,
    NullOnly,
}

struct ExportedArrayState {
    _owner: ArrayOwner,
    buffer_ptrs: Vec<*const c_void>,
    children: Vec<*mut ArrowArray>,
    dictionary: *mut ArrowArray,
}

// SAFETY: `ArrayOwner` holds only `Arc` and owned `Vec`s (`Send + Sync`); pointer tables are
// immutable until exclusive `release_array`.
unsafe impl Send for ExportedArrayState {}
// SAFETY: Shared reads of immutable exported Arrow buffers across threads are safe.
unsafe impl Sync for ExportedArrayState {}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ExportedArrayState>();
    assert_send_sync::<ExportedSchemaState>();
};

impl Drop for ExportedArrayState {
    fn drop(&mut self) {
        drop_arrow_children!(self.children, self.dictionary);
    }
}

/// Official Arrow C Data Interface `ArrowArray.release` callback.
///
/// # Safety
/// Must be called by an Arrow consumer with a valid pointer to an array produced by this module.
unsafe extern "C" fn release_array(array: *mut ArrowArray) {
    ffi_guard!(ret: (), {
        if array.is_null() {
            return;
        }
        // SAFETY: Caller guarantees non-NULL `array` points to a live `ArrowArray`.
        let a = unsafe { &mut *array };
        if a.release.is_none() {
            return;
        }
        let priv_ptr = a.private_data.cast::<ExportedArrayState>();
        *a = ArrowArray::empty();
        if !priv_ptr.is_null() {
            // SAFETY: `priv_ptr` was allocated via `Box::into_raw` in `build_array_node`.
            unsafe { drop(Box::from_raw(priv_ptr)) };
        }
    })
}

fn build_array_node(
    length: usize,
    null_count: usize,
    owner: ArrayOwner,
    buffer_ptrs: Vec<*const c_void>,
    children: Vec<ArrowArray>,
    dictionary: Option<ArrowArray>,
) -> ArrowArray {
    let child_ptrs: Vec<*mut ArrowArray> = children
        .into_iter()
        .map(|c| Box::into_raw(Box::new(c)))
        .collect();
    let dict_ptr = dictionary.map_or(ptr::null_mut(), |d| Box::into_raw(Box::new(d)));
    let mut state = Box::new(ExportedArrayState {
        _owner: owner,
        buffer_ptrs,
        children: child_ptrs,
        dictionary: dict_ptr,
    });
    let n_buffers = state.buffer_ptrs.len() as i64;
    let buffers_ptr = if state.buffer_ptrs.is_empty() {
        ptr::null_mut()
    } else {
        state.buffer_ptrs.as_mut_ptr()
    };
    let n_children = state.children.len() as i64;
    let children_ptr = if state.children.is_empty() {
        ptr::null_mut()
    } else {
        state.children.as_mut_ptr()
    };
    ArrowArray {
        length: length as i64,
        null_count: null_count as i64,
        offset: 0,
        n_buffers,
        n_children,
        buffers: buffers_ptr,
        children: children_ptr,
        dictionary: dict_ptr,
        release: Some(release_array),
        private_data: Box::into_raw(state).cast::<c_void>(),
    }
}

#[inline]
fn validity_ptr_and_nulls(col: &ColumnVector<'static>) -> (*const c_void, usize) {
    match col.validity() {
        None => (ptr::null(), 0),
        Some(bm) => (bm.words().as_ptr().cast::<c_void>(), bm.count_nulls()),
    }
}

fn pack_bool_bitmap(flags: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; flags.len().div_ceil(8)];
    for (i, &b) in flags.iter().enumerate() {
        if b != 0 {
            out[i >> 3] |= 1u8 << (i & 7);
        }
    }
    out
}

fn build_view_buffers(
    validity_ptr: *const c_void,
    views: &[StringView],
    buffers: &BufferBackingList<'static>,
) -> (Vec<*const c_void>, Vec<i64>) {
    let data_bufs = buffers.as_slice();
    let variadic_sizes: Vec<i64> = data_bufs.iter().map(|b| b.len() as i64).collect();
    let mut ptrs = Vec::with_capacity(3 + data_bufs.len());
    ptrs.push(validity_ptr);
    ptrs.push(views.as_ptr().cast::<c_void>());
    ptrs.extend(
        data_bufs
            .iter()
            .map(|b| b.as_slice().as_ptr().cast::<c_void>()),
    );
    ptrs.push(if variadic_sizes.is_empty() {
        EMPTY_I64_SLICE.as_ptr().cast::<c_void>()
    } else {
        variadic_sizes.as_ptr().cast::<c_void>()
    });
    (ptrs, variadic_sizes)
}

fn materialize_constant(
    ty: &LogicalType,
    value: &ScalarValue,
    len: usize,
) -> Result<ColumnVector<'static>, ArrowFfiError> {
    if let LogicalType::Dict {
        key_bits,
        value_type,
    } = ty
    {
        let is_null = value.is_null_or_absent();
        let dict_val = materialize_constant(value_type, value, usize::from(!is_null))?;
        let keys = if *key_bits <= 16 {
            DictKeys::U16(vec![0u16; len])
        } else {
            DictKeys::U32(vec![0u32; len])
        };
        let val = (is_null && len > 0).then(|| ValidityBitmap::all_null(len));
        return Ok(ColumnVector::with_validity(
            ty.clone(),
            ColumnData::Dictionary {
                keys,
                values: Arc::new(dict_val),
            },
            val,
        ));
    }
    ColumnVector::try_from_scalars(ty.clone(), &vec![value.clone(); len])
        .ok_or_else(|| ArrowFfiError::Runtime("out of memory materializing constant column".into()))
}

fn export_dict_keys(
    col: Arc<ColumnVector<'static>>,
    keys: &DictKeys,
    fixed_stream_schema: bool,
) -> Result<(&'static str, *const c_void, ArrayOwner), ArrowFfiError> {
    let LogicalType::Dict { key_bits, .. } = col.logical_type else {
        return Err(ArrowFfiError::InvalidArgument(format!(
            "ColumnData::Dictionary has non-Dict logical_type {:?}",
            col.logical_type
        )));
    };
    if !matches!(
        (keys, key_bits <= 16),
        (DictKeys::U16(_), true) | (DictKeys::U32(_), false)
    ) {
        return Err(ArrowFfiError::InvalidArgument(format!(
            "dictionary key_bits ({key_bits}) mismatches DictKeys variant"
        )));
    }
    match keys {
        DictKeys::U16(v) => {
            let fits_i16 = v.iter().all(|&k| k <= i16::MAX as u16);
            if (!fixed_stream_schema || key_bits <= 15) && fits_i16 {
                Ok(("s", v.as_ptr().cast(), ArrayOwner::Column(col)))
            } else if fixed_stream_schema && key_bits <= 15 {
                Err(ArrowFfiError::InvalidArgument(
                    "u16 dict key exceeds i16::MAX".into(),
                ))
            } else {
                let w: Vec<i32> = v.iter().map(|&k| i32::from(k)).collect();
                Ok((
                    "i",
                    w.as_ptr().cast(),
                    ArrayOwner::ColumnWithAux {
                        _col: col,
                        _aux: AuxBuf::I32(w),
                    },
                ))
            }
        }
        DictKeys::U32(v) => {
            if v.iter().all(|&k| k <= i32::MAX as u32) {
                Ok(("i", v.as_ptr().cast(), ArrayOwner::Column(col)))
            } else if fixed_stream_schema {
                Err(ArrowFfiError::InvalidArgument(
                    "u32 dict key exceeds i32::MAX in stream".into(),
                ))
            } else {
                let w: Vec<i64> = v.iter().map(|&k| i64::from(k)).collect();
                Ok((
                    "l",
                    w.as_ptr().cast(),
                    ArrayOwner::ColumnWithAux {
                        _col: col,
                        _aux: AuxBuf::I64(w),
                    },
                ))
            }
        }
    }
}

/// Core unified column exporter: emits `(Some(schema), array)` when `name.is_some()` (picking the
/// narrowest zero-copy signed dictionary index width), or `(None, array)` when `name.is_none()`
/// (matching the fixed schema from [`export_field_schema_with_tz`]).
fn export_col(
    name: Option<&str>,
    col: Arc<ColumnVector<'static>>,
    nullable: bool,
    tz_table: &TimezoneTable,
) -> Result<(Option<ArrowSchema>, ArrowArray), ArrowFfiError> {
    let len = col.len();
    let (val_ptr, null_count) = validity_ptr_and_nulls(&col);
    let flags = if nullable { ARROW_FLAG_NULLABLE } else { 0 };
    let fixed_schema = name.is_none();

    macro_rules! flat {
        ($slice:expr) => {{
            let data_ptr = $slice.as_ptr().cast::<c_void>();
            build_array_node(
                len,
                null_count,
                ArrayOwner::Column(Arc::clone(&col)),
                vec![val_ptr, data_ptr],
                Vec::new(),
                None,
            )
        }};
        (dec_or_flat $slice:expr) => {{
            if matches!(col.logical_type, LogicalType::Decimal { .. }) {
                let w: Vec<i128> = $slice.iter().map(|&x| i128::from(x)).collect();
                let ptr = w.as_ptr().cast::<c_void>();
                build_array_node(
                    len,
                    null_count,
                    ArrayOwner::ColumnWithAux {
                        _col: Arc::clone(&col),
                        _aux: AuxBuf::I128(w),
                    },
                    vec![val_ptr, ptr],
                    Vec::new(),
                    None,
                )
            } else {
                flat!($slice)
            }
        }};
    }

    match &col.data {
        ColumnData::Constant { value, len: clen } => {
            if col.logical_type == LogicalType::Null {
                let sch = name
                    .map(|n| export_field_schema_with_tz(n, &LogicalType::Null, nullable, tz_table))
                    .transpose()?;
                return Ok((
                    sch,
                    build_array_node(
                        *clen,
                        *clen,
                        ArrayOwner::NullOnly,
                        Vec::new(),
                        Vec::new(),
                        None,
                    ),
                ));
            }
            let mat = materialize_constant(&col.logical_type, value, *clen)?;
            return export_col(name, Arc::new(mat), nullable, tz_table);
        }
        ColumnData::Dictionary { keys, values } => {
            // Validate & prepare keys BEFORE exporting dictionary values so errors never leak
            // already-allocated `ArrowSchema`/`ArrowArray` children.
            let (idx_fmt, keys_ptr, owner) =
                export_dict_keys(Arc::clone(&col), keys, fixed_schema)?;
            let (dict_sch, dict_arr) =
                export_col(name.map(|_| ""), Arc::clone(values), true, tz_table)?;
            let sch =
                name.map(|n| build_schema_node(n, idx_fmt, None, flags, Vec::new(), dict_sch));
            let arr = build_array_node(
                len,
                null_count,
                owner,
                vec![val_ptr, keys_ptr],
                Vec::new(),
                Some(dict_arr),
            );
            return Ok((sch, arr));
        }
        ColumnData::List { offsets, values } => {
            if offsets.last().is_some_and(|&last| last > i32::MAX as u32) {
                return Err(ArrowFfiError::InvalidArgument(
                    "List offset exceeds Arrow i32::MAX limit".into(),
                ));
            }
            let offsets_ptr = offsets.as_ptr().cast::<c_void>();
            let (ch_sch, ch_arr) = export_col(
                name.map(|_| "item"),
                Arc::new((**values).clone()),
                true,
                tz_table,
            )?;
            let sch = name.map(|n| {
                build_schema_node(n, "+l", None, flags, ch_sch.into_iter().collect(), None)
            });
            let arr = build_array_node(
                len,
                null_count,
                ArrayOwner::Column(col),
                vec![val_ptr, offsets_ptr],
                vec![ch_arr],
                None,
            );
            return Ok((sch, arr));
        }
        ColumnData::Struct { fields, .. } => {
            let mut ch_schemas = SchemaVec(Vec::with_capacity(if name.is_some() {
                fields.len()
            } else {
                0
            }));
            let mut ch_arrays = ArrayVec(Vec::with_capacity(fields.len()));
            for (fname, fcol) in fields {
                let (cs, ca) = export_col(
                    name.map(|_| fname.as_ref()),
                    Arc::new(fcol.clone()),
                    true,
                    tz_table,
                )?;
                if let Some(s) = cs {
                    ch_schemas.0.push(s);
                }
                ch_arrays.0.push(ca);
            }
            let sch =
                name.map(|n| build_schema_node(n, "+s", None, flags, ch_schemas.into_vec(), None));
            let arr = build_array_node(
                len,
                null_count,
                ArrayOwner::Column(col),
                vec![val_ptr],
                ch_arrays.into_vec(),
                None,
            );
            return Ok((sch, arr));
        }
        _ => {}
    }

    let sch = name
        .map(|n| export_field_schema_with_tz(n, &col.logical_type, nullable, tz_table))
        .transpose()?;
    let arr = match &col.data {
        ColumnData::FlatI32(v) => flat!(dec_or_flat v),
        ColumnData::FlatI64(v) => flat!(dec_or_flat v),
        ColumnData::FlatU64(v) => flat!(v),
        ColumnData::FlatI128(v) => flat!(v),
        ColumnData::FlatF64(v) => flat!(v),
        ColumnData::FlatBool(v) => {
            let packed = pack_bool_bitmap(v);
            let ptr = packed.as_ptr().cast::<c_void>();
            build_array_node(
                len,
                null_count,
                ArrayOwner::ColumnWithAux {
                    _col: col,
                    _aux: AuxBuf::U8(packed),
                },
                vec![val_ptr, ptr],
                Vec::new(),
                None,
            )
        }
        ColumnData::StringView { views, buffers } => {
            let (ptrs, sizes) = build_view_buffers(val_ptr, views, buffers);
            build_array_node(
                len,
                null_count,
                ArrayOwner::ViewChild {
                    _col: col,
                    _variadic_sizes: sizes,
                },
                ptrs,
                Vec::new(),
                None,
            )
        }
        ColumnData::Variant(vc) => {
            let meta_arr = match &vc.metadata {
                VariantMeta::Shared(arc) => {
                    let (sv, shared_buf, variadic_sizes) =
                        if let Some(inline) = StringView::try_new_inline(arc) {
                            (inline, None, Vec::new())
                        } else {
                            let sv = StringView::try_new_outline(arc, 0, 0).ok_or_else(|| {
                                ArrowFfiError::InvalidArgument(
                                    "Variant metadata exceeds StringView limit".into(),
                                )
                            })?;
                            (sv, Some(Arc::clone(arc)), vec![arc.len() as i64])
                        };
                    let views = vec![sv; len];
                    let mut ptrs = vec![ptr::null(), views.as_ptr().cast::<c_void>()];
                    if let Some(ref b) = shared_buf {
                        ptrs.push(b.as_ptr().cast::<c_void>());
                        ptrs.push(variadic_sizes.as_ptr().cast::<c_void>());
                    } else {
                        ptrs.push(EMPTY_I64_SLICE.as_ptr().cast::<c_void>());
                    }
                    build_array_node(
                        len,
                        0,
                        ArrayOwner::SharedVariantMeta {
                            _views: views,
                            _shared_buf: shared_buf,
                            _variadic_sizes: variadic_sizes,
                        },
                        ptrs,
                        Vec::new(),
                        None,
                    )
                }
                VariantMeta::PerRow { views, buffers } => {
                    let (ptrs, sizes) = build_view_buffers(ptr::null(), views, buffers);
                    build_array_node(
                        len,
                        0,
                        ArrayOwner::ViewChild {
                            _col: Arc::clone(&col),
                            _variadic_sizes: sizes,
                        },
                        ptrs,
                        Vec::new(),
                        None,
                    )
                }
            };
            let (val_ptrs, val_sizes) = build_view_buffers(ptr::null(), &vc.values, &vc.buffers);
            let val_arr = build_array_node(
                len,
                0,
                ArrayOwner::ViewChild {
                    _col: Arc::clone(&col),
                    _variadic_sizes: val_sizes,
                },
                val_ptrs,
                Vec::new(),
                None,
            );
            build_array_node(
                len,
                null_count,
                ArrayOwner::Column(col),
                vec![val_ptr],
                vec![meta_arr, val_arr],
                None,
            )
        }
        _ => {
            return Err(ArrowFfiError::Unsupported(format!(
                "unsupported ColumnData variant for Arrow export: {:?}",
                col.logical_type
            )));
        }
    };
    Ok((sch, arr))
}

/// Exports a single `Arc<ColumnVector<'static>>` into an [`ArrowArray`] matching the fixed schema
/// produced by [`export_field_schema_with_tz`].
pub fn export_column_array(col: Arc<ColumnVector<'static>>) -> Result<ArrowArray, ArrowFfiError> {
    export_col(None, col, true, &TimezoneTable::new()).map(|(_, arr)| arr)
}

fn prepare_batch(mut batch: OwnedBatch) -> Result<OwnedBatch, ArrowFfiError> {
    batch
        .ensure_no_outliers()
        .map_err(|e| ArrowFfiError::InvalidArgument(e.to_string()))?;
    if batch.sel.is_some() {
        batch.compact();
    }
    Ok(batch)
}

/// Exports an [`OwnedBatch`] as a top-level `"+s"` Struct [`ArrowArray`].
pub fn export_batch_array(batch: OwnedBatch) -> Result<ArrowArray, ArrowFfiError> {
    let batch = prepare_batch(batch)?;
    let len = batch.len();
    let mut children = ArrayVec(Vec::with_capacity(batch.columns.len()));
    for col in batch.columns {
        children.0.push(export_column_array(Arc::new(col))?);
    }
    Ok(build_array_node(
        len,
        0,
        ArrayOwner::BatchRoot,
        vec![ptr::null()],
        children.into_vec(),
        None,
    ))
}

/// Exports an [`OwnedBatch`] together with its column `names` and [`TimezoneTable`] into a
/// matched `(ArrowSchema, ArrowArray)` pair.
pub fn export_batch_with_tz(
    names: &[String],
    batch: OwnedBatch,
    tz_table: &TimezoneTable,
) -> Result<(ArrowSchema, ArrowArray), ArrowFfiError> {
    if names.len() != batch.columns.len() {
        return Err(ArrowFfiError::InvalidArgument(format!(
            "column names len ({}) != columns len ({})",
            names.len(),
            batch.columns.len()
        )));
    }
    let batch = prepare_batch(batch)?;
    let len = batch.len();
    let mut ch_schemas = SchemaVec(Vec::with_capacity(batch.columns.len()));
    let mut ch_arrays = ArrayVec(Vec::with_capacity(batch.columns.len()));
    for (name, col) in names.iter().zip(batch.columns) {
        let (cs, ca) = export_col(Some(name.as_str()), Arc::new(col), true, tz_table)?;
        ch_schemas.0.push(cs.expect("named export produces schema"));
        ch_arrays.0.push(ca);
    }
    let schema = build_schema_node("", "+s", None, 0, ch_schemas.into_vec(), None);
    let array = build_array_node(
        len,
        0,
        ArrayOwner::BatchRoot,
        vec![ptr::null()],
        ch_arrays.into_vec(),
        None,
    );
    Ok((schema, array))
}

/// Exports an [`OwnedBatch`] together with its column `names` into `(ArrowSchema, ArrowArray)`.
pub fn export_batch(
    names: &[String],
    batch: OwnedBatch,
) -> Result<(ArrowSchema, ArrowArray), ArrowFfiError> {
    export_batch_with_tz(names, batch, &TimezoneTable::new())
}
