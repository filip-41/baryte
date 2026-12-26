//! Lossless byte-preserving CST edit session (`stury_edit_*`).

use std::ffi::c_char;
use std::sync::atomic::AtomicBool;

use stury::{EditOptions, EditSession, EditStep, EditTarget, InsertSpec, Position, ValueSpec};

use crate::bytes::{SturyBytes, check_out_ptr, opt_str, req_bytes, req_str, write_out};
use crate::error::{FfiError, PoisonableHandle, STURY_ERR_SYNTAX, SturyErr};
use crate::ffi_guard;
use crate::ops::resolve_format;
use crate::{STURY_FORMAT_UNKNOWN, format_from_c};

/// Commit flags for [`stury_edit_commit`].
pub const STURY_EDIT_REFLOW: u32 = 1 << 0;
pub const STURY_EDIT_ANCHORS: u32 = 1 << 1;
pub const STURY_EDIT_VERIFY: u32 = 1 << 2;

/// Opaque lossless CST edit session handle (`stury_edit_t`).
pub struct SturyEdit {
    session: EditSession,
    poisoned: AtomicBool,
}

impl PoisonableHandle for SturyEdit {
    #[inline]
    fn poison_flag(&self) -> &AtomicBool {
        &self.poisoned
    }
}

/// Owned RFC 6901 JSON Pointer path segments converted to `EditStep` slices.
pub enum OwnedStep {
    Key(String),
    Index(usize),
}

pub fn parse_json_pointer(ptr_str: &str) -> Result<Vec<OwnedStep>, FfiError> {
    if ptr_str.is_empty() {
        return Ok(Vec::new());
    }
    if !ptr_str.starts_with('/') {
        return Err(FfiError::invalid_arg(format!(
            "JSON Pointer must be empty or start with `/`, got `{ptr_str}`"
        )));
    }
    let mut steps = Vec::new();
    for raw_seg in ptr_str[1..].split('/') {
        let mut unescaped = String::with_capacity(raw_seg.len());
        let mut chars = raw_seg.chars();
        while let Some(c) = chars.next() {
            if c == '~' {
                match chars.next() {
                    Some('0') => unescaped.push('~'),
                    Some('1') => unescaped.push('/'),
                    _ => {
                        return Err(FfiError::invalid_arg(format!(
                            "invalid RFC 6901 escape in JSON Pointer `{ptr_str}`"
                        )));
                    }
                }
            } else {
                unescaped.push(c);
            }
        }
        // RFC 6901 array indices are non-negative integers without leading zeros (except "0").
        let is_idx = unescaped == "0"
            || (!unescaped.is_empty()
                && !unescaped.starts_with('0')
                && unescaped.bytes().all(|b| b.is_ascii_digit()));
        if is_idx && let Ok(idx) = unescaped.parse::<usize>() {
            steps.push(OwnedStep::Index(idx));
            continue;
        }
        steps.push(OwnedStep::Key(unescaped));
    }
    Ok(steps)
}

pub fn as_edit_steps(owned: &[OwnedStep]) -> Vec<EditStep<'_>> {
    owned
        .iter()
        .map(|s| match s {
            OwnedStep::Key(k) => EditStep::Key(k.as_str()),
            OwnedStep::Index(i) => EditStep::Index(*i),
        })
        .collect()
}

fn as_key_only_steps<'a>(owned: &'a [OwnedStep], key_bufs: &'a [String]) -> Vec<EditStep<'a>> {
    owned
        .iter()
        .zip(key_bufs.iter())
        .map(|(s, kb)| match s {
            OwnedStep::Key(k) => EditStep::Key(k.as_str()),
            OwnedStep::Index(_) => EditStep::Key(kb.as_str()),
        })
        .collect()
}

/// Parses a single RFC 8259 JSON value byte slice into a [`ValueSpec`].
fn parse_json_value_spec(json_bytes: &[u8]) -> Result<ValueSpec, FfiError> {
    let tape = stury::formats::json::build(json_bytes)
        .map_err(|e| FfiError::new(STURY_ERR_SYNTAX, format!("invalid JSON value: {e}")))?;
    Ok(ValueSpec::from_scalar(&tape.to_scalar(0)))
}

/// Runs an edit operation along already-parsed RFC 6901 JSON Pointer steps, retrying with numeric
/// segments treated as string object keys (e.g. `{"0": {}}` via `"/0"`) if the index-typed path fails.
pub fn with_owned_pointer_retry<T>(
    owned: &[OwnedStep],
    mut op: impl FnMut(&[EditStep<'_>]) -> Result<T, stury::EditError>,
) -> Result<T, FfiError> {
    let steps = as_edit_steps(owned);
    match op(&steps) {
        Ok(v) => Ok(v),
        Err(err) if owned.iter().any(|s| matches!(s, OwnedStep::Index(_))) => {
            let key_bufs: Vec<String> = owned
                .iter()
                .map(|s| match s {
                    OwnedStep::Index(i) => i.to_string(),
                    OwnedStep::Key(_) => String::new(),
                })
                .collect();
            let ksteps = as_key_only_steps(owned, &key_bufs);
            op(&ksteps).map_err(|_| FfiError::from(err))
        }
        Err(err) => Err(FfiError::from(err)),
    }
}

/// Runs an edit operation along an RFC 6901 JSON Pointer, retrying with numeric segments treated
/// as string object keys (e.g. `{"0": {}}` via `"/0"`) if the index-typed path fails.
pub fn with_pointer_retry<T>(
    ptr_str: &str,
    op: impl FnMut(&[EditStep<'_>]) -> Result<T, stury::EditError>,
) -> Result<T, FfiError> {
    let owned = parse_json_pointer(ptr_str)?;
    with_owned_pointer_retry(&owned, op)
}

/// Opens a lossless byte-preserving CST edit session over `data[..len]` in `fmt`.
///
/// # Safety
/// `data` must point to `len` readable bytes; `out_edit` must be a valid non-NULL pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn stury_edit_open(
    data: *const u8,
    len: usize,
    fmt: u32,
    out_edit: *mut *mut SturyEdit,
) -> SturyErr {
    ffi_guard!({
        check_out_ptr(out_edit, "out_edit")?;
        // SAFETY: Caller guarantees `data` is readable for `len` bytes.
        let bytes = unsafe { req_bytes(data, len, "data")? };
        let format = resolve_format(bytes, fmt)?;
        let session = stury::edit(bytes, format)?;
        let handle = Box::new(SturyEdit {
            session,
            poisoned: AtomicBool::new(false),
        });
        // SAFETY: `out_edit` was validated non-NULL above.
        unsafe { write_out(out_edit, Box::into_raw(handle), "out_edit") }
    })
}

/// Replaces the value at RFC 6901 JSON Pointer `pointer` with the parsed JSON value `json_val`.
///
/// # Safety
/// `edit`, `pointer`, and `json_val` must be valid pointers for their declared lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn stury_edit_set(
    edit: *mut SturyEdit,
    pointer: *const c_char,
    pointer_len: usize,
    json_val: *const u8,
    json_val_len: usize,
) -> SturyErr {
    ffi_guard!(mut edit, |e| {
        // SAFETY: Caller guarantees `pointer` and `json_val` are readable for their lengths.
        let ptr_str = unsafe { req_str(pointer, pointer_len, "pointer")? };
        // SAFETY: Same as above.
        let val_bytes = unsafe { req_bytes(json_val, json_val_len, "json_val")? };
        let spec = parse_json_value_spec(val_bytes)?;
        with_pointer_retry(ptr_str, |steps| {
            e.session.set(EditTarget::Path(steps), spec.clone())
        })
    })
}

/// Deletes the member or array element at RFC 6901 JSON Pointer `pointer`.
///
/// # Safety
/// `edit` and `pointer` must be valid pointers for their declared lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn stury_edit_delete(
    edit: *mut SturyEdit,
    pointer: *const c_char,
    pointer_len: usize,
) -> SturyErr {
    ffi_guard!(mut edit, |e| {
        // SAFETY: Caller guarantees `pointer` is readable for `pointer_len` bytes.
        let ptr_str = unsafe { req_str(pointer, pointer_len, "pointer")? };
        with_pointer_retry(ptr_str, |steps| e.session.delete(EditTarget::Path(steps)))
    })
}

/// Inserts a new object member (`key_opt != NULL`) or array element (`key_opt == NULL`) into the
/// container at RFC 6901 JSON Pointer `container_pointer`.
///
/// `index < 0` appends at the end (`Position::Last`); `index >= 0` inserts at `Position::At(index)`.
///
/// # Safety
/// `edit`, `container_pointer`, optional `key_opt`, and `json_val` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn stury_edit_insert(
    edit: *mut SturyEdit,
    container_pointer: *const c_char,
    container_pointer_len: usize,
    key_opt: *const c_char,
    key_len: usize,
    index: i64,
    json_val: *const u8,
    json_val_len: usize,
) -> SturyErr {
    ffi_guard!(mut edit, |e| {
        // SAFETY: Caller guarantees pointers are valid for their declared lengths.
        let ptr_str = unsafe {
            req_str(
                container_pointer,
                container_pointer_len,
                "container_pointer",
            )?
        };
        // SAFETY: Same as above.
        let key = unsafe { opt_str(key_opt, key_len, "key_opt")? };
        // SAFETY: Same as above.
        let val_bytes = unsafe { req_bytes(json_val, json_val_len, "json_val")? };

        let value = parse_json_value_spec(val_bytes)?;
        let pos = if index < 0 {
            Position::Last
        } else if index == 0 {
            Position::First
        } else {
            Position::At(index as usize)
        };
        with_pointer_retry(ptr_str, |steps| {
            let spec = match key {
                Some(k) => InsertSpec::Member {
                    key: k.to_owned(),
                    value: value.clone(),
                },
                None => InsertSpec::Item(value.clone()),
            };
            e.session.insert(EditTarget::Path(steps), pos, spec)
        })
        .map(|_| ())
    })
}

/// Commits all staged lossless edits and writes the rendered UTF-8 bytes into `*out`.
///
/// Pass `target_fmt == STURY_FORMAT_UNKNOWN` to preserve the base document's original format.
///
/// # Safety
/// `edit` and `out` must be valid non-NULL pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn stury_edit_commit(
    edit: *mut SturyEdit,
    target_fmt: u32,
    flags: u32,
    out: *mut SturyBytes,
) -> SturyErr {
    ffi_guard!(mut edit, |e| {
        check_out_ptr(out, "out")?;
        let target_format = if target_fmt == STURY_FORMAT_UNKNOWN {
            None
        } else {
            Some(format_from_c(target_fmt).ok_or_else(|| {
                FfiError::invalid_arg(format!("unknown target format id {target_fmt}"))
            })?)
        };
        let opts = EditOptions {
            reflow: (flags & STURY_EDIT_REFLOW) != 0,
            edit_anchors: (flags & STURY_EDIT_ANCHORS) != 0,
            verify: (flags & STURY_EDIT_VERIFY) != 0,
            target_format,
            ..EditOptions::default()
        };
        let committed = e.session.commit(opts)?;
        // SAFETY: `out` was validated non-NULL above.
        unsafe { write_out(out, SturyBytes::from_vec(committed.bytes), "out") }
    })
}

/// Frees a `stury_edit_t` handle. NULL-safe.
///
/// # Safety
/// `edit` must be NULL or a live pointer returned by `stury_edit_open`, freed at most once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn stury_edit_free(edit: *mut SturyEdit) {
    ffi_guard!(ret: (), {
        if !edit.is_null() {
            // SAFETY: `edit` was allocated via `Box::into_raw` in `stury_edit_open`.
            let _ = unsafe { Box::from_raw(edit) };
        }
    })
}
