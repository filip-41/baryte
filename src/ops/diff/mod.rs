//! Sub-quadratic semantic & columnar diff, RFC 6902 / lossless CST patch application, and
//! guarded semistructured 3-way CST merge (`no_std + alloc`, `#![forbid(unsafe_code)]`).
//!
//! # Modules
//! - [`semantic`]: Sub-quadratic structural & cross-format diff over [`TreeTape`] and
//!   [`DiffValue`] (plus [`ScalarValue`](crate::model::columnar::ScalarValue) under `__columnar`),
//!   with Myers / Patience-Histogram LCS, `O(N)` primary-key object-array matching, optional
//!   content-hash move detection, and RFC 6902 JSON Patch serialization.
//! - [`columnar`] (`__columnar`): `O(N)` hash-keyed primary-key diff over
//!   [`OwnedBatch`](crate::model::columnar::OwnedBatch) slices.
//! - [`patch`]: Atomic all-or-nothing RFC 6902 / [`DiffOp`] patch application on values and
//!   lossless CST [`EditSession`](crate::ops::edit::EditSession) lowering.
//! - [`merge`]: Guarded semistructured 3-way `(base, ours, theirs)` CST merge with duplicate-key
//!   guards, YAML alias/anchor safety guards, keyed-array merge, and conflict-marker rendering.

#![forbid(unsafe_code)]

/// `O(N)` primary-key columnar diff over `OwnedBatch` slices.
#[cfg(feature = "__columnar")]
pub mod columnar;
/// Guarded semistructured 3-way CST merge over JSON/JSONC/JSON5, YAML, and XML.
pub mod merge;
/// Atomic semantic and byte-preserving lossless CST patch application.
pub mod patch;
/// Sub-quadratic semantic and cross-format diff with RFC 6902 JSON Patch serialization.
pub mod semantic;

use alloc::borrow::Cow;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::model::columnar::hash::{hash_bytes, mix64};
use crate::model::cst::driver::ValueSpec;
use crate::model::cst::helpers::canonical_decimal;
use crate::model::cst::layout::EditError;
use crate::model::{NodeKind, NodeRole, TreeTape, node_flags};

#[cfg(feature = "__columnar")]
pub use columnar::{
    ColumnarDiffOptions, ColumnarDiffResult, ColumnarRowChange, diff_batches,
    diff_batches_with_options,
};
pub use merge::{
    ConflictKind, ConflictStrategy, MergeConflict, MergeOptions, MergeResult, merge_cst,
    merge_values,
};
#[cfg(feature = "__columnar")]
pub use patch::apply_patch_scalar;
pub use patch::{apply_patch_cst, apply_patch_to_session, apply_patch_value};
#[cfg(feature = "__columnar")]
pub use semantic::diff_scalars;
pub use semantic::{diff_tapes, diff_to_json_patch, diff_values, parse_json_patch};

/// Default maximum container nesting depth for diff, patch, and merge traversals.
pub const DEFAULT_MAX_DEPTH: usize = 1024;

/// Default Myers edit-distance cutoff before switching to Patience/Histogram LCS.
pub const DEFAULT_MAX_MYERS_EDITS: usize = 128;

/// Format-neutral owned semantic value used across [`DiffOp`], patching, and 3-way merge.
///
/// Works in `no_std + alloc` builds regardless of whether `__columnar` is enabled, and converts
/// losslessly to and from [`ValueSpec`] and (under `__columnar`)
/// [`ScalarValue`](crate::model::columnar::ScalarValue).
#[derive(Debug, Clone)]
pub enum DiffValue {
    /// Null literal.
    Null,
    /// Boolean literal (`true` / `false`).
    Bool(bool),
    /// Signed 64-bit integer.
    Int(i64),
    /// Unsigned 64-bit integer.
    UInt(u64),
    /// IEEE-754 64-bit floating-point number.
    Float(f64),
    /// Owned UTF-8 string.
    String(String),
    /// Owned raw binary byte sequence.
    Bytes(Vec<u8>),
    /// Ordered list of values.
    Array(Vec<DiffValue>),
    /// Ordered list of `(key, value)` object/mapping entries.
    Object(Vec<(String, DiffValue)>),
}

impl PartialEq for DiffValue {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.semantically_eq(other)
    }
}

impl DiffValue {
    /// Returns `true` if this value is [`Self::Null`].
    #[inline]
    #[must_use]
    pub const fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    /// Returns `true` if this value is a primitive scalar (not `Array` or `Object`).
    #[inline]
    #[must_use]
    pub const fn is_scalar(&self) -> bool {
        !matches!(self, Self::Array(_) | Self::Object(_))
    }

    /// Returns a coarse structural kind tag for type-change detection.
    #[inline]
    #[must_use]
    pub const fn kind_tag(&self) -> u8 {
        match self {
            Self::Null => 0,
            Self::Bool(_) => 1,
            Self::Int(_) | Self::UInt(_) | Self::Float(_) => 2,
            Self::String(_) => 3,
            Self::Bytes(_) => 4,
            Self::Array(_) => 5,
            Self::Object(_) => 6,
        }
    }

    /// Materializes the subtree rooted at `idx` in a [`TreeTape`] into an owned [`DiffValue`].
    #[must_use]
    pub fn from_tape(tape: &TreeTape<'_>, idx: usize) -> Self {
        from_tape_depth(tape, idx, 0)
    }

    /// Converts this value into a CST [`ValueSpec`] suitable for [`crate::ops::edit::EditSession`].
    pub fn to_value_spec(&self) -> Result<ValueSpec, PatchError> {
        to_value_spec_depth(self, 0)
    }

    /// Converts a [`ScalarValue`](crate::model::columnar::ScalarValue) into a [`DiffValue`].
    #[cfg(feature = "__columnar")]
    #[must_use]
    pub fn from_scalar(val: &crate::model::columnar::ScalarValue) -> Self {
        from_scalar_depth(val, 0)
    }

    /// Converts this [`DiffValue`] into a [`ScalarValue`](crate::model::columnar::ScalarValue).
    #[cfg(feature = "__columnar")]
    #[must_use]
    pub fn to_scalar(&self) -> crate::model::columnar::ScalarValue {
        to_scalar_depth(self, 0)
    }

    /// Semantic equality across numeric encodings (`Int`/`UInt`/`Float`), `-0.0 == +0.0`,
    /// canonical `NaN == NaN`, and order-insensitive object member comparison.
    #[must_use]
    pub fn semantically_eq(&self, other: &Self) -> bool {
        semantically_eq_depth(self, other, 0)
    }

    /// Computes a deterministic seeded 64-bit content hash consistent with [`Self::semantically_eq`].
    ///
    /// Equal values always produce identical hashes (including cross-type integers/floats,
    /// `-0.0`/`+0.0`, `NaN`, and reordered object keys).
    #[must_use]
    pub fn content_hash(&self, seed: u64) -> u64 {
        content_hash_depth(self, seed, 0)
    }

    /// Serializes this value as strict RFC 8259 JSON text.
    ///
    /// Returns [`DiffError::UnspellableValue`] if a non-finite float (`NaN` / `±Infinity`) or
    /// raw binary [`DiffValue::Bytes`] value is encountered.
    pub fn to_json_string(&self) -> Result<String, DiffError> {
        let mut out = String::new();
        write_diff_value_json(self, &mut out, 0)?;
        Ok(out)
    }

    /// Serializes this value as JSON-like diagnostic text (spelling `NaN`/`Infinity` and hex bytes
    /// rather than failing), used for conflict markers and human-readable diagnostics.
    #[must_use]
    pub(crate) fn to_display_json(&self) -> String {
        let mut out = String::new();
        write_diff_value_display(self, &mut out, 0);
        out
    }

    /// Looks up an object field by key name (last occurrence wins if duplicates exist).
    #[must_use]
    pub fn get_field(&self, key: &str) -> Option<&Self> {
        let Self::Object(entries) = self else {
            return None;
        };
        entries.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v)
    }
}

#[cfg(feature = "__columnar")]
impl From<crate::model::columnar::ScalarValue> for DiffValue {
    #[inline]
    fn from(v: crate::model::columnar::ScalarValue) -> Self {
        Self::from_scalar(&v)
    }
}

#[cfg(feature = "__columnar")]
impl From<&crate::model::columnar::ScalarValue> for DiffValue {
    #[inline]
    fn from(v: &crate::model::columnar::ScalarValue) -> Self {
        Self::from_scalar(v)
    }
}

/// Single structural diff or RFC 6902 JSON Patch operation.
#[derive(Debug, Clone, PartialEq)]
pub enum DiffOp {
    /// Adds a value at RFC 6901 JSON Pointer `path`.
    Add {
        /// Destination RFC 6901 JSON Pointer.
        path: String,
        /// Value to insert or assign.
        value: DiffValue,
    },
    /// Removes the value at RFC 6901 JSON Pointer `path`.
    Remove {
        /// Target RFC 6901 JSON Pointer.
        path: String,
    },
    /// Replaces the existing value at RFC 6901 JSON Pointer `path`.
    Replace {
        /// Target RFC 6901 JSON Pointer.
        path: String,
        /// Previous value when known (omitted from RFC 6902 JSON Patch serialization).
        old_value: Option<DiffValue>,
        /// Replacement value.
        value: DiffValue,
    },
    /// Moves a value from RFC 6901 pointer `from` to `path`.
    Move {
        /// Source RFC 6901 JSON Pointer.
        from: String,
        /// Destination RFC 6901 JSON Pointer.
        path: String,
    },
    /// Copies the value at RFC 6901 pointer `from` to `path` (RFC 6902 `copy`).
    Copy {
        /// Source RFC 6901 JSON Pointer.
        from: String,
        /// Destination RFC 6901 JSON Pointer.
        path: String,
    },
    /// Asserts that the value at RFC 6901 pointer `path` equals `value` (RFC 6902 `test`).
    Test {
        /// Target RFC 6901 JSON Pointer.
        path: String,
        /// Expected value.
        value: DiffValue,
    },
}

/// Options controlling semantic and cross-format [`diff_tapes`] / [`diff_values`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiffOptions<'a> {
    /// Optional primary-key field name for `O(N)` object-array matching (e.g. `Some("id")`).
    ///
    /// When set and every element of both arrays is an object with a unique scalar value for this
    /// field, elements are matched by key in `O(N)` instead of positional index drift.
    pub array_key: Option<&'a str>,
    /// Enable content-hash move detection for intra-array and cross-container moves.
    pub detect_moves: bool,
    /// Maximum Myers edit distance before falling back to Patience/Histogram LCS.
    pub max_myers_edits: usize,
    /// Maximum container nesting depth.
    pub max_depth: usize,
    /// Seed for content hashing (`0` uses a deterministic built-in seed).
    pub seed: u64,
    /// Optional upper bound on emitted operations (`None` = unlimited).
    pub max_ops: Option<usize>,
}

impl Default for DiffOptions<'_> {
    #[inline]
    fn default() -> Self {
        Self {
            array_key: None,
            detect_moves: true,
            max_myers_edits: DEFAULT_MAX_MYERS_EDITS,
            max_depth: DEFAULT_MAX_DEPTH,
            seed: 0,
            max_ops: None,
        }
    }
}

/// Error returned by semantic or columnar diff operations.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum DiffError {
    /// Document nesting exceeded [`DiffOptions::max_depth`].
    DepthExceeded,
    /// Value cannot be serialized into strict RFC 6902 JSON (e.g. `NaN`, `±Infinity`, raw bytes).
    UnspellableValue(&'static str),
    /// Invalid key column index or mismatched schema in columnar diff.
    InvalidColumn {
        /// Human-readable explanation.
        message: String,
    },
    /// Duplicate primary key encountered when uniqueness is strictly enforced.
    DuplicateKey {
        /// Row index where the duplicate key was observed.
        row: usize,
    },
}

impl fmt::Display for DiffError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DepthExceeded => f.write_str("maximum diff nesting depth exceeded"),
            Self::UnspellableValue(msg) => write!(f, "value cannot be serialized to JSON: {msg}"),
            Self::InvalidColumn { message } => write!(f, "invalid columnar diff schema: {message}"),
            Self::DuplicateKey { row } => write!(f, "duplicate primary key at row {row}"),
        }
    }
}

impl core::error::Error for DiffError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        None
    }
}

/// Error returned by RFC 6902 / lossless CST patch application or patch parsing.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum PatchError {
    /// Malformed RFC 6901 JSON Pointer syntax.
    InvalidPointer {
        /// Offending pointer string.
        pointer: String,
    },
    /// Malformed RFC 6902 JSON Patch input.
    InvalidPatchJson {
        /// Diagnostic description.
        message: String,
    },
    /// Target path, member, or array index does not exist.
    NotFound {
        /// Target RFC 6901 JSON Pointer.
        path: String,
    },
    /// Invalid operation target (e.g. removing root, moving into own descendant, wrong container type).
    InvalidTarget {
        /// Target RFC 6901 JSON Pointer.
        path: String,
        /// Explanation of why the target is invalid.
        reason: &'static str,
    },
    /// Array index is out of bounds or invalid (e.g. leading zero).
    IndexOutOfBounds {
        /// Target RFC 6901 JSON Pointer.
        path: String,
    },
    /// RFC 6902 `test` operation failed because actual value differed from expected value.
    TestFailed {
        /// Target RFC 6901 JSON Pointer.
        path: String,
    },
    /// Value cannot be converted into the target CST format.
    UnspellableValue(&'static str),
    /// Nesting depth exceeded during patch conversion or application.
    DepthExceeded,
    /// Underlying lossless CST [`EditError`].
    CstEdit(EditError),
}

impl From<EditError> for PatchError {
    #[inline]
    fn from(err: EditError) -> Self {
        Self::CstEdit(err)
    }
}

impl fmt::Display for PatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPointer { pointer } => write!(f, "invalid JSON Pointer: {pointer:?}"),
            Self::InvalidPatchJson { message } => write!(f, "invalid JSON Patch: {message}"),
            Self::NotFound { path } => write!(f, "patch target not found: {path:?}"),
            Self::InvalidTarget { path, reason } => {
                write!(f, "invalid patch target {path:?}: {reason}")
            }
            Self::IndexOutOfBounds { path } => write!(f, "array index out of bounds at {path:?}"),
            Self::TestFailed { path } => write!(f, "RFC 6902 test operation failed at {path:?}"),
            Self::UnspellableValue(msg) => write!(f, "unspellable patch value: {msg}"),
            Self::DepthExceeded => f.write_str("maximum patch nesting depth exceeded"),
            Self::CstEdit(e) => write!(f, "CST edit failed during patch application: {e}"),
        }
    }
}

impl core::error::Error for PatchError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::CstEdit(e) => Some(e),
            _ => None,
        }
    }
}

/// Error returned by guarded 3-way CST merge operations.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum MergeError {
    /// Duplicate object/mapping key detected by the duplicate-key safety guard.
    DuplicateKey {
        /// Revision where the duplicate was found (`"base"`, `"ours"`, `"theirs"`, or `"merged"`).
        revision: &'static str,
        /// RFC 6901 JSON Pointer to the container with the duplicate key.
        path: String,
        /// Duplicate normalized key name.
        key: String,
    },
    /// YAML anchor, alias, or merge-key (`<<`) safety guard refused silent unsharing or corruption.
    YamlAnchorGuard {
        /// RFC 6901 JSON Pointer affected by the guarded YAML anchor/alias/merge-key.
        path: String,
        /// Human-readable reason explaining the refusal.
        reason: &'static str,
    },
    /// Nesting depth exceeded [`MergeOptions::max_depth`].
    DepthExceeded,
    /// Patch lowering failure while applying merged edits onto the CST.
    Patch(PatchError),
    /// Underlying lossless CST [`EditError`].
    CstEdit(EditError),
}

impl From<EditError> for MergeError {
    #[inline]
    fn from(err: EditError) -> Self {
        Self::CstEdit(err)
    }
}

impl From<PatchError> for MergeError {
    #[inline]
    fn from(err: PatchError) -> Self {
        match err {
            PatchError::CstEdit(EditError::AliasUnshare) => Self::YamlAnchorGuard {
                path: String::new(),
                reason: "merge mutation would unshare a YAML alias or anchor",
            },
            other => Self::Patch(other),
        }
    }
}

impl fmt::Display for MergeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateKey {
                revision,
                path,
                key,
            } => write!(
                f,
                "duplicate-key guard refused merge: duplicate key {key:?} at {path:?} in {revision}"
            ),
            Self::YamlAnchorGuard { path, reason } => {
                write!(f, "YAML anchor guard refused merge at {path:?}: {reason}")
            }
            Self::DepthExceeded => f.write_str("maximum merge nesting depth exceeded"),
            Self::Patch(e) => write!(f, "merge patch error: {e}"),
            Self::CstEdit(e) => write!(f, "merge CST edit error: {e}"),
        }
    }
}

impl core::error::Error for MergeError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Patch(e) => Some(e),
            Self::CstEdit(e) => Some(e),
            _ => None,
        }
    }
}

// ============================================================================
// RFC 6901 JSON Pointer utilities
// ============================================================================

/// Escapes a single reference token per RFC 6901 (`~` -> `~0`, `/` -> `~1`).
#[must_use]
pub fn escape_pointer_segment(seg: &str) -> Cow<'_, str> {
    if !seg.bytes().any(|b| b == b'~' || b == b'/') {
        return Cow::Borrowed(seg);
    }
    let mut out = String::with_capacity(seg.len() + 4);
    for ch in seg.chars() {
        match ch {
            '~' => out.push_str("~0"),
            '/' => out.push_str("~1"),
            other => out.push(other),
        }
    }
    Cow::Owned(out)
}

/// Appends one escaped segment onto an RFC 6901 JSON Pointer string.
pub fn push_pointer_segment(pointer: &mut String, seg: &str) {
    pointer.push('/');
    pointer.push_str(&escape_pointer_segment(seg));
}

/// Encodes a slice of unescaped segments into an RFC 6901 JSON Pointer string.
#[must_use]
pub fn encode_pointer<S: AsRef<str>>(segments: &[S]) -> String {
    let mut out = String::new();
    for s in segments {
        push_pointer_segment(&mut out, s.as_ref());
    }
    out
}

/// Joins a parent RFC 6901 pointer with one additional unescaped segment.
#[must_use]
pub fn join_pointer(parent: &str, seg: &str) -> String {
    let esc = escape_pointer_segment(seg);
    let mut out = String::with_capacity(parent.len() + 1 + esc.len());
    out.push_str(parent);
    out.push('/');
    out.push_str(&esc);
    out
}

/// Decodes an RFC 6901 JSON Pointer string into unescaped reference tokens.
pub fn decode_pointer(pointer: &str) -> Result<Vec<String>, PatchError> {
    if pointer.is_empty() {
        return Ok(Vec::new());
    }
    let Some(rest) = pointer.strip_prefix('/') else {
        return Err(PatchError::InvalidPointer {
            pointer: String::from(pointer),
        });
    };
    let mut out = Vec::new();
    for raw in rest.split('/') {
        out.push(unescape_pointer_segment(raw, pointer)?);
    }
    Ok(out)
}

fn unescape_pointer_segment(raw: &str, full_pointer: &str) -> Result<String, PatchError> {
    if !raw.contains('~') {
        return Ok(String::from(raw));
    }
    let mut out = String::with_capacity(raw.len());
    let bytes = raw.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'~' {
            match bytes.get(i + 1) {
                Some(b'0') => out.push('~'),
                Some(b'1') => out.push('/'),
                _ => {
                    return Err(PatchError::InvalidPointer {
                        pointer: String::from(full_pointer),
                    });
                }
            }
            i += 2;
        } else {
            let ch = raw[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    Ok(out)
}

/// Parses an RFC 6901 strict non-negative array index (forbidding leading zeros like `"01"`).
pub(crate) fn parse_rfc6901_index(seg: &str) -> Option<usize> {
    if seg.is_empty() {
        return None;
    }
    if seg.len() > 1 && seg.starts_with('0') {
        return None;
    }
    if !seg.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    seg.parse::<usize>().ok()
}

// ============================================================================
// DiffValue conversions, canonical equality, and content hashing
// ============================================================================

const HASH_TAG_NULL: u64 = 0x1111_2222_3333_4444;
const HASH_TAG_BOOL: u64 = 0x2222_3333_4444_5555;
const HASH_TAG_NUM: u64 = 0x3333_4444_5555_6666;
const HASH_TAG_NAN: u64 = 0x4444_5555_6666_7777;
const HASH_TAG_POS_INF: u64 = 0x5555_6666_7777_8888;
const HASH_TAG_NEG_INF: u64 = 0x6666_7777_8888_9999;
const HASH_TAG_STR: u64 = 0x7777_8888_9999_aaaa;
const HASH_TAG_BYTES: u64 = 0x8888_9999_aaaa_bbbb;
const HASH_TAG_ARR: u64 = 0x9999_aaaa_bbbb_cccc;
const HASH_TAG_OBJ: u64 = 0xaaaa_bbbb_cccc_dddd;
const MERSENNE_P: u64 = (1u64 << 61) - 1;

#[inline]
const fn mersenne_u64(v: u64) -> u64 {
    let r = (v & MERSENNE_P) + (v >> 61);
    if r >= MERSENNE_P { r - MERSENNE_P } else { r }
}

#[inline]
const fn mersenne_i64(v: i64) -> u64 {
    let r = mersenne_u64(v.unsigned_abs());
    if v < 0 && r != 0 { MERSENNE_P - r } else { r }
}

#[inline]
const fn mersenne_f64(v: f64) -> Option<u64> {
    let bits = v.to_bits();
    let abs = bits & 0x7fff_ffff_ffff_ffff;
    if abs >= 0x7ff0_0000_0000_0000 {
        return None;
    }
    if abs == 0 {
        return Some(0);
    }
    let sign = bits >> 63;
    let exp_raw = ((abs >> 52) & 0x7ff) as i32;
    let frac = abs & ((1u64 << 52) - 1);
    let is_sub = (exp_raw == 0) as i32;
    let mant = if exp_raw == 0 {
        frac
    } else {
        (1u64 << 52) | frac
    };
    let exp2 = (exp_raw + is_sub) - 1075;
    let shift = ((exp2 + 1220) as u32) % 61;
    let shifted = (mant as u128) << shift;
    let rot = ((shifted as u64) & MERSENNE_P) | ((shifted >> 61) as u64);
    Some(if sign != 0 { MERSENNE_P - rot } else { rot })
}

#[inline]
const fn hash_num_residue(r: u64, seed: u64) -> u64 {
    mix64(r ^ seed ^ HASH_TAG_NUM)
}

#[inline]
pub(crate) fn eq_i64_f64(n: i64, f: f64) -> bool {
    if !f.is_finite() {
        return false;
    }
    if !(-9_223_372_036_854_775_808.0..9_223_372_036_854_775_808.0).contains(&f) {
        return false;
    }
    let trunc = f as i64;
    n == trunc && (f - (trunc as f64)) == 0.0
}

#[inline]
pub(crate) fn eq_u64_f64(n: u64, f: f64) -> bool {
    if !f.is_finite() || !(0.0..18_446_744_073_709_551_616.0).contains(&f) {
        return false;
    }
    let trunc = f as u64;
    n == trunc && (f - (trunc as f64)) == 0.0
}

#[inline]
pub(crate) fn eq_f64_canonical(a: f64, b: f64) -> bool {
    (a == b) || (a.is_nan() && b.is_nan())
}

fn content_hash_depth(val: &DiffValue, seed: u64, depth: usize) -> u64 {
    if depth >= DEFAULT_MAX_DEPTH {
        return mix64(seed ^ HASH_TAG_NULL);
    }
    match val {
        DiffValue::Null => mix64(seed ^ HASH_TAG_NULL),
        DiffValue::Bool(b) => mix64(u64::from(*b) ^ seed ^ HASH_TAG_BOOL),
        DiffValue::Int(v) => hash_num_residue(mersenne_i64(*v), seed),
        DiffValue::UInt(v) => hash_num_residue(mersenne_u64(*v), seed),
        DiffValue::Float(v) => match mersenne_f64(*v) {
            Some(r) => hash_num_residue(r, seed),
            None if v.is_nan() => mix64(seed ^ HASH_TAG_NAN),
            None if v.is_sign_negative() => mix64(seed ^ HASH_TAG_NEG_INF),
            None => mix64(seed ^ HASH_TAG_POS_INF),
        },
        DiffValue::String(s) => mix64(hash_bytes(s.as_bytes(), seed) ^ HASH_TAG_STR),
        DiffValue::Bytes(b) => mix64(hash_bytes(b.as_slice(), seed) ^ HASH_TAG_BYTES),
        DiffValue::Array(items) => {
            let mut acc = mix64(seed ^ HASH_TAG_ARR ^ (items.len() as u64));
            for (i, item) in items.iter().enumerate() {
                let eh = content_hash_depth(item, seed, depth + 1);
                acc =
                    mix64(acc.wrapping_add(eh ^ ((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))));
            }
            acc
        }
        DiffValue::Object(entries) => {
            // Commutative fold over distinct keys (last-key-wins semantics if duplicate exists).
            let mut acc = mix64(seed ^ HASH_TAG_OBJ ^ (entries.len() as u64));
            for (k, v) in entries {
                let kh = hash_bytes(k.as_bytes(), seed);
                let vh = content_hash_depth(v, seed, depth + 1);
                acc = acc.wrapping_add(mix64(kh ^ mix64(vh)));
            }
            mix64(acc)
        }
    }
}

fn semantically_eq_depth(a: &DiffValue, b: &DiffValue, depth: usize) -> bool {
    if depth >= DEFAULT_MAX_DEPTH {
        return false;
    }
    match (a, b) {
        (DiffValue::Null, DiffValue::Null) => true,
        (DiffValue::Bool(x), DiffValue::Bool(y)) => x == y,
        (DiffValue::Int(x), DiffValue::Int(y)) => x == y,
        (DiffValue::UInt(x), DiffValue::UInt(y)) => x == y,
        (DiffValue::Int(x), DiffValue::UInt(y)) | (DiffValue::UInt(y), DiffValue::Int(x)) => {
            *x >= 0 && (*x as u64) == *y
        }
        (DiffValue::Int(x), DiffValue::Float(y)) | (DiffValue::Float(y), DiffValue::Int(x)) => {
            eq_i64_f64(*x, *y)
        }
        (DiffValue::UInt(x), DiffValue::Float(y)) | (DiffValue::Float(y), DiffValue::UInt(x)) => {
            eq_u64_f64(*x, *y)
        }
        (DiffValue::Float(x), DiffValue::Float(y)) => eq_f64_canonical(*x, *y),
        (DiffValue::String(x), DiffValue::String(y)) => x == y,
        (DiffValue::Bytes(x), DiffValue::Bytes(y)) => x == y,
        (DiffValue::Array(xs), DiffValue::Array(ys)) => {
            xs.len() == ys.len()
                && xs
                    .iter()
                    .zip(ys)
                    .all(|(x, y)| semantically_eq_depth(x, y, depth + 1))
        }
        (DiffValue::Object(xs), DiffValue::Object(ys)) => {
            if xs.len() != ys.len() {
                return false;
            }
            // Fast path when keys are in identical order (common case).
            if xs.iter().zip(ys).all(|((kx, _), (ky, _))| kx == ky) {
                return xs
                    .iter()
                    .zip(ys)
                    .all(|((_, vx), (_, vy))| semantically_eq_depth(vx, vy, depth + 1));
            }
            // Order-insensitive object comparison via BTreeMap for O(K log K) worst case.
            let mut map_x = alloc::collections::BTreeMap::new();
            for (k, v) in xs {
                map_x.insert(k.as_str(), v);
            }
            if map_x.len() != ys.len() {
                // Handle duplicate-key objects conservatively.
                let mut map_y = alloc::collections::BTreeMap::new();
                for (k, v) in ys {
                    map_y.insert(k.as_str(), v);
                }
                return map_x.len() == map_y.len()
                    && map_x.iter().all(|(k, vx)| {
                        map_y
                            .get(k)
                            .is_some_and(|vy| semantically_eq_depth(vx, vy, depth + 1))
                    });
            }
            for (k, vy) in ys {
                let Some(vx) = map_x.remove(k.as_str()) else {
                    return false;
                };
                if !semantically_eq_depth(vx, vy, depth + 1) {
                    return false;
                }
            }
            map_x.is_empty()
        }
        _ => false,
    }
}

/// Decodes a tape key node into a UTF-8 string without requiring `__columnar`.
pub(crate) fn decode_tape_key(tape: &TreeTape<'_>, idx: usize, buf: &mut Vec<u8>) -> String {
    let Some(&kn) = tape.nodes().get(idx) else {
        return String::new();
    };
    match kn.kind() {
        Some(NodeKind::String) => {
            if (kn.flags() & node_flags::NEEDS_DECODE) == 0 {
                tape.raw_bytes(kn)
                    .map(|b| String::from_utf8_lossy(b).into_owned())
                    .unwrap_or_default()
            } else {
                tape.decode_string_lossy(kn, buf)
            }
        }
        Some(NodeKind::Null) => String::from("null"),
        Some(NodeKind::True) => String::from("true"),
        Some(NodeKind::False) => String::from("false"),
        Some(NodeKind::Int) => format!("{}", kn.lo() as i64),
        Some(NodeKind::Uint) => format!("{}", kn.lo()),
        Some(NodeKind::Float) => {
            let f = f64::from_bits(kn.lo());
            if f.is_nan() {
                String::from("NaN")
            } else if f.is_infinite() {
                String::from(if f.is_sign_negative() {
                    "-Infinity"
                } else {
                    "Infinity"
                })
            } else {
                format!("{f}")
            }
        }
        _ => tape
            .raw_bytes(kn)
            .map(|b| String::from_utf8_lossy(b).into_owned())
            .unwrap_or_default(),
    }
}

fn parse_tape_number(raw: &[u8]) -> DiffValue {
    let Ok(s) = core::str::from_utf8(raw) else {
        return DiffValue::Null;
    };
    if let Ok(i) = s.parse::<i64>() {
        return DiffValue::Int(i);
    }
    if let Ok(u) = s.parse::<u64>() {
        return DiffValue::UInt(u);
    }
    // Check if an exponential/fractional spelling is an exact integer (e.g. `1.0`, `1e2`).
    if let Some((neg, digits, exp)) = canonical_decimal(raw) {
        if digits.is_empty() {
            return DiffValue::Int(0);
        }
        if exp >= 0 && (digits.len() as i128).saturating_add(exp) <= 20 {
            let mut acc: u128 = 0;
            for &d in &digits {
                acc = acc * 10 + u128::from(d - b'0');
            }
            for _ in 0..exp {
                acc = acc.saturating_mul(10);
            }
            if neg {
                if acc <= (i64::MAX as u128) + 1 {
                    let v = if acc == (i64::MAX as u128) + 1 {
                        i64::MIN
                    } else {
                        -(acc as i64)
                    };
                    return DiffValue::Int(v);
                }
            } else if acc <= i64::MAX as u128 {
                return DiffValue::Int(acc as i64);
            } else if acc <= u64::MAX as u128 {
                return DiffValue::UInt(acc as u64);
            }
        }
    }
    s.parse::<f64>().map_or(DiffValue::Null, DiffValue::Float)
}

fn from_tape_depth(tape: &TreeTape<'_>, idx: usize, depth: usize) -> DiffValue {
    if depth >= DEFAULT_MAX_DEPTH {
        return DiffValue::Null;
    }
    let Some(&n) = tape.nodes().get(idx) else {
        return DiffValue::Null;
    };
    let mut buf = Vec::new();
    match n.kind() {
        Some(NodeKind::Null) => DiffValue::Null,
        Some(NodeKind::False) => DiffValue::Bool(false),
        Some(NodeKind::True) => DiffValue::Bool(true),
        Some(NodeKind::Int) => DiffValue::Int(n.lo() as i64),
        Some(NodeKind::Uint) => DiffValue::UInt(n.lo()),
        Some(NodeKind::Float) => DiffValue::Float(f64::from_bits(n.lo())),
        Some(NodeKind::Number) => tape.raw_bytes(n).map_or(DiffValue::Null, parse_tape_number),
        Some(NodeKind::String) => DiffValue::String(tape.decode_string_lossy(n, &mut buf)),
        Some(NodeKind::Bytes) => {
            DiffValue::Bytes(tape.raw_bytes(n).map(<[u8]>::to_vec).unwrap_or_default())
        }
        Some(NodeKind::Date32) => DiffValue::Int(i64::from(n.lo() as i32)),
        Some(NodeKind::Timestamp64) => DiffValue::Int(n.lo() as i64),
        Some(NodeKind::Decimal64) => {
            let scale = ((n.n() >> 8) & 0xFF) as i8;
            let raw = n.lo() as i64;
            if scale == 0 {
                DiffValue::Int(raw)
            } else {
                DiffValue::String(format_scaled_i128(i128::from(raw), scale))
            }
        }
        Some(NodeKind::Array) => {
            let end = idx.saturating_add(n.n() as usize).min(tape.nodes().len());
            let mut items = Vec::new();
            let mut ci = idx + 1;
            while ci < end {
                items.push(from_tape_depth(tape, ci, depth + 1));
                ci = tape.next_sibling(ci);
            }
            DiffValue::Array(items)
        }
        Some(NodeKind::Object) => {
            let end = idx.saturating_add(n.n() as usize).min(tape.nodes().len());
            let mut entries = Vec::new();
            let mut ki = idx + 1;
            while ki < end {
                let k = decode_tape_key(tape, ki, &mut buf);
                let vi = tape.next_sibling(ki);
                if vi >= end {
                    break;
                }
                entries.push((k, from_tape_depth(tape, vi, depth + 1)));
                ki = tape.next_sibling(vi);
            }
            DiffValue::Object(entries)
        }
        Some(NodeKind::Text | NodeKind::Attr) => DiffValue::String(
            tape.raw_bytes(n)
                .map(|b| String::from_utf8_lossy(b).into_owned())
                .unwrap_or_default(),
        ),
        Some(NodeKind::Document) => {
            let end = idx.saturating_add(n.n() as usize).min(tape.nodes().len());
            let mut cur = idx + 1;
            while cur < end {
                if tape.nodes()[cur].kind() == Some(NodeKind::Element) {
                    let tag = tape
                        .nodes()
                        .get(cur + 1)
                        .and_then(|tn| tape.raw_bytes(*tn))
                        .map(|b| String::from_utf8_lossy(b).into_owned())
                        .unwrap_or_default();
                    let elem = element_from_tape(tape, cur, depth + 1);
                    return DiffValue::Object(alloc::vec![(tag, elem)]);
                }
                cur = tape.next_sibling(cur);
            }
            DiffValue::Null
        }
        Some(NodeKind::Element) => element_from_tape(tape, idx, depth),
        _ => DiffValue::Null,
    }
}

fn element_from_tape(tape: &TreeTape<'_>, idx: usize, depth: usize) -> DiffValue {
    if depth >= DEFAULT_MAX_DEPTH {
        return DiffValue::Null;
    }
    let end = idx
        .saturating_add(tape.nodes()[idx].n() as usize)
        .min(tape.nodes().len());
    let mut attrs: Vec<(String, DiffValue)> = Vec::new();
    let mut children: Vec<(String, Vec<usize>)> = Vec::new();
    let mut all_text = String::new();
    let mut non_ws_text = String::new();
    let mut buf = Vec::new();
    let mut cur = idx + 2;
    while cur < end {
        let cn = tape.nodes()[cur];
        match cn.kind() {
            Some(NodeKind::String) if cn.role() == Some(NodeRole::Key) => {
                if cur + 1 < end && tape.nodes()[cur + 1].kind() == Some(NodeKind::Attr) {
                    let mut k = String::from("@");
                    k.push_str(&tape.decode_string_lossy(cn, &mut buf));
                    let v = tape
                        .raw_bytes(tape.nodes()[cur + 1])
                        .map(|b| String::from_utf8_lossy(b).into_owned())
                        .unwrap_or_default();
                    attrs.push((k, DiffValue::String(v)));
                }
                cur += 2;
            }
            Some(NodeKind::Element) => {
                let tag = tape
                    .nodes()
                    .get(cur + 1)
                    .and_then(|tn| tape.raw_bytes(*tn))
                    .map(|b| String::from_utf8_lossy(b).into_owned())
                    .unwrap_or_default();
                if let Some((_, list)) = children.iter_mut().find(|(t, _)| *t == tag) {
                    list.push(cur);
                } else {
                    children.push((tag, alloc::vec![cur]));
                }
                cur = tape.next_sibling(cur);
            }
            Some(NodeKind::Text) => {
                if let Some(b) = tape.raw_bytes(cn) {
                    let s = String::from_utf8_lossy(b);
                    all_text.push_str(&s);
                    if !cn.is_ws_only() {
                        non_ws_text.push_str(&s);
                    }
                }
                cur += 1;
            }
            _ => cur = tape.next_sibling(cur),
        }
    }
    if attrs.is_empty() && children.is_empty() {
        return DiffValue::String(all_text);
    }
    let mut fields =
        Vec::with_capacity(attrs.len() + children.len() + usize::from(!non_ws_text.is_empty()));
    fields.extend(attrs);
    if !non_ws_text.is_empty() {
        fields.push((String::from("#text"), DiffValue::String(non_ws_text)));
    }
    for (tag, indices) in children {
        let val = if indices.len() == 1 {
            element_from_tape(tape, indices[0], depth + 1)
        } else {
            DiffValue::Array(
                indices
                    .into_iter()
                    .map(|ci| element_from_tape(tape, ci, depth + 1))
                    .collect(),
            )
        };
        fields.push((tag, val));
    }
    DiffValue::Object(fields)
}

fn format_scaled_i128(value: i128, scale: i8) -> String {
    let neg = value < 0;
    let digits = format!("{}", value.unsigned_abs());
    let mut out = String::new();
    if neg {
        out.push('-');
    }
    if scale > 0 {
        let s = scale as usize;
        if digits.len() <= s {
            out.push_str("0.");
            for _ in 0..(s - digits.len()) {
                out.push('0');
            }
            out.push_str(&digits);
        } else {
            let split = digits.len() - s;
            out.push_str(&digits[..split]);
            out.push('.');
            out.push_str(&digits[split..]);
        }
    } else {
        out.push_str(&digits);
        for _ in 0..(scale.unsigned_abs() as usize) {
            out.push('0');
        }
    }
    out
}

fn to_value_spec_depth(val: &DiffValue, depth: usize) -> Result<ValueSpec, PatchError> {
    if depth >= DEFAULT_MAX_DEPTH {
        return Err(PatchError::DepthExceeded);
    }
    match val {
        DiffValue::Null => Ok(ValueSpec::Null),
        DiffValue::Bool(b) => Ok(ValueSpec::Bool(*b)),
        DiffValue::Int(i) => Ok(ValueSpec::Int(*i)),
        DiffValue::UInt(u) => {
            if let Ok(i) = i64::try_from(*u) {
                Ok(ValueSpec::Int(i))
            } else {
                Ok(ValueSpec::Raw(format!("{u}")))
            }
        }
        DiffValue::Float(f) => Ok(ValueSpec::Float(*f)),
        DiffValue::String(s) => Ok(ValueSpec::String(s.clone())),
        DiffValue::Bytes(_) => Err(PatchError::UnspellableValue(
            "binary bytes cannot be lowered to text CST ValueSpec",
        )),
        DiffValue::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(to_value_spec_depth(item, depth + 1)?);
            }
            Ok(ValueSpec::Array(out))
        }
        DiffValue::Object(entries) => {
            let mut out = Vec::with_capacity(entries.len());
            for (k, v) in entries {
                out.push((k.clone(), to_value_spec_depth(v, depth + 1)?));
            }
            Ok(ValueSpec::Object(out))
        }
    }
}

#[cfg(feature = "__columnar")]
fn from_scalar_depth(val: &crate::model::columnar::ScalarValue, depth: usize) -> DiffValue {
    use crate::model::columnar::ScalarValue;
    if depth >= DEFAULT_MAX_DEPTH {
        return DiffValue::Null;
    }
    match val {
        ScalarValue::Null | ScalarValue::Absent => DiffValue::Null,
        ScalarValue::Bool(b) => DiffValue::Bool(*b),
        ScalarValue::Int32(i) | ScalarValue::Date32(i) => DiffValue::Int(i64::from(*i)),
        ScalarValue::Int64(i) => DiffValue::Int(*i),
        ScalarValue::UInt64(u) => DiffValue::UInt(*u),
        ScalarValue::Int128(i) => {
            if let Ok(v) = i64::try_from(*i) {
                DiffValue::Int(v)
            } else if let Ok(v) = u64::try_from(*i) {
                DiffValue::UInt(v)
            } else {
                DiffValue::Float(*i as f64)
            }
        }
        ScalarValue::Decimal128 { value, scale, .. } => {
            if *scale == 0 {
                if let Ok(v) = i64::try_from(*value) {
                    return DiffValue::Int(v);
                }
                if let Ok(v) = u64::try_from(*value) {
                    return DiffValue::UInt(v);
                }
            }
            let s = format_scaled_i128(*value, *scale);
            parse_tape_number(s.as_bytes())
        }
        ScalarValue::Timestamp64 { ticks, .. } => DiffValue::Int(*ticks),
        ScalarValue::Float64(f) => DiffValue::Float(*f),
        ScalarValue::Utf8(s) => DiffValue::String(s.clone()),
        ScalarValue::Binary(b) | ScalarValue::Variant(b) => DiffValue::Bytes(b.clone()),
        ScalarValue::List(items) => DiffValue::Array(
            items
                .iter()
                .map(|x| from_scalar_depth(x, depth + 1))
                .collect(),
        ),
        ScalarValue::Struct(fields) => DiffValue::Object(
            fields
                .iter()
                .map(|(k, v)| (String::from(k.as_ref()), from_scalar_depth(v, depth + 1)))
                .collect(),
        ),
    }
}

#[cfg(feature = "__columnar")]
fn to_scalar_depth(val: &DiffValue, depth: usize) -> crate::model::columnar::ScalarValue {
    use crate::model::columnar::ScalarValue;
    use alloc::boxed::Box;
    if depth >= DEFAULT_MAX_DEPTH {
        return ScalarValue::Null;
    }
    match val {
        DiffValue::Null => ScalarValue::Null,
        DiffValue::Bool(b) => ScalarValue::Bool(*b),
        DiffValue::Int(i) => ScalarValue::Int64(*i),
        DiffValue::UInt(u) => ScalarValue::UInt64(*u),
        DiffValue::Float(f) => ScalarValue::Float64(*f),
        DiffValue::String(s) => ScalarValue::Utf8(s.clone()),
        DiffValue::Bytes(b) => ScalarValue::Binary(b.clone()),
        DiffValue::Array(items) => ScalarValue::List(
            items
                .iter()
                .map(|x| to_scalar_depth(x, depth + 1))
                .collect(),
        ),
        DiffValue::Object(entries) => ScalarValue::Struct(
            entries
                .iter()
                .map(|(k, v)| (Box::from(k.as_str()), to_scalar_depth(v, depth + 1)))
                .collect(),
        ),
    }
}

// ============================================================================
// JSON serialization & self-contained strict JSON parser for DiffValue
// ============================================================================

pub(crate) fn write_json_str(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use core::fmt::Write;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

pub(crate) fn write_diff_value_json(
    val: &DiffValue,
    out: &mut String,
    depth: usize,
) -> Result<(), DiffError> {
    write_diff_value_fmt(val, out, depth, true)
}

fn write_diff_value_display(val: &DiffValue, out: &mut String, depth: usize) {
    let _ = write_diff_value_fmt(val, out, depth, false);
}

fn write_diff_value_fmt(
    val: &DiffValue,
    out: &mut String,
    depth: usize,
    strict: bool,
) -> Result<(), DiffError> {
    use core::fmt::Write;
    if depth >= DEFAULT_MAX_DEPTH {
        if strict {
            return Err(DiffError::DepthExceeded);
        }
        out.push_str("...");
        return Ok(());
    }
    match val {
        DiffValue::Null => out.push_str("null"),
        DiffValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        DiffValue::Int(i) => {
            let _ = write!(out, "{i}");
        }
        DiffValue::UInt(u) => {
            let _ = write!(out, "{u}");
        }
        DiffValue::Float(f) => {
            if !f.is_finite() {
                if strict {
                    return Err(DiffError::UnspellableValue(
                        "non-finite float cannot be serialized to strict JSON",
                    ));
                }
                if f.is_nan() {
                    out.push_str("NaN");
                } else if f.is_sign_negative() {
                    out.push_str("-Infinity");
                } else {
                    out.push_str("Infinity");
                }
            } else if *f == 0.0 {
                out.push('0');
            } else {
                let _ = write!(out, "{f}");
            }
        }
        DiffValue::String(s) => write_json_str(s, out),
        DiffValue::Bytes(b) => {
            if strict {
                return Err(DiffError::UnspellableValue(
                    "raw binary bytes cannot be serialized to strict JSON",
                ));
            }
            out.push_str("\"0x");
            for byte in b {
                let _ = write!(out, "{byte:02x}");
            }
            out.push('"');
        }
        DiffValue::Array(items) => {
            out.push('[');
            let sep = if strict { "," } else { ", " };
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(sep);
                }
                write_diff_value_fmt(item, out, depth + 1, strict)?;
            }
            out.push(']');
        }
        DiffValue::Object(entries) => {
            out.push('{');
            let (sep, colon) = if strict { (",", ":") } else { (", ", ": ") };
            for (i, (k, v)) in entries.iter().enumerate() {
                if i > 0 {
                    out.push_str(sep);
                }
                write_json_str(k, out);
                out.push_str(colon);
                write_diff_value_fmt(v, out, depth + 1, strict)?;
            }
            out.push('}');
        }
    }
    Ok(())
}

/// Minimal strict RFC 8259 JSON parser producing [`DiffValue`] (works in `no_std + alloc` even
/// when `fmt-json` is disabled).
pub(crate) fn parse_json_value(input: &[u8]) -> Result<DiffValue, PatchError> {
    let mut p = JsonParser {
        bytes: input,
        pos: 0,
    };
    p.skip_ws();
    let val = p.parse_value(0)?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err(PatchError::InvalidPatchJson {
            message: format!("trailing byte at offset {}", p.pos),
        });
    }
    Ok(val)
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn err(&self, msg: &str) -> PatchError {
        PatchError::InvalidPatchJson {
            message: format!("{msg} at byte {}", self.pos),
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<DiffValue, PatchError> {
        if depth >= DEFAULT_MAX_DEPTH {
            return Err(PatchError::DepthExceeded);
        }
        self.skip_ws();
        let Some(&b) = self.bytes.get(self.pos) else {
            return Err(self.err("unexpected end of JSON"));
        };
        match b {
            b'n' => {
                if self.bytes[self.pos..].starts_with(b"null") {
                    self.pos += 4;
                    Ok(DiffValue::Null)
                } else {
                    Err(self.err("invalid literal"))
                }
            }
            b't' => {
                if self.bytes[self.pos..].starts_with(b"true") {
                    self.pos += 4;
                    Ok(DiffValue::Bool(true))
                } else {
                    Err(self.err("invalid literal"))
                }
            }
            b'f' => {
                if self.bytes[self.pos..].starts_with(b"false") {
                    self.pos += 5;
                    Ok(DiffValue::Bool(false))
                } else {
                    Err(self.err("invalid literal"))
                }
            }
            b'"' => self.parse_string().map(DiffValue::String),
            b'[' => self.parse_array(depth),
            b'{' => self.parse_object(depth),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(self.err("unexpected byte")),
        }
    }

    fn parse_string(&mut self) -> Result<String, PatchError> {
        self.pos += 1; // consume '"'
        let start = self.pos;
        let mut has_escape = false;
        while let Some(&b) = self.bytes.get(self.pos) {
            if b == b'"' {
                let raw = &self.bytes[start..self.pos];
                self.pos += 1;
                if !has_escape {
                    let s = core::str::from_utf8(raw).map_err(|_| self.err("invalid UTF-8"))?;
                    return Ok(String::from(s));
                }
                let mut decoded = Vec::with_capacity(raw.len());
                crate::model::unescape_json_string_append(raw, &mut decoded)
                    .map_err(|_| self.err("invalid JSON string escape"))?;
                let s = String::from_utf8(decoded).map_err(|_| self.err("invalid UTF-8"))?;
                return Ok(s);
            }
            if b == b'\\' {
                has_escape = true;
                self.pos += 2;
                continue;
            }
            if b < 0x20 {
                return Err(self.err("unescaped control character in string"));
            }
            self.pos += 1;
        }
        Err(self.err("unterminated string"))
    }

    fn parse_number(&mut self) -> Result<DiffValue, PatchError> {
        let start = self.pos;
        if self.bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        match self.bytes.get(self.pos) {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while self.bytes.get(self.pos).is_some_and(u8::is_ascii_digit) {
                    self.pos += 1;
                }
            }
            _ => return Err(self.err("invalid number")),
        }
        if self.bytes.get(self.pos) == Some(&b'.') {
            self.pos += 1;
            if !self.bytes.get(self.pos).is_some_and(u8::is_ascii_digit) {
                return Err(self.err("missing fractional digits"));
            }
            while self.bytes.get(self.pos).is_some_and(u8::is_ascii_digit) {
                self.pos += 1;
            }
        }
        if matches!(self.bytes.get(self.pos), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.bytes.get(self.pos), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !self.bytes.get(self.pos).is_some_and(u8::is_ascii_digit) {
                return Err(self.err("missing exponent digits"));
            }
            while self.bytes.get(self.pos).is_some_and(u8::is_ascii_digit) {
                self.pos += 1;
            }
        }
        Ok(parse_tape_number(&self.bytes[start..self.pos]))
    }

    fn parse_array(&mut self, depth: usize) -> Result<DiffValue, PatchError> {
        self.pos += 1; // consume '['
        self.skip_ws();
        let mut items = Vec::new();
        if self.bytes.get(self.pos) == Some(&b']') {
            self.pos += 1;
            return Ok(DiffValue::Array(items));
        }
        loop {
            items.push(self.parse_value(depth + 1)?);
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(DiffValue::Array(items));
                }
                _ => return Err(self.err("expected ',' or ']' in array")),
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<DiffValue, PatchError> {
        self.pos += 1; // consume '{'
        self.skip_ws();
        let mut entries = Vec::new();
        if self.bytes.get(self.pos) == Some(&b'}') {
            self.pos += 1;
            return Ok(DiffValue::Object(entries));
        }
        loop {
            self.skip_ws();
            if self.bytes.get(self.pos) != Some(&b'"') {
                return Err(self.err("expected string key in object"));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.bytes.get(self.pos) != Some(&b':') {
                return Err(self.err("expected ':' after object key"));
            }
            self.pos += 1;
            let val = self.parse_value(depth + 1)?;
            entries.push((key, val));
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(DiffValue::Object(entries));
                }
                _ => return Err(self.err("expected ',' or '}' in object")),
            }
        }
    }
}
