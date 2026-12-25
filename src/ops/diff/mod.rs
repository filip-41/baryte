//! Sub-quadratic semantic & columnar diff, RFC 6902 / lossless CST patch application, and
//! guarded semistructured 3-way CST merge (`no_std + alloc`, `#![forbid(unsafe_code)]`).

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
mod tape;

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::{format, string::String, vec, vec::Vec};
use core::{cmp::Ordering, fmt};

use crate::model::columnar::hash::{
    cmp_i64_f64, cmp_u64_f64, hash_bytes, mersenne_residue_f64, mersenne_residue_i64,
    mersenne_residue_u64, mix64,
};
use crate::model::cst::{driver::ValueSpec, helpers::canonical_decimal, layout::EditError};
use crate::model::write::{
    format_decimal128, write_f64_display_bytes, write_i64_bytes, write_json_escaped_str_sink,
    write_u64_bytes,
};
use crate::model::{Node, NodeKind, NodeRole, TreeTape, node_flags};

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
pub use patch::{
    DEFAULT_MAX_PATCH_NODES, PatchOptions, apply_patch_cst, apply_patch_to_session,
    apply_patch_to_session_with_options, apply_patch_value, apply_patch_value_with_options,
};
#[cfg(feature = "__columnar")]
pub use semantic::diff_scalars;
pub use semantic::{diff_tapes, diff_to_json_patch, diff_values, parse_json_patch};

/// Default maximum container nesting depth for diff, patch, and merge traversals.
pub const DEFAULT_MAX_DEPTH: usize = 1024;
/// Default Myers edit-distance cutoff before switching to Patience/Histogram LCS.
pub const DEFAULT_MAX_MYERS_EDITS: usize = 128;

/// Format-neutral owned semantic value used across [`DiffOp`], patching, and 3-way merge.
#[derive(Debug, Clone)]
pub enum DiffValue {
    /// Null literal.
    Null,
    /// Boolean literal.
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

impl Drop for DiffValue {
    fn drop(&mut self) {
        let mut stack = match self {
            Self::Array(xs) if !xs.is_empty() => core::mem::take(xs),
            Self::Object(es) if !es.is_empty() => {
                core::mem::take(es).into_iter().map(|(_, v)| v).collect()
            }
            _ => return,
        };
        while let Some(mut val) = stack.pop() {
            match &mut val {
                Self::Array(xs) => stack.append(xs),
                Self::Object(es) => stack.extend(es.drain(..).map(|(_, v)| v)),
                _ => {}
            }
        }
    }
}

impl PartialEq for DiffValue {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.semantically_eq(other)
    }
}

impl DiffValue {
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
        from_tape_depth(tape, idx, 0, DEFAULT_MAX_DEPTH).unwrap_or(Self::Null)
    }
    /// Converts this value into a CST [`ValueSpec`].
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
    /// Semantic equality across numeric encodings, `-0.0 == +0.0`, canonical `NaN == NaN`,
    /// and last-key-wins order-insensitive object comparison.
    #[must_use]
    pub fn semantically_eq(&self, other: &Self) -> bool {
        semantically_eq_iter(self, other)
    }
    /// Computes a deterministic seeded 64-bit content hash consistent with [`Self::semantically_eq`].
    #[must_use]
    pub fn content_hash(&self, seed: u64) -> u64 {
        content_hash_depth(self, seed, 0)
    }
    #[must_use]
    pub(crate) fn to_display_json(&self) -> String {
        let mut out = Vec::new();
        let _ = write_diff_value_fmt(self, &mut out, 0, false);
        String::from_utf8(out).unwrap_or_default()
    }
    pub(crate) fn to_key_string(&self) -> String {
        match self {
            Self::String(s) => s.clone(),
            other => other.to_display_json(),
        }
    }
    /// Looks up an object field by key name (last occurrence wins if duplicates exist).
    #[must_use]
    pub fn get_field(&self, key: &str) -> Option<&Self> {
        match self {
            Self::Object(es) => es.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    pub(crate) fn get_path(&self, segs: &[String], path: &str) -> Result<&Self, PatchError> {
        let mut cur = self;
        for seg in segs {
            cur = match cur {
                Self::Object(_) => cur
                    .get_field(seg)
                    .ok_or_else(|| PatchError::NotFound { path: path.into() })?,
                Self::Array(xs) => parse_rfc6901_index(seg)
                    .and_then(|i| xs.get(i))
                    .ok_or_else(|| PatchError::IndexOutOfBounds { path: path.into() })?,
                _ => return Err(PatchError::NotFound { path: path.into() }),
            };
        }
        Ok(cur)
    }
}

/// Single structural diff or RFC 6902 JSON Patch operation.
#[derive(Debug, Clone, PartialEq)]
pub enum DiffOp {
    /// Adds a value at RFC 6901 JSON Pointer `path`.
    Add {
        /// Destination pointer.
        path: String,
        /// Value to insert.
        value: DiffValue,
    },
    /// Removes the value at RFC 6901 JSON Pointer `path`.
    Remove {
        /// Target pointer.
        path: String,
    },
    /// Replaces the existing value at RFC 6901 JSON Pointer `path`.
    Replace {
        /// Target pointer.
        path: String,
        /// Previous value when known.
        old_value: Option<DiffValue>,
        /// Replacement value.
        value: DiffValue,
    },
    /// Moves a value from RFC 6901 pointer `from` to `path`.
    Move {
        /// Source pointer.
        from: String,
        /// Destination pointer.
        path: String,
    },
    /// Copies the value at RFC 6901 pointer `from` to `path`.
    Copy {
        /// Source pointer.
        from: String,
        /// Destination pointer.
        path: String,
    },
    /// Asserts that the value at RFC 6901 pointer `path` equals `value`.
    Test {
        /// Target pointer.
        path: String,
        /// Expected value.
        value: DiffValue,
    },
}

impl DiffOp {
    #[inline]
    pub(crate) fn path(&self) -> &str {
        match self {
            Self::Add { path, .. }
            | Self::Remove { path }
            | Self::Replace { path, .. }
            | Self::Move { path, .. }
            | Self::Copy { path, .. }
            | Self::Test { path, .. } => path,
        }
    }
}

/// Options controlling semantic and cross-format [`diff_tapes`] / [`diff_values`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiffOptions<'a> {
    /// Optional primary-key field name for `O(N)` object-array matching.
    pub array_key: Option<&'a str>,
    /// Enable content-hash move detection.
    pub detect_moves: bool,
    /// Maximum Myers edit distance before falling back to Patience/Histogram LCS.
    pub max_myers_edits: usize,
    /// Maximum container nesting depth.
    pub max_depth: usize,
    /// Seed for content hashing (`0` uses a deterministic built-in seed).
    pub seed: u64,
    /// Optional upper bound on emitted operations.
    pub max_ops: Option<usize>,
    /// Populate [`DiffOp::Replace::old_value`] (set `false` to skip materializing old values).
    pub include_old_values: bool,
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
            include_old_values: true,
        }
    }
}

/// Error returned by semantic or columnar diff operations.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum DiffError {
    /// Document nesting exceeded [`DiffOptions::max_depth`].
    DepthExceeded,
    /// Value cannot be serialized into strict RFC 6902 JSON.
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
            Self::UnspellableValue(m) => write!(f, "value cannot be serialized to JSON: {m}"),
            Self::InvalidColumn { message } => write!(f, "invalid columnar diff schema: {message}"),
            Self::DuplicateKey { row } => write!(f, "duplicate primary key at row {row}"),
        }
    }
}
impl core::error::Error for DiffError {}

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
        /// Target pointer.
        path: String,
    },
    /// Invalid operation target.
    InvalidTarget {
        /// Target pointer.
        path: String,
        /// Explanation.
        reason: &'static str,
    },
    /// Array index is out of bounds or invalid.
    IndexOutOfBounds {
        /// Target pointer.
        path: String,
    },
    /// RFC 6902 `test` operation failed.
    TestFailed {
        /// Target pointer.
        path: String,
    },
    /// Value cannot be converted into the target CST format.
    UnspellableValue(&'static str),
    /// Nesting depth exceeded during patch conversion or application.
    DepthExceeded,
    /// Cumulative node/memory budget exceeded.
    BudgetExceeded,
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
            Self::UnspellableValue(m) => write!(f, "unspellable patch value: {m}"),
            Self::DepthExceeded => f.write_str("maximum patch nesting depth exceeded"),
            Self::BudgetExceeded => f.write_str("patch node budget exceeded"),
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
        /// Revision where the duplicate was found.
        revision: &'static str,
        /// Container pointer.
        path: String,
        /// Duplicate normalized key name.
        key: String,
    },
    /// YAML anchor, alias, or merge-key (`<<`) safety guard refused silent unsharing.
    YamlAnchorGuard {
        /// Affected pointer.
        path: String,
        /// Reason explaining the refusal.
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

// Shared O(1) open-addressing hash table & primary-key index

const EMPTY_SLOT: u32 = u32::MAX;

/// Flat open-addressing hash table supporting unique lookups and `O(1)` FIFO duplicate chaining.
pub(crate) struct IndexTable {
    mask: usize,
    slots: Vec<(u64, u32)>,
    queue: Vec<(u32, u32)>,
    next: Vec<u32>,
}

impl IndexTable {
    pub(crate) fn new(expected_keys: usize, fifo_cap: usize) -> Self {
        let cap = expected_keys
            .saturating_mul(2)
            .max(16)
            .checked_next_power_of_two()
            .unwrap_or(1usize << (usize::BITS - 1));
        Self {
            mask: cap - 1,
            slots: vec![(0, EMPTY_SLOT); cap],
            queue: vec![(EMPTY_SLOT, EMPTY_SLOT); if fifo_cap > 0 { cap } else { 0 }],
            next: vec![EMPTY_SLOT; fifo_cap],
        }
    }
    #[inline]
    fn probe(&self, hash: u64, mut eq: impl FnMut(usize) -> bool) -> (usize, bool) {
        let mut s = (hash as usize) & self.mask;
        loop {
            let (sh, rep) = self.slots[s];
            if rep == EMPTY_SLOT || (sh == hash && eq(rep as usize)) {
                return (s, rep != EMPTY_SLOT);
            }
            s = (s + 1) & self.mask;
        }
    }
    pub(crate) fn insert_unique(
        &mut self,
        idx: usize,
        h: u64,
        eq: impl FnMut(usize) -> bool,
    ) -> bool {
        let (s, found) = self.probe(h, eq);
        if !found {
            self.slots[s] = (h, idx as u32);
        }
        !found
    }
    pub(crate) fn insert_fifo(
        &mut self,
        idx: usize,
        h: u64,
        eq: impl FnMut(usize) -> bool,
    ) -> bool {
        let (id, (s, found)) = (idx as u32, self.probe(h, eq));
        if !found {
            (self.slots[s], self.queue[s]) = ((h, id), (id, id));
        } else {
            (self.next[self.queue[s].1 as usize], self.queue[s].1) = (id, id);
        }
        !found
    }
    pub(crate) fn get(&self, h: u64, eq: impl FnMut(usize) -> bool) -> Option<usize> {
        let (s, found) = self.probe(h, eq);
        found.then(|| self.slots[s].1 as usize)
    }
    pub(crate) fn pop_fifo(&mut self, h: u64, eq: impl FnMut(usize) -> bool) -> Option<usize> {
        let (s, found) = self.probe(h, eq);
        let head = found
            .then(|| self.queue[s].0)
            .filter(|&x| x != EMPTY_SLOT)?;
        self.queue[s].0 = self.next[head as usize];
        Some(head as usize)
    }
}

/// `O(N)` unique scalar primary-key index over object arrays, shared by diff & 3-way merge.
pub(crate) struct KeyedIndex<K> {
    pub(crate) keys: Vec<(K, u64)>,
    table: IndexTable,
}

impl<K: Copy> KeyedIndex<K> {
    pub(crate) fn build_with<'a, T>(
        items: &'a [T],
        mut key_of: impl FnMut(&'a T) -> Option<(K, u64)>,
        mut eq: impl FnMut(K, K) -> bool,
    ) -> Option<Self> {
        let (mut keys, mut table) = (
            Vec::<(K, u64)>::with_capacity(items.len()),
            IndexTable::new(items.len(), 0),
        );
        for (idx, item) in items.iter().enumerate() {
            let (kv, h) = key_of(item)?;
            if !table.insert_unique(idx, h, |p| eq(keys[p].0, kv)) {
                return None;
            }
            keys.push((kv, h));
        }
        Some(Self { keys, table })
    }
    #[inline]
    pub(crate) fn find_with(&self, hash: u64, mut eq: impl FnMut(K) -> bool) -> Option<usize> {
        self.table.get(hash, |p| eq(self.keys[p].0))
    }
}

// RFC 6901 JSON Pointer utilities

/// Appends one RFC 6901-escaped segment (`~` -> `~0`, `/` -> `~1`) onto `pointer`.
pub fn push_pointer_segment(pointer: &mut String, seg: &str) {
    pointer.push('/');
    if seg.bytes().any(|b| b == b'~' || b == b'/') {
        for ch in seg.chars() {
            match ch {
                '~' => pointer.push_str("~0"),
                '/' => pointer.push_str("~1"),
                c => pointer.push(c),
            }
        }
    } else {
        pointer.push_str(seg);
    }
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
    let mut out = String::from(parent);
    push_pointer_segment(&mut out, seg);
    out
}

/// Decodes an RFC 6901 JSON Pointer string into unescaped reference tokens.
pub fn decode_pointer(pointer: &str) -> Result<Vec<String>, PatchError> {
    let bad = || PatchError::InvalidPointer {
        pointer: pointer.into(),
    };
    if pointer.is_empty() {
        return Ok(Vec::new());
    }
    pointer
        .strip_prefix('/')
        .ok_or_else(bad)?
        .split('/')
        .map(|raw| {
            if !raw.contains('~') {
                return Ok(String::from(raw));
            }
            let (mut seg, mut chars) = (String::with_capacity(raw.len()), raw.chars());
            while let Some(ch) = chars.next() {
                seg.push(if ch == '~' {
                    match chars.next() {
                        Some('0') => '~',
                        Some('1') => '/',
                        _ => return Err(bad()),
                    }
                } else {
                    ch
                });
            }
            Ok(seg)
        })
        .collect()
}

pub(crate) fn parse_rfc6901_index(seg: &str) -> Option<usize> {
    if seg.is_empty()
        || (seg.len() > 1 && seg.starts_with('0'))
        || !seg.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    seg.parse().ok()
}

// Canonical numeric equality, iterative semantic equality, and content hashing

pub(crate) const HASH_TAG_NULL: u64 = 0x1111_2222_3333_4444;
pub(crate) const HASH_TAG_BOOL: u64 = 0x2222_3333_4444_5555;
pub(crate) const HASH_TAG_NUM: u64 = 0x3333_4444_5555_6666;
const HASH_TAG_NAN: u64 = 0x4444_5555_6666_7777;
const HASH_TAG_POS_INF: u64 = 0x5555_6666_7777_8888;
const HASH_TAG_NEG_INF: u64 = 0x6666_7777_8888_9999;
pub(crate) const HASH_TAG_STR: u64 = 0x7777_8888_9999_aaaa;
const HASH_TAG_BYTES: u64 = 0x8888_9999_aaaa_bbbb;
pub(crate) const HASH_TAG_ARR: u64 = 0x9999_aaaa_bbbb_cccc;
pub(crate) const HASH_TAG_OBJ: u64 = 0xaaaa_bbbb_cccc_dddd;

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
        DiffValue::Int(v) => mix64(mersenne_residue_i64(*v) ^ seed ^ HASH_TAG_NUM),
        DiffValue::UInt(v) => mix64(mersenne_residue_u64(*v) ^ seed ^ HASH_TAG_NUM),
        DiffValue::Float(v) => match mersenne_residue_f64(*v) {
            Some(r) => mix64(r ^ seed ^ HASH_TAG_NUM),
            None if v.is_nan() => mix64(seed ^ HASH_TAG_NAN),
            None if v.is_sign_negative() => mix64(seed ^ HASH_TAG_NEG_INF),
            None => mix64(seed ^ HASH_TAG_POS_INF),
        },
        DiffValue::String(s) => mix64(hash_bytes(s.as_bytes(), seed) ^ HASH_TAG_STR),
        DiffValue::Bytes(b) => mix64(hash_bytes(b.as_slice(), seed) ^ HASH_TAG_BYTES),
        DiffValue::Array(items) => items.iter().enumerate().fold(
            mix64(seed ^ HASH_TAG_ARR ^ (items.len() as u64)),
            |acc, (i, it)| {
                mix64(acc.wrapping_add(
                    content_hash_depth(it, seed, depth + 1)
                        ^ ((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)),
                ))
            },
        ),
        DiffValue::Object(es) => {
            let (mut d, mut sum, mut seen) = (0u64, 0u64, (es.len() > 8).then(BTreeSet::new));
            for (ri, (k, v)) in es.iter().rev().enumerate() {
                if seen.as_mut().map_or_else(
                    || !es[es.len() - ri..].iter().any(|(k2, _)| k2 == k),
                    |s| s.insert(k.as_str()),
                ) {
                    d += 1;
                    sum = sum.wrapping_add(mix64(
                        hash_bytes(k.as_bytes(), seed)
                            ^ mix64(content_hash_depth(v, seed, depth + 1)),
                    ));
                }
            }
            mix64(mix64(seed ^ HASH_TAG_OBJ ^ d).wrapping_add(sum))
        }
    }
}

fn semantically_eq_iter(a: &DiffValue, b: &DiffValue) -> bool {
    let mut stack = vec![(a, b)];
    while let Some((lhs, rhs)) = stack.pop() {
        match (lhs, rhs) {
            (DiffValue::Null, DiffValue::Null) => {}
            (DiffValue::Bool(x), DiffValue::Bool(y)) if x == y => {}
            (DiffValue::Int(x), DiffValue::Int(y)) if x == y => {}
            (DiffValue::UInt(x), DiffValue::UInt(y)) if x == y => {}
            (DiffValue::Int(x), DiffValue::UInt(y)) | (DiffValue::UInt(y), DiffValue::Int(x))
                if *x >= 0 && (*x as u64) == *y => {}
            (DiffValue::Int(x), DiffValue::Float(y)) | (DiffValue::Float(y), DiffValue::Int(x))
                if cmp_i64_f64(*x, *y) == Some(Ordering::Equal) => {}
            (DiffValue::UInt(x), DiffValue::Float(y))
            | (DiffValue::Float(y), DiffValue::UInt(x))
                if cmp_u64_f64(*x, *y) == Some(Ordering::Equal) => {}
            (DiffValue::Float(x), DiffValue::Float(y)) if eq_f64_canonical(*x, *y) => {}
            (DiffValue::String(x), DiffValue::String(y)) if x == y => {}
            (DiffValue::Bytes(x), DiffValue::Bytes(y)) if x == y => {}
            (DiffValue::Array(xs), DiffValue::Array(ys)) if xs.len() == ys.len() => {
                stack.extend(xs.iter().zip(ys))
            }
            (DiffValue::Object(xs), DiffValue::Object(ys)) => {
                if xs.len() == ys.len()
                    && xs.len() <= 8
                    && xs.iter().zip(ys).all(|((kx, _), (ky, _))| kx == ky)
                    && (1..xs.len()).all(|i| !xs[..i].iter().any(|(k, _)| k == &xs[i].0))
                {
                    stack.extend(xs.iter().zip(ys).map(|((_, vx), (_, vy))| (vx, vy)));
                    continue;
                }
                let mx: BTreeMap<_, _> = xs.iter().map(|(k, v)| (k.as_str(), v)).collect();
                let my: BTreeMap<_, _> = ys.iter().map(|(k, v)| (k.as_str(), v)).collect();
                if mx.len() != my.len() {
                    return false;
                }
                for (k, vx) in mx {
                    let Some(&vy) = my.get(k) else { return false };
                    stack.push((vx, vy));
                }
            }
            _ => return false,
        }
    }
    true
}

// TreeTape / ValueSpec / ScalarValue conversions

#[inline]
fn raw_node_str(tape: &TreeTape<'_>, n: Node) -> String {
    tape.raw_bytes(n)
        .map(|b| String::from_utf8_lossy(b).into_owned())
        .unwrap_or_default()
}
#[inline]
fn elem_tag(tape: &TreeTape<'_>, idx: usize) -> String {
    tape.nodes()
        .get(idx + 1)
        .map(|&tn| raw_node_str(tape, tn))
        .unwrap_or_default()
}

fn parse_tape_number(raw: &[u8]) -> Option<DiffValue> {
    let s = core::str::from_utf8(raw).ok()?;
    if let Ok(i) = s.parse::<i64>() {
        return Some(DiffValue::Int(i));
    }
    if let Ok(u) = s.parse::<u64>() {
        return Some(DiffValue::UInt(u));
    }
    if let Some((neg, digits, exp)) = canonical_decimal(raw) {
        if digits.is_empty() {
            return Some(DiffValue::Int(0));
        }
        if exp >= 0
            && (digits.len() as i128).saturating_add(exp) <= 20
            && let Some(acc) = 10u128.checked_pow(exp as u32).and_then(|p| {
                digits
                    .iter()
                    .fold(0u128, |a, &d| a * 10 + u128::from(d - b'0'))
                    .checked_mul(p)
            })
        {
            let sv = if neg {
                (acc as i128).wrapping_neg()
            } else {
                acc as i128
            };
            if let Ok(i) = i64::try_from(sv) {
                return Some(DiffValue::Int(i));
            }
            if !neg && let Ok(u) = u64::try_from(acc) {
                return Some(DiffValue::UInt(u));
            }
        }
    }
    s.parse::<f64>().ok().map(DiffValue::Float)
}

pub(crate) fn from_tape_depth(
    tape: &TreeTape<'_>,
    idx: usize,
    depth: usize,
    max_depth: usize,
) -> Result<DiffValue, ()> {
    if depth > max_depth {
        return Err(());
    }
    let Some(&n) = tape.nodes().get(idx) else {
        return Ok(DiffValue::Null);
    };
    let mut buf = Vec::new();
    let end = idx.saturating_add(n.n() as usize).min(tape.nodes().len());
    Ok(match n.kind() {
        Some(NodeKind::False | NodeKind::True) => DiffValue::Bool(n.kind() == Some(NodeKind::True)),
        Some(NodeKind::Int | NodeKind::Timestamp64) => DiffValue::Int(n.lo() as i64),
        Some(NodeKind::Date32) => DiffValue::Int(i64::from(n.lo() as i32)),
        Some(NodeKind::Uint) => DiffValue::UInt(n.lo()),
        Some(NodeKind::Float) => DiffValue::Float(f64::from_bits(n.lo())),
        Some(NodeKind::Number) => tape
            .raw_bytes(n)
            .and_then(parse_tape_number)
            .unwrap_or(DiffValue::Null),
        Some(NodeKind::String) => DiffValue::String(tape.decode_string_lossy(n, &mut buf)),
        Some(NodeKind::Bytes) => {
            DiffValue::Bytes(tape.raw_bytes(n).map(<[u8]>::to_vec).unwrap_or_default())
        }
        Some(NodeKind::Decimal64) => {
            decimal_to_diff_value(i128::from(n.lo() as i64), ((n.n() >> 8) & 0xFF) as i8)
        }
        Some(NodeKind::Text | NodeKind::Attr) => DiffValue::String(raw_node_str(tape, n)),
        Some(NodeKind::Array) => {
            let (mut items, mut ci) = (Vec::new(), idx + 1);
            while ci < end {
                items.push(from_tape_depth(tape, ci, depth + 1, max_depth)?);
                ci = tape.next_sibling(ci);
            }
            DiffValue::Array(items)
        }
        Some(NodeKind::Object) => {
            let (mut entries, mut ki) = (Vec::new(), idx + 1);
            while ki < end {
                let k = from_tape_depth(tape, ki, depth + 1, max_depth)?.to_key_string();
                let vi = tape.next_sibling(ki);
                if vi >= end {
                    break;
                }
                entries.push((k, from_tape_depth(tape, vi, depth + 1, max_depth)?));
                ki = tape.next_sibling(vi);
            }
            DiffValue::Object(entries)
        }
        Some(NodeKind::Document) => match first_doc_element(tape, idx, end) {
            Some(cur) => DiffValue::Object(vec![(
                elem_tag(tape, cur),
                element_from_tape(tape, cur, depth + 1, max_depth)?,
            )]),
            None => DiffValue::Null,
        },
        Some(NodeKind::Element) => element_from_tape(tape, idx, depth, max_depth)?,
        _ => DiffValue::Null,
    })
}

fn first_doc_element(tape: &TreeTape<'_>, idx: usize, end: usize) -> Option<usize> {
    let mut cur = idx + 1;
    while cur < end {
        if tape.nodes()[cur].kind() == Some(NodeKind::Element) {
            return Some(cur);
        }
        cur = tape.next_sibling(cur);
    }
    None
}

/// Walks a [`TreeTape`] directly along RFC 6901 `segs` and materializes only the targeted subtree.
pub(crate) fn tape_read_at(
    tape: &TreeTape<'_>,
    segs: &[String],
    full_path: &str,
    max_depth: usize,
) -> Result<DiffValue, PatchError> {
    let nf = || PatchError::NotFound {
        path: full_path.into(),
    };
    let oob = || PatchError::IndexOutOfBounds {
        path: full_path.into(),
    };
    let nodes = tape.nodes();
    if nodes.is_empty() {
        return Err(nf());
    }
    let (mut idx, mut s_i) = (0usize, 0usize);
    while s_i < segs.len() {
        if s_i > max_depth {
            return Err(PatchError::DepthExceeded);
        }
        let (seg, end) = (&segs[s_i], tape.next_sibling(idx).min(nodes.len()));
        idx = match nodes[idx].kind() {
            Some(NodeKind::Object) => {
                let (mut ki, mut found) = (idx + 1, None);
                while ki < end {
                    let vi = tape.next_sibling(ki);
                    if vi >= end {
                        break;
                    }
                    let kn = nodes[ki];
                    let hit = if kn.kind() == Some(NodeKind::String)
                        && (kn.flags() & node_flags::NEEDS_DECODE) == 0
                    {
                        tape.raw_bytes(kn) == Some(seg.as_bytes())
                    } else {
                        from_tape_depth(tape, ki, s_i + 1, max_depth)
                            .map_err(|()| PatchError::DepthExceeded)?
                            .to_key_string()
                            == *seg
                    };
                    if hit {
                        found = Some(vi);
                    }
                    ki = tape.next_sibling(vi);
                }
                found.ok_or_else(nf)?
            }
            Some(NodeKind::Array) => {
                let mut ci = idx + 1;
                for _ in 0..parse_rfc6901_index(seg).ok_or_else(oob)? {
                    if ci >= end {
                        return Err(oob());
                    }
                    ci = tape.next_sibling(ci);
                }
                (ci < end).then_some(ci).ok_or_else(oob)?
            }
            Some(NodeKind::Document) => first_doc_element(tape, idx, end)
                .filter(|&cur| elem_tag(tape, cur) == *seg)
                .ok_or_else(nf)?,
            Some(NodeKind::Element) => {
                return element_from_tape(tape, idx, s_i, max_depth)
                    .map_err(|()| PatchError::DepthExceeded)?
                    .get_path(&segs[s_i..], full_path)
                    .cloned();
            }
            _ => return Err(nf()),
        };
        s_i += 1;
    }
    from_tape_depth(tape, idx, s_i, max_depth).map_err(|()| PatchError::DepthExceeded)
}

fn element_from_tape(
    tape: &TreeTape<'_>,
    idx: usize,
    depth: usize,
    max_depth: usize,
) -> Result<DiffValue, ()> {
    if depth > max_depth {
        return Err(());
    }
    let (nodes, mut cur) = (tape.nodes(), idx + 2);
    let end = idx.saturating_add(nodes[idx].n() as usize).min(nodes.len());
    let (mut attrs, mut children, mut tag_pos) = (
        Vec::new(),
        Vec::<(String, Vec<usize>)>::new(),
        BTreeMap::new(),
    );
    let (mut all_text, mut non_ws, mut buf) = (String::new(), String::new(), Vec::new());
    while cur < end {
        let cn = nodes[cur];
        match cn.kind() {
            Some(NodeKind::String) if cn.role() == Some(NodeRole::Key) => {
                if cur + 1 < end && nodes[cur + 1].kind() == Some(NodeKind::Attr) {
                    attrs.push((
                        format!("@{}", tape.decode_string_lossy(cn, &mut buf)),
                        DiffValue::String(raw_node_str(tape, nodes[cur + 1])),
                    ));
                }
                cur += 2;
            }
            Some(NodeKind::Element) => {
                let tag = elem_tag(tape, cur);
                let pos = *tag_pos.entry(tag.clone()).or_insert_with(|| {
                    children.push((tag, Vec::new()));
                    children.len() - 1
                });
                children[pos].1.push(cur);
                cur = tape.next_sibling(cur);
            }
            Some(NodeKind::Text) => {
                if let Some(b) = tape.raw_bytes(cn) {
                    let s = String::from_utf8_lossy(b);
                    all_text.push_str(&s);
                    if !cn.is_ws_only() {
                        non_ws.push_str(&s);
                    }
                }
                cur += 1;
            }
            _ => cur = tape.next_sibling(cur),
        }
    }
    if attrs.is_empty() && children.is_empty() {
        return Ok(DiffValue::String(all_text));
    }
    if !non_ws.is_empty() {
        attrs.push((String::from("#text"), DiffValue::String(non_ws)));
    }
    for (tag, indices) in children {
        let val = match indices.as_slice() {
            [only] => element_from_tape(tape, *only, depth + 1, max_depth)?,
            many => DiffValue::Array(
                many.iter()
                    .map(|&ci| element_from_tape(tape, ci, depth + 1, max_depth))
                    .collect::<Result<Vec<_>, _>>()?,
            ),
        };
        attrs.push((tag, val));
    }
    Ok(DiffValue::Object(attrs))
}

fn decimal_to_diff_value(value: i128, scale: i8) -> DiffValue {
    if scale == 0 {
        if let Ok(v) = i64::try_from(value) {
            return DiffValue::Int(v);
        }
        if let Ok(v) = u64::try_from(value) {
            return DiffValue::UInt(v);
        }
    }
    let mut s = String::new();
    format_decimal128(value, scale, &mut s);
    DiffValue::String(s)
}

fn to_value_spec_depth(val: &DiffValue, depth: usize) -> Result<ValueSpec, PatchError> {
    if depth >= DEFAULT_MAX_DEPTH {
        return Err(PatchError::DepthExceeded);
    }
    match val {
        DiffValue::Null => Ok(ValueSpec::Null),
        DiffValue::Bool(b) => Ok(ValueSpec::Bool(*b)),
        DiffValue::Int(i) => Ok(ValueSpec::Int(*i)),
        DiffValue::UInt(u) => Ok(i64::try_from(*u)
            .map(ValueSpec::Int)
            .unwrap_or_else(|_| ValueSpec::Raw(format!("{u}")))),
        DiffValue::Float(f) => Ok(ValueSpec::Float(*f)),
        DiffValue::String(s) => Ok(ValueSpec::String(s.clone())),
        DiffValue::Bytes(_) => Err(PatchError::UnspellableValue(
            "binary bytes cannot be lowered to text CST ValueSpec",
        )),
        DiffValue::Array(xs) => xs
            .iter()
            .map(|it| to_value_spec_depth(it, depth + 1))
            .collect::<Result<Vec<_>, _>>()
            .map(ValueSpec::Array),
        DiffValue::Object(es) => es
            .iter()
            .map(|(k, v)| Ok((k.clone(), to_value_spec_depth(v, depth + 1)?)))
            .collect::<Result<Vec<_>, _>>()
            .map(ValueSpec::Object),
    }
}

#[cfg(feature = "__columnar")]
fn from_scalar_depth(val: &crate::model::columnar::ScalarValue, depth: usize) -> DiffValue {
    use crate::model::columnar::ScalarValue as SV;
    if depth >= DEFAULT_MAX_DEPTH {
        return DiffValue::Null;
    }
    match val {
        SV::Null | SV::Absent => DiffValue::Null,
        SV::Bool(b) => DiffValue::Bool(*b),
        SV::Int32(i) | SV::Date32(i) => DiffValue::Int(i64::from(*i)),
        SV::Int64(i) | SV::Timestamp64 { ticks: i, .. } => DiffValue::Int(*i),
        SV::UInt64(u) => DiffValue::UInt(*u),
        SV::Int128(i) => decimal_to_diff_value(*i, 0),
        SV::Decimal128 { value, scale, .. } => decimal_to_diff_value(*value, *scale),
        SV::Float64(f) => DiffValue::Float(*f),
        SV::Utf8(s) => DiffValue::String(s.clone()),
        SV::Binary(b) | SV::Variant(b) => DiffValue::Bytes(b.clone()),
        SV::List(xs) => {
            DiffValue::Array(xs.iter().map(|x| from_scalar_depth(x, depth + 1)).collect())
        }
        SV::Struct(fs) => DiffValue::Object(
            fs.iter()
                .map(|(k, v)| (String::from(k.as_ref()), from_scalar_depth(v, depth + 1)))
                .collect(),
        ),
    }
}

#[cfg(feature = "__columnar")]
fn to_scalar_depth(val: &DiffValue, depth: usize) -> crate::model::columnar::ScalarValue {
    use crate::model::columnar::ScalarValue as SV;
    if depth >= DEFAULT_MAX_DEPTH {
        return SV::Null;
    }
    match val {
        DiffValue::Null => SV::Null,
        DiffValue::Bool(b) => SV::Bool(*b),
        DiffValue::Int(i) => SV::Int64(*i),
        DiffValue::UInt(u) => SV::UInt64(*u),
        DiffValue::Float(f) => SV::Float64(*f),
        DiffValue::String(s) => SV::Utf8(s.clone()),
        DiffValue::Bytes(b) => SV::Binary(b.clone()),
        DiffValue::Array(xs) => {
            SV::List(xs.iter().map(|x| to_scalar_depth(x, depth + 1)).collect())
        }
        DiffValue::Object(es) => SV::Struct(
            es.iter()
                .map(|(k, v)| {
                    (
                        alloc::boxed::Box::from(k.as_str()),
                        to_scalar_depth(v, depth + 1),
                    )
                })
                .collect(),
        ),
    }
}

// JSON serialization & strict RFC 8259 JSON parser

#[inline]
pub(crate) fn write_json_str(s: &str, out: &mut Vec<u8>) {
    write_json_escaped_str_sink(s.as_bytes(), false, out);
}

pub(crate) fn write_diff_value_fmt(
    val: &DiffValue,
    out: &mut Vec<u8>,
    depth: usize,
    strict: bool,
) -> Result<(), DiffError> {
    if depth >= DEFAULT_MAX_DEPTH {
        if strict {
            return Err(DiffError::DepthExceeded);
        }
        out.extend_from_slice(b"...");
        return Ok(());
    }
    let sep: &[u8] = if strict { b"," } else { b", " };
    match val {
        DiffValue::Null => out.extend_from_slice(b"null"),
        DiffValue::Bool(b) => out.extend_from_slice(if *b { b"true" } else { b"false" }),
        DiffValue::Int(i) => write_i64_bytes(*i, out),
        DiffValue::UInt(u) => write_u64_bytes(*u, out),
        DiffValue::Float(f) if !f.is_finite() => {
            if strict {
                return Err(DiffError::UnspellableValue(
                    "non-finite float cannot be serialized to strict JSON",
                ));
            }
            out.extend_from_slice(if f.is_nan() {
                b"NaN"
            } else if f.is_sign_negative() {
                b"-Infinity"
            } else {
                b"Infinity"
            });
        }
        DiffValue::Float(f) if *f == 0.0 => out.push(b'0'),
        DiffValue::Float(f) => write_f64_display_bytes(*f, out),
        DiffValue::String(s) => write_json_str(s, out),
        DiffValue::Bytes(b) => {
            if strict {
                return Err(DiffError::UnspellableValue(
                    "raw binary bytes cannot be serialized to strict JSON",
                ));
            }
            const HEX: &[u8; 16] = b"0123456789abcdef";
            out.extend_from_slice(b"\"0x");
            for &byte in b {
                out.extend_from_slice(&[HEX[(byte >> 4) as usize], HEX[(byte & 15) as usize]]);
            }
            out.push(b'"');
        }
        DiffValue::Array(items) => {
            out.push(b'[');
            for (i, it) in items.iter().enumerate() {
                if i > 0 {
                    out.extend_from_slice(sep);
                }
                write_diff_value_fmt(it, out, depth + 1, strict)?;
            }
            out.push(b']');
        }
        DiffValue::Object(entries) => {
            out.push(b'{');
            for (i, (k, v)) in entries.iter().enumerate() {
                if i > 0 {
                    out.extend_from_slice(sep);
                }
                write_json_str(k, out);
                out.extend_from_slice(if strict { b":" } else { b": " });
                write_diff_value_fmt(v, out, depth + 1, strict)?;
            }
            out.push(b'}');
        }
    }
    Ok(())
}

pub(crate) fn parse_json_value(input: &[u8]) -> Result<DiffValue, PatchError> {
    fn ws(b: &[u8], p: &mut usize) {
        while b
            .get(*p)
            .is_some_and(|c| matches!(c, b' ' | b'\t' | b'\r' | b'\n'))
        {
            *p += 1;
        }
    }
    fn err(p: usize, msg: &str) -> PatchError {
        PatchError::InvalidPatchJson {
            message: format!("{msg} at byte {p}"),
        }
    }
    fn digits(b: &[u8], p: &mut usize) -> bool {
        let s = *p;
        while b.get(*p).is_some_and(u8::is_ascii_digit) {
            *p += 1;
        }
        *p > s
    }
    fn parse_str(b: &[u8], p: &mut usize) -> Result<String, PatchError> {
        *p += 1;
        let (start, mut esc) = (*p, false);
        while let Some(&c) = b.get(*p) {
            match c {
                b'"' => {
                    let raw = &b[start..*p];
                    *p += 1;
                    if !esc {
                        return core::str::from_utf8(raw)
                            .map(String::from)
                            .map_err(|_| err(*p, "invalid UTF-8"));
                    }
                    let mut dec = Vec::with_capacity(raw.len());
                    crate::model::unescape_json_string_append(raw, &mut dec)
                        .map_err(|_| err(*p, "invalid escape"))?;
                    return String::from_utf8(dec).map_err(|_| err(*p, "invalid UTF-8"));
                }
                b'\\' => (esc, *p) = (true, *p + 2),
                0..=0x1f => return Err(err(*p, "unescaped control character")),
                _ => *p += 1,
            }
        }
        Err(err(*p, "unterminated string"))
    }
    fn parse_val(b: &[u8], p: &mut usize, depth: usize) -> Result<DiffValue, PatchError> {
        if depth >= DEFAULT_MAX_DEPTH {
            return Err(PatchError::DepthExceeded);
        }
        ws(b, p);
        let rest = &b[*p..];
        match rest.first().copied() {
            Some(b'n') if rest.starts_with(b"null") => {
                *p += 4;
                Ok(DiffValue::Null)
            }
            Some(b't' | b'f') if rest.starts_with(b"true") || rest.starts_with(b"false") => {
                let t = rest[0] == b't';
                *p += if t { 4 } else { 5 };
                Ok(DiffValue::Bool(t))
            }
            Some(b'"') => parse_str(b, p).map(DiffValue::String),
            Some(b'[' | b'{') => {
                let (is_obj, close) = (rest[0] == b'{', if rest[0] == b'{' { b'}' } else { b']' });
                *p += 1;
                ws(b, p);
                let (mut arr, mut obj) = (Vec::new(), Vec::new());
                if b.get(*p) != Some(&close) {
                    loop {
                        ws(b, p);
                        if is_obj {
                            if b.get(*p) != Some(&b'"') {
                                return Err(err(*p, "expected string key"));
                            }
                            let k = parse_str(b, p)?;
                            ws(b, p);
                            if b.get(*p) != Some(&b':') {
                                return Err(err(*p, "expected ':'"));
                            }
                            *p += 1;
                            obj.push((k, parse_val(b, p, depth + 1)?));
                        } else {
                            arr.push(parse_val(b, p, depth + 1)?);
                        }
                        ws(b, p);
                        match b.get(*p).copied() {
                            Some(b',') => *p += 1,
                            Some(c) if c == close => break,
                            _ => return Err(err(*p, "expected ',' or closing delimiter")),
                        }
                    }
                }
                *p += 1;
                Ok(if is_obj {
                    DiffValue::Object(obj)
                } else {
                    DiffValue::Array(arr)
                })
            }
            Some(b'-' | b'0'..=b'9') => {
                let start = *p;
                *p += usize::from(b.get(*p) == Some(&b'-'));
                match b.get(*p) {
                    Some(b'0') => *p += 1,
                    Some(b'1'..=b'9') => {
                        digits(b, p);
                    }
                    _ => return Err(err(*p, "invalid number")),
                }
                if b.get(*p) == Some(&b'.') && {
                    *p += 1;
                    !digits(b, p)
                } {
                    return Err(err(*p, "missing fractional digits"));
                }
                if matches!(b.get(*p), Some(b'e' | b'E')) && {
                    *p += 1 + usize::from(matches!(b.get(*p + 1), Some(b'+' | b'-')));
                    !digits(b, p)
                } {
                    return Err(err(*p, "missing exponent digits"));
                }
                match parse_tape_number(&b[start..*p]) {
                    Some(DiffValue::Float(f)) if !f.is_finite() => {
                        Err(err(*p, "JSON number overflows finite f64"))
                    }
                    Some(v) => Ok(v),
                    None => Err(err(*p, "invalid JSON number")),
                }
            }
            _ => Err(err(*p, "unexpected byte or EOF")),
        }
    }
    let mut pos = 0;
    let val = parse_val(input, &mut pos, 0)?;
    ws(input, &mut pos);
    (pos == input.len())
        .then_some(val)
        .ok_or_else(|| err(pos, "trailing byte"))
}
