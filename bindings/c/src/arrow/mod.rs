//! Zero-dependency Apache Arrow C Data Interface & C Stream Interface structs and helpers.
//!
//! Layout and ownership semantics match the official Apache Arrow C Data Interface and
//! C Stream Interface specifications verbatim so consumers can interoperate with PyArrow,
//! DuckDB, Polars, nanoarrow, arrow-rs, and C/C++ callers without any `arrow-rs` dependency.

pub mod export;
pub mod import;
pub mod stream;

use std::ffi::{c_char, c_int, c_void};
use std::fmt;
use std::ptr;

use crate::error::{FfiError, STURY_ERR_INVALID_ARG, STURY_ERR_UNSUPPORTED};
use crate::ffi_guard;

/// Arrow schema flag: dictionary values are ordered.
pub const ARROW_FLAG_DICTIONARY_ORDERED: i64 = 1;
/// Arrow schema flag: column/field may contain nulls.
pub const ARROW_FLAG_NULLABLE: i64 = 2;
/// Arrow schema flag: map keys are sorted.
pub const ARROW_FLAG_MAP_KEYS_SORTED: i64 = 4;

/// POSIX errno constants returned by `ArrowArrayStream` callbacks.
pub const ERRNO_EIO: c_int = 5;
pub const ERRNO_ENOMEM: c_int = 12;
pub const ERRNO_EINVAL: c_int = 22;

/// Apache Arrow C Data Interface `ArrowSchema` struct (`#[repr(C)]`).
#[repr(C)]
pub struct ArrowSchema {
    pub format: *const c_char,
    pub name: *const c_char,
    pub metadata: *const c_char,
    pub flags: i64,
    pub n_children: i64,
    pub children: *mut *mut ArrowSchema,
    pub dictionary: *mut ArrowSchema,
    pub release: Option<unsafe extern "C" fn(*mut ArrowSchema)>,
    pub private_data: *mut c_void,
}

impl Default for ArrowSchema {
    #[inline]
    fn default() -> Self {
        Self::empty()
    }
}

impl ArrowSchema {
    /// Returns a zeroed/released `ArrowSchema` (`release == None`).
    #[inline]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            format: ptr::null(),
            name: ptr::null(),
            metadata: ptr::null(),
            flags: 0,
            n_children: 0,
            children: ptr::null_mut(),
            dictionary: ptr::null_mut(),
            release: None,
            private_data: ptr::null_mut(),
        }
    }

    /// Invokes `self.release` if present and marks the schema released.
    pub fn release_in_place(&mut self) {
        if let Some(rel) = self.release {
            // SAFETY: Calling the producer-supplied `release` callback with a valid mutable
            // pointer to this live `ArrowSchema` per the Arrow C Data Interface spec.
            unsafe { rel(self as *mut Self) };
            self.release = None;
        }
    }
}

/// Apache Arrow C Data Interface `ArrowArray` struct (`#[repr(C)]`).
#[repr(C)]
pub struct ArrowArray {
    pub length: i64,
    pub null_count: i64,
    pub offset: i64,
    pub n_buffers: i64,
    pub n_children: i64,
    pub buffers: *mut *const c_void,
    pub children: *mut *mut ArrowArray,
    pub dictionary: *mut ArrowArray,
    pub release: Option<unsafe extern "C" fn(*mut ArrowArray)>,
    pub private_data: *mut c_void,
}

impl Default for ArrowArray {
    #[inline]
    fn default() -> Self {
        Self::empty()
    }
}

impl ArrowArray {
    /// Returns a zeroed/released `ArrowArray` (`release == None`).
    #[inline]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            length: 0,
            null_count: 0,
            offset: 0,
            n_buffers: 0,
            n_children: 0,
            buffers: ptr::null_mut(),
            children: ptr::null_mut(),
            dictionary: ptr::null_mut(),
            release: None,
            private_data: ptr::null_mut(),
        }
    }

    /// Invokes `self.release` if present and marks the array released.
    pub fn release_in_place(&mut self) {
        if let Some(rel) = self.release {
            // SAFETY: Calling the producer-supplied `release` callback with a valid mutable
            // pointer to this live `ArrowArray` per the Arrow C Data Interface spec.
            unsafe { rel(self as *mut Self) };
            self.release = None;
        }
    }
}

/// Apache Arrow C Stream Interface `ArrowArrayStream` struct (`#[repr(C)]`).
#[repr(C)]
pub struct ArrowArrayStream {
    pub get_schema: Option<unsafe extern "C" fn(*mut ArrowArrayStream, *mut ArrowSchema) -> c_int>,
    pub get_next: Option<unsafe extern "C" fn(*mut ArrowArrayStream, *mut ArrowArray) -> c_int>,
    pub get_last_error: Option<unsafe extern "C" fn(*mut ArrowArrayStream) -> *const c_char>,
    pub release: Option<unsafe extern "C" fn(*mut ArrowArrayStream)>,
    pub private_data: *mut c_void,
}

impl Default for ArrowArrayStream {
    #[inline]
    fn default() -> Self {
        Self::empty()
    }
}

impl ArrowArrayStream {
    /// Returns a zeroed/released `ArrowArrayStream` (`release == None`).
    #[inline]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            get_schema: None,
            get_next: None,
            get_last_error: None,
            release: None,
            private_data: ptr::null_mut(),
        }
    }

    /// Invokes `self.release` if present and marks the stream released.
    pub fn release_in_place(&mut self) {
        if let Some(rel) = self.release {
            // SAFETY: Calling the producer-supplied `release` callback with a valid mutable
            // pointer to this live `ArrowArrayStream` per the Arrow C Stream Interface spec.
            unsafe { rel(self as *mut Self) };
            self.release = None;
        }
    }
}

/// Error returned by Arrow C Data / C Stream export, import, or streaming operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArrowFfiError {
    InvalidArgument(String),
    Unsupported(String),
    Runtime(String),
}

impl fmt::Display for ArrowFfiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArgument(m) => write!(f, "invalid Arrow argument: {m}"),
            Self::Unsupported(m) => write!(f, "unsupported Arrow feature: {m}"),
            Self::Runtime(m) => write!(f, "Arrow stream runtime error: {m}"),
        }
    }
}

impl std::error::Error for ArrowFfiError {}

impl ArrowFfiError {
    /// Maps this error to a POSIX errno value for `ArrowArrayStream` callbacks.
    #[inline]
    #[must_use]
    pub fn to_errno(&self) -> c_int {
        match self {
            Self::InvalidArgument(_) | Self::Unsupported(_) => ERRNO_EINVAL,
            Self::Runtime(_) => ERRNO_EIO,
        }
    }
}

impl From<ArrowFfiError> for FfiError {
    fn from(err: ArrowFfiError) -> Self {
        match err {
            ArrowFfiError::InvalidArgument(m) => FfiError::new(STURY_ERR_INVALID_ARG, m),
            ArrowFfiError::Unsupported(m) => FfiError::new(STURY_ERR_UNSUPPORTED, m),
            ArrowFfiError::Runtime(m) => FfiError::query(m),
        }
    }
}

/// Null-safe helper releasing an `ArrowSchema` and setting `schema->release = NULL`.
///
/// # Safety
/// If `schema` is non-NULL, it must point to a valid `ArrowSchema`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn stury_arrow_schema_release(schema: *mut ArrowSchema) {
    ffi_guard!(ret: (), {
        if !schema.is_null() {
            // SAFETY: Caller guarantees non-NULL `schema` is a valid mutable `ArrowSchema`.
            unsafe { (*schema).release_in_place() };
        }
    })
}

/// Null-safe helper releasing an `ArrowArray` and setting `array->release = NULL`.
///
/// # Safety
/// If `array` is non-NULL, it must point to a valid `ArrowArray`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn stury_arrow_array_release(array: *mut ArrowArray) {
    ffi_guard!(ret: (), {
        if !array.is_null() {
            // SAFETY: Caller guarantees non-NULL `array` is a valid mutable `ArrowArray`.
            unsafe { (*array).release_in_place() };
        }
    })
}

/// Null-safe helper releasing an `ArrowArrayStream` and setting `stream->release = NULL`.
///
/// # Safety
/// If `stream` is non-NULL, it must point to a valid `ArrowArrayStream`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn stury_arrow_stream_release(stream: *mut ArrowArrayStream) {
    ffi_guard!(ret: (), {
        if !stream.is_null() {
            // SAFETY: Caller guarantees non-NULL `stream` is a valid mutable `ArrowArrayStream`.
            unsafe { (*stream).release_in_place() };
        }
    })
}
