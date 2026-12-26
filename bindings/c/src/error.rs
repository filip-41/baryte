//! Structured C ABI error codes, thread-local error detail storage, and panic-catching FFI guard.

use std::any::Any;
use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char};
use std::sync::atomic::{AtomicBool, Ordering};

use stury::model::SourceError;
use stury::model::write::WriteError;
use stury::ops::schema::SchemaError;
use stury::ops::store::{DbError, TxError};
use stury::{EditError, ErrorKind};

/// Structured status/error code returned by fallible C ABI functions.
pub type SturyErr = i32;

/// Operation succeeded.
pub const STURY_OK: SturyErr = 0;
/// Invalid argument (NULL pointer, unknown format/enum, invalid UTF-8, or overflow).
pub const STURY_ERR_INVALID_ARG: SturyErr = 1;
/// Input syntax or structural parse error.
pub const STURY_ERR_SYNTAX: SturyErr = 2;
/// Unsupported format, feature, or operation.
pub const STURY_ERR_UNSUPPORTED: SturyErr = 3;
/// Type mismatch or unspellable value.
pub const STURY_ERR_TYPE_MISMATCH: SturyErr = 4;
/// Depth, node, step, or memory limit exceeded.
pub const STURY_ERR_LIMIT: SturyErr = 5;
/// Underlying I/O error.
pub const STURY_ERR_IO: SturyErr = 6;
/// Operation cancelled cooperatively.
pub const STURY_ERR_CANCELLED: SturyErr = 7;
/// Semantic diff or patch failure.
pub const STURY_ERR_DIFF: SturyErr = 8;
/// Lossless CST edit error.
pub const STURY_ERR_EDIT: SturyErr = 9;
/// Query compilation or execution failure.
pub const STURY_ERR_QUERY: SturyErr = 10;
/// `.dbsty/` storage, catalog, or transaction conflict failure.
pub const STURY_ERR_STORAGE: SturyErr = 11;
/// Exclusive `.dbsty/` write transaction is already active (`try_begin_write`).
pub const STURY_ERR_BUSY: SturyErr = 12;
/// Schema compilation or resolution error.
pub const STURY_ERR_SCHEMA: SturyErr = 13;
/// Instance failed schema validation.
pub const STURY_ERR_SCHEMA_INVALID: SturyErr = 14;
/// Requested key, field, child index, or row was not found.
pub const STURY_ERR_NOT_FOUND: SturyErr = 15;
/// Mutable handle was poisoned by a prior panic and can only be freed.
pub const STURY_ERR_POISONED: SturyErr = 16;
/// Internal Rust panic caught cleanly at the FFI boundary.
pub const STURY_ERR_PANIC: SturyErr = 17;

static EMPTY_CSTR: &CStr = c"";

thread_local! {
    static LAST_ERROR: RefCell<Option<CString>> = const { RefCell::new(None) };
}

/// Internal error carrying both the C ABI error code and human-readable detail message.
#[derive(Debug, Clone)]
pub struct FfiError {
    pub code: SturyErr,
    pub message: String,
}

impl FfiError {
    #[inline]
    pub fn new(code: SturyErr, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }

    #[inline]
    pub fn invalid_arg(message: impl Into<String>) -> Self {
        Self::new(STURY_ERR_INVALID_ARG, message)
    }

    #[inline]
    pub fn not_found(message: impl Into<String>) -> Self {
        Self::new(STURY_ERR_NOT_FOUND, message)
    }

    #[inline]
    pub fn type_mismatch(message: impl Into<String>) -> Self {
        Self::new(STURY_ERR_TYPE_MISMATCH, message)
    }

    #[inline]
    pub fn unsupported(message: impl Into<String>) -> Self {
        Self::new(STURY_ERR_UNSUPPORTED, message)
    }

    #[inline]
    pub fn syntax(message: impl Into<String>) -> Self {
        Self::new(STURY_ERR_SYNTAX, message)
    }

    #[inline]
    pub fn query(message: impl Into<String>) -> Self {
        Self::new(STURY_ERR_QUERY, message)
    }
}

impl From<stury::Error> for FfiError {
    fn from(err: stury::Error) -> Self {
        let code = match err.kind() {
            ErrorKind::Syntax => STURY_ERR_SYNTAX,
            ErrorKind::UnsupportedFormat | ErrorKind::UnsupportedFeature => STURY_ERR_UNSUPPORTED,
            ErrorKind::InvalidOption => STURY_ERR_INVALID_ARG,
            ErrorKind::TypeMismatch => STURY_ERR_TYPE_MISMATCH,
            ErrorKind::LimitExceeded => STURY_ERR_LIMIT,
            ErrorKind::Io => STURY_ERR_IO,
            ErrorKind::Cancelled => STURY_ERR_CANCELLED,
            ErrorKind::Diff => STURY_ERR_DIFF,
            ErrorKind::Edit => STURY_ERR_EDIT,
            ErrorKind::Query => STURY_ERR_QUERY,
            ErrorKind::Storage => STURY_ERR_STORAGE,
            ErrorKind::Schema => STURY_ERR_SCHEMA,
            _ => STURY_ERR_UNSUPPORTED,
        };
        Self::new(code, err.to_string())
    }
}

macro_rules! impl_via_stury_err {
    ($($ty:ty),+ $(,)?) => {$(
        impl From<$ty> for FfiError {
            #[inline]
            fn from(err: $ty) -> Self {
                Self::from(stury::Error::from(err))
            }
        }
    )+};
}
impl_via_stury_err!(WriteError, EditError, SchemaError, SourceError);

impl From<DbError> for FfiError {
    fn from(err: DbError) -> Self {
        let code = match &err {
            DbError::NotFound(_) => STURY_ERR_NOT_FOUND,
            DbError::InvalidArgument(_) => STURY_ERR_INVALID_ARG,
            DbError::SchemaMismatch(_) => STURY_ERR_TYPE_MISMATCH,
            DbError::OutOfMemory => STURY_ERR_LIMIT,
            DbError::Cancelled => STURY_ERR_CANCELLED,
            DbError::Io(_) | DbError::IoPoisoned => STURY_ERR_IO,
            DbError::Locked => STURY_ERR_BUSY,
            _ => STURY_ERR_STORAGE,
        };
        Self::new(code, err.to_string())
    }
}

impl From<TxError> for FfiError {
    fn from(err: TxError) -> Self {
        match err {
            TxError::Busy => {
                Self::new(STURY_ERR_BUSY, "exclusive write transaction already active")
            }
            TxError::IoPoisoned => Self::new(STURY_ERR_IO, "engine is I/O poisoned"),
            TxError::ReadOnly => Self::new(STURY_ERR_STORAGE, "database is read-only"),
            TxError::WriteConflict => Self::new(STURY_ERR_STORAGE, "transaction write conflict"),
            TxError::UniqueViolation { index } => Self::new(
                STURY_ERR_STORAGE,
                format!("unique constraint violation on index `{index}`"),
            ),
            TxError::Db(d) => Self::from(d),
            other => Self::new(STURY_ERR_STORAGE, other.to_string()),
        }
    }
}

/// Converts a Rust string to a NUL-safe `CString`, replacing interior NULs with `?`.
pub(crate) fn to_cstring_lossy(msg: &str) -> CString {
    CString::new(msg).unwrap_or_else(|_| {
        let sanitized: Vec<u8> = msg.bytes().map(|b| if b == 0 { b'?' } else { b }).collect();
        // SAFETY: Every NUL byte was replaced with `b'?'`, so `sanitized` contains no interior NULs.
        unsafe { CString::from_vec_unchecked(sanitized) }
    })
}

/// Records `msg` as the calling thread's last error detail.
pub(crate) fn set_last_error(msg: &str) {
    let cstr = to_cstring_lossy(msg);
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = Some(cstr);
    });
}

/// Clears the calling thread's last error detail.
pub(crate) fn clear_last_error() {
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = None;
    });
}

/// Extracts a human-readable message from a caught panic payload.
pub(crate) fn panic_payload_message(payload: Box<dyn Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&'static str>() {
        format!("stury panic: {s}")
    } else if let Some(s) = payload.downcast_ref::<String>() {
        format!("stury panic: {s}")
    } else {
        String::from("stury panic: unknown payload")
    }
}

/// Trait implemented by mutable FFI handles that can be poisoned on panic.
pub(crate) trait PoisonableHandle {
    fn poison_flag(&self) -> &AtomicBool;

    #[inline]
    fn is_poisoned(&self) -> bool {
        self.poison_flag().load(Ordering::Acquire)
    }

    #[inline]
    fn mark_poisoned(&self) {
        self.poison_flag().store(true, Ordering::Release);
    }
}

/// Runs an FFI closure returning `Result<(), FfiError>`, converting errors and panics into
/// `stury_err_t` and recording detail in thread-local storage.
pub(crate) fn run_ffi_err<F>(f: F) -> SturyErr
where
    F: FnOnce() -> Result<(), FfiError>,
{
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(Ok(())) => {
            clear_last_error();
            STURY_OK
        }
        Ok(Err(err)) => {
            set_last_error(&err.message);
            err.code
        }
        Err(payload) => {
            set_last_error(&panic_payload_message(payload));
            STURY_ERR_PANIC
        }
    }
}

/// Runs an FFI closure over a mutable poisonable handle pointer, checking NULL & poison before
/// running and poisoning the handle if a Rust panic occurs.
///
/// # Safety
/// If `handle` is non-NULL, it must point to a valid, exclusively borrowed `H` for the duration
/// of the call.
pub(crate) unsafe fn run_ffi_handle_mut<H, F>(handle: *mut H, f: F) -> SturyErr
where
    H: PoisonableHandle,
    F: FnOnce(&mut H) -> Result<(), FfiError>,
{
    if handle.is_null() {
        set_last_error("NULL mutable handle passed to stury");
        return STURY_ERR_INVALID_ARG;
    }
    // SAFETY: Caller guarantees non-NULL `handle` points to a valid live `H` for this call.
    let h = unsafe { &mut *handle };
    if h.is_poisoned() {
        set_last_error("handle is poisoned after a prior panic");
        return STURY_ERR_POISONED;
    }
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(h))) {
        Ok(Ok(())) => {
            clear_last_error();
            STURY_OK
        }
        Ok(Err(err)) => {
            set_last_error(&err.message);
            err.code
        }
        Err(payload) => {
            h.mark_poisoned();
            set_last_error(&panic_payload_message(payload));
            STURY_ERR_PANIC
        }
    }
}

/// Runs an FFI closure over a shared poisonable handle pointer, checking NULL & poison before
/// running.
///
/// # Safety
/// If `handle` is non-NULL, it must point to a valid live `H` for the duration of the call.
pub(crate) unsafe fn run_ffi_handle_ref<H, F>(handle: *const H, f: F) -> SturyErr
where
    H: PoisonableHandle,
    F: FnOnce(&H) -> Result<(), FfiError>,
{
    if handle.is_null() {
        set_last_error("NULL handle passed to stury");
        return STURY_ERR_INVALID_ARG;
    }
    // SAFETY: Caller guarantees non-NULL `handle` points to a valid live `H` for this call.
    let h = unsafe { &*handle };
    if h.is_poisoned() {
        set_last_error("handle is poisoned after a prior panic");
        return STURY_ERR_POISONED;
    }
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(h))) {
        Ok(Ok(())) => {
            clear_last_error();
            STURY_OK
        }
        Ok(Err(err)) => {
            set_last_error(&err.message);
            err.code
        }
        Err(payload) => {
            h.mark_poisoned();
            set_last_error(&panic_payload_message(payload));
            STURY_ERR_PANIC
        }
    }
}

/// Runs an FFI closure returning a plain value `R`, catching panics and returning `default` on
/// unwind while recording the panic message in thread-local last error.
pub(crate) fn run_ffi_val<R, F>(default: R, f: F) -> R
where
    F: FnOnce() -> R,
{
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(v) => v,
        Err(payload) => {
            set_last_error(&panic_payload_message(payload));
            default
        }
    }
}

/// Safe type-inference helper tying a closure's `&mut H` argument to `*mut H` outside `unsafe`.
#[inline(always)]
pub(crate) fn tie_mut_closure<H, F>(_: *mut H, f: F) -> F
where
    F: FnOnce(&mut H) -> Result<(), FfiError>,
{
    f
}

/// Safe type-inference helper tying a closure's `&H` argument to `*const H` outside `unsafe`.
#[inline(always)]
pub(crate) fn tie_ref_closure<H, F>(_: *const H, f: F) -> F
where
    F: FnOnce(&H) -> Result<(), FfiError>,
{
    f
}

/// Unified panic-catching and handle-poisoning FFI boundary guard wrapping EVERY `extern "C"`
/// entrypoint in `stury-c`.
#[macro_export]
macro_rules! ffi_guard {
    (mut $ptr:expr, |$h:ident| $body:block) => {{
        let ptr = $ptr;
        let f = $crate::error::tie_mut_closure(ptr, |$h| $body);
        // SAFETY: Pointer validity for non-NULL handles is guaranteed by the C ABI contract.
        unsafe { $crate::error::run_ffi_handle_mut(ptr, f) }
    }};
    (ref $ptr:expr, |$h:ident| $body:block) => {{
        let ptr = $ptr;
        let f = $crate::error::tie_ref_closure(ptr, |$h| $body);
        // SAFETY: Pointer validity for non-NULL handles is guaranteed by the C ABI contract.
        unsafe { $crate::error::run_ffi_handle_ref(ptr, f) }
    }};
    (ret: $default:expr, $body:block) => {
        $crate::error::run_ffi_val($default, || $body)
    };
    ($body:block) => {
        $crate::error::run_ffi_err(|| $body)
    };
}

/// Returns the calling thread's most recent error detail as a NUL-terminated UTF-8 string
/// (or `""` when no error is recorded). Valid until the next `stury_*` call on the same thread.
#[unsafe(no_mangle)]
pub extern "C" fn stury_last_error() -> *const c_char {
    ffi_guard!(ret: EMPTY_CSTR.as_ptr(), {
        LAST_ERROR.with(|slot| match &*slot.borrow() {
            Some(c) => c.as_ptr(),
            None => EMPTY_CSTR.as_ptr(),
        })
    })
}

/// Clears the calling thread's recorded error detail.
#[unsafe(no_mangle)]
pub extern "C" fn stury_last_error_clear() {
    ffi_guard!(ret: (), {
        clear_last_error();
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DummyHandle {
        value: i32,
        poisoned: AtomicBool,
    }

    impl PoisonableHandle for DummyHandle {
        fn poison_flag(&self) -> &AtomicBool {
            &self.poisoned
        }
    }

    #[test]
    fn ffi_guard_catches_panic_and_poisons_handle() {
        let ptr = Box::into_raw(Box::new(DummyHandle {
            value: 10,
            poisoned: AtomicBool::new(false),
        }));

        let ok = ffi_guard!(mut ptr, |x| {
            x.value += 5;
            Ok(())
        });
        assert_eq!(ok, STURY_OK);
        // SAFETY: `ptr` is uniquely owned here and no other reference is live.
        unsafe {
            assert_eq!((*ptr).value, 15);
            assert!(!(*ptr).is_poisoned());
        }

        let panicked = ffi_guard!(mut ptr, |x| {
            x.value = 99;
            panic!("simulated internal panic");
        });
        assert_eq!(panicked, STURY_ERR_PANIC);
        // SAFETY: `ptr` remains uniquely owned and live after the caught panic.
        unsafe {
            assert!((*ptr).is_poisoned());
        }
        // SAFETY: `stury_last_error()` always returns a valid NUL-terminated C string.
        let msg = unsafe { CStr::from_ptr(stury_last_error()) }
            .to_str()
            .unwrap();
        assert!(msg.contains("simulated internal panic"), "got: {msg}");

        // Subsequent calls on the poisoned handle must immediately return STURY_ERR_POISONED
        // without executing the body.
        let mut body_ran = false;
        let after = ffi_guard!(mut ptr, |_x| {
            body_ran = true;
            Ok(())
        });
        assert_eq!(after, STURY_ERR_POISONED);
        assert!(!body_ran);

        // SAFETY: Reclaim `Box::into_raw` allocation once all uses of `ptr` have ended.
        let _ = unsafe { Box::from_raw(ptr) };

        // NULL handle returns STURY_ERR_INVALID_ARG.
        let null_err = ffi_guard!(mut std::ptr::null_mut::<DummyHandle>(), |_x| { Ok(()) });
        assert_eq!(null_err, STURY_ERR_INVALID_ARG);
    }
}
