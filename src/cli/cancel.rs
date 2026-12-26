//! Shared cooperative SIGINT/Ctrl-C cancellation token for all CLI commands.

#[cfg(any(unix, windows))]
use std::sync::atomic::AtomicU8;
use std::sync::atomic::{AtomicBool, Ordering};

use stury::engine::EngineError;
use stury::host::CancelToken;
use stury::model::{SourceError, SourceErrorKind};
use stury::ops::query::QueryError;

use super::diag::{CliError, EXIT_SIGINT};

/// Resettable process-wide CLI [`CancelToken`] (supports REPL in-flight Ctrl-C recovery).
pub(crate) struct CliCancelToken(AtomicBool);

impl CliCancelToken {
    const fn new() -> Self {
        Self(AtomicBool::new(false))
    }

    #[cfg_attr(not(any(unix, windows)), allow(dead_code))]
    #[inline]
    pub(crate) fn cancel(&self) {
        self.0.store(true, Ordering::Release);
    }

    #[inline]
    pub(crate) fn reset(&self) {
        self.0.store(false, Ordering::Release);
    }
}

impl CancelToken for CliCancelToken {
    #[inline]
    fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

static CANCEL: CliCancelToken = CliCancelToken::new();
static REPL_MODE: AtomicBool = AtomicBool::new(false);
#[cfg(any(unix, windows))]
static SIGINT_COUNT: AtomicU8 = AtomicU8::new(0);

/// Returns the process-wide CLI [`CancelToken`].
#[inline]
pub(crate) fn token() -> &'static CliCancelToken {
    &CANCEL
}

/// Resets the process-wide cancellation flag (used by interactive REPL between queries).
#[inline]
pub(crate) fn reset() {
    CANCEL.reset();
    #[cfg(any(unix, windows))]
    SIGINT_COUNT.store(0, Ordering::Release);
}

/// Toggles REPL Ctrl-C mode so repeated Ctrl-C cancels queries instead of aborting the process.
#[inline]
pub(crate) fn set_repl_mode(enabled: bool) {
    REPL_MODE.store(enabled, Ordering::Release);
}

/// Returns `true` once SIGINT/Ctrl-C has been received.
#[inline]
pub(crate) fn is_cancelled() -> bool {
    CANCEL.is_cancelled()
}

/// Returns `Err` with exit code 130 if cancellation has been requested.
#[inline]
pub(crate) fn check_cancelled() -> Result<(), CliError> {
    if CANCEL.is_cancelled() {
        Err(cancelled_error())
    } else {
        Ok(())
    }
}

/// Canonical CLI error for SIGINT cancellation (exit code 130).
pub(crate) fn cancelled_error() -> CliError {
    CliError::with_code(EXIT_SIGINT, "stury: interrupted")
}

/// Returns `true` if `err` represents cooperative cancellation.
pub(crate) fn is_source_cancelled(err: &SourceError) -> bool {
    err.kind == SourceErrorKind::Cancelled
}

/// Returns `true` if an engine error represents cancellation.
pub(crate) fn is_engine_cancelled(err: &EngineError) -> bool {
    matches!(err, EngineError::Cancelled)
        || matches!(err, EngineError::Source(se) if se.kind == SourceErrorKind::Cancelled)
}

/// Returns `true` if a query error represents cancellation.
pub(crate) fn is_query_cancelled(err: &QueryError) -> bool {
    matches!(err, QueryError::Engine(ee) if is_engine_cancelled(ee))
}

#[cfg(unix)]
#[allow(unsafe_code)]
unsafe extern "C" fn handle_sigint(_sig: i32) {
    let prev = SIGINT_COUNT.load(Ordering::Relaxed);
    SIGINT_COUNT.store(if prev == 0 { 1 } else { 2 }, Ordering::Relaxed);
    CANCEL.cancel();
    if prev >= 1 && !REPL_MODE.load(Ordering::Relaxed) {
        unsafe extern "C" {
            fn _exit(status: i32) -> !;
        }
        // SAFETY: POSIX async-signal-safe immediate process termination on second SIGINT.
        unsafe { _exit(i32::from(EXIT_SIGINT)) };
    }
}

/// Installs the platform SIGINT/Ctrl-C handler that trips [`token()`].
///
/// Uses `sigaction` with `sa_flags = 0` (no `SA_RESTART`) so blocking reads return `EINTR`
/// on the first Ctrl-C, and preserves `SIG_IGN` when invoked as a backgrounded job.
#[cfg(unix)]
#[allow(unsafe_code)]
pub(crate) fn install_signal_handler() {
    const SIGINT: i32 = 2;
    const SIG_IGN: usize = 1;

    #[cfg(any(target_os = "macos", target_os = "ios", target_os = "openbsd"))]
    #[repr(C)]
    struct SigAction {
        sa_handler: usize,
        sa_mask: u32,
        sa_flags: i32,
    }

    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    #[repr(C)]
    struct SigAction {
        sa_handler: usize,
        sa_mask: [usize; 128 / core::mem::size_of::<usize>()],
        sa_flags: i32,
        sa_restorer: usize,
    }

    #[cfg(all(target_os = "linux", target_env = "musl"))]
    #[repr(C)]
    struct SigAction {
        sa_handler: usize,
        sa_flags: usize,
        sa_restorer: usize,
        sa_mask: [usize; 128 / core::mem::size_of::<usize>()],
    }

    #[cfg(target_os = "freebsd")]
    #[repr(C)]
    struct SigAction {
        sa_handler: usize,
        sa_flags: i32,
        sa_mask: [u32; 4],
    }

    #[cfg(target_os = "netbsd")]
    #[repr(C)]
    struct SigAction {
        sa_handler: usize,
        sa_mask: [u32; 4],
        sa_flags: i32,
    }

    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "openbsd",
        all(target_os = "linux", any(target_env = "gnu", target_env = "musl")),
        target_os = "freebsd",
        target_os = "netbsd"
    ))]
    {
        unsafe extern "C" {
            fn sigaction(sig: i32, act: *const SigAction, oact: *mut SigAction) -> i32;
        }
        // SAFETY: `SigAction` matches the platform POSIX `struct sigaction` ABI, zero-init
        // yields an empty `sa_mask` and `sa_flags = 0` (no `SA_RESTART`), and `handle_sigint`
        // performs only async-signal-safe atomic ops and `_exit`.
        unsafe {
            let mut old: SigAction = core::mem::zeroed();
            if sigaction(SIGINT, core::ptr::null(), &mut old) == 0 && old.sa_handler == SIG_IGN {
                return;
            }
            let mut act: SigAction = core::mem::zeroed();
            act.sa_handler = handle_sigint as *const () as usize;
            let _ = sigaction(SIGINT, &act, core::ptr::null_mut());
        }
    }

    #[cfg(not(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "openbsd",
        all(target_os = "linux", any(target_env = "gnu", target_env = "musl")),
        target_os = "freebsd",
        target_os = "netbsd"
    )))]
    {
        unsafe extern "C" {
            fn signal(sig: i32, handler: usize) -> usize;
        }
        // SAFETY: Fallback for other Unix targets; preserves `SIG_IGN`.
        unsafe {
            let prev = signal(SIGINT, handle_sigint as *const () as usize);
            if prev == SIG_IGN {
                let _ = signal(SIGINT, SIG_IGN);
            }
        }
    }
}

#[cfg(windows)]
#[allow(unsafe_code)]
extern "system" fn handle_ctrl_c(ctrl_type: u32) -> i32 {
    const CTRL_C_EVENT: u32 = 0;
    const CTRL_BREAK_EVENT: u32 = 1;
    if ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT {
        let prev = SIGINT_COUNT.load(Ordering::Relaxed);
        SIGINT_COUNT.store(if prev == 0 { 1 } else { 2 }, Ordering::Relaxed);
        CANCEL.cancel();
        return if prev == 0 || REPL_MODE.load(Ordering::Relaxed) {
            1
        } else {
            0
        };
    }
    0
}

/// Installs the Windows console Ctrl-C handler that trips [`token()`].
#[cfg(windows)]
#[allow(unsafe_code)]
pub(crate) fn install_signal_handler() {
    type CtrlHandler = Option<extern "system" fn(u32) -> i32>;
    unsafe extern "system" {
        fn SetConsoleCtrlHandler(handler: CtrlHandler, add: i32) -> i32;
    }
    // SAFETY: `handle_ctrl_c` only updates process-wide atomics and returns a Win32 BOOL.
    unsafe {
        let _ = SetConsoleCtrlHandler(Some(handle_ctrl_c), 1);
    }
}

/// No-op signal installation on targets without POSIX/Win32 console signals (e.g. WASI).
#[cfg(not(any(unix, windows)))]
pub(crate) fn install_signal_handler() {}
