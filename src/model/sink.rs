//! Streaming [`DemandSink`] trait, control actions, and zero-allocation [`ValidateSink`].

use super::{NodeKind, NodeRole};

/// Control action returned by [`DemandSink`] callbacks to steer parser traversal.
///
/// - [`Continue`](Self::Continue): proceed normally.
/// - [`SkipSubtree`](Self::SkipSubtree): strictly validate and skip the current value/container.
/// - [`SkipRestOfContainer`](Self::SkipRestOfContainer): strictly validate and skip the rest of the enclosing container.
/// - [`Stop`](Self::Stop): clean early termination returning `Ok(consumed_offset)`.
/// - [`Abort`](Self::Abort): immediate stop returning `Err(ParseErrorKind::SinkAborted)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum SinkAction {
    /// Continue parsing normally.
    Continue = 0,
    /// Strictly validate and skip the current value or container.
    SkipSubtree = 1,
    /// Strictly validate and skip the remainder of the enclosing container.
    SkipRestOfContainer = 2,
    /// Stop cleanly and return `Ok(consumed_offset)`.
    Stop = 3,
    /// Abort immediately and return [`super::ParseErrorKind::SinkAborted`].
    Abort = 4,
}

/// Streaming event consumer driven directly by parsers without allocating a [`super::TreeTape`].
///
/// Implement this trait to build custom projections, early-stopping searches, or typed decoders
/// directly on top of the parser. Parsers always invoke [`finish_regs`](Self::finish_regs) on
/// every exit path, including errors and early stops.
pub trait DemandSink {
    /// Set to `true` only when every callback is an unconditional no-op returning
    /// [`SinkAction::Continue`] (as in [`ValidateSink`]).
    const IS_NOOP: bool = false;

    /// Enables [`SinkAction::SkipSubtree`] and [`SinkAction::SkipRestOfContainer`] support.
    ///
    /// Defaults to `true` so custom sinks can return skip actions safely. Sinks that never skip
    /// (such as [`ValidateSink`]) may override this to `false` to compile out skip paths.
    const CAN_SKIP: bool = true;

    /// Small `Copy` cursor state threaded by value through the parser loop (use `()` if unused).
    // Passed by value as local SSA state so LLVM keeps cursors in registers across writes.
    type Regs: Copy;

    /// Returns the initial cursor state before parsing begins.
    fn init_regs(&mut self) -> Self::Regs;

    /// Commits final cursor state back to `self` when parsing ends (success, stop, or error).
    fn finish_regs(&mut self, regs: Self::Regs);

    /// Invoked for each source-backed scalar token (`lo..lo + len` excludes quotes for strings).
    fn on_scalar(
        &mut self,
        regs: Self::Regs,
        lo: u64,
        len: u32,
        kind: NodeKind,
        role: NodeRole,
        flags: u16,
    ) -> (Self::Regs, SinkAction);

    /// Invoked by formats that emit decoded or non-source-backed scalar bytes.
    ///
    /// Non-noop sinks handling such formats should override this; the default implementation
    /// returns [`SinkAction::Abort`].
    #[inline]
    fn on_scalar_bytes(
        &mut self,
        regs: Self::Regs,
        _bytes: &[u8],
        _kind: NodeKind,
        _role: NodeRole,
        _flags: u16,
    ) -> (Self::Regs, SinkAction) {
        if Self::IS_NOOP {
            (regs, SinkAction::Continue)
        } else {
            debug_assert!(
                false,
                "non-noop DemandSink must implement on_scalar_bytes for non-JSON formats"
            );
            (regs, SinkAction::Abort)
        }
    }

    /// Invoked by typed/binary formats emitting inline 64-bit scalars ([`NodeKind::is_inline_typed`]).
    ///
    /// Non-noop sinks handling such formats should override this; the default implementation
    /// returns [`SinkAction::Abort`].
    #[inline]
    fn on_typed_scalar(
        &mut self,
        regs: Self::Regs,
        _payload: u64,
        _meta: u32,
        _kind: NodeKind,
        _role: NodeRole,
        _flags: u16,
    ) -> (Self::Regs, SinkAction) {
        if Self::IS_NOOP {
            (regs, SinkAction::Continue)
        } else {
            debug_assert!(
                false,
                "non-noop DemandSink must implement on_typed_scalar for typed formats"
            );
            (regs, SinkAction::Abort)
        }
    }

    /// Invoked when opening an [`Array`](NodeKind::Array) or [`Object`](NodeKind::Object) at byte
    /// offset `lo`.
    fn on_open(
        &mut self,
        regs: Self::Regs,
        lo: u64,
        kind: NodeKind,
        role: NodeRole,
    ) -> (Self::Regs, SinkAction);

    /// Invoked when closing the innermost open container at byte offset `close_offset`.
    fn on_close(
        &mut self,
        regs: Self::Regs,
        close_offset: u64,
        kind: NodeKind,
    ) -> (Self::Regs, SinkAction);

    /// Internal batch hook for consecutive array opens (`[[[[`) within `INLINE_DEPTH`.
    /// Returns `(regs, action, opened_count)`.
    #[doc(hidden)]
    #[inline(always)]
    fn open_array_run(
        &mut self,
        regs: Self::Regs,
        start_off: u64,
        count: usize,
    ) -> (Self::Regs, SinkAction, usize) {
        default_open_array_run(self, regs, start_off, count)
    }

    /// Internal batch hook for consecutive array closes (`]]]]`) within `INLINE_DEPTH`.
    /// Returns `(regs, action, closed_count)`.
    #[doc(hidden)]
    #[inline(always)]
    fn close_array_run(
        &mut self,
        regs: Self::Regs,
        start_off: u64,
        count: usize,
    ) -> (Self::Regs, SinkAction, usize) {
        default_close_array_run(self, regs, start_off, count)
    }

    /// Internal batch hook for consecutive container closes within `INLINE_DEPTH`.
    #[doc(hidden)]
    #[inline(always)]
    fn close_inline_run<F>(&mut self, regs: Self::Regs, step_close: F) -> (Self::Regs, SinkAction)
    where
        F: FnMut() -> (u64, NodeKind, bool),
    {
        default_close_inline_run(self, regs, step_close)
    }

    /// Internal batch hook for 64-byte SIMD numeric array-of-arrays blocks (`numblocks`).
    ///
    /// Returns `Some((regs, action))` when handled directly, or `None` to fall back to the
    /// per-token `on_scalar`/`on_open`/`on_close` loop.
    ///
    /// # Safety
    /// Caller guarantees `base <= q`, `q` has 64 readable bytes, all masks come from a strictly
    /// validated 64-byte numeric block whose container depth stays `>= 1`, `start` (when read
    /// before a separator) lies in `base..=q`, and `opens_count == opens.count_ones() as usize`.
    #[doc(hidden)]
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn emit_number_block_unchecked(
        &mut self,
        _regs: Self::Regs,
        _base: *const u8,
        _q: *const u8,
        _start: *const u8,
        _has_dot: bool,
        _ends: u64,
        _dots: u64,
        _seps: u64,
        _opens: u64,
        _closes: u64,
        _opens_count: usize,
    ) -> Option<(Self::Regs, SinkAction)> {
        None
    }
}

#[inline(always)]
pub(super) fn default_open_array_run<S: DemandSink + ?Sized>(
    sink: &mut S,
    mut regs: S::Regs,
    start_off: u64,
    count: usize,
) -> (S::Regs, SinkAction, usize) {
    for i in 0..count {
        let (r, act) = sink.on_open(regs, start_off + i as u64, NodeKind::Array, NodeRole::Value);
        regs = r;
        if act != SinkAction::Continue {
            return (regs, act, i + 1);
        }
    }
    (regs, SinkAction::Continue, count)
}

#[inline(always)]
pub(super) fn default_close_array_run<S: DemandSink + ?Sized>(
    sink: &mut S,
    mut regs: S::Regs,
    start_off: u64,
    count: usize,
) -> (S::Regs, SinkAction, usize) {
    for i in 0..count {
        let (r, act) = sink.on_close(regs, start_off + i as u64, NodeKind::Array);
        regs = r;
        if act != SinkAction::Continue {
            return (regs, act, i + 1);
        }
    }
    (regs, SinkAction::Continue, count)
}

#[inline(always)]
pub(super) fn default_close_inline_run<S: DemandSink + ?Sized, F>(
    sink: &mut S,
    mut regs: S::Regs,
    mut step_close: F,
) -> (S::Regs, SinkAction)
where
    F: FnMut() -> (u64, NodeKind, bool),
{
    loop {
        let (off, kind, more) = step_close();
        let (r, act) = sink.on_close(regs, off, kind);
        regs = r;
        if act != SinkAction::Continue || !more {
            return (regs, act);
        }
    }
}

/// Zero-allocation no-op [`DemandSink`] for pure syntax validation.
pub struct ValidateSink;

impl DemandSink for ValidateSink {
    const IS_NOOP: bool = true;
    const CAN_SKIP: bool = false;
    type Regs = ();

    #[inline(always)]
    fn init_regs(&mut self) {}

    #[inline(always)]
    fn finish_regs(&mut self, _regs: ()) {}

    #[inline(always)]
    fn on_scalar(
        &mut self,
        _regs: (),
        _lo: u64,
        _len: u32,
        _kind: NodeKind,
        _role: NodeRole,
        _flags: u16,
    ) -> ((), SinkAction) {
        ((), SinkAction::Continue)
    }

    #[inline(always)]
    fn on_open(
        &mut self,
        _regs: (),
        _lo: u64,
        _kind: NodeKind,
        _role: NodeRole,
    ) -> ((), SinkAction) {
        ((), SinkAction::Continue)
    }

    #[inline(always)]
    fn on_close(&mut self, _regs: (), _close_offset: u64, _kind: NodeKind) -> ((), SinkAction) {
        ((), SinkAction::Continue)
    }

    #[inline(always)]
    fn open_array_run(
        &mut self,
        _regs: (),
        _start_off: u64,
        count: usize,
    ) -> ((), SinkAction, usize) {
        ((), SinkAction::Continue, count)
    }

    #[inline(always)]
    fn close_array_run(
        &mut self,
        _regs: (),
        _start_off: u64,
        count: usize,
    ) -> ((), SinkAction, usize) {
        ((), SinkAction::Continue, count)
    }
}
