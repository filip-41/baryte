//! Push `BatchSink` -> Pull Apache Arrow C Stream Interface (`ArrowArrayStream`) bridge.
//!
//! On native targets, uses a producer thread feeding a bounded SPSC channel (`sync_channel(4)`)
//! for backpressure, an `AtomicCancelToken` cancelled on `release`, clean thread join on `release`,
//! panic safety via `catch_unwind`, and a stream-owned `CString` for `get_last_error`.
//!
//! On `wasm` targets (`target_family = "wasm"`), runs a single-threaded collect-then-yield fallback
//! without spawning OS threads so `wasm32-unknown-emscripten` / Pyodide builds cleanly.

#[cfg(target_family = "wasm")]
use std::collections::VecDeque;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::ptr;
use std::sync::Arc;
#[cfg(not(target_family = "wasm"))]
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender};
#[cfg(not(target_family = "wasm"))]
use std::thread::{self, JoinHandle};
use std::time::Duration;

use stury::engine::{BatchSink, EngineError};
use stury::host::{AtomicCancelToken, CancelToken, InlineExecutor, NoopClock};
use stury::model::columnar::{
    LogicalType, OwnedBatch, StreamSchemaPolicy, TimezoneTable, align_batch_to_schema,
    resolve_stream_schema,
};
use stury::ops::query::{QueryEngine, QueryPlan};

use super::export::{export_batch_array, export_batch_schema_with_tz};
use super::{ArrowArray, ArrowArrayStream, ArrowFfiError, ArrowSchema, ERRNO_EINVAL, ERRNO_EIO};
use crate::error::{panic_payload_message, to_cstring_lossy};
use crate::ffi_guard;

/// Bounded SPSC channel capacity providing backpressure between push `BatchSink` and pull `get_next`.
#[cfg(not(target_family = "wasm"))]
const STREAM_CHANNEL_BOUND: usize = 4;

/// Result of a timed pull from [`ArrowArrayStream::get_next_timeout`].
pub enum StreamNext {
    /// A batch was produced and exported.
    Batch(ArrowArray),
    /// No batch arrived within the timeout; the stream is still active.
    Pending,
    /// The stream reached clean end-of-stream.
    Eos,
}

#[cfg(not(target_family = "wasm"))]
enum StreamMsg {
    Batch(OwnedBatch),
    Err(String),
}

#[cfg(not(target_family = "wasm"))]
struct ChannelBatchSink {
    tx: SyncSender<StreamMsg>,
    cancel: Arc<AtomicCancelToken>,
}

#[cfg(not(target_family = "wasm"))]
impl BatchSink for ChannelBatchSink {
    fn push_batch(&mut self, batch: OwnedBatch) -> Result<(), EngineError> {
        if self.cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        if batch.is_empty() {
            return Ok(());
        }
        self.tx
            .send(StreamMsg::Batch(batch))
            .map_err(|_| EngineError::Cancelled)
    }
}

#[cfg(target_family = "wasm")]
struct VecBatchSink {
    batches: VecDeque<OwnedBatch>,
    cancel: Arc<AtomicCancelToken>,
}

#[cfg(target_family = "wasm")]
impl BatchSink for VecBatchSink {
    fn push_batch(&mut self, batch: OwnedBatch) -> Result<(), EngineError> {
        if self.cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        if !batch.is_empty() {
            self.batches.push_back(batch);
        }
        Ok(())
    }
}

struct StreamState {
    names: Vec<String>,
    schema: Vec<LogicalType>,
    tz_table: TimezoneTable,
    #[cfg(not(target_family = "wasm"))]
    rx: Option<Receiver<StreamMsg>>,
    #[cfg(not(target_family = "wasm"))]
    peeked: Option<OwnedBatch>,
    #[cfg(target_family = "wasm")]
    pending: VecDeque<OwnedBatch>,
    #[cfg(target_family = "wasm")]
    pending_error: Option<String>,
    cancel: Arc<AtomicCancelToken>,
    #[cfg(not(target_family = "wasm"))]
    producer: Option<JoinHandle<()>>,
    last_error: Option<CString>,
    done: bool,
}

impl StreamState {
    fn fail(&mut self, msg: &str, code: c_int) -> c_int {
        self.done = true;
        self.last_error = Some(to_cstring_lossy(msg));
        code
    }

    fn pin_from_first_batch(&mut self, b: OwnedBatch) -> Result<(), String> {
        self.schema = resolve_stream_schema(
            &self.schema,
            Some(&b),
            false,
            StreamSchemaPolicy::PinFromFirstBatch,
        )
        .map_err(|e| e.to_string())?;
        if self.names.len() != self.schema.len() {
            self.names = (0..self.schema.len()).map(|i| format!("col_{i}")).collect();
        }
        #[cfg(not(target_family = "wasm"))]
        {
            self.peeked = Some(b);
        }
        #[cfg(target_family = "wasm")]
        {
            self.pending.push_front(b);
        }
        Ok(())
    }

    fn finish_empty_schema(&mut self) {
        self.done = true;
        if !self.names.is_empty() {
            self.schema = vec![LogicalType::Null; self.names.len()];
        }
    }

    #[cfg(not(target_family = "wasm"))]
    fn ensure_pinned_schema(&mut self) -> Result<(), c_int> {
        if !self.schema.is_empty() || self.peeked.is_some() || self.done {
            return Ok(());
        }
        match self.rx.as_ref().and_then(|rx| rx.recv().ok()) {
            Some(StreamMsg::Batch(b)) => self
                .pin_from_first_batch(b)
                .map_err(|msg| self.fail(&msg, ERRNO_EIO)),
            Some(StreamMsg::Err(msg)) => Err(self.fail(&msg, ERRNO_EIO)),
            None => {
                self.finish_empty_schema();
                Ok(())
            }
        }
    }

    #[cfg(not(target_family = "wasm"))]
    fn ensure_pinned_schema_timeout(&mut self, timeout: Duration) -> Result<bool, ArrowFfiError> {
        if !self.schema.is_empty() || self.peeked.is_some() || self.done {
            return Ok(true);
        }
        let Some(rx) = self.rx.as_ref() else {
            self.finish_empty_schema();
            return Ok(true);
        };
        match rx.recv_timeout(timeout) {
            Ok(StreamMsg::Batch(b)) => self.pin_from_first_batch(b).map(|()| true).map_err(|msg| {
                self.fail(&msg, ERRNO_EIO);
                ArrowFfiError::Runtime(msg)
            }),
            Ok(StreamMsg::Err(msg)) => {
                self.fail(&msg, ERRNO_EIO);
                Err(ArrowFfiError::Runtime(msg))
            }
            Err(RecvTimeoutError::Timeout) => Ok(false),
            Err(RecvTimeoutError::Disconnected) => {
                self.finish_empty_schema();
                Ok(true)
            }
        }
    }

    #[cfg(target_family = "wasm")]
    fn ensure_pinned_schema(&mut self) -> Result<(), c_int> {
        if !self.schema.is_empty() || self.done {
            return Ok(());
        }
        if let Some(b) = self.pending.pop_front() {
            return self
                .pin_from_first_batch(b)
                .map_err(|msg| self.fail(&msg, ERRNO_EIO));
        }
        if let Some(msg) = self.pending_error.take() {
            return Err(self.fail(&msg, ERRNO_EIO));
        }
        self.finish_empty_schema();
        Ok(())
    }

    fn align_batch(&self, mut batch: OwnedBatch) -> Result<OwnedBatch, ArrowFfiError> {
        batch
            .ensure_no_outliers()
            .map_err(|e| ArrowFfiError::InvalidArgument(e.to_string()))?;
        if batch.sel.is_some() {
            batch.compact();
        }
        align_batch_to_schema(batch, &self.schema, StreamSchemaPolicy::PinFromPlan)
            .map_err(|e| ArrowFfiError::Runtime(e.to_string()))
    }
}

impl Drop for StreamState {
    fn drop(&mut self) {
        self.cancel.cancel();
        #[cfg(not(target_family = "wasm"))]
        {
            // Drop `rx` BEFORE joining so a producer blocked on `SyncSender::send` wakes immediately.
            self.rx = None;
            self.peeked = None;
            if let Some(handle) = self.producer.take() {
                let _ = handle.join();
            }
        }
        #[cfg(target_family = "wasm")]
        {
            self.pending.clear();
        }
    }
}

/// Extracts a mutable reference to `StreamState` from a live `ArrowArrayStream`.
///
/// # Safety
/// If `stream` is non-NULL, it must point to a live `ArrowArrayStream` owned by this module and
/// accessed serially per the Arrow C Stream Interface contract.
unsafe fn stream_state_mut<'a>(stream: *mut ArrowArrayStream) -> Option<&'a mut StreamState> {
    if stream.is_null() {
        return None;
    }
    // SAFETY: Caller guarantees non-NULL `stream` is valid.
    let st_ptr = unsafe { (*stream).private_data.cast::<StreamState>() };
    if st_ptr.is_null() {
        return None;
    }
    // SAFETY: `st_ptr` is owned by this live stream and accessed serially.
    Some(unsafe { &mut *st_ptr })
}

unsafe extern "C" fn stream_get_schema(
    stream: *mut ArrowArrayStream,
    out: *mut ArrowSchema,
) -> c_int {
    ffi_guard!(ret: ERRNO_EIO, {
        if out.is_null() {
            return ERRNO_EINVAL;
        }
        // SAFETY: Forwarding Arrow C Stream callback contract.
        let Some(st) = (unsafe { stream_state_mut(stream) }) else {
            return ERRNO_EINVAL;
        };
        if let Err(code) = st.ensure_pinned_schema() {
            return code;
        }
        match export_batch_schema_with_tz(&st.names, &st.schema, &st.tz_table) {
            Ok(schema) => {
                // SAFETY: Caller guarantees non-NULL `out` is aligned and writable.
                unsafe { out.write(schema) };
                0
            }
            Err(err) => {
                st.last_error = Some(to_cstring_lossy(&err.to_string()));
                err.to_errno()
            }
        }
    })
}

unsafe extern "C" fn stream_get_next(stream: *mut ArrowArrayStream, out: *mut ArrowArray) -> c_int {
    ffi_guard!(ret: ERRNO_EIO, {
        if out.is_null() {
            return ERRNO_EINVAL;
        }
        // Mark `out` released (`release == NULL`) upfront so EOS leaves `out->release == NULL`.
        // SAFETY: Caller guarantees non-NULL `out` is aligned and writable.
        unsafe { out.write(ArrowArray::empty()) };
        // SAFETY: Forwarding Arrow C Stream callback contract.
        let Some(st) = (unsafe { stream_state_mut(stream) }) else {
            return ERRNO_EINVAL;
        };
        if st.done {
            return 0;
        }
        if let Err(code) = st.ensure_pinned_schema() {
            return code;
        }
        #[cfg(not(target_family = "wasm"))]
        let batch = if let Some(b) = st.peeked.take() {
            b
        } else {
            match st.rx.as_ref().and_then(|rx| rx.recv().ok()) {
                Some(StreamMsg::Batch(b)) => b,
                Some(StreamMsg::Err(msg)) => return st.fail(&msg, ERRNO_EIO),
                None => {
                    st.done = true;
                    return 0;
                }
            }
        };
        #[cfg(target_family = "wasm")]
        let batch = if let Some(b) = st.pending.pop_front() {
            b
        } else if let Some(msg) = st.pending_error.take() {
            return st.fail(&msg, ERRNO_EIO);
        } else {
            st.done = true;
            return 0;
        };
        let aligned = match st.align_batch(batch) {
            Ok(b) => b,
            Err(err) => return st.fail(&err.to_string(), err.to_errno()),
        };
        match export_batch_array(aligned) {
            Ok(arr) => {
                // SAFETY: `out` was validated non-NULL above.
                unsafe { out.write(arr) };
                0
            }
            Err(err) => st.fail(&err.to_string(), err.to_errno()),
        }
    })
}

unsafe extern "C" fn stream_get_last_error(stream: *mut ArrowArrayStream) -> *const c_char {
    ffi_guard!(ret: ptr::null(), {
        // SAFETY: Forwarding Arrow C Stream callback contract.
        unsafe { stream_state_mut(stream) }
            .and_then(|st| st.last_error.as_ref())
            .map_or(ptr::null(), |c| c.as_ptr())
    })
}

unsafe extern "C" fn stream_release(stream: *mut ArrowArrayStream) {
    ffi_guard!(ret: (), {
        if stream.is_null() {
            return;
        }
        // SAFETY: Caller guarantees valid non-NULL `stream`.
        let s = unsafe { &mut *stream };
        if s.release.is_none() {
            return;
        }
        let st_ptr = s.private_data.cast::<StreamState>();
        *s = ArrowArrayStream::empty();
        if !st_ptr.is_null() {
            // SAFETY: `st_ptr` was allocated via `Box::into_raw` in `spawn_stream`.
            unsafe { drop(Box::from_raw(st_ptr)) };
        }
    })
}

/// Extracts top-level child column names from an Arrow C Data struct [`ArrowSchema`].
pub fn extract_schema_names(schema: &ArrowSchema) -> Vec<String> {
    if schema.n_children <= 0 || schema.children.is_null() {
        return Vec::new();
    }
    (0..schema.n_children as usize)
        .map(|i| {
            // SAFETY: `i < n_children` and `schema.children` is non-NULL per Arrow C Data spec.
            let child = unsafe { *schema.children.add(i) };
            // SAFETY: Non-NULL child schema pointer is valid; non-NULL `name` is a C string.
            let s = (!child.is_null())
                .then(|| unsafe { (*child).name })
                .filter(|p| !p.is_null())
                .map(|p| unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
                .unwrap_or_default();
            if s.is_empty() { format!("col_{i}") } else { s }
        })
        .collect()
}

impl ArrowArrayStream {
    #[cfg(not(target_family = "wasm"))]
    fn is_stury_owned(&self) -> bool {
        let next_ok = self.get_next.is_some_and(|f| {
            ptr::fn_addr_eq(
                f,
                stream_get_next
                    as unsafe extern "C" fn(*mut ArrowArrayStream, *mut ArrowArray) -> c_int,
            )
        });
        let rel_ok = self.release.is_some_and(|f| {
            ptr::fn_addr_eq(
                f,
                stream_release as unsafe extern "C" fn(*mut ArrowArrayStream),
            )
        });
        next_ok && rel_ok && !self.private_data.is_null()
    }

    /// Queries the stream's last error string, if any.
    pub fn last_error(&mut self) -> Option<String> {
        let f = self.get_last_error?;
        // SAFETY: `self` is a live `ArrowArrayStream`; `get_last_error` returns NULL or a C string.
        let ptr = unsafe { f(self as *mut Self) };
        if ptr.is_null() {
            return None;
        }
        // SAFETY: Non-NULL string returned by `get_last_error` is valid until the next stream call.
        Some(
            unsafe { CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned(),
        )
    }

    /// Invokes `get_schema` safely, returning an owned [`ArrowSchema`].
    pub fn get_schema_safe(&mut self) -> Result<ArrowSchema, ArrowFfiError> {
        let get_schema = self.get_schema.ok_or_else(|| {
            ArrowFfiError::InvalidArgument(String::from("ArrowArrayStream has NULL get_schema"))
        })?;
        let mut schema = ArrowSchema::empty();
        // SAFETY: `self` is live and `schema` is valid writable storage per Arrow C Stream spec.
        let rc = unsafe { get_schema(self as *mut Self, &mut schema) };
        if rc != 0 {
            schema.release_in_place();
            return Err(ArrowFfiError::Runtime(
                self.last_error()
                    .unwrap_or_else(|| format!("Arrow stream errno {rc}")),
            ));
        }
        Ok(schema)
    }

    /// Polls `get_schema` with a bounded wait on `stury-c`-owned streams (`Ok(None)` on timeout);
    /// falls back to blocking [`Self::get_schema_safe`] for foreign streams or wasm.
    pub fn get_schema_timeout(
        &mut self,
        #[cfg_attr(target_family = "wasm", allow(unused_variables))] timeout: Duration,
    ) -> Result<Option<ArrowSchema>, ArrowFfiError> {
        #[cfg(not(target_family = "wasm"))]
        if self.is_stury_owned() {
            // SAFETY: Verified `self` is a live `stury-c`-owned stream via `is_stury_owned()`.
            let st = unsafe { &mut *self.private_data.cast::<StreamState>() };
            if !st.ensure_pinned_schema_timeout(timeout)? {
                return Ok(None);
            }
            return export_batch_schema_with_tz(&st.names, &st.schema, &st.tz_table).map(Some);
        }
        self.get_schema_safe().map(Some)
    }

    /// Invokes `get_next` safely, returning `Ok(None)` at clean end-of-stream.
    pub fn get_next_safe(&mut self) -> Result<Option<ArrowArray>, ArrowFfiError> {
        let get_next = self.get_next.ok_or_else(|| {
            ArrowFfiError::InvalidArgument(String::from("ArrowArrayStream has NULL get_next"))
        })?;
        let mut array = ArrowArray::empty();
        // SAFETY: `self` is live and `array` is valid writable storage per Arrow C Stream spec.
        let rc = unsafe { get_next(self as *mut Self, &mut array) };
        if rc != 0 {
            array.release_in_place();
            return Err(ArrowFfiError::Runtime(
                self.last_error()
                    .unwrap_or_else(|| format!("Arrow stream errno {rc}")),
            ));
        }
        Ok(array.release.is_some().then_some(array))
    }

    /// Pulls the next batch with a bounded `timeout` on `stury-c`-owned streams, returning
    /// [`StreamNext::Pending`] when no batch arrives within `timeout` so callers (e.g. Python
    /// `py.check_signals()`) can poll for cancellation; falls back to [`Self::get_next_safe`] for
    /// foreign streams or wasm.
    pub fn get_next_timeout(
        &mut self,
        #[cfg_attr(target_family = "wasm", allow(unused_variables))] timeout: Duration,
    ) -> Result<StreamNext, ArrowFfiError> {
        #[cfg(not(target_family = "wasm"))]
        if self.is_stury_owned() {
            // SAFETY: Verified `self` is a live `stury-c`-owned stream via `is_stury_owned()`.
            let st = unsafe { &mut *self.private_data.cast::<StreamState>() };
            if st.done {
                return Ok(StreamNext::Eos);
            }
            if !st.ensure_pinned_schema_timeout(timeout)? {
                return Ok(StreamNext::Pending);
            }
            let batch = if let Some(b) = st.peeked.take() {
                b
            } else {
                let Some(rx) = st.rx.as_ref() else {
                    st.done = true;
                    return Ok(StreamNext::Eos);
                };
                match rx.recv_timeout(timeout) {
                    Ok(StreamMsg::Batch(b)) => b,
                    Ok(StreamMsg::Err(msg)) => {
                        st.fail(&msg, ERRNO_EIO);
                        return Err(ArrowFfiError::Runtime(msg));
                    }
                    Err(RecvTimeoutError::Timeout) => return Ok(StreamNext::Pending),
                    Err(RecvTimeoutError::Disconnected) => {
                        st.done = true;
                        return Ok(StreamNext::Eos);
                    }
                }
            };
            let aligned = st.align_batch(batch).inspect_err(|err| {
                st.fail(&err.to_string(), err.to_errno());
            })?;
            let arr = export_batch_array(aligned).inspect_err(|err| {
                st.fail(&err.to_string(), err.to_errno());
            })?;
            return Ok(StreamNext::Batch(arr));
        }
        match self.get_next_safe()? {
            Some(arr) => Ok(StreamNext::Batch(arr)),
            None => Ok(StreamNext::Eos),
        }
    }
}

/// Spawns a backpressured, panic-safe producer thread (or single-threaded collector on `wasm`)
/// feeding an [`ArrowArrayStream`].
fn spawn_stream<F>(
    #[cfg_attr(target_family = "wasm", allow(unused_variables))] thread_name: &str,
    names: Vec<String>,
    schema: Vec<LogicalType>,
    tz_table: TimezoneTable,
    cancel: Arc<AtomicCancelToken>,
    body: F,
) -> Result<ArrowArrayStream, ArrowFfiError>
where
    F: FnOnce(&mut dyn BatchSink, &dyn CancelToken) -> Result<(), String> + Send + 'static,
{
    #[cfg(not(target_family = "wasm"))]
    let state = {
        let (tx, rx) = mpsc::sync_channel::<StreamMsg>(STREAM_CHANNEL_BOUND);
        let cancel_bg = Arc::clone(&cancel);

        let producer = thread::Builder::new()
            .name(String::from(thread_name))
            .spawn(move || {
                let mut sink = ChannelBatchSink {
                    tx: tx.clone(),
                    cancel: Arc::clone(&cancel_bg),
                };
                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    body(&mut sink, &*cancel_bg)
                })) {
                    Ok(Ok(())) => {}
                    Ok(Err(msg)) if !cancel_bg.is_cancelled() => {
                        let _ = tx.send(StreamMsg::Err(msg));
                    }
                    Err(payload) if !cancel_bg.is_cancelled() => {
                        let _ = tx.send(StreamMsg::Err(panic_payload_message(payload)));
                    }
                    _ => {}
                }
            })
            .map_err(|e| ArrowFfiError::Runtime(format!("failed to spawn stream producer: {e}")))?;

        StreamState {
            names,
            schema,
            tz_table,
            rx: Some(rx),
            peeked: None,
            cancel,
            producer: Some(producer),
            last_error: None,
            done: false,
        }
    };

    #[cfg(target_family = "wasm")]
    let state = {
        let mut sink = VecBatchSink {
            batches: VecDeque::new(),
            cancel: Arc::clone(&cancel),
        };
        let pending_error = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            body(&mut sink, &*cancel)
        })) {
            Ok(Ok(())) => None,
            Ok(Err(msg)) if !cancel.is_cancelled() => Some(msg),
            Err(payload) if !cancel.is_cancelled() => Some(panic_payload_message(payload)),
            _ => None,
        };
        StreamState {
            names,
            schema,
            tz_table,
            pending: sink.batches,
            pending_error,
            cancel,
            last_error: None,
            done: false,
        }
    };

    Ok(ArrowArrayStream {
        get_schema: Some(stream_get_schema),
        get_next: Some(stream_get_next),
        get_last_error: Some(stream_get_last_error),
        release: Some(stream_release),
        private_data: Box::into_raw(Box::new(state)).cast::<c_void>(),
    })
}

/// Bridges a compiled [`QueryPlan`] with an external [`AtomicCancelToken`] into an
/// [`ArrowArrayStream`].
pub fn stream_from_query_plan_with_cancel(
    engine: QueryEngine,
    plan: QueryPlan,
    cancel: Arc<AtomicCancelToken>,
) -> Result<ArrowArrayStream, ArrowFfiError> {
    let (names, schema) = (plan.output_names.clone(), plan.output_schema.clone());
    spawn_stream(
        "stury-arrow-stream",
        names,
        schema,
        TimezoneTable::new(),
        cancel,
        move |sink, tok| {
            engine
                .execute_into_sink(&plan, &InlineExecutor, tok, &NoopClock, sink)
                .map(|_| ())
                .map_err(|e| e.to_string())
        },
    )
}

/// Bridges a compiled [`QueryPlan`] executing via `QueryEngine::execute_into_sink` into a
/// backpressured, cancellable Apache Arrow [`ArrowArrayStream`].
pub fn stream_from_query_plan(
    engine: QueryEngine,
    plan: QueryPlan,
) -> Result<ArrowArrayStream, ArrowFfiError> {
    stream_from_query_plan_with_cancel(engine, plan, Arc::new(AtomicCancelToken::new()))
}

/// Bridges a producer closure with an external [`AtomicCancelToken`] into an [`ArrowArrayStream`].
pub fn stream_from_sink_producer_with_cancel<F>(
    names: Vec<String>,
    schema: Vec<LogicalType>,
    cancel: Arc<AtomicCancelToken>,
    producer_fn: F,
) -> Result<ArrowArrayStream, ArrowFfiError>
where
    F: FnOnce(&mut dyn BatchSink, &dyn CancelToken) -> Result<(), String> + Send + 'static,
{
    spawn_stream(
        "stury-arrow-stream",
        names,
        schema,
        TimezoneTable::new(),
        cancel,
        producer_fn,
    )
}

/// Bridges a `FnOnce(&mut dyn BatchSink, &dyn CancelToken) -> Result<(), String>` producer into a
/// backpressured, cancellable Apache Arrow [`ArrowArrayStream`].
pub fn stream_from_sink_producer<F>(
    names: Vec<String>,
    schema: Vec<LogicalType>,
    producer_fn: F,
) -> Result<ArrowArrayStream, ArrowFfiError>
where
    F: FnOnce(&mut dyn BatchSink, &dyn CancelToken) -> Result<(), String> + Send + 'static,
{
    stream_from_sink_producer_with_cancel(
        names,
        schema,
        Arc::new(AtomicCancelToken::new()),
        producer_fn,
    )
}

/// Creates an [`ArrowArrayStream`] yielding a pre-materialized list of [`OwnedBatch`]es.
pub fn stream_from_batches(
    names: Vec<String>,
    schema: Vec<LogicalType>,
    batches: Vec<OwnedBatch>,
) -> Result<ArrowArrayStream, ArrowFfiError> {
    spawn_stream(
        "stury-arrow-batches",
        names,
        schema,
        TimezoneTable::new(),
        Arc::new(AtomicCancelToken::new()),
        move |sink, cancel| {
            for batch in batches {
                if cancel.is_cancelled() || sink.push_batch(batch).is_err() {
                    break;
                }
            }
            Ok(())
        },
    )
}
