//! Format-agnostic zero-DOM `--stream` events, [`StreamSink`] over [`crate::model::DemandSink`],
//! and bounded-RAM [`FusedFromStream`] document reconstruction.

#![forbid(unsafe_code)]

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use crate::model::columnar::ScalarValue;
use crate::model::{DemandSink, NodeKind, NodeRole, SinkAction, node_flags, unescape_json_string};

/// Single path element emitted in `--stream` events.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamPathStep {
    /// Zero-based array index.
    Index(u64),
    /// Decoded UTF-8 object member key.
    Key(String),
}

impl StreamPathStep {
    /// Converts this path step into a [`ScalarValue`] (`Int64` or `Utf8`).
    #[must_use]
    pub fn to_scalar(&self) -> ScalarValue {
        match self {
            Self::Index(i) => ScalarValue::Int64(*i as i64),
            Self::Key(k) => ScalarValue::Utf8(k.clone()),
        }
    }
}

/// Event emitted by zero-DOM `--stream` traversal (exact jq 1.8.2 `--stream` wire shape).
#[derive(Debug, Clone, PartialEq)]
pub enum StreamEvent {
    /// Leaf value or empty container (`[path, value]`).
    Leaf {
        /// Path from the document root to this leaf.
        path: Vec<StreamPathStep>,
        /// Scalar value (or empty `List`/`Struct` for empty containers).
        value: ScalarValue,
    },
    /// Non-empty container close event (`[path_of_last_element]`).
    Close {
        /// Path of the container's last emitted child.
        path: Vec<StreamPathStep>,
    },
    /// Parse error event emitted when `stream_errors` is enabled (`["error", path]`).
    Error {
        /// Human-readable parse error diagnostic.
        message: String,
        /// Active path at the byte offset where the error occurred.
        path: Vec<StreamPathStep>,
    },
}

/// Configuration for zero-DOM `--stream` and fused `fromstream` execution.
#[derive(Debug, Clone, Copy)]
pub struct JsonStreamConfig {
    /// Emit [`StreamEvent::Error`] instead of failing on malformed JSON (`--stream-errors`).
    pub stream_errors: bool,
    /// Maximum allowed container nesting depth (default `512`).
    pub max_depth: usize,
    /// Maximum total emitted events / reconstructed nodes (`0` = unlimited).
    pub max_nodes: usize,
}

impl Default for JsonStreamConfig {
    fn default() -> Self {
        Self {
            stream_errors: false,
            max_depth: 512,
            max_nodes: 1_000_000,
        }
    }
}

struct Frame {
    is_array: bool,
    next_idx: u64,
    had_child: bool,
    last_step: Option<StreamPathStep>,
}

/// Format-agnostic [`DemandSink`] emitting [`StreamEvent`]s directly without building a
/// [`crate::model::TreeTape`].
pub struct StreamSink<'a, F> {
    src: &'a [u8],
    path: Vec<StreamPathStep>,
    stack: Vec<Frame>,
    unesc_buf: Vec<u8>,
    emitted: usize,
    max_nodes: usize,
    last_end: usize,
    stopped_by_cb: bool,
    overflowed: bool,
    on_event: F,
}

impl<'a, F: FnMut(StreamEvent) -> bool> StreamSink<'a, F> {
    /// Constructs a new [`StreamSink`] over `src` carrying `emitted` prior event count and
    /// `max_nodes` limit (`0` = unlimited).
    #[must_use]
    pub fn new(src: &'a [u8], emitted: usize, max_nodes: usize, on_event: F) -> Self {
        Self {
            src,
            path: Vec::new(),
            stack: Vec::new(),
            unesc_buf: Vec::new(),
            emitted,
            max_nodes,
            last_end: 0,
            stopped_by_cb: false,
            overflowed: false,
            on_event,
        }
    }

    /// Returns total events emitted so far.
    #[inline]
    #[must_use]
    pub const fn emitted(&self) -> usize {
        self.emitted
    }

    /// Returns `true` if the event callback returned `false` to stop traversal early.
    #[inline]
    #[must_use]
    pub const fn stopped_by_cb(&self) -> bool {
        self.stopped_by_cb
    }

    /// Returns `true` if `max_nodes` was exceeded.
    #[inline]
    #[must_use]
    pub const fn overflowed(&self) -> bool {
        self.overflowed
    }

    /// Consumes this sink and emits a [`StreamEvent::Error`] with active path context at `err_off`.
    pub fn emit_parse_error(mut self, err_off: usize, message: String) {
        let mut path = self.path;
        // When an error occurs inside an array before the element's `on_scalar`/`on_open`,
        // include the active array index (`next_idx`) in the reported error path.
        if let Some(top) = self.stack.last()
            && top.is_array
        {
            let lo = self.last_end.min(self.src.len());
            let hi = err_off.min(self.src.len());
            if !top.had_child || (lo <= hi && self.src[lo..hi].contains(&b',')) {
                path.push(StreamPathStep::Index(top.next_idx));
            }
        }
        let _ = (self.on_event)(StreamEvent::Error { message, path });
    }

    fn emit(&mut self, ev: StreamEvent) -> SinkAction {
        if self.max_nodes > 0 && self.emitted >= self.max_nodes {
            self.overflowed = true;
            return SinkAction::Abort;
        }
        self.emitted += 1;
        if !(self.on_event)(ev) {
            self.stopped_by_cb = true;
            return SinkAction::Stop;
        }
        SinkAction::Continue
    }

    fn decode_str(&mut self, lo: u64, len: u32, flags: u16) -> String {
        decode_json_str(self.src, lo, len, flags, &mut self.unesc_buf)
    }
}

#[inline]
fn decode_json_str(src: &[u8], lo: u64, len: u32, flags: u16, unesc_buf: &mut Vec<u8>) -> String {
    let raw = &src[lo as usize..lo as usize + len as usize];
    if (flags & node_flags::NEEDS_DECODE) == 0 {
        String::from_utf8_lossy(raw).into_owned()
    } else {
        let _ = unescape_json_string(raw, unesc_buf);
        String::from_utf8_lossy(unesc_buf).into_owned()
    }
}

#[inline]
fn decode_scalar_number(raw: &[u8], flags: u16) -> ScalarValue {
    if (flags & node_flags::HAS_FRAC_OR_EXP) == 0 {
        if !raw.is_empty() && raw.len() <= 18 {
            let neg = raw[0] == b'-';
            let digits = &raw[usize::from(neg)..];
            if !digits.is_empty() {
                let mut acc = 0i64;
                let mut ok = true;
                for &b in digits {
                    let d = b.wrapping_sub(b'0');
                    if d > 9 {
                        ok = false;
                        break;
                    }
                    acc = acc * 10 + i64::from(d);
                }
                if ok {
                    return ScalarValue::Int64(if neg { -acc } else { acc });
                }
            }
        }
        let s = core::str::from_utf8(raw).unwrap_or("0");
        if let Ok(iv) = s.parse::<i64>() {
            ScalarValue::Int64(iv)
        } else if let Ok(iv) = s.parse::<i128>() {
            ScalarValue::Int128(iv)
        } else {
            ScalarValue::Float64(s.parse::<f64>().unwrap_or(0.0))
        }
    } else {
        let s = core::str::from_utf8(raw).unwrap_or("0");
        ScalarValue::Float64(s.parse::<f64>().unwrap_or(0.0))
    }
}

impl<F: FnMut(StreamEvent) -> bool> DemandSink for StreamSink<'_, F> {
    type Regs = ();
    fn init_regs(&mut self) {}
    fn finish_regs(&mut self, _: ()) {}

    fn on_open(&mut self, _: (), _lo: u64, kind: NodeKind, _role: NodeRole) -> ((), SinkAction) {
        if let Some(parent) = self.stack.last_mut() {
            parent.had_child = true;
            if parent.is_array {
                let step = StreamPathStep::Index(parent.next_idx);
                parent.next_idx += 1;
                self.path.push(step);
            }
        }
        self.stack.push(Frame {
            is_array: kind == NodeKind::Array,
            next_idx: 0,
            had_child: false,
            last_step: None,
        });
        ((), SinkAction::Continue)
    }

    fn on_scalar(
        &mut self,
        _: (),
        lo: u64,
        len: u32,
        kind: NodeKind,
        role: NodeRole,
        flags: u16,
    ) -> ((), SinkAction) {
        self.last_end = lo as usize + len as usize;
        if role == NodeRole::Key {
            let key = self.decode_str(lo, len, flags);
            self.path.push(StreamPathStep::Key(key));
            return ((), SinkAction::Continue);
        }
        let has_parent = if let Some(parent) = self.stack.last_mut() {
            parent.had_child = true;
            if parent.is_array {
                let step = StreamPathStep::Index(parent.next_idx);
                parent.next_idx += 1;
                self.path.push(step);
            }
            true
        } else {
            false
        };

        let val = match kind {
            NodeKind::Null => ScalarValue::Null,
            NodeKind::False => ScalarValue::Bool(false),
            NodeKind::True => ScalarValue::Bool(true),
            NodeKind::String => ScalarValue::Utf8(decode_json_str(
                self.src,
                lo,
                len,
                flags,
                &mut self.unesc_buf,
            )),
            NodeKind::Number => {
                decode_scalar_number(&self.src[lo as usize..lo as usize + len as usize], flags)
            }
            _ => ScalarValue::Null,
        };

        let act = self.emit(StreamEvent::Leaf {
            path: self.path.clone(),
            value: val,
        });
        if has_parent {
            let popped = self.path.pop();
            if let Some(parent) = self.stack.last_mut() {
                parent.last_step = popped;
            }
        }
        ((), act)
    }

    fn on_close(&mut self, _: (), close_off: u64, kind: NodeKind) -> ((), SinkAction) {
        self.last_end = close_off as usize + 1;
        let Some(frame) = self.stack.pop() else {
            return ((), SinkAction::Continue);
        };
        let act = if !frame.had_child {
            let empty = if kind == NodeKind::Array {
                ScalarValue::List(Vec::new())
            } else {
                ScalarValue::Struct(Vec::new())
            };
            self.emit(StreamEvent::Leaf {
                path: self.path.clone(),
                value: empty,
            })
        } else if let Some(last) = frame.last_step {
            self.path.push(last);
            let a = self.emit(StreamEvent::Close {
                path: self.path.clone(),
            });
            self.path.pop();
            a
        } else {
            SinkAction::Continue
        };
        if let Some(parent) = self.stack.last_mut() {
            parent.last_step = self.path.pop();
        }
        ((), act)
    }
}

enum FusedFrame {
    Arr {
        elems: Vec<ScalarValue>,
        cursor: usize,
        parent_slot: usize,
        had_child: bool,
    },
    Obj {
        fields: Vec<(Box<str>, ScalarValue)>,
        pending_key: Option<Box<str>>,
        parent_slot: usize,
        had_child: bool,
    },
}

/// Direct zero-DOM [`DemandSink`] reconstructing truncated [`ScalarValue`] documents without
/// allocating intermediate [`StreamEvent`]s, path vectors, or cloned values.
///
/// Exact semantic equivalent of piping [`StreamSink`] into [`FusedFromStream::new`].
pub struct FusedStreamSink<'a, F> {
    src: &'a [u8],
    truncate_depth: usize,
    max_depth: usize,
    max_nodes: usize,
    depth: usize,
    build_stack: Vec<FusedFrame>,
    nodes_used: usize,
    unesc_buf: Vec<u8>,
    stopped_by_cb: bool,
    error: Option<String>,
    on_value: F,
}

impl<'a, F: FnMut(ScalarValue) -> bool> FusedStreamSink<'a, F> {
    /// Creates a direct fused stream sink over `src` stripping `truncate_depth` outer containers.
    #[must_use]
    pub fn new(
        src: &'a [u8],
        truncate_depth: usize,
        max_depth: usize,
        max_nodes: usize,
        on_value: F,
    ) -> Self {
        Self {
            src,
            truncate_depth,
            max_depth,
            max_nodes,
            depth: 0,
            build_stack: Vec::new(),
            nodes_used: 0,
            unesc_buf: Vec::new(),
            stopped_by_cb: false,
            error: None,
            on_value,
        }
    }

    /// Returns `true` if `on_value` returned `false` to stop traversal early.
    #[inline]
    #[must_use]
    pub const fn stopped_by_cb(&self) -> bool {
        self.stopped_by_cb
    }

    /// Consumes and returns any reconstruction limit error raised during streaming.
    #[inline]
    pub fn take_error(&mut self) -> Option<String> {
        self.error.take()
    }

    #[inline]
    fn decode_boxed_str(&mut self, lo: u64, len: u32, flags: u16) -> Box<str> {
        let raw = &self.src[lo as usize..lo as usize + len as usize];
        if (flags & node_flags::NEEDS_DECODE) == 0
            && let Ok(s) = core::str::from_utf8(raw)
        {
            return Box::from(s);
        }
        decode_json_str(self.src, lo, len, flags, &mut self.unesc_buf).into_boxed_str()
    }

    #[inline]
    fn attach_scalar_to_parent(&mut self, val: ScalarValue) -> SinkAction {
        let Some(frame) = self.build_stack.last_mut() else {
            self.nodes_used = 0;
            if !(self.on_value)(val) {
                self.stopped_by_cb = true;
                return SinkAction::Stop;
            }
            return SinkAction::Continue;
        };
        match frame {
            FusedFrame::Arr {
                elems,
                cursor,
                had_child,
                ..
            } => {
                *had_child = true;
                let idx = *cursor;
                *cursor += 1;
                if idx < elems.len() {
                    elems[idx] = val;
                } else {
                    if self.max_nodes > 0 && self.nodes_used >= self.max_nodes {
                        self.error = Some(String::from("fromstream memory/node limit exceeded"));
                        return SinkAction::Abort;
                    }
                    self.nodes_used += 1;
                    elems.push(val);
                }
            }
            FusedFrame::Obj {
                fields,
                pending_key,
                had_child,
                ..
            } => {
                *had_child = true;
                let key = pending_key.take().unwrap_or_default();
                if let Some((_, existing)) = fields.iter_mut().find(|(fk, _)| *fk == key) {
                    *existing = val;
                } else {
                    if self.max_nodes > 0 && self.nodes_used >= self.max_nodes {
                        self.error = Some(String::from("fromstream memory/node limit exceeded"));
                        return SinkAction::Abort;
                    }
                    self.nodes_used += 1;
                    fields.push((key, val));
                }
            }
        }
        SinkAction::Continue
    }
}

impl<F: FnMut(ScalarValue) -> bool> DemandSink for FusedStreamSink<'_, F> {
    type Regs = ();
    fn init_regs(&mut self) {}
    fn finish_regs(&mut self, _: ()) {}

    fn on_open(&mut self, _: (), _lo: u64, kind: NodeKind, _role: NodeRole) -> ((), SinkAction) {
        if self.depth >= self.truncate_depth {
            let rel = self.depth - self.truncate_depth;
            if rel > self.max_depth {
                self.error = Some(String::from("fromstream depth limit exceeded"));
                return ((), SinkAction::Abort);
            }
            // Overlay duplicate containers in place by temporarily moving any matching existing
            // container out of the parent slot into the new frame, so nested resets (scalars,
            // `null`, empty `{}`/`[]`, or mismatched kinds) wipe the exact slot in document order.
            let next_frame = match self.build_stack.last_mut() {
                None => {
                    if kind == NodeKind::Array {
                        FusedFrame::Arr {
                            elems: Vec::new(),
                            cursor: 0,
                            parent_slot: 0,
                            had_child: false,
                        }
                    } else {
                        FusedFrame::Obj {
                            fields: Vec::new(),
                            pending_key: None,
                            parent_slot: 0,
                            had_child: false,
                        }
                    }
                }
                Some(FusedFrame::Arr {
                    elems,
                    cursor,
                    had_child,
                    ..
                }) => {
                    *had_child = true;
                    let idx = *cursor;
                    *cursor += 1;
                    if idx < elems.len() {
                        match (kind, &mut elems[idx]) {
                            (NodeKind::Array, ScalarValue::List(existing)) => FusedFrame::Arr {
                                elems: core::mem::take(existing),
                                cursor: 0,
                                parent_slot: idx,
                                had_child: false,
                            },
                            (NodeKind::Object, ScalarValue::Struct(existing)) => FusedFrame::Obj {
                                fields: core::mem::take(existing),
                                pending_key: None,
                                parent_slot: idx,
                                had_child: false,
                            },
                            (NodeKind::Array, _) => FusedFrame::Arr {
                                elems: Vec::new(),
                                cursor: 0,
                                parent_slot: idx,
                                had_child: false,
                            },
                            (_, _) => FusedFrame::Obj {
                                fields: Vec::new(),
                                pending_key: None,
                                parent_slot: idx,
                                had_child: false,
                            },
                        }
                    } else {
                        if self.max_nodes > 0 && self.nodes_used >= self.max_nodes {
                            self.error =
                                Some(String::from("fromstream memory/node limit exceeded"));
                            return ((), SinkAction::Abort);
                        }
                        self.nodes_used += 1;
                        elems.push(ScalarValue::Null);
                        if kind == NodeKind::Array {
                            FusedFrame::Arr {
                                elems: Vec::new(),
                                cursor: 0,
                                parent_slot: idx,
                                had_child: false,
                            }
                        } else {
                            FusedFrame::Obj {
                                fields: Vec::new(),
                                pending_key: None,
                                parent_slot: idx,
                                had_child: false,
                            }
                        }
                    }
                }
                Some(FusedFrame::Obj {
                    fields,
                    pending_key,
                    had_child,
                    ..
                }) => {
                    *had_child = true;
                    let key = pending_key.take().unwrap_or_default();
                    if let Some(idx) = fields.iter().position(|(fk, _)| *fk == key) {
                        match (kind, &mut fields[idx].1) {
                            (NodeKind::Array, ScalarValue::List(existing)) => FusedFrame::Arr {
                                elems: core::mem::take(existing),
                                cursor: 0,
                                parent_slot: idx,
                                had_child: false,
                            },
                            (NodeKind::Object, ScalarValue::Struct(existing)) => FusedFrame::Obj {
                                fields: core::mem::take(existing),
                                pending_key: None,
                                parent_slot: idx,
                                had_child: false,
                            },
                            (NodeKind::Array, _) => FusedFrame::Arr {
                                elems: Vec::new(),
                                cursor: 0,
                                parent_slot: idx,
                                had_child: false,
                            },
                            (_, _) => FusedFrame::Obj {
                                fields: Vec::new(),
                                pending_key: None,
                                parent_slot: idx,
                                had_child: false,
                            },
                        }
                    } else {
                        if self.max_nodes > 0 && self.nodes_used >= self.max_nodes {
                            self.error =
                                Some(String::from("fromstream memory/node limit exceeded"));
                            return ((), SinkAction::Abort);
                        }
                        self.nodes_used += 1;
                        let idx = fields.len();
                        fields.push((key, ScalarValue::Null));
                        if kind == NodeKind::Array {
                            FusedFrame::Arr {
                                elems: Vec::new(),
                                cursor: 0,
                                parent_slot: idx,
                                had_child: false,
                            }
                        } else {
                            FusedFrame::Obj {
                                fields: Vec::new(),
                                pending_key: None,
                                parent_slot: idx,
                                had_child: false,
                            }
                        }
                    }
                }
            };
            self.build_stack.push(next_frame);
        }
        self.depth += 1;
        ((), SinkAction::Continue)
    }

    fn on_scalar(
        &mut self,
        _: (),
        lo: u64,
        len: u32,
        kind: NodeKind,
        role: NodeRole,
        flags: u16,
    ) -> ((), SinkAction) {
        if role == NodeRole::Key {
            if self.depth > self.truncate_depth {
                let k = self.decode_boxed_str(lo, len, flags);
                if let Some(FusedFrame::Obj { pending_key, .. }) = self.build_stack.last_mut() {
                    *pending_key = Some(k);
                }
            }
            return ((), SinkAction::Continue);
        }
        if self.truncate_depth > 0 && self.depth <= self.truncate_depth {
            return ((), SinkAction::Continue);
        }
        if self.depth - self.truncate_depth > self.max_depth {
            self.error = Some(String::from("fromstream depth limit exceeded"));
            return ((), SinkAction::Abort);
        }
        let val = match kind {
            NodeKind::Null => ScalarValue::Null,
            NodeKind::False => ScalarValue::Bool(false),
            NodeKind::True => ScalarValue::Bool(true),
            NodeKind::String => ScalarValue::Utf8(decode_json_str(
                self.src,
                lo,
                len,
                flags,
                &mut self.unesc_buf,
            )),
            NodeKind::Number => {
                decode_scalar_number(&self.src[lo as usize..lo as usize + len as usize], flags)
            }
            _ => ScalarValue::Null,
        };
        ((), self.attach_scalar_to_parent(val))
    }

    fn on_close(&mut self, _: (), _close_off: u64, _kind: NodeKind) -> ((), SinkAction) {
        self.depth = self.depth.saturating_sub(1);
        if self.depth < self.truncate_depth {
            return ((), SinkAction::Continue);
        }
        let Some(frame) = self.build_stack.pop() else {
            return ((), SinkAction::Continue);
        };
        let (val, had_child, parent_slot) = match frame {
            FusedFrame::Arr {
                elems,
                parent_slot,
                had_child,
                ..
            } => {
                // An empty `[]` (no child events) wipes any overlaid array rather than preserving it.
                let v = if had_child {
                    ScalarValue::List(elems)
                } else {
                    ScalarValue::List(Vec::new())
                };
                (v, had_child, parent_slot)
            }
            FusedFrame::Obj {
                fields,
                parent_slot,
                had_child,
                ..
            } => {
                // An empty `{}` (no child events) wipes any overlaid object rather than preserving it.
                let v = if had_child {
                    ScalarValue::Struct(fields)
                } else {
                    ScalarValue::Struct(Vec::new())
                };
                (v, had_child, parent_slot)
            }
        };
        if self.depth == self.truncate_depth {
            self.nodes_used = 0;
            if !had_child && self.truncate_depth > 0 {
                return ((), SinkAction::Continue);
            }
            if !(self.on_value)(val) {
                self.stopped_by_cb = true;
                return ((), SinkAction::Stop);
            }
            return ((), SinkAction::Continue);
        }
        match self.build_stack.last_mut() {
            Some(FusedFrame::Arr { elems, .. }) => elems[parent_slot] = val,
            Some(FusedFrame::Obj { fields, .. }) => fields[parent_slot].1 = val,
            None => {}
        }
        ((), SinkAction::Continue)
    }
}

/// Fused bounded-RAM `fromstream(truncate_depth | truncate_stream)` document reconstructor.
///
/// Consumes [`StreamEvent`]s one by one, strips the first `truncate_depth` path elements (dropping
/// events whose path length `<= truncate_depth`), and yields each completed [`ScalarValue`]
/// directly without allocating intermediate jq path-event arrays.
pub struct FusedFromStream {
    truncate_depth: usize,
    max_depth: usize,
    max_nodes: usize,
    cur: Option<ScalarValue>,
    nodes_used: usize,
}

impl FusedFromStream {
    /// Creates a fused stream reconstructor with truncation depth `truncate_depth` (`0` = full
    /// document, `1` = elements of top-level array/object, etc.).
    #[must_use]
    pub const fn new(truncate_depth: usize, max_depth: usize, max_nodes: usize) -> Self {
        Self {
            truncate_depth,
            max_depth,
            max_nodes,
            cur: None,
            nodes_used: 0,
        }
    }

    /// Feeds one [`StreamEvent`], returning `Ok(Some(doc))` whenever a reconstructed value closes.
    pub fn push_event(&mut self, ev: &StreamEvent) -> Result<Option<ScalarValue>, String> {
        match ev {
            StreamEvent::Error { message, .. } => Err(message.clone()),
            StreamEvent::Leaf { path, value } => {
                if path.len() < self.truncate_depth {
                    return Ok(None);
                }
                let sub = &path[self.truncate_depth..];
                if sub.len() > self.max_depth {
                    return Err(String::from("fromstream depth limit exceeded"));
                }
                if sub.is_empty() {
                    if self.truncate_depth > 0 {
                        // Matches jq `truncate_stream`: drops events with `path.len() <= n`.
                        return Ok(None);
                    }
                    self.nodes_used = 0;
                    return Ok(Some(value.clone()));
                }
                let root = self.cur.get_or_insert(ScalarValue::Null);
                insert_path(
                    root,
                    sub,
                    value.clone(),
                    &mut self.nodes_used,
                    self.max_nodes,
                )?;
                Ok(None)
            }
            StreamEvent::Close { path } => {
                if path.len() <= self.truncate_depth {
                    return Ok(None);
                }
                let sub = &path[self.truncate_depth..];
                if sub.len() == 1 {
                    self.nodes_used = 0;
                    return Ok(self.cur.take());
                }
                Ok(None)
            }
        }
    }
}

fn insert_path(
    target: &mut ScalarValue,
    steps: &[StreamPathStep],
    val: ScalarValue,
    nodes_used: &mut usize,
    max_nodes: usize,
) -> Result<(), String> {
    let Some((first, rest)) = steps.split_first() else {
        *target = val;
        return Ok(());
    };
    match first {
        StreamPathStep::Index(i) => {
            let idx = usize::try_from(*i).map_err(|_| String::from("stream index overflow"))?;
            if idx > 1_000_000 {
                return Err(String::from("stream array index exceeds limit"));
            }
            if !matches!(target, ScalarValue::List(_)) {
                *target = ScalarValue::List(Vec::new());
            }
            if let ScalarValue::List(arr) = target {
                if idx >= arr.len() {
                    let growth = idx.saturating_add(1).saturating_sub(arr.len());
                    if max_nodes > 0 && nodes_used.saturating_add(growth) > max_nodes {
                        return Err(String::from("fromstream memory/node limit exceeded"));
                    }
                    *nodes_used = nodes_used.saturating_add(growth);
                    arr.resize(idx + 1, ScalarValue::Null);
                }
                insert_path(&mut arr[idx], rest, val, nodes_used, max_nodes)?;
            }
        }
        StreamPathStep::Key(k) => {
            if !matches!(target, ScalarValue::Struct(_)) {
                *target = ScalarValue::Struct(Vec::new());
            }
            if let ScalarValue::Struct(fields) = target {
                if let Some((_, existing)) =
                    fields.iter_mut().find(|(fk, _)| fk.as_ref() == k.as_str())
                {
                    insert_path(existing, rest, val, nodes_used, max_nodes)?;
                } else {
                    if max_nodes > 0 && nodes_used.saturating_add(1) > max_nodes {
                        return Err(String::from("fromstream memory/node limit exceeded"));
                    }
                    *nodes_used = nodes_used.saturating_add(1);
                    let mut child = ScalarValue::Null;
                    insert_path(&mut child, rest, val, nodes_used, max_nodes)?;
                    fields.push((k.clone().into_boxed_str(), child));
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    enum Ev {
        Open(NodeKind),
        Key(&'static str),
        Int(i64),
        Null,
        Close(NodeKind),
    }

    fn run_both(evs: &[Ev], depth: usize) -> (Vec<ScalarValue>, Vec<ScalarValue>) {
        // Pre-populate backing slice once so both sinks read identical offsets.
        let mut backing = Vec::new();
        let mut ranges = Vec::with_capacity(evs.len());
        for ev in evs {
            match *ev {
                Ev::Key(k) => {
                    let lo = backing.len() as u64;
                    backing.extend_from_slice(k.as_bytes());
                    ranges.push((lo, k.len() as u32));
                }
                Ev::Int(v) => {
                    let lo = backing.len() as u64;
                    let s = alloc::format!("{v}");
                    backing.extend_from_slice(s.as_bytes());
                    ranges.push((lo, s.len() as u32));
                }
                _ => ranges.push((0, 0)),
            }
        }
        let drive = |sink: &mut dyn FnMut(&Ev, u64, u32)| {
            for (ev, &(lo, len)) in evs.iter().zip(&ranges) {
                sink(ev, lo, len);
            }
        };

        let mut fused_out = Vec::new();
        {
            let mut fused = FusedStreamSink::new(&backing, depth, 64, 1024, |v| {
                fused_out.push(v);
                true
            });
            drive(&mut |ev, lo, len| match *ev {
                Ev::Open(k) => {
                    let _ = fused.on_open((), 0, k, NodeRole::Value);
                }
                Ev::Key(_) => {
                    let _ = fused.on_scalar((), lo, len, NodeKind::String, NodeRole::Key, 0);
                }
                Ev::Int(_) => {
                    let _ = fused.on_scalar((), lo, len, NodeKind::Number, NodeRole::Value, 0);
                }
                Ev::Null => {
                    let _ = fused.on_scalar((), 0, 0, NodeKind::Null, NodeRole::Value, 0);
                }
                Ev::Close(k) => {
                    let _ = fused.on_close((), 0, k);
                }
            });
        }

        let mut ref_out = Vec::new();
        {
            let mut recon = FusedFromStream::new(depth, 64, 1024);
            let mut stream = StreamSink::new(&backing, 0, 1024, |se| {
                if let Some(v) = recon.push_event(&se).unwrap() {
                    ref_out.push(v);
                }
                true
            });
            drive(&mut |ev, lo, len| match *ev {
                Ev::Open(k) => {
                    let _ = stream.on_open((), 0, k, NodeRole::Value);
                }
                Ev::Key(_) => {
                    let _ = stream.on_scalar((), lo, len, NodeKind::String, NodeRole::Key, 0);
                }
                Ev::Int(_) => {
                    let _ = stream.on_scalar((), lo, len, NodeKind::Number, NodeRole::Value, 0);
                }
                Ev::Null => {
                    let _ = stream.on_scalar((), 0, 0, NodeKind::Null, NodeRole::Value, 0);
                }
                Ev::Close(k) => {
                    let _ = stream.on_close((), 0, k);
                }
            });
        }
        (fused_out, ref_out)
    }

    #[test]
    fn fused_stream_sink_merges_duplicate_key_containers_matching_fromstream() {
        use NodeKind::{Array as Arr, Object as Obj};

        // 1. `[{"a":{"x":1},"a":{"y":2}}]` -> `{"a":{"x":1,"y":2}}` (depth 1 and 0).
        let dup_obj = vec![
            Ev::Open(Arr),
            Ev::Open(Obj),
            Ev::Key("a"),
            Ev::Open(Obj),
            Ev::Key("x"),
            Ev::Int(1),
            Ev::Close(Obj),
            Ev::Key("a"),
            Ev::Open(Obj),
            Ev::Key("y"),
            Ev::Int(2),
            Ev::Close(Obj),
            Ev::Close(Obj),
            Ev::Close(Arr),
        ];
        for depth in [0, 1] {
            let (got, want) = run_both(&dup_obj, depth);
            assert_eq!(got, want, "dup_obj depth={depth}");
        }
        let (got_d1, _) = run_both(&dup_obj, 1);
        assert_eq!(
            got_d1,
            vec![ScalarValue::Struct(vec![(
                Box::from("a"),
                ScalarValue::Struct(vec![
                    (Box::from("x"), ScalarValue::Int64(1)),
                    (Box::from("y"), ScalarValue::Int64(2)),
                ]),
            )])]
        );

        // 2. `[{"a":[1,2],"a":[3]}]` -> `{"a":[3,2]}` (prefix overlay preserves tail!).
        let dup_arr = vec![
            Ev::Open(Arr),
            Ev::Open(Obj),
            Ev::Key("a"),
            Ev::Open(Arr),
            Ev::Int(1),
            Ev::Int(2),
            Ev::Close(Arr),
            Ev::Key("a"),
            Ev::Open(Arr),
            Ev::Int(3),
            Ev::Close(Arr),
            Ev::Close(Obj),
            Ev::Close(Arr),
        ];
        for depth in [0, 1] {
            let (got, want) = run_both(&dup_arr, depth);
            assert_eq!(got, want, "dup_arr depth={depth}");
        }
        let (got_arr_d1, _) = run_both(&dup_arr, 1);
        assert_eq!(
            got_arr_d1,
            vec![ScalarValue::Struct(vec![(
                Box::from("a"),
                ScalarValue::List(vec![ScalarValue::Int64(3), ScalarValue::Int64(2)]),
            )])]
        );

        // 3. Empty containers `{}` and `[]` replace `existing` rather than merging.
        let empty_obj_replace = vec![
            Ev::Open(Obj),
            Ev::Key("a"),
            Ev::Open(Obj),
            Ev::Key("x"),
            Ev::Int(1),
            Ev::Close(Obj),
            Ev::Key("a"),
            Ev::Open(Obj),
            Ev::Close(Obj),
            Ev::Close(Obj),
        ];
        let (got_eo, want_eo) = run_both(&empty_obj_replace, 0);
        assert_eq!(got_eo, want_eo);
        assert_eq!(
            got_eo,
            vec![ScalarValue::Struct(vec![(
                Box::from("a"),
                ScalarValue::Struct(Vec::new()),
            )])]
        );

        let empty_arr_replace = vec![
            Ev::Open(Obj),
            Ev::Key("a"),
            Ev::Open(Arr),
            Ev::Int(1),
            Ev::Int(2),
            Ev::Close(Arr),
            Ev::Key("a"),
            Ev::Open(Arr),
            Ev::Close(Arr),
            Ev::Close(Obj),
        ];
        let (got_ea, want_ea) = run_both(&empty_arr_replace, 0);
        assert_eq!(got_ea, want_ea);
        assert_eq!(
            got_ea,
            vec![ScalarValue::Struct(vec![(
                Box::from("a"),
                ScalarValue::List(Vec::new()),
            )])]
        );

        // 4. Nested list-of-objects merge: `{"a":[{"x":1},{"z":3}],"a":[{"y":2}]}`.
        let nested = vec![
            Ev::Open(Obj),
            Ev::Key("a"),
            Ev::Open(Arr),
            Ev::Open(Obj),
            Ev::Key("x"),
            Ev::Int(1),
            Ev::Close(Obj),
            Ev::Open(Obj),
            Ev::Key("z"),
            Ev::Int(3),
            Ev::Close(Obj),
            Ev::Close(Arr),
            Ev::Key("a"),
            Ev::Open(Arr),
            Ev::Open(Obj),
            Ev::Key("y"),
            Ev::Int(2),
            Ev::Close(Obj),
            Ev::Close(Arr),
            Ev::Close(Obj),
        ];
        let (got_n, want_n) = run_both(&nested, 0);
        assert_eq!(got_n, want_n);
    }

    #[test]
    fn fused_stream_sink_preserves_intermediate_nested_resets_on_duplicate_keys() {
        use NodeKind::{Array as Arr, Object as Obj};

        // 1. `{"a":{"c":[1,2]},"a":{"c":null,"c":[9]}}` -> `{"a":{"c":[9]}}` (intermediate null wipes `[1,2]`).
        let null_reset = vec![
            Ev::Open(Obj),
            Ev::Key("a"),
            Ev::Open(Obj),
            Ev::Key("c"),
            Ev::Open(Arr),
            Ev::Int(1),
            Ev::Int(2),
            Ev::Close(Arr),
            Ev::Close(Obj),
            Ev::Key("a"),
            Ev::Open(Obj),
            Ev::Key("c"),
            Ev::Null,
            Ev::Key("c"),
            Ev::Open(Arr),
            Ev::Int(9),
            Ev::Close(Arr),
            Ev::Close(Obj),
            Ev::Close(Obj),
        ];
        let (got_nr, want_nr) = run_both(&null_reset, 0);
        assert_eq!(got_nr, want_nr);
        assert_eq!(
            got_nr,
            vec![ScalarValue::Struct(vec![(
                Box::from("a"),
                ScalarValue::Struct(vec![(
                    Box::from("c"),
                    ScalarValue::List(vec![ScalarValue::Int64(9)]),
                )]),
            )])]
        );

        // 2. `{"a":{"c":[1,2]},"a":{"c":[],"c":[9]}}` -> `{"a":{"c":[9]}}` (intermediate `[]` wipes `[1,2]`).
        let empty_arr_reset = vec![
            Ev::Open(Obj),
            Ev::Key("a"),
            Ev::Open(Obj),
            Ev::Key("c"),
            Ev::Open(Arr),
            Ev::Int(1),
            Ev::Int(2),
            Ev::Close(Arr),
            Ev::Close(Obj),
            Ev::Key("a"),
            Ev::Open(Obj),
            Ev::Key("c"),
            Ev::Open(Arr),
            Ev::Close(Arr),
            Ev::Key("c"),
            Ev::Open(Arr),
            Ev::Int(9),
            Ev::Close(Arr),
            Ev::Close(Obj),
            Ev::Close(Obj),
        ];
        let (got_ear, want_ear) = run_both(&empty_arr_reset, 0);
        assert_eq!(got_ear, want_ear);
        assert_eq!(got_ear, got_nr);

        // 3. `{"a":{"c":{"x":1}},"a":{"c":{},"c":{"y":2}}}` -> `{"a":{"c":{"y":2}}}` (intermediate `{}` wipes `{"x":1}`).
        let empty_obj_reset = vec![
            Ev::Open(Obj),
            Ev::Key("a"),
            Ev::Open(Obj),
            Ev::Key("c"),
            Ev::Open(Obj),
            Ev::Key("x"),
            Ev::Int(1),
            Ev::Close(Obj),
            Ev::Close(Obj),
            Ev::Key("a"),
            Ev::Open(Obj),
            Ev::Key("c"),
            Ev::Open(Obj),
            Ev::Close(Obj),
            Ev::Key("c"),
            Ev::Open(Obj),
            Ev::Key("y"),
            Ev::Int(2),
            Ev::Close(Obj),
            Ev::Close(Obj),
            Ev::Close(Obj),
        ];
        let (got_eor, want_eor) = run_both(&empty_obj_reset, 0);
        assert_eq!(got_eor, want_eor);
        assert_eq!(
            got_eor,
            vec![ScalarValue::Struct(vec![(
                Box::from("a"),
                ScalarValue::Struct(vec![(
                    Box::from("c"),
                    ScalarValue::Struct(vec![(Box::from("y"), ScalarValue::Int64(2))]),
                )]),
            )])]
        );

        // 4. Nested inside arrays: `[{"a":[{"c":[1,2]},{"d":99}],"a":[{"c":null,"c":[9]}]}]`
        //    at both depth 0 and depth 1 -> element 0's `c` resets to `[9]` while element 1 stays `{"d":99}`.
        let nested_in_arr = vec![
            Ev::Open(Arr),
            Ev::Open(Obj),
            Ev::Key("a"),
            Ev::Open(Arr),
            Ev::Open(Obj),
            Ev::Key("c"),
            Ev::Open(Arr),
            Ev::Int(1),
            Ev::Int(2),
            Ev::Close(Arr),
            Ev::Close(Obj),
            Ev::Open(Obj),
            Ev::Key("d"),
            Ev::Int(99),
            Ev::Close(Obj),
            Ev::Close(Arr),
            Ev::Key("a"),
            Ev::Open(Arr),
            Ev::Open(Obj),
            Ev::Key("c"),
            Ev::Null,
            Ev::Key("c"),
            Ev::Open(Arr),
            Ev::Int(9),
            Ev::Close(Arr),
            Ev::Close(Obj),
            Ev::Close(Arr),
            Ev::Close(Obj),
            Ev::Close(Arr),
        ];
        for depth in [0, 1] {
            let (got, want) = run_both(&nested_in_arr, depth);
            assert_eq!(got, want, "nested_in_arr depth={depth}");
        }
        let (got_d1, _) = run_both(&nested_in_arr, 1);
        assert_eq!(
            got_d1,
            vec![ScalarValue::Struct(vec![(
                Box::from("a"),
                ScalarValue::List(vec![
                    ScalarValue::Struct(vec![(
                        Box::from("c"),
                        ScalarValue::List(vec![ScalarValue::Int64(9)]),
                    )]),
                    ScalarValue::Struct(vec![(Box::from("d"), ScalarValue::Int64(99))]),
                ]),
            )])]
        );
    }
}
