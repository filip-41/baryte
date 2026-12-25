//! Universal zero-DOM JSON `--stream` driver directly on [`crate::model::DemandSink`] (zero
//! `TreeTape` allocation), `--stream-errors` recovery, and fused `fromstream(N | truncate_stream)`
//! bounded-RAM reconstruction.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;

use crate::model::columnar::ScalarValue;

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

/// Zero-DOM JSON `--stream` driver directly over `formats::json::parse_with_options` and
/// [`crate::model::DemandSink`] — allocates zero `TreeTape` nodes!
#[cfg(feature = "fmt-json")]
pub fn stream_json_zero_dom<F>(
    src: &[u8],
    cfg: JsonStreamConfig,
    mut on_event: F,
) -> Result<(), String>
where
    F: FnMut(StreamEvent) -> bool,
{
    use crate::formats::json::{ParseOptions, parse_with_options};
    use crate::model::{
        DemandSink, NodeKind, NodeRole, SinkAction, node_flags, unescape_json_string,
    };

    struct Frame {
        is_array: bool,
        next_idx: u64,
        had_child: bool,
        last_step: Option<StreamPathStep>,
    }

    struct StreamSink<'a, F> {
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

    impl<F: FnMut(StreamEvent) -> bool> StreamSink<'_, F> {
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
            let raw = &self.src[lo as usize..lo as usize + len as usize];
            if (flags & node_flags::NEEDS_DECODE) == 0 {
                String::from_utf8_lossy(raw).into_owned()
            } else {
                let _ = unescape_json_string(raw, &mut self.unesc_buf);
                String::from_utf8_lossy(&self.unesc_buf).into_owned()
            }
        }
    }

    impl<F: FnMut(StreamEvent) -> bool> DemandSink for StreamSink<'_, F> {
        type Regs = ();
        fn init_regs(&mut self) {}
        fn finish_regs(&mut self, _: ()) {}

        fn on_open(
            &mut self,
            _: (),
            _lo: u64,
            kind: NodeKind,
            _role: NodeRole,
        ) -> ((), SinkAction) {
            if let Some(parent) = self.stack.last_mut() {
                parent.had_child = true;
                if parent.is_array {
                    let step = StreamPathStep::Index(parent.next_idx);
                    parent.next_idx += 1;
                    parent.last_step = Some(step.clone());
                    self.path.push(step);
                } else {
                    parent.last_step = self.path.last().cloned();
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
                    parent.last_step = Some(step.clone());
                    self.path.push(step);
                } else {
                    parent.last_step = self.path.last().cloned();
                }
                true
            } else {
                false
            };

            let val = match kind {
                NodeKind::Null => ScalarValue::Null,
                NodeKind::False => ScalarValue::Bool(false),
                NodeKind::True => ScalarValue::Bool(true),
                NodeKind::String => ScalarValue::Utf8(self.decode_str(lo, len, flags)),
                NodeKind::Number => {
                    let raw = &self.src[lo as usize..lo as usize + len as usize];
                    let s = core::str::from_utf8(raw).unwrap_or("0");
                    if (flags & node_flags::HAS_FRAC_OR_EXP) == 0 {
                        if let Ok(iv) = s.parse::<i64>() {
                            ScalarValue::Int64(iv)
                        } else if let Ok(iv) = s.parse::<i128>() {
                            ScalarValue::Int128(iv)
                        } else {
                            ScalarValue::Float64(s.parse::<f64>().unwrap_or(0.0))
                        }
                    } else {
                        ScalarValue::Float64(s.parse::<f64>().unwrap_or(0.0))
                    }
                }
                _ => ScalarValue::Null,
            };

            let act = self.emit(StreamEvent::Leaf {
                path: self.path.clone(),
                value: val,
            });
            if has_parent {
                self.path.pop();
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
            if !self.stack.is_empty() {
                self.path.pop();
            }
            ((), act)
        }
    }

    let mut pos = if src.starts_with(&[0xEF, 0xBB, 0xBF]) {
        3
    } else {
        0
    };
    while pos < src.len() && matches!(src[pos], b' ' | b'\t' | b'\n' | b'\r') {
        pos += 1;
    }

    let parse_opts = ParseOptions {
        max_depth: cfg.max_depth,
        allow_bom: false,
        allow_trailing: true,
    };
    let mut emitted = 0usize;

    while pos < src.len() {
        let slice = &src[pos..];
        let mut sink = StreamSink {
            src: slice,
            path: Vec::new(),
            stack: Vec::new(),
            unesc_buf: Vec::new(),
            emitted,
            max_nodes: cfg.max_nodes,
            last_end: 0,
            stopped_by_cb: false,
            overflowed: false,
            on_event: &mut on_event,
        };

        match parse_with_options(slice, &mut sink, parse_opts) {
            Ok(consumed) => {
                emitted = sink.emitted;
                if sink.stopped_by_cb {
                    return Ok(());
                }
                let step = (consumed as usize).max(1);
                pos = pos.saturating_add(step).min(src.len());
                while pos < src.len() && matches!(src[pos], b' ' | b'\t' | b'\n' | b'\r') {
                    pos += 1;
                }
            }
            Err(_) if sink.stopped_by_cb => return Ok(()),
            Err(_) if sink.overflowed => return Err(String::from("stream event limit exceeded")),
            Err(e) => {
                let err_off = e.offset as usize;
                let abs_off = pos.saturating_add(err_off);
                let msg = alloc::format!("parse error at byte {abs_off}: {:?}", e.kind);
                if cfg.stream_errors {
                    let mut path = sink.path;
                    // When an error occurs inside an array before the element's `on_scalar`/`on_open`,
                    // include the active array index (`next_idx`) in the reported error path.
                    if let Some(top) = sink.stack.last()
                        && top.is_array
                    {
                        let lo = sink.last_end.min(slice.len());
                        let hi = err_off.min(slice.len());
                        if !top.had_child || (lo <= hi && slice[lo..hi].contains(&b',')) {
                            path.push(StreamPathStep::Index(top.next_idx));
                        }
                    }
                    let _ = (sink.on_event)(StreamEvent::Error { message: msg, path });
                    return Ok(());
                }
                return Err(msg);
            }
        }
    }
    Ok(())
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

/// Convenience helper: streams JSON zero-DOM and reconstructs values via fused
/// `fromstream(truncate_depth | truncate_stream)`.
#[cfg(feature = "fmt-json")]
pub fn fromstream_json_truncated(
    src: &[u8],
    truncate_depth: usize,
    cfg: JsonStreamConfig,
) -> Result<Vec<ScalarValue>, String> {
    let mut recon = FusedFromStream::new(truncate_depth, cfg.max_depth, cfg.max_nodes);
    let mut out = Vec::new();
    let mut err_slot: Option<String> = None;
    stream_json_zero_dom(src, cfg, |ev| match recon.push_event(&ev) {
        Ok(Some(v)) => {
            out.push(v);
            true
        }
        Ok(None) => true,
        Err(e) => {
            err_slot = Some(e);
            false
        }
    })?;
    if let Some(e) = err_slot {
        return Err(e);
    }
    Ok(out)
}
