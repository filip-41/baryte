//! Zero-DOM JSON `--stream` driver directly over [`crate::formats::json::parse_with_options`] and
//! [`crate::model::stream::StreamSink`], plus bounded-RAM [`fromstream_json_truncated`].

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;

use crate::model::columnar::ScalarValue;
pub use crate::model::stream::{
    FusedFromStream, JsonStreamConfig, StreamEvent, StreamPathStep, StreamSink,
};

use super::{ParseOptions, parse_with_options};

/// Zero-DOM JSON `--stream` driver directly over [`parse_with_options`] and
/// [`crate::model::DemandSink`] — allocates zero `TreeTape` nodes.
pub fn stream_json_zero_dom<F>(
    src: &[u8],
    cfg: JsonStreamConfig,
    mut on_event: F,
) -> Result<(), String>
where
    F: FnMut(StreamEvent) -> bool,
{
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
        let mut sink = StreamSink::new(slice, emitted, cfg.max_nodes, &mut on_event);

        match parse_with_options(slice, &mut sink, parse_opts) {
            Ok(consumed) => {
                emitted = sink.emitted();
                if sink.stopped_by_cb() {
                    return Ok(());
                }
                let step = (consumed as usize).max(1);
                pos = pos.saturating_add(step).min(src.len());
                while pos < src.len() && matches!(src[pos], b' ' | b'\t' | b'\n' | b'\r') {
                    pos += 1;
                }
            }
            Err(_) if sink.stopped_by_cb() => return Ok(()),
            Err(_) if sink.overflowed() => return Err(String::from("stream event limit exceeded")),
            Err(e) => {
                let err_off = e.offset as usize;
                let abs_off = pos.saturating_add(err_off);
                let msg = alloc::format!("parse error at byte {abs_off}: {:?}", e.kind);
                if cfg.stream_errors {
                    sink.emit_parse_error(err_off, msg);
                    return Ok(());
                }
                return Err(msg);
            }
        }
    }
    Ok(())
}

/// Convenience helper: streams JSON zero-DOM and reconstructs values via fused
/// `fromstream(truncate_depth | truncate_stream)`.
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
