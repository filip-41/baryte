//! Zero-DOM JSON `--stream` driver directly over [`crate::formats::json::parse_with_options`] and
//! [`crate::model::stream::StreamSink`], plus bounded-RAM [`fromstream_json_truncated`].

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;

use crate::model::columnar::ScalarValue;
#[cfg(test)]
use crate::model::stream::FusedFromStream;
use crate::model::stream::{FusedStreamSink, JsonStreamConfig, StreamEvent, StreamSink};

use super::{ParseOptions, parser::parse_with_options_cold};

/// Zero-DOM JSON `--stream` driver directly over [`crate::formats::json::parse_with_options`] and
/// [`crate::model::DemandSink`] — allocates zero `TreeTape` nodes.
#[inline]
pub fn stream_json_zero_dom<F>(
    src: &[u8],
    cfg: JsonStreamConfig,
    mut on_event: F,
) -> Result<(), String>
where
    F: FnMut(StreamEvent) -> bool,
{
    stream_json_zero_dom_dyn(src, cfg, &mut on_event)
}

#[inline(never)]
fn stream_json_zero_dom_dyn(
    src: &[u8],
    cfg: JsonStreamConfig,
    on_event: &mut dyn FnMut(StreamEvent) -> bool,
) -> Result<(), String> {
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
        let mut sink = StreamSink::new(slice, emitted, cfg.max_nodes, &mut *on_event);

        match parse_with_options_cold(slice, &mut sink, parse_opts) {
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

/// Streams JSON zero-DOM and invokes `on_value` for each reconstructed value under fused
/// `fromstream(truncate_depth | truncate_stream)` without allocating [`StreamEvent`]s.
#[inline]
pub fn stream_json_fused_truncated<F>(
    src: &[u8],
    truncate_depth: usize,
    cfg: JsonStreamConfig,
    mut on_value: F,
) -> Result<(), String>
where
    F: FnMut(ScalarValue) -> bool,
{
    stream_json_fused_truncated_dyn(src, truncate_depth, cfg, &mut on_value)
}

#[inline(never)]
fn stream_json_fused_truncated_dyn(
    src: &[u8],
    truncate_depth: usize,
    cfg: JsonStreamConfig,
    on_value: &mut dyn FnMut(ScalarValue) -> bool,
) -> Result<(), String> {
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

    while pos < src.len() {
        let slice = &src[pos..];
        let mut sink = FusedStreamSink::new(
            slice,
            truncate_depth,
            cfg.max_depth,
            cfg.max_nodes,
            &mut *on_value,
        );
        match parse_with_options_cold(slice, &mut sink, parse_opts) {
            Ok(consumed) => {
                if let Some(e) = sink.take_error() {
                    return Err(e);
                }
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
            Err(e) => {
                if let Some(err_msg) = sink.take_error() {
                    return Err(err_msg);
                }
                let abs_off = pos.saturating_add(e.offset as usize);
                return Err(alloc::format!(
                    "parse error at byte {abs_off}: {:?}",
                    e.kind
                ));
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
    let mut out = Vec::new();
    stream_json_fused_truncated(src, truncate_depth, cfg, |v| {
        out.push(v);
        true
    })?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_fromstream(
        src: &[u8],
        truncate_depth: usize,
        cfg: JsonStreamConfig,
    ) -> Result<Vec<ScalarValue>, String> {
        let mut recon = FusedFromStream::new(truncate_depth, cfg.max_depth, cfg.max_nodes);
        let mut out = Vec::new();
        let mut err_slot = None;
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

    #[test]
    fn fused_stream_sink_matches_event_reconstructor_exact_parity() {
        let docs: &[&[u8]] = &[
            br#"42"#,
            br#"[]"#,
            br#"{}"#,
            br#"[1, {}, [], {"a": 1, "a": 2, "b": {"c": [], "d": "x\ny"}}]"#,
            br#"[{"k": [1, 2]}, {"k": []}, {"k": {"p": true, "q": null, "r": -3.5}}]"#,
            br#"{"a":1} {"b":[2,3]}"#,
        ];
        let cfg = JsonStreamConfig::default();
        for &doc in docs {
            for depth in 0..=2 {
                let got = fromstream_json_truncated(doc, depth, cfg);
                let want = reference_fromstream(doc, depth, cfg);
                assert_eq!(
                    got,
                    want,
                    "depth={depth} doc={}",
                    core::str::from_utf8(doc).unwrap()
                );
            }
        }
        // Early callback stop yields only the requested prefix.
        let mut prefix = Vec::new();
        stream_json_fused_truncated(br#"[{"a":1},{"a":2},{"a":3}]"#, 1, cfg, |v| {
            prefix.push(v);
            prefix.len() < 2
        })
        .unwrap();
        assert_eq!(prefix.len(), 2);
    }
}
