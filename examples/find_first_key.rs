//! Example: zero-DOM early-stopping top-level key lookup via a custom [`DemandSink`].
//!
//! Demonstrates [`SinkAction::SkipSubtree`] (skipping unmatched fields without allocating a tape)
//! and [`SinkAction::Stop`] (stopping immediately once the target field finishes).
//!
//! Run with:
//! `cargo run --example find_first_key`
//! or pass a file path and key name:
//! `cargo run --example find_first_key -- path/to/file.json target_key`

use std::env;
use std::fs;
use std::process;

use baryte::formats::json::parse;
use baryte::model::{
    DemandSink, NodeKind, NodeRole, ParseError, ParseErrorKind, SinkAction, node_flags,
    unescape_json_string,
};

/// Byte range of a matched top-level JSON value.
///
/// For `NodeKind::String`, `lo..end` excludes the surrounding quotes; for containers,
/// `lo..end` includes the enclosing `{...}` or `[...]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FoundSpan {
    lo: u64,
    end: u64,
    kind: NodeKind,
    flags: u16,
}

struct FindFirstKeySink<'a> {
    src: &'a [u8],
    key: &'a [u8],
    depth: usize,
    matched_key: bool,
    capturing_container: Option<(u64, NodeKind)>,
    found: Option<FoundSpan>,
    oom: bool,
    decode_buf: Vec<u8>,
}

impl<'a> FindFirstKeySink<'a> {
    const fn new(src: &'a [u8], key: &'a [u8]) -> Self {
        Self {
            src,
            key,
            depth: 0,
            matched_key: false,
            capturing_container: None,
            found: None,
            oom: false,
            decode_buf: Vec::new(),
        }
    }
}

impl DemandSink for FindFirstKeySink<'_> {
    type Regs = ();

    fn init_regs(&mut self) {}
    fn finish_regs(&mut self, _: ()) {}

    fn on_scalar(
        &mut self,
        _: (),
        lo: u64,
        len: u32,
        kind: NodeKind,
        role: NodeRole,
        flags: u16,
    ) -> ((), SinkAction) {
        if self.depth == 0 {
            return ((), SinkAction::Stop);
        }
        if self.depth == 1 {
            if role == NodeRole::Key {
                let raw = &self.src[lo as usize..lo as usize + len as usize];
                self.matched_key = if (flags & node_flags::NEEDS_DECODE) == 0 {
                    raw == self.key
                } else {
                    if unescape_json_string(raw, &mut self.decode_buf).is_err() {
                        self.oom = true;
                        return ((), SinkAction::Abort);
                    }
                    self.decode_buf.as_slice() == self.key
                };
                if !self.matched_key {
                    return ((), SinkAction::SkipSubtree);
                }
            } else if self.matched_key {
                self.found = Some(FoundSpan {
                    lo,
                    end: lo + u64::from(len),
                    kind,
                    flags,
                });
                return ((), SinkAction::Stop);
            }
        }
        ((), SinkAction::Continue)
    }

    fn on_open(&mut self, _: (), lo: u64, kind: NodeKind, _: NodeRole) -> ((), SinkAction) {
        if self.depth == 0 && kind != NodeKind::Object {
            return ((), SinkAction::Stop);
        }
        if self.depth == 1 && self.matched_key {
            self.capturing_container = Some((lo, kind));
            self.matched_key = false;
        }
        self.depth += 1;
        ((), SinkAction::Continue)
    }

    fn on_close(&mut self, _: (), close_offset: u64, _: NodeKind) -> ((), SinkAction) {
        self.depth -= 1;
        if self.depth == 1
            && let Some((lo, kind)) = self.capturing_container.take()
        {
            self.found = Some(FoundSpan {
                lo,
                end: close_offset + 1,
                kind,
                flags: 0,
            });
            return ((), SinkAction::Stop);
        }
        ((), SinkAction::Continue)
    }
}

fn find_first_key(src: &[u8], key: &[u8]) -> Result<Option<FoundSpan>, ParseError> {
    let mut sink = FindFirstKeySink::new(src, key);
    match parse(src, &mut sink) {
        Ok(_) => Ok(sink.found),
        Err(e) if e.kind == ParseErrorKind::SinkAborted && sink.oom => {
            Err(ParseError::from_u64(e.offset, ParseErrorKind::OutOfMemory))
        }
        Err(e) => Err(e),
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let (data, key): (Vec<u8>, String) = match args.as_slice() {
        [] => (
            br#"{"ignored": [1, {"nested": true}], "target": "hello\u0021", "tail": 99}"#.to_vec(),
            "target".to_owned(),
        ),
        [path, key] => {
            let bytes = fs::read(path).unwrap_or_else(|e| {
                eprintln!("failed to read {path}: {e}");
                process::exit(1);
            });
            (bytes, key.clone())
        }
        _ => {
            eprintln!("usage: find_first_key [<file.json> <key>]");
            process::exit(2);
        }
    };

    match find_first_key(&data, key.as_bytes()) {
        Ok(Some(span)) => {
            let raw = &data[span.lo as usize..span.end as usize];
            if span.kind == NodeKind::String && (span.flags & node_flags::NEEDS_DECODE) != 0 {
                let mut decoded = Vec::new();
                unescape_json_string(raw, &mut decoded).expect("valid JSON string");
                println!(
                    "found {:?} at {}..{}: {}",
                    span.kind,
                    span.lo,
                    span.end,
                    String::from_utf8_lossy(&decoded)
                );
            } else {
                println!(
                    "found {:?} at {}..{}: {}",
                    span.kind,
                    span.lo,
                    span.end,
                    String::from_utf8_lossy(raw)
                );
            }
        }
        Ok(None) => println!("key {key:?} not found"),
        Err(e) => {
            eprintln!("parse error: {e}");
            process::exit(1);
        }
    }
}
