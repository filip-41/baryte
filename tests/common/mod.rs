#![allow(dead_code)]

use baryte::formats::json::{ParseOptions, parse_with_tier};
use baryte::kern::{IsaTier, detect_tier};
use baryte::model::{
    DemandSink, NodeKind, NodeRole, ParseError, ParseErrorKind, SinkAction, node_flags,
    unescape_json_string,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FoundSpan {
    pub lo: u64,
    pub end: u64,
    pub kind: NodeKind,
    pub flags: u16,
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

pub fn find_first_key_with_tier(
    src: &[u8],
    key: &[u8],
    tier: IsaTier,
    opts: ParseOptions,
) -> Result<Option<FoundSpan>, ParseError> {
    let mut sink = FindFirstKeySink::new(src, key);
    match parse_with_tier(src, &mut sink, tier, opts) {
        Ok(_) => Ok(sink.found),
        Err(e) if e.kind == ParseErrorKind::SinkAborted && sink.oom => {
            Err(ParseError::from_u64(e.offset, ParseErrorKind::OutOfMemory))
        }
        Err(e) => Err(e),
    }
}

pub fn find_first_key(src: &[u8], key: &[u8]) -> Result<Option<FoundSpan>, ParseError> {
    find_first_key_with_tier(src, key, detect_tier(), ParseOptions::default())
}
