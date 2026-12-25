#![no_main]

use std::sync::OnceLock;

use libfuzzer_sys::fuzz_target;
use stury::formats::json::{
    Framing, ParseOptions, StreamOptions, parse_with_tier, validate_stream_with_tier,
};
use stury::host::{InlineExecutor, NeverCancel, ThreadPoolExecutor};
use stury::kern::{IsaTier, detect_tier};
use stury::model::{
    DemandSink, NodeKind, NodeRole, ParseErrorKind, SinkAction, unescape_json_string,
    unescape_json_string_append,
};

fn decode_hex_nibble_ref(b: u8) -> Option<u16> {
    match b {
        b'0'..=b'9' => Some(u16::from(b - b'0')),
        b'a'..=b'f' => Some(u16::from(b - b'a' + 10)),
        b'A'..=b'F' => Some(u16::from(b - b'A' + 10)),
        _ => None,
    }
}

fn decode_hex4_ref(slice: &[u8]) -> Option<u16> {
    if slice.len() < 4 {
        return None;
    }
    let d0 = decode_hex_nibble_ref(slice[0])?;
    let d1 = decode_hex_nibble_ref(slice[1])?;
    let d2 = decode_hex_nibble_ref(slice[2])?;
    let d3 = decode_hex_nibble_ref(slice[3])?;
    Some((d0 << 12) | (d1 << 8) | (d2 << 4) | d3)
}

/// Pure byte-by-byte scalar reference RFC 8259 unescaper matching `unescape_json_string_append`.
fn ref_unescape_json_string(raw: &[u8]) -> Result<Vec<u8>, ParseErrorKind> {
    let mut out = Vec::with_capacity(raw.len());
    let mut i = 0usize;
    while i < raw.len() {
        let b = raw[i];
        if b != b'\\' {
            out.push(b);
            i += 1;
            continue;
        }
        if i + 1 >= raw.len() {
            return Err(ParseErrorKind::UnexpectedEof);
        }
        let esc = raw[i + 1];
        match esc {
            b'"' => {
                out.push(b'"');
                i += 2;
            }
            b'\\' => {
                out.push(b'\\');
                i += 2;
            }
            b'/' => {
                out.push(b'/');
                i += 2;
            }
            b'b' => {
                out.push(0x08);
                i += 2;
            }
            b'f' => {
                out.push(0x0C);
                i += 2;
            }
            b'n' => {
                out.push(b'\n');
                i += 2;
            }
            b'r' => {
                out.push(b'\r');
                i += 2;
            }
            b't' => {
                out.push(b'\t');
                i += 2;
            }
            b'u' => {
                if i + 6 > raw.len() {
                    return Err(ParseErrorKind::UnexpectedEof);
                }
                let hi = decode_hex4_ref(&raw[i + 2..i + 6])
                    .ok_or(ParseErrorKind::InvalidUnicodeEscape)?;
                i += 6;
                if (0xD800..=0xDBFF).contains(&hi) {
                    if i + 6 > raw.len() {
                        let truncated = i == raw.len()
                            || (raw[i] == b'\\' && raw.get(i + 1).is_none_or(|&c| c == b'u'));
                        return Err(if truncated {
                            ParseErrorKind::UnexpectedEof
                        } else {
                            ParseErrorKind::InvalidUnicodeEscape
                        });
                    }
                    if raw[i] != b'\\' || raw[i + 1] != b'u' {
                        return Err(ParseErrorKind::InvalidUnicodeEscape);
                    }
                    let lo = decode_hex4_ref(&raw[i + 2..i + 6])
                        .ok_or(ParseErrorKind::InvalidUnicodeEscape)?;
                    if !(0xDC00..=0xDFFF).contains(&lo) {
                        return Err(ParseErrorKind::InvalidUnicodeEscape);
                    }
                    i += 6;
                    let cp = 0x10000 + ((u32::from(hi - 0xD800) << 10) | u32::from(lo - 0xDC00));
                    let ch = char::from_u32(cp).unwrap();
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                } else if (0xDC00..=0xDFFF).contains(&hi) {
                    return Err(ParseErrorKind::InvalidUnicodeEscape);
                } else {
                    let ch = char::from_u32(u32::from(hi)).unwrap();
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
            _ => return Err(ParseErrorKind::InvalidEscape),
        }
    }
    Ok(out)
}

fn shared_pool() -> &'static ThreadPoolExecutor {
    static POOL: OnceLock<ThreadPoolExecutor> = OnceLock::new();
    POOL.get_or_init(|| ThreadPoolExecutor::new(2))
}

#[derive(Clone, Copy)]
enum Trigger {
    Stop,
    SkipSubtree,
    SkipRest,
}

struct FuzzSink {
    target: usize,
    trigger: Trigger,
    seen: usize,
    events: Vec<(u64, u32, u8, u8)>,
}

impl DemandSink for FuzzSink {
    const CAN_SKIP: bool = true;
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
        _: u16,
    ) -> ((), SinkAction) {
        let idx = self.seen;
        self.seen += 1;
        self.events.push((lo, len, kind as u8, role as u8));
        let act = if idx == self.target {
            match self.trigger {
                Trigger::Stop => SinkAction::Stop,
                Trigger::SkipSubtree => SinkAction::Continue,
                Trigger::SkipRest => {
                    if role == NodeRole::Key {
                        SinkAction::Continue
                    } else {
                        SinkAction::SkipRestOfContainer
                    }
                }
            }
        } else {
            SinkAction::Continue
        };
        ((), act)
    }

    fn on_open(&mut self, _: (), lo: u64, kind: NodeKind, role: NodeRole) -> ((), SinkAction) {
        let idx = self.seen;
        self.seen += 1;
        self.events.push((lo, 1, kind as u8, role as u8));
        let act = if idx == self.target {
            match self.trigger {
                Trigger::Stop => SinkAction::Stop,
                Trigger::SkipSubtree => SinkAction::SkipSubtree,
                Trigger::SkipRest => SinkAction::Continue,
            }
        } else {
            SinkAction::Continue
        };
        ((), act)
    }

    fn on_close(&mut self, _: (), lo: u64, kind: NodeKind) -> ((), SinkAction) {
        let idx = self.seen;
        self.seen += 1;
        self.events.push((lo, 0, kind as u8, 255));
        let act = if idx == self.target {
            match self.trigger {
                Trigger::Stop => SinkAction::Stop,
                Trigger::SkipSubtree => SinkAction::Continue,
                Trigger::SkipRest => SinkAction::SkipRestOfContainer,
            }
        } else {
            SinkAction::Continue
        };
        ((), act)
    }
}

fuzz_target!(|data: &[u8]| {
    if data.len() < 2 || data.len() > 32_768 {
        return;
    }

    let b0 = data[0];
    let b1 = data[1];
    let src = &data[2..];

    let framing = match b0 & 3 {
        0 => Framing::Ndjson,
        1 => Framing::Rfc7464,
        _ => Framing::Concatenated,
    };
    let chunk_size = match (b0 >> 2) & 3 {
        0 => 1,
        1 => 13,
        2 => 64,
        _ => 256,
    };
    let limit = match (b0 >> 4) & 3 {
        0 => None,
        1 => Some(0),
        2 => Some(1),
        _ => Some(3),
    };
    let max_depth = match (b0 >> 6) & 3 {
        0 => 1,
        1 => 4,
        2 => 32,
        _ => 256,
    };

    let parse_opts = ParseOptions {
        max_depth,
        allow_bom: (b1 & 1) != 0,
        allow_trailing: false,
    };
    let active = detect_tier();

    // 1. Stream determinism across chunk sizes, threads, and SIMD vs Portable tiers.
    let ref_opts = StreamOptions {
        parse: parse_opts,
        chunk_size: 4096,
        limit,
        ..StreamOptions::default()
    };
    let test_opts = StreamOptions {
        parse: parse_opts,
        chunk_size,
        limit,
        ..StreamOptions::default()
    };

    let ref_st = validate_stream_with_tier(
        src,
        framing,
        ref_opts,
        IsaTier::Portable,
        &InlineExecutor,
        &NeverCancel,
    );
    let simd_st = validate_stream_with_tier(
        src,
        framing,
        test_opts,
        active,
        &InlineExecutor,
        &NeverCancel,
    );
    assert_eq!(
        simd_st, ref_st,
        "stream mismatch framing={framing:?} cs={chunk_size} lim={limit:?}"
    );

    if framing != Framing::Concatenated && src.len() >= 16 {
        let mt_st =
            validate_stream_with_tier(src, framing, test_opts, active, shared_pool(), &NeverCancel);
        assert_eq!(
            mt_st, ref_st,
            "MT stream mismatch framing={framing:?} cs={chunk_size}"
        );
    }

    // 2. SkipSubtree / SkipRestOfContainer / Stop parity: active SIMD == Portable.
    let trigger = match (b1 >> 1) & 3 {
        0 => Trigger::Stop,
        1 => Trigger::SkipSubtree,
        _ => Trigger::SkipRest,
    };
    let target = ((b1 >> 3) & 15) as usize;
    let mut s_port = FuzzSink {
        target,
        trigger,
        seen: 0,
        events: Vec::new(),
    };
    let mut s_simd = FuzzSink {
        target,
        trigger,
        seen: 0,
        events: Vec::new(),
    };
    let r_port = parse_with_tier(src, &mut s_port, IsaTier::Portable, parse_opts);
    let r_simd = parse_with_tier(src, &mut s_simd, active, parse_opts);
    assert_eq!(r_simd, r_port, "skip/stop result mismatch");
    assert_eq!(s_simd.events, s_port.events, "skip/stop events mismatch");

    // 3. Differential oracle for `unescape_json_string` and `unescape_json_string_append`
    //    across ALL byte slices (valid UTF-8 and arbitrary non-UTF-8) vs byte-by-byte reference.
    let expected = ref_unescape_json_string(src);
    let mut decoded = Vec::new();
    let got_fresh = unescape_json_string(src, &mut decoded);
    let mut appended = b"PREFIX:".to_vec();
    let got_append = unescape_json_string_append(src, &mut appended);

    match expected {
        Ok(ref_bytes) => {
            assert_eq!(got_fresh, Ok(()), "unescape_json_string unexpected Err");
            assert_eq!(decoded, ref_bytes, "unescape_json_string output drift");
            assert_eq!(
                got_append,
                Ok(()),
                "unescape_json_string_append unexpected Err"
            );
            assert!(
                appended.starts_with(b"PREFIX:"),
                "unescape_json_string_append clobbered existing prefix"
            );
            assert_eq!(
                &appended[7..],
                ref_bytes.as_slice(),
                "unescape_json_string_append output drift"
            );
            if core::str::from_utf8(src).is_ok() {
                assert!(core::str::from_utf8(&decoded).is_ok());
            }
        }
        Err(ref_err) => {
            assert_eq!(
                got_fresh,
                Err(ref_err),
                "unescape_json_string error kind mismatch"
            );
            assert_eq!(
                got_append,
                Err(ref_err),
                "unescape_json_string_append error kind mismatch"
            );
        }
    }
});
