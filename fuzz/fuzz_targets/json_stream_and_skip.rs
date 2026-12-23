#![no_main]

use std::sync::OnceLock;

use baryte::formats::json::{
    Framing, ParseOptions, StreamOptions, parse_with_tier, validate_stream_with_tier,
};
use baryte::host::{InlineExecutor, NeverCancel, ThreadPoolExecutor};
use baryte::kern::{IsaTier, detect_tier};
use baryte::model::{DemandSink, NodeKind, NodeRole, SinkAction, unescape_json_string};
use libfuzzer_sys::fuzz_target;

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

    // 3. Raw string unescaper safety + UTF-8 validity invariant (for valid UTF-8 input).
    let mut decoded = Vec::new();
    if core::str::from_utf8(src).is_ok() && unescape_json_string(src, &mut decoded).is_ok() {
        assert!(core::str::from_utf8(&decoded).is_ok());
    }
});
