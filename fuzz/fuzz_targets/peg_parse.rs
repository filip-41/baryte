#![no_main]

use libfuzzer_sys::fuzz_target;
use stury::engine::auto::{
    CompiledRegex, GrokRegistry, PegBatchOptions, PegEngine, PegLimits, PegScratch, RegexOptions,
    RegexScratch, compile_iregexp,
};
use stury::lang::peg;

const FUZZ_PEG_LIMITS: PegLimits = PegLimits {
    max_steps: 50_000,
    max_depth: 128,
    max_captures: 4_096,
};

fuzz_target!(|data: &[u8]| {
    if data.len() < 2 || data.len() > 4096 {
        return;
    }
    let mode = data[0];
    let split = ((data[1] as usize) * (data.len() - 2)) / 256;
    let (pat_bytes, input_bytes) = data[2..].split_at(split);
    let Ok(pat_str) = core::str::from_utf8(pat_bytes) else {
        return;
    };

    match mode % 4 {
        0 => {
            if let Ok(prog) = peg::compile(pat_str)
                && let Ok(engine) = PegEngine::new(prog)
            {
                let mut scratch = PegScratch::new();
                let _ = engine.matches(input_bytes, &mut scratch);
                let _ = engine.parse_to_tape(input_bytes, false, &FUZZ_PEG_LIMITS, &mut scratch);
                let opts = PegBatchOptions {
                    batch_size: 64,
                    include_loc: true,
                    skip_unmatched: true,
                    partial: false,
                    limits: FUZZ_PEG_LIMITS,
                };
                let _ = engine.parse_lines_to_batches(input_bytes, &opts, &mut scratch);
            }
        }
        1 => {
            let opts = RegexOptions {
                dense_dfa_limit: 32 * 1024,
                hybrid_cache_capacity: 64 * 1024,
                onepass_limit: 32 * 1024,
                nfa_size_limit: 256 * 1024,
                ..RegexOptions::default()
            };
            if let Ok(re) = CompiledRegex::compile(pat_str, &opts) {
                let mut rs = re.new_scratch();
                let _ = re.is_match(input_bytes, &mut rs);
                let _ = re.find(input_bytes, &mut rs);
                let _ = re.match_anchored_end(input_bytes, 0, &mut rs);
                let mut caps = Vec::new();
                let _ = re.captures_at(input_bytes, 0, false, &mut rs, &mut caps);
            }
        }
        2 => {
            if let Ok(re) = compile_iregexp(pat_str) {
                let mut rs = RegexScratch::new();
                let _ = re.is_full_match(input_bytes, &mut rs);
            }
        }
        _ => {
            let reg = GrokRegistry::new();
            let opts = RegexOptions {
                dense_dfa_limit: 32 * 1024,
                hybrid_cache_capacity: 64 * 1024,
                onepass_limit: 32 * 1024,
                nfa_size_limit: 256 * 1024,
                ..RegexOptions::default()
            };
            if let Ok(g) = reg.compile(pat_str, &opts) {
                let mut rs = g.regex.new_scratch();
                let _ = g.match_fields(input_bytes, &mut rs);
            }
        }
    }
});
