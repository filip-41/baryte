#![no_main]

use libfuzzer_sys::fuzz_target;
use stury::engine::auto::{
    CompiledRegex, GrokRegistry, PegBatchOptions, PegEngine, PegError, PegLimits, PegScratch,
    RegexOptions, RegexScratch, compile_iregexp,
};
use stury::lang::peg;

const FUZZ_PEG_LIMITS: PegLimits = PegLimits {
    max_steps: 50_000,
    max_depth: 128,
    max_captures: 4_096,
};

fn assert_peg_tape_well_formed(
    tape: &stury::model::TreeTape<'_>,
    spans: &[(u32, u32)],
    input_len: usize,
) {
    let nodes = tape.nodes();
    assert_eq!(
        nodes.len(),
        spans.len(),
        "TreeTape nodes/spans length mismatch"
    );
    for (idx, (&node, &(lo, hi))) in nodes.iter().zip(spans.iter()).enumerate() {
        assert!(
            lo <= hi && (hi as usize) <= input_len,
            "invalid span ({lo}, {hi}) at node {idx} for input_len={input_len}"
        );
        if node.is_container() {
            let n = node.n() as usize;
            assert!(
                n >= 1 && idx + n <= nodes.len(),
                "invalid container span n={n} at node {idx} of {}",
                nodes.len()
            );
        }
    }
}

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
            if let Ok(prog) = peg::compile(pat_str) {
                let mut prog_nomemo = prog.clone();
                prog_nomemo.memo_count = 0;

                if let (Ok(eng_memo), Ok(eng_nomemo)) =
                    (PegEngine::new(prog), PegEngine::new(prog_nomemo))
                {
                    let mut sc_memo = PegScratch::new();
                    let mut sc_nomemo = PegScratch::new();

                    let m_memo = eng_memo.matches(input_bytes, &mut sc_memo);
                    let res_memo =
                        eng_memo.parse_to_tape(input_bytes, false, &FUZZ_PEG_LIMITS, &mut sc_memo);
                    match &res_memo {
                        Ok(pt) => {
                            assert!(
                                m_memo,
                                "PEG matches()==false but parse_to_tape()==Ok for grammar: {pat_str:?}"
                            );
                            assert_peg_tape_well_formed(&pt.tape, &pt.spans, input_bytes.len());
                        }
                        Err(PegError::NoMatch(_)) => {
                            assert!(
                                !m_memo,
                                "PEG matches()==true but parse_to_tape()==NoMatch for grammar: {pat_str:?}"
                            );
                        }
                        Err(_) => {}
                    }

                    // Memo=true vs Memo=false parity when both complete within step budget.
                    let res_nomemo = eng_nomemo.parse_to_tape(
                        input_bytes,
                        false,
                        &FUZZ_PEG_LIMITS,
                        &mut sc_nomemo,
                    );
                    match (&res_memo, &res_nomemo) {
                        (Ok(a), Ok(b)) => {
                            assert_eq!(
                                a.tape.nodes(),
                                b.tape.nodes(),
                                "PEG memo=true/false tape drift"
                            );
                            assert_eq!(a.spans, b.spans, "PEG memo=true/false span drift");
                        }
                        (Ok(_), Err(PegError::NoMatch(_))) | (Err(PegError::NoMatch(_)), Ok(_)) => {
                            panic!(
                                "PEG memo=true vs memo=false match disagreement for grammar: {pat_str:?}"
                            );
                        }
                        _ => {}
                    }

                    let opts = PegBatchOptions {
                        batch_size: 64,
                        include_loc: true,
                        skip_unmatched: true,
                        partial: false,
                        limits: FUZZ_PEG_LIMITS,
                    };
                    let _ = eng_memo.parse_lines_to_batches(input_bytes, &opts, &mut sc_memo);
                }
            }
        }
        1 => {
            let dense_opts = RegexOptions {
                dense_dfa_limit: 32 * 1024,
                hybrid_cache_capacity: 64 * 1024,
                onepass_limit: 32 * 1024,
                nfa_size_limit: 256 * 1024,
                ..RegexOptions::default()
            };
            let hybrid_opts = RegexOptions {
                dense_dfa_limit: 0,
                hybrid_cache_capacity: 64 * 1024,
                onepass_limit: 0,
                nfa_size_limit: 256 * 1024,
                ..RegexOptions::default()
            };
            let pike_opts = RegexOptions {
                dense_dfa_limit: 0,
                hybrid_cache_capacity: 0,
                onepass_limit: 0,
                nfa_size_limit: 256 * 1024,
                ..RegexOptions::default()
            };
            if let (Ok(r_dense), Ok(r_hybrid), Ok(r_pike)) = (
                CompiledRegex::compile(pat_str, &dense_opts),
                CompiledRegex::compile(pat_str, &hybrid_opts),
                CompiledRegex::compile(pat_str, &pike_opts),
            ) {
                let (mut s_d, mut s_h, mut s_p) = (
                    r_dense.new_scratch(),
                    r_hybrid.new_scratch(),
                    r_pike.new_scratch(),
                );
                let (md, mh, mp) = (
                    r_dense.is_match(input_bytes, &mut s_d),
                    r_hybrid.is_match(input_bytes, &mut s_h),
                    r_pike.is_match(input_bytes, &mut s_p),
                );
                assert_eq!(
                    md, mh,
                    "Regex is_match DenseDfa vs Hybrid drift for {pat_str:?}"
                );
                assert_eq!(
                    md, mp,
                    "Regex is_match DenseDfa vs PikeVm drift for {pat_str:?}"
                );

                let (fd, fh, fp) = (
                    r_dense.find(input_bytes, &mut s_d),
                    r_hybrid.find(input_bytes, &mut s_h),
                    r_pike.find(input_bytes, &mut s_p),
                );
                assert_eq!(
                    fd, fh,
                    "Regex find DenseDfa vs Hybrid drift for {pat_str:?}"
                );
                assert_eq!(
                    fd, fp,
                    "Regex find DenseDfa vs PikeVm drift for {pat_str:?}"
                );

                let (ad, ah, ap) = (
                    r_dense.match_anchored_end(input_bytes, 0, &mut s_d),
                    r_hybrid.match_anchored_end(input_bytes, 0, &mut s_h),
                    r_pike.match_anchored_end(input_bytes, 0, &mut s_p),
                );
                assert_eq!(ad, ah, "Regex anchored DenseDfa vs Hybrid drift");
                assert_eq!(ad, ap, "Regex anchored DenseDfa vs PikeVm drift");

                let (mut cd, mut cp) = (Vec::new(), Vec::new());
                let od = r_dense.captures_at(input_bytes, 0, false, &mut s_d, &mut cd);
                let op = r_pike.captures_at(input_bytes, 0, false, &mut s_p, &mut cp);
                assert_eq!(od, op, "Regex captures_at OnePass/Dense vs PikeVm drift");
                if od {
                    assert_eq!(cd, cp, "Regex capture slots mismatch");
                }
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
