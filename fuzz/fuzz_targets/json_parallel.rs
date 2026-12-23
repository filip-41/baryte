#![no_main]

use std::sync::OnceLock;

use libfuzzer_sys::fuzz_target;
use stury::formats::json::{
    ParseOptions, build_parallel_with_tier_and_chunk, build_with_tier,
    validate_parallel_with_tier_and_chunk, validate_parallel_with_tier_chunk_and_wave,
    validate_with_tier,
};
use stury::host::{InlineExecutor, NeverCancel, ThreadPoolExecutor};
use stury::kern::{IsaTier, detect_tier};
use stury::model::{NodeKind, node_flags};

fn shared_pool() -> &'static ThreadPoolExecutor {
    static POOL: OnceLock<ThreadPoolExecutor> = OnceLock::new();
    POOL.get_or_init(|| ThreadPoolExecutor::new(2))
}

fuzz_target!(|data: &[u8]| {
    if data.len() < 2 || data.len() > 65_536 {
        return;
    }

    let b0 = data[0];
    let b1 = data[1];
    let src = &data[2..];

    let chunk_size = match b0 & 3 {
        0 => 64,
        1 => 128,
        2 => 256,
        _ => 512,
    };
    let max_depth = match (b0 >> 2) & 7 {
        0 => 0,
        1 => 1,
        2 => 2,
        3 => 4,
        4 => 8,
        5 => 64,
        6 => 128,
        _ => 1024,
    };
    let opts = ParseOptions {
        max_depth,
        allow_bom: (b0 & 0x20) != 0,
        allow_trailing: (b0 & 0x40) != 0,
    };
    let active = detect_tier();
    let par_tier = if (b1 & 1) == 0 {
        active
    } else {
        IsaTier::Portable
    };

    // 1. Single-thread Portable vs active SIMD exact parity.
    let ref_v = validate_with_tier(src, IsaTier::Portable, opts);
    let simd_v = validate_with_tier(src, active, opts);
    assert_eq!(simd_v, ref_v, "SIMD vs Portable validate mismatch");

    let ref_b = build_with_tier(src, IsaTier::Portable, opts);
    let simd_b = build_with_tier(src, active, opts);
    assert_eq!(
        ref_v.is_ok(),
        ref_b.is_ok(),
        "Portable validate vs build ok/err mismatch"
    );
    match (&ref_b, &simd_b) {
        (Ok(rt), Ok(st)) => {
            assert_eq!(st.nodes(), rt.nodes(), "SIMD vs Portable nodes mismatch");
            assert_eq!(
                st.root_close(),
                rt.root_close(),
                "SIMD vs Portable root_close mismatch"
            );
        }
        (Err(re), Err(se)) => assert_eq!(se, re, "SIMD vs Portable build err mismatch"),
        _ => panic!("SIMD vs Portable build ok/err mismatch"),
    }

    // 2. Parallel single-document exact parity against Portable single-thread oracle.
    let par_v = validate_parallel_with_tier_and_chunk(
        src,
        opts,
        &InlineExecutor,
        &NeverCancel,
        par_tier,
        chunk_size,
    );
    assert_eq!(
        par_v, ref_v,
        "parallel validate mismatch (cs={chunk_size}, tier={par_tier:?}, opts={opts:?})"
    );

    let wave_size = if (b1 & 4) == 0 {
        chunk_size
    } else {
        chunk_size * 2
    };
    let wave_v = validate_parallel_with_tier_chunk_and_wave(
        src,
        opts,
        &InlineExecutor,
        &NeverCancel,
        par_tier,
        chunk_size,
        wave_size,
    );
    assert_eq!(
        wave_v, ref_v,
        "wave validate mismatch (cs={chunk_size}, wave={wave_size}, tier={par_tier:?}, opts={opts:?})"
    );

    let par_b = build_parallel_with_tier_and_chunk(
        src,
        opts,
        &InlineExecutor,
        &NeverCancel,
        par_tier,
        chunk_size,
    );
    match (&ref_b, &par_b) {
        (Ok(rt), Ok(pt)) => {
            assert_eq!(
                pt.nodes(),
                rt.nodes(),
                "parallel nodes mismatch (cs={chunk_size}, tier={par_tier:?})"
            );
            assert_eq!(
                pt.root_close(),
                rt.root_close(),
                "parallel root_close mismatch (cs={chunk_size})"
            );
            let mut scratch = Vec::new();
            for (i, &n) in rt.nodes().iter().enumerate() {
                if n.is_container() {
                    assert_eq!(
                        pt.container_len(i as u32),
                        rt.container_len(i as u32),
                        "parallel container_len mismatch at {i}"
                    );
                } else if n.kind() == Some(NodeKind::String) {
                    pt.decode_string(n, &mut scratch)
                        .expect("string node")
                        .expect("valid JSON string must decode");
                    let s = core::str::from_utf8(&scratch).expect("decoded string must be UTF-8");
                    let pure_ascii = (n.flags() & node_flags::PURE_ASCII) != 0;
                    assert_eq!(s.is_ascii(), pure_ascii, "PURE_ASCII flag mismatch");
                }
            }
        }
        (Err(re), Err(pe)) => {
            assert_eq!(
                pe, re,
                "parallel build err mismatch (cs={chunk_size}, tier={par_tier:?}, opts={opts:?})"
            );
        }
        _ => panic!("parallel build ok/err mismatch (cs={chunk_size})"),
    }

    // 3. Multi-threaded parallel check on larger inputs (reuses static 2-thread pool).
    if src.len() >= 128 && (b1 & 2) == 0 {
        let mt_b = build_parallel_with_tier_and_chunk(
            src,
            opts,
            shared_pool(),
            &NeverCancel,
            active,
            chunk_size,
        );
        match (&ref_b, &mt_b) {
            (Ok(rt), Ok(pt)) => {
                assert_eq!(pt.nodes(), rt.nodes(), "MT parallel nodes mismatch");
                assert_eq!(
                    pt.root_close(),
                    rt.root_close(),
                    "MT parallel root_close mismatch"
                );
            }
            (Err(re), Err(pe)) => assert_eq!(pe, re, "MT parallel build err mismatch"),
            _ => panic!("MT parallel build ok/err mismatch"),
        }
    }
});
