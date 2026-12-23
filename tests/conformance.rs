//! RFC 8259 conformance, SIMD-vs-scalar differential tests, and `stury` oracle checks.

#![cfg(all(feature = "std", feature = "fmt-json"))]

mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use common::{FoundSpan, find_first_key, find_first_key_with_tier};
use stury::formats::json::{
    ParseOptions, build, build_parallel, build_parallel_with_tier_and_chunk, build_with_options,
    build_with_tier, parse_with_tier, validate_parallel, validate_parallel_with_tier_and_chunk,
    validate_parallel_with_tier_chunk_and_wave, validate_with_options, validate_with_tier,
};
use stury::host::{InlineExecutor, NeverCancel, ThreadPoolExecutor};
use stury::kern::IsaTier;
use stury::model::{
    DEFAULT_MAX_DEPTH, DemandSink, NodeKind, NodeRole, ParseErrorKind, SinkAction, ValidateSink,
    node_flags,
};

const INLINE_DEPTH: usize = 1024;

fn supported_tiers() -> impl Iterator<Item = IsaTier> {
    IsaTier::ALL.into_iter().filter(|t| t.is_supported())
}

fn stury_root() -> PathBuf {
    if let Ok(p) = std::env::var("STURY_REF_ROOT") {
        return PathBuf::from(p);
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join("stury")
}

fn assert_tiers_agree(name: &str, src: &[u8]) -> bool {
    let def = ParseOptions::default();
    let v_port = validate_with_tier(src, IsaTier::Portable, def);
    let b_port = build_with_tier(src, IsaTier::Portable, def);
    assert_eq!(
        v_port.is_ok(),
        b_port.is_ok(),
        "{name}: portable validate vs build mismatch"
    );
    for tier in supported_tiers() {
        let v = validate_with_tier(src, tier, def);
        assert_eq!(
            v, v_port,
            "{name}: validate mismatch on {tier:?}: got={v:?}, portable={v_port:?}"
        );
        let b = build_with_tier(src, tier, def);
        assert_eq!(
            b.as_ref().err(),
            b_port.as_ref().err(),
            "{name}: build mismatch on {tier:?}: got={b:?}, portable={b_port:?}"
        );
        if let (Ok(t1), Ok(t2)) = (b, &b_port) {
            assert_eq!(
                t1.nodes(),
                t2.nodes(),
                "{name}: tape nodes differ on {tier:?}"
            );
            assert_eq!(
                t1.root_close(),
                t2.root_close(),
                "{name}: root_close differs on {tier:?}"
            );
        }
    }
    b_port.is_ok()
}

#[test]
fn depth_limit_boundary() {
    for depth in [INLINE_DEPTH, INLINE_DEPTH + 64, DEFAULT_MAX_DEPTH] {
        let mut ok_doc = Vec::with_capacity(depth * 2);
        ok_doc.resize(depth, b'[');
        ok_doc.resize(depth * 2, b']');
        assert!(assert_tiers_agree(&format!("depth_{depth}"), &ok_doc));
    }

    let mut bad_doc = Vec::with_capacity((DEFAULT_MAX_DEPTH + 1) * 2);
    bad_doc.resize(DEFAULT_MAX_DEPTH + 1, b'[');
    bad_doc.resize((DEFAULT_MAX_DEPTH + 1) * 2, b']');
    for tier in supported_tiers() {
        assert_eq!(
            validate_with_tier(&bad_doc, tier, ParseOptions::default())
                .unwrap_err()
                .kind,
            ParseErrorKind::DepthExceeded,
            "{tier:?}"
        );
    }
}

#[test]
fn boundary_64_stress() {
    let payloads: &[&[u8]] = &[
        br#"{"a":"x\"y\\z\n\uD83D\uDE00","b":1234567890,"c":true,"d":false,"e":null}"#,
        r#"["café","世界","🦀","a\\","b\"c","\"\""]"#.as_bytes(),
        br#"[-0,0,1,-1,1.0,1e0,1E+0,1e-0,12345678901234567890]"#,
    ];
    let mut buf = Vec::new();
    for (idx, payload) in payloads.iter().enumerate() {
        for pad in 0..=140 {
            buf.clear();
            buf.resize(pad, b' ');
            buf.extend_from_slice(payload);
            assert!(
                assert_tiers_agree(&format!("payload_{idx}_pad_{pad}"), &buf),
                "expected valid at pad={pad}"
            );
        }
    }

    for bs_count in 1..=12 {
        for prefix_len in 55..=66 {
            buf.clear();
            buf.push(b'"');
            buf.resize(1 + prefix_len, b'a');
            buf.extend(std::iter::repeat_n(b'\\', bs_count));
            buf.push(b'"');
            let expected_valid = bs_count % 2 == 0;
            let valid = assert_tiers_agree(&format!("bs_{bs_count}_pre_{prefix_len}"), &buf);
            assert_eq!(valid, expected_valid);
        }
    }

    let bad_payloads: &[&[u8]] = &[
        br#"["\uD800"]"#,
        br#"["\uDC00"]"#,
        br#"["\uD800\uD800"]"#,
        br#"["\uD800a"]"#,
        br#"["\u123"]"#,
        br#"["\x"]"#,
        b"[\"\x01\"]",
        b"[\"\x1f\"]",
        b"[01]",
        b"[-]",
        b"[1.]",
        b"[1e]",
        b"[1e+]",
        b"[1,]",
        b"{\"a\":1,}",
        b"123true",
        b"123\"a\"",
        b"\"a\"\"b\"",
        b"{\"a\":1} 2",
        b"\"abc\"\\",
        b"{\"a\":\\}",
    ];
    for (idx, payload) in bad_payloads.iter().enumerate() {
        for pad in [0, 58, 60, 62, 63, 64] {
            buf.clear();
            buf.resize(pad, b' ');
            buf.extend_from_slice(payload);
            assert!(!assert_tiers_agree(&format!("bad_{idx}_pad_{pad}"), &buf));
        }
    }
}

#[test]
fn container_child_count_overflow() {
    let n = usize::from(node_flags::CONTAINER_MAX_CHILDREN) + 5;
    let mut src = Vec::with_capacity(n * 2 + 2);
    src.push(b'[');
    for i in 0..n {
        if i > 0 {
            src.push(b',');
        }
        src.push(b'0');
    }
    src.push(b']');

    let t1 = build(&src).unwrap();
    let t2 = build_with_tier(&src, IsaTier::Portable, ParseOptions::default()).unwrap();
    assert_eq!(t1.nodes(), t2.nodes());
    assert_eq!(t1.container_len(0), Some(n as u32));
}

#[test]
fn stop_early_judges_only_consumed_bytes() {
    let mut src = Vec::new();
    src.extend_from_slice(br#"{"target": "ok", "later": ""#);
    src.push(0xFF);
    src.push(0x01);
    src.extend_from_slice(br#""}"#);

    let def = ParseOptions::default();
    let f1 = find_first_key(&src, b"target").unwrap().unwrap();
    let f2 = find_first_key_with_tier(&src, b"target", IsaTier::Portable, def)
        .unwrap()
        .unwrap();
    assert_eq!(f1, f2);
    assert_eq!(f1.kind, NodeKind::String);
    assert_eq!(&src[f1.lo as usize..f1.end as usize], b"ok");

    let mut bad_before = Vec::new();
    bad_before.extend_from_slice(br#"{"target": ""#);
    bad_before.push(0xFF);
    bad_before.extend_from_slice(br#"", "after": 1}"#);
    assert!(find_first_key(&bad_before, b"target").is_err());
    assert!(find_first_key_with_tier(&bad_before, b"target", IsaTier::Portable, def).is_err());

    // Early-stop on scalars and containers must reject invalid follow bytes immediately after the value.
    for bad in [
        br#"{"target": 123abc}"#.as_slice(),
        br#"{"target": 123: bad}"#,
        br#"{"target": true{bad}"#,
        br#"{"target": "ok"bad}"#,
        br#"{"target": "ok": bad}"#,
        br#"{"target": [1]bad}"#,
        br#"{"target": {"x":1}bad}"#,
        br#"{"target": {}bad}"#,
        br#"{"target": []bad}"#,
        br#"{"target": 123]"#,
        br#"{"target": true]"#,
    ] {
        assert!(
            find_first_key(bad, b"target").is_err(),
            "expected err on {bad:?}"
        );
        assert!(
            find_first_key_with_tier(bad, b"target", IsaTier::Portable, def).is_err(),
            "expected portable err on {bad:?}"
        );
    }

    // Skipped unmatched keys must still strictly validate RFC 8259 before reaching `target`.
    assert!(find_first_key(br#"{"skip": [1, 2, bad], "target": 1}"#, b"target").is_err());
    assert!(
        find_first_key_with_tier(
            br#"{"skip": {"a": [1, 2, 3]}, "target": 42, "later": bad}"#,
            b"target",
            IsaTier::Portable,
            def
        )
        .unwrap()
        .is_some()
    );
}

#[test]
fn pure_ascii_flag_respects_unicode_escapes_and_allow_trailing() {
    let t = build(br#"["\u0041", "\u00E9", "\uD83D\uDE00", "plain"]"#).unwrap();
    let nodes = t.nodes();
    assert_ne!(nodes[1].flags() & node_flags::PURE_ASCII, 0);
    assert_ne!(nodes[1].flags() & node_flags::NEEDS_DECODE, 0);
    assert_eq!(nodes[2].flags() & node_flags::PURE_ASCII, 0);
    assert_ne!(nodes[2].flags() & node_flags::NEEDS_DECODE, 0);
    assert_eq!(nodes[3].flags() & node_flags::PURE_ASCII, 0);
    assert_ne!(nodes[3].flags() & node_flags::NEEDS_DECODE, 0);
    assert_ne!(nodes[4].flags() & node_flags::PURE_ASCII, 0);
    assert_eq!(nodes[4].flags() & node_flags::NEEDS_DECODE, 0);

    // Same on short (< 16 B) tail path.
    let short_u = build(br#""\u00E9""#).unwrap();
    assert_eq!(short_u.nodes()[0].flags() & node_flags::PURE_ASCII, 0);

    struct NoopFinishSink {
        finished: bool,
    }
    impl DemandSink for NoopFinishSink {
        const IS_NOOP: bool = true;
        type Regs = ();
        fn init_regs(&mut self) {}
        fn finish_regs(&mut self, _: ()) {
            self.finished = true;
        }
        fn on_scalar(
            &mut self,
            _: (),
            _: u64,
            _: u32,
            _: NodeKind,
            _: NodeRole,
            _: u16,
        ) -> ((), SinkAction) {
            ((), SinkAction::Continue)
        }
        fn on_open(&mut self, _: (), _: u64, _: NodeKind, _: NodeRole) -> ((), SinkAction) {
            ((), SinkAction::Continue)
        }
        fn on_close(&mut self, _: (), _: u64, _: NodeKind) -> ((), SinkAction) {
            ((), SinkAction::Continue)
        }
    }

    let trailing_opts = ParseOptions {
        allow_trailing: true,
        allow_bom: false,
        ..ParseOptions::default()
    };
    for tier in supported_tiers() {
        // Concatenated valid JSON streams.
        for (input, expect_end) in [
            (br#"true{"a":1}"#.as_slice(), 4u64),
            (br#"null[1]"#, 4),
            (br#"false"x""#, 5),
            (br#"123"hi""#, 3),
            (br#"{"a":1}123"#, 7),
        ] {
            let mut s = NoopFinishSink { finished: false };
            let off = parse_with_tier(input, &mut s, tier, trailing_opts).unwrap();
            assert_eq!(off, expect_end, "input={input:?}");
            assert!(s.finished);
        }
        // Invalid trailing after numbers/literals must fail even with allow_trailing=true.
        for bad in [
            br#"123abc"#.as_slice(),
            br#"123true"#,
            br#"truefalse"#,
            b"\xEF\xBB\xBF1",
        ] {
            let mut s = NoopFinishSink { finished: false };
            assert!(
                parse_with_tier(bad, &mut s, tier, trailing_opts).is_err(),
                "expected err on {bad:?}"
            );
            assert!(s.finished, "finish_regs must run on error for {bad:?}");
        }
    }
}

fn json_test_suite_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/JSONTestSuite/test_parsing")
}

#[test]
fn json_test_suite_and_stury_differential_oracle() {
    let suite_dir = json_test_suite_dir();
    assert!(
        suite_dir.is_dir(),
        "vendored JSONTestSuite missing at {}",
        suite_dir.display()
    );

    let stury_bin = stury_root().join("build/stury");
    let has_stury = stury_bin.is_file();

    let mut entries: Vec<_> = fs::read_dir(suite_dir)
        .expect("read JSONTestSuite dir")
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|ext| ext == "json"))
        .collect();
    entries.sort();
    assert!(entries.len() >= 300);

    let mut y_count = 0usize;
    let mut n_count = 0usize;
    let mut i_count = 0usize;
    let mut stury_diffs = Vec::new();

    for path in entries {
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let data = fs::read(&path).expect("read test file");
        let valid = assert_tiers_agree(&name, &data);

        if valid {
            let tape = build(&data).unwrap();
            let mut scratch = Vec::new();
            for &node in tape.nodes() {
                if node.kind() == Some(NodeKind::String) {
                    tape.decode_string(node, &mut scratch)
                        .expect("string node")
                        .unwrap_or_else(|e| panic!("{name}: decode_string failed: {e:?}"));
                    let s = std::str::from_utf8(&scratch)
                        .unwrap_or_else(|e| panic!("{name}: invalid UTF-8 after decode: {e}"));
                    let pure_ascii = (node.flags() & node_flags::PURE_ASCII) != 0;
                    assert_eq!(
                        s.is_ascii(),
                        pure_ascii,
                        "{name}: PURE_ASCII mismatch for {s:?}"
                    );
                    let raw = tape.raw_bytes(node).unwrap();
                    let needs_decode = (node.flags() & node_flags::NEEDS_DECODE) != 0;
                    assert_eq!(
                        raw.contains(&b'\\'),
                        needs_decode,
                        "{name}: NEEDS_DECODE mismatch for {raw:?}"
                    );
                }
            }
        }

        if name.starts_with("y_") {
            y_count += 1;
            assert!(valid, "JSONTestSuite {name} must be accepted");
        } else if name.starts_with("n_") {
            n_count += 1;
            assert!(!valid, "JSONTestSuite {name} must be rejected");
        } else if name.starts_with("i_") {
            i_count += 1;
            if name == "i_string_UTF-16LE_with_BOM.json" {
                assert!(!valid, "{name} must be rejected by raw JSON library");
                continue;
            }
            if has_stury {
                let status = Command::new(&stury_bin)
                    .args(["check", "--from", "json"])
                    .arg(&path)
                    .output()
                    .expect("run stury oracle");
                let stury_valid = status.status.success();
                if valid != stury_valid {
                    stury_diffs.push(format!(
                        "{name}: stury-rs={valid}, stury-odin={stury_valid}"
                    ));
                }
            }
        }
    }

    assert!(
        stury_diffs.is_empty(),
        "differential mismatches vs stury on i_* ({}):\n{}",
        stury_diffs.len(),
        stury_diffs.join("\n")
    );
    assert!(y_count >= 90 && n_count >= 180 && i_count >= 30);
}

#[test]
fn real_fixtures_simd_matches_portable() {
    let fixtures_dir = stury_root().join("bench/fixtures");
    if !fixtures_dir.is_dir() {
        return;
    }
    for rel in [
        "corpus/twitter.json",
        "corpus/citm_catalog.json",
        "corpus/canada.json",
    ] {
        let path = fixtures_dir.join(rel);
        if !path.is_file() {
            continue;
        }
        let data = fs::read(&path).expect("read fixture");
        assert!(assert_tiers_agree(rel, &data));
    }
}

#[test]
fn parallel_ndjson_rfc7464_concat_determinism_and_limit() {
    use stury::formats::json::{
        Framing, JsonChunkCtx, PrefilterMode, StreamOptions, StreamVisitor,
        process_stream_with_tier, validate_stream_with_tier,
    };
    use stury::host::{
        AtomicCancelToken, Executor, InlineExecutor, NeverCancel, ThreadPoolExecutor,
    };

    // Custom zero-DOM StreamVisitor extracting the `"id"` field span of every record in order.
    struct IdProjector;
    impl<'src> StreamVisitor<'src> for IdProjector {
        type ChunkAcc = Vec<Option<FoundSpan>>;
        type Output = Vec<Option<FoundSpan>>;

        fn new_chunk(
            &self,
            _chunk_seq: usize,
            _chunk_start: usize,
            _chunk_slice: &'src [u8],
        ) -> Self::ChunkAcc {
            Vec::new()
        }

        fn visit_record(
            &self,
            acc: &mut Self::ChunkAcc,
            ctx: &mut JsonChunkCtx<'_, 'src>,
            rec: &'src [u8],
            rec_lo: u64,
            parse_opts: ParseOptions,
            tier: IsaTier,
        ) -> Result<(u64, bool), stury::model::ParseError> {
            // Exercise `ctx.parse` (worker-local `MemberGaps` reuse) for full strict validation.
            let mut vs = ValidateSink;
            let consumed = ctx.parse(rec, rec_lo, &mut vs, tier, parse_opts)?;
            let mut found = find_first_key_with_tier(rec, b"id", tier, parse_opts)?;
            if let Some(ref mut span) = found {
                span.lo += rec_lo;
                span.end += rec_lo;
            }
            acc.push(found);
            Ok((consumed, true))
        }

        fn truncate_chunk(&self, acc: &mut Self::ChunkAcc, keep: usize) {
            acc.truncate(keep);
        }

        fn combine_chunk(&self, out: &mut Self::Output, mut acc: Self::ChunkAcc) {
            out.append(&mut acc);
        }
    }

    // Build a 200-line NDJSON corpus including a giant > 512 B single-line record, CRLF, and blank lines.
    let mut ndjson = Vec::new();
    let mut rfc7464 = Vec::new();
    let mut expected_ids: Vec<String> = Vec::new();
    for i in 0..200u32 {
        let pad = if i == 77 {
            "x".repeat(600)
        } else {
            String::new()
        };
        let line = format!("{{\"id\":{i},\"pad\":\"{pad}\",\"ok\":true}}");
        expected_ids.push(i.to_string());
        ndjson.extend_from_slice(line.as_bytes());
        if i % 3 == 0 {
            ndjson.extend_from_slice(b"\r\n\n");
        } else if i + 1 < 200 {
            ndjson.push(b'\n');
        }
        rfc7464.push(0x1E);
        if i % 5 == 0 {
            // Multi-line RFC 7464 record.
            rfc7464.extend_from_slice(
                format!("{{\n  \"id\": {i},\n  \"pad\": \"{pad}\"\n}}\n").as_bytes(),
            );
        } else {
            rfc7464.extend_from_slice(line.as_bytes());
            rfc7464.push(b'\n');
        }
    }

    let pool2 = ThreadPoolExecutor::new(2);
    let pool4 = ThreadPoolExecutor::new(4);
    let pool8 = ThreadPoolExecutor::new(8);
    let inline = InlineExecutor;
    let execs: [&dyn Executor; 4] = [&inline, &pool2, &pool4, &pool8];

    // 1. Exhaustive chunk sizes (1..=64 + 128 + 1024) across 1/2/4/8 threads & all supported ISA tiers.
    for (framing, data) in [(Framing::Ndjson, &ndjson), (Framing::Rfc7464, &rfc7464)] {
        for tier in supported_tiers() {
            for &cs in &[1usize, 2, 7, 15, 32, 64, 128, 1024] {
                for &exec in &execs {
                    let opts = StreamOptions {
                        chunk_size: cs,
                        ..StreamOptions::default()
                    };
                    let st =
                        validate_stream_with_tier(data, framing, opts, tier, exec, &NeverCancel)
                            .unwrap_or_else(|e| {
                                panic!("{framing:?} {tier:?} cs={cs} failed: {e:?}")
                            });
                    assert_eq!(st.emitted, 200);
                }
            }
        }
    }

    // 2. Deterministic ordered projection + LIMIT (including discarding mid-chunk & later-chunk errors).
    let mut err_ndjson = Vec::new();
    let mut err_offsets = Vec::new();
    for i in 0..120u32 {
        if i == 40 || i == 90 {
            let line_start = err_ndjson.len();
            err_ndjson.extend_from_slice(b"{\"id\": bad}\n");
            err_offsets.push((line_start + 7) as u64);
        } else {
            err_ndjson.extend_from_slice(format!("{{\"id\":{i}}}\n").as_bytes());
        }
    }
    let first_err_off = err_offsets[0];

    let proj = IdProjector;
    for &cs in &[1usize, 13, 64, 256, 4096] {
        for &exec in &execs {
            // Without limit: MUST deterministically report the FIRST error (`i == 40`), never `i == 90`.
            let mut out = Vec::new();
            let err = process_stream_with_tier(
                &err_ndjson,
                Framing::Ndjson,
                StreamOptions {
                    chunk_size: cs,
                    ..StreamOptions::default()
                },
                stury::kern::detect_tier(),
                exec,
                &NeverCancel,
                &proj,
                &mut out,
            )
            .unwrap_err();
            assert_eq!(err.offset, first_err_off, "cs={cs}");
            assert_eq!(err.kind, ParseErrorKind::UnexpectedByte);

            // With limit == 40 (exact boundary right before the first error, possibly mid-chunk):
            // MUST succeed with exact IDs 0..40 and discard the trailing error at record 40!
            let mut out_lim = Vec::new();
            let st = process_stream_with_tier(
                &err_ndjson,
                Framing::Ndjson,
                StreamOptions {
                    chunk_size: cs,
                    limit: Some(40),
                    ..StreamOptions::default()
                },
                stury::kern::detect_tier(),
                exec,
                &NeverCancel,
                &proj,
                &mut out_lim,
            )
            .unwrap_or_else(|e| panic!("limit=40 cs={cs} should discard err at rec 40: {e:?}"));
            assert_eq!(st.emitted, 40);
            assert_eq!(out_lim.len(), 40);
            for (idx, span) in out_lim.iter().enumerate() {
                let s = span.expect("id span");
                let text = &err_ndjson[s.lo as usize..s.end as usize];
                assert_eq!(text, idx.to_string().as_bytes(), "order mismatch at {idx}");
            }

            // With limit == 41: MUST fail at exact `first_err_off`.
            let mut out_41 = Vec::new();
            let err41 = process_stream_with_tier(
                &err_ndjson,
                Framing::Ndjson,
                StreamOptions {
                    chunk_size: cs,
                    limit: Some(41),
                    ..StreamOptions::default()
                },
                stury::kern::detect_tier(),
                exec,
                &NeverCancel,
                &proj,
                &mut out_41,
            )
            .unwrap_err();
            assert_eq!(err41.offset, first_err_off, "limit=41 cs={cs}");
        }
    }

    // 3. RelaxedSkip prefilter skips invalid non-matching lines ONLY when no `\` is present,
    //    and NEVER skips a line containing `\` (protecting `\uXXXX` / escaped matches).
    let prefilter_src =
        b"{\"bad\": NOT_JSON_NO_MATCH}\n{\"msg\":\"\\u0065rror\"}\n{\"msg\":\"error\"}\n";
    let st = validate_stream_with_tier(
        prefilter_src,
        Framing::Ndjson,
        StreamOptions {
            chunk_size: 16,
            prefilter: PrefilterMode::RelaxedSkip {
                needles: &[b"error"],
            },
            ..StreamOptions::default()
        },
        stury::kern::detect_tier(),
        &pool4,
        &NeverCancel,
    )
    .unwrap();
    assert_eq!(st.emitted, 2);
    assert_eq!(st.skipped_prefilter, 1);

    // 4. Cancellation stops parallel execution cleanly with `ParseErrorKind::Cancelled`.
    let cancel = AtomicCancelToken::new();
    cancel.cancel();
    let err = validate_stream_with_tier(
        &ndjson,
        Framing::Ndjson,
        StreamOptions {
            chunk_size: 32,
            ..StreamOptions::default()
        },
        stury::kern::detect_tier(),
        &pool4,
        &cancel,
    )
    .unwrap_err();
    assert_eq!(err.kind, ParseErrorKind::Cancelled);
}

#[test]
fn parallel_single_doc_parity_fixtures_jts_and_adversarial() {
    let pool4 = ThreadPoolExecutor::new(4);
    let inline = InlineExecutor;
    let opts = ParseOptions::default();
    let active_tier = stury::kern::detect_tier();

    let assert_exact_parity = |src: &[u8], o: ParseOptions, cs: usize, tier: IsaTier| {
        let ref_v = validate_with_options(src, o);
        let par_v = validate_parallel_with_tier_and_chunk(src, o, &pool4, &NeverCancel, tier, cs);
        assert_eq!(par_v, ref_v, "validate mismatch cs={cs} tier={tier:?}");
        if cs <= 4096 {
            for wave_bytes in [cs, cs.saturating_mul(2)] {
                let par_w = validate_parallel_with_tier_chunk_and_wave(
                    src,
                    o,
                    &pool4,
                    &NeverCancel,
                    tier,
                    cs,
                    wave_bytes,
                );
                assert_eq!(
                    par_w, ref_v,
                    "wave validate mismatch cs={cs} wave={wave_bytes} tier={tier:?}"
                );
            }
        }

        let ref_b = build_with_options(src, o);
        let par_b = build_parallel_with_tier_and_chunk(src, o, &pool4, &NeverCancel, tier, cs);
        match (ref_b, par_b) {
            (Ok(rt), Ok(pt)) => {
                assert_eq!(
                    pt.nodes(),
                    rt.nodes(),
                    "nodes mismatch cs={cs} tier={tier:?}"
                );
                assert_eq!(
                    pt.root_close(),
                    rt.root_close(),
                    "root_close mismatch cs={cs} tier={tier:?}"
                );
                for (i, n) in rt.nodes().iter().enumerate() {
                    if n.is_container() {
                        assert_eq!(
                            pt.container_len(i as u32),
                            rt.container_len(i as u32),
                            "container_len mismatch at {i} cs={cs} tier={tier:?}"
                        );
                    }
                }
            }
            (Err(re), Err(pe)) => {
                assert_eq!(pe, re, "build error mismatch cs={cs} tier={tier:?}");
            }
            (r, p) => panic!(
                "build ok/err mismatch cs={cs} tier={tier:?}: ref={:?} par={:?}",
                r.as_ref().map(|t| t.nodes().len()),
                p.as_ref().map(|t| t.nodes().len())
            ),
        }
    };

    // 1. Adversarial boundary-straddling tokens across alignments at cs = 64.
    let boundary_cases: &[&[u8]] = &[
        b"12345678901234567890",
        b"-0.123456789e+10",
        b"01",
        b"123true",
        b"true123",
        b"true",
        b"false",
        b"null",
        b"\"hello \\\" world \\\\ end\"",
        b"\"\\\\\\\"still string\"",
        b"\"\\uD83D\\uDE00\"",
        b"\"\\uD83D\\uD83D\\uDE00\"",
        b"\"\\uD83D\\u0041\"",
        b"\"\\u123\"",
        b"\"caf\xC3\xA9 \xE2\x82\xAC \xF0\x9F\xA6\x80\"",
        b"\"bad \xE2\x82\"",
        b"\"overlong \xC0\xAF\"",
        b"[1 \"bad\\x\"]",
        b"{\"bad\\x\": 1}",
        b"[1 01]",
        b"[1 [[[]]]]",
        b"\"unclosed \\x tail",
        b"\"unclosed \xFF tail",
        b"\"unclosed \\uD800a tail",
        b"   ",
        b"\xEF\xBB\xBF{\"bom\":true}",
        b"{\"a\":1} trailing",
        b"{\"long_key_crossing_wave_boundary\": \"long_val_crossing_wave_boundary\", \"k2\": 12345678901234567890}",
        b"{\"k\": \"caf\xC3\xA9 \xE2\x82\xAC \xF0\x9F\xA6\x80 \\uD83D\\uDE00 \\\"esc\\\"\", \"n\": -0.5e+12}",
        b"[\"a\", \"unclosed across waves \\u0041 \xC3\xA9",
        b"[\"a\", \"unclosed with bad esc \\x across waves",
        b"[1, \"bad_utf8_at_wave \xE2\x82\"]",
    ];
    for &case in boundary_cases {
        for pad in [
            0usize, 1, 58, 59, 60, 61, 62, 63, 64, 65, 122, 125, 126, 127, 128, 129,
        ] {
            let mut buf = vec![b' '; pad];
            buf.extend_from_slice(case);
            assert_exact_parity(&buf, opts, 64, active_tier);
            if active_tier != IsaTier::Portable && (60..=64).contains(&pad) {
                assert_exact_parity(&buf, opts, 64, IsaTier::Portable);
            }
        }
    }

    // 2. Pathological inputs: deep nesting, max_depth boundary, giant multi-chunk number,
    //    multi-chunk backslash string, and >65535 overflow ChildCount spanning chunks.
    let mut deep_ok = vec![b'['; 2_000];
    deep_ok.extend_from_slice(b"42");
    deep_ok.extend(std::iter::repeat_n(b']', 2_000));
    assert_exact_parity(&deep_ok, opts, 64, active_tier);
    assert_exact_parity(
        &deep_ok,
        ParseOptions {
            max_depth: 500,
            ..opts
        },
        64,
        active_tier,
    );

    let mut giant_num = vec![b'1'; 256];
    giant_num[128] = b'.';
    assert_exact_parity(&giant_num, opts, 64, active_tier);

    // > 64 B valid number straddling a chunk boundary (exercises unbounded lookback to plans[c-1].start).
    let mut long_straddle_num = vec![b' '; 56];
    long_straddle_num.extend_from_slice(b"[1.");
    long_straddle_num.extend(std::iter::repeat_n(b'0', 72));
    long_straddle_num.extend_from_slice(b", 1, 2]");
    assert_exact_parity(&long_straddle_num, opts, 128, active_tier);

    // Single-chunk `all_scalar` number followed by non-`all_scalar` chunk with invalid trailing bytes.
    let mut all_scalar_bad_root = vec![b'1'; 64];
    all_scalar_bad_root.extend_from_slice(b"0abc  ");
    assert_exact_parity(&all_scalar_bad_root, opts, 64, active_tier);

    let mut all_scalar_bad_arr = vec![b'['];
    all_scalar_bad_arr.extend(std::iter::repeat_n(b' ', 63));
    all_scalar_bad_arr.extend(std::iter::repeat_n(b'1', 64));
    all_scalar_bad_arr.extend_from_slice(b"0true]");
    assert_exact_parity(&all_scalar_bad_arr, opts, 64, active_tier);

    // `GiantNumStart` inside a local container opened from a locked outer array (child count = 4).
    let mut locked_giant = Vec::new();
    locked_giant.push(b'[');
    locked_giant.push(b'0');
    locked_giant.extend(std::iter::repeat_n(b' ', 62)); // chunk 0 ends at 64
    locked_giant.extend_from_slice(b", 1, 2, [1");
    locked_giant.extend(std::iter::repeat_n(b'0', 54)); // chunk 1 ends at 128
    locked_giant.extend(std::iter::repeat_n(b'0', 64)); // chunk 2 all_scalar
    locked_giant.extend_from_slice(b"0]]");
    assert_exact_parity(&locked_giant, opts, 64, active_tier);

    // `<= 18`-digit integer straddling into a short `all_scalar` final chunk (exact `INT_FAST` parity).
    let mut short_int_giant = vec![b' '; 58];
    short_int_giant.extend_from_slice(b"123456789012"); // 6 bytes in chunk 0, 6 bytes all_scalar chunk 1
    assert_exact_parity(&short_int_giant, opts, 64, active_tier);

    // Huge `max_depth` (`i32::MAX`, `usize::MAX`) must never wrap negative in depth checking.
    for huge_depth in [i32::MAX as usize, usize::MAX] {
        assert_exact_parity(
            &deep_ok,
            ParseOptions {
                max_depth: huge_depth,
                ..opts
            },
            64,
            active_tier,
        );
    }

    // Huge `chunk_size` clamped cleanly without arithmetic overflow or OOM.
    for huge_cs in [1usize << 40, usize::MAX] {
        assert_exact_parity(b"[1,2,3]", opts, huge_cs, active_tier);
    }

    // Surrogate pair split right after the low surrogate's `\` (`\uD83D\ | uDE00`) followed by a
    // later escape error inside the same chunk.
    let mut surr_split_bs = Vec::from(&b"[\""[..]);
    surr_split_bs.extend(std::iter::repeat_n(b'p', 55)); // 2 + 55 = 57
    surr_split_bs.extend_from_slice(br"\uD83D\uDE00"); // `\` at 63 -> esc_in=1 at chunk 1 (64)
    surr_split_bs.extend(std::iter::repeat_n(b'p', 40));
    surr_split_bs.extend_from_slice(br"\uD83D\x"); // real error inside chunk 1!
    surr_split_bs.extend(std::iter::repeat_n(0xFFu8, 64)); // later error in chunk 2
    assert_exact_parity(&surr_split_bs, opts, 64, active_tier);

    // Multi-block escaped + UTF-8 string exercising `validate_block_by_mask` and tail zero-init.
    let mut multi_esc = Vec::from(&b"[\""[..]);
    for _ in 0..8 {
        multi_esc.extend_from_slice(b"aaaaaaaaaaaaaaaaaaaa\\nbbbbbbbbbbbbbbbbbbbb\\u00e9");
    }
    multi_esc.extend_from_slice(b"\"]");
    assert_exact_parity(&multi_esc, opts, 128, active_tier);

    let mut bs_str = Vec::with_capacity(300);
    bs_str.push(b'"');
    bs_str.extend(std::iter::repeat_n(b'\\', 256));
    bs_str.push(b'"');
    assert_exact_parity(&bs_str, opts, 64, active_tier);

    let mut big_arr = Vec::with_capacity(140_000);
    big_arr.push(b'[');
    for i in 0..70_000u32 {
        if i > 0 {
            big_arr.push(b',');
        }
        big_arr.push(b'1');
    }
    big_arr.push(b']');
    assert_exact_parity(&big_arr, opts, 4096, active_tier);

    // 3. Public `validate_parallel` / `build_parallel` gating + `allow_trailing` + `allow_bom`.
    let trailing = b"{\"a\":1} {\"b\":2}";
    let trailing_opts = ParseOptions {
        allow_trailing: true,
        ..opts
    };
    assert!(validate_parallel(trailing, trailing_opts, &pool4, &NeverCancel).is_ok());
    let tp = build_parallel(trailing, trailing_opts, &pool4, &NeverCancel).unwrap();
    assert_eq!(tp.root_close(), 7);

    let bom_off = ParseOptions {
        allow_bom: false,
        ..opts
    };
    assert_exact_parity(b"\xEF\xBB\xBF{}", bom_off, 64, active_tier);

    // 4. All 318 vendored JSONTestSuite cases (always runs in CI).
    let jts_dir = json_test_suite_dir();
    assert!(jts_dir.is_dir(), "vendored JSONTestSuite missing");
    let mut count = 0usize;
    let mut entries: Vec<_> = fs::read_dir(&jts_dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "json"))
        .collect();
    entries.sort();
    for p in entries {
        let data = fs::read(&p).unwrap();
        assert_exact_parity(&data, opts, 64, active_tier);
        if data.len() > 64 {
            assert_eq!(
                validate_parallel_with_tier_and_chunk(
                    &data,
                    opts,
                    &inline,
                    &NeverCancel,
                    active_tier,
                    128,
                )
                .is_ok(),
                stury::formats::json::validate(&data).is_ok(),
                "128B chunk parallel mismatch on {}",
                p.display()
            );
        }
        count += 1;
    }
    assert!(count >= 300, "expected full JSONTestSuite, saw {count}");

    // 5. Real fixtures when sibling `stury` repo is present.
    let fixtures_dir = stury_root().join("bench/fixtures");
    if fixtures_dir.is_dir() {
        for rel in [
            "corpus/twitter.json",
            "corpus/citm_catalog.json",
            "corpus/canada.json",
            "logs.json",
            "documents.json",
            "wide.json",
            "nested.json",
            "deep.json",
            "escape.json",
            "utf8.json",
            "longtext.json",
            "pretty.json",
        ] {
            let p = fixtures_dir.join(rel);
            if let Ok(data) = fs::read(&p) {
                let ref_t = build(&data).unwrap();
                validate_parallel(&data, opts, &pool4, &NeverCancel).unwrap();
                validate_parallel_with_tier_chunk_and_wave(
                    &data,
                    opts,
                    &pool4,
                    &NeverCancel,
                    active_tier,
                    64 * 1024,
                    256 * 1024,
                )
                .unwrap();
                let par_t = build_parallel(&data, opts, &pool4, &NeverCancel).unwrap();
                assert_eq!(par_t.nodes(), ref_t.nodes(), "fixture {rel}");
                assert_eq!(par_t.root_close(), ref_t.root_close(), "fixture {rel}");
            }
        }
    }
}

#[test]
fn skip_and_stop_every_node_parity() {
    #[derive(Clone, Copy)]
    enum Trigger {
        Stop,
        SkipSubtree,
        SkipRest,
    }

    struct ActionAtSink {
        target: usize,
        trigger: Trigger,
        seen: usize,
        events: Vec<(u64, u32, u8, u8)>,
    }

    impl DemandSink for ActionAtSink {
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

    let doc = br#"{"a":[1,2,{"x":"caf\u00e9","y":[true,false,null,{}]}],"b":{"k1":"v1","k2":[10,-20.5e2,[[30]]]},"c":"end"}"#;
    let opts = ParseOptions::default();

    for target in 0..40 {
        for trigger in [Trigger::Stop, Trigger::SkipSubtree, Trigger::SkipRest] {
            let mut ref_sink = ActionAtSink {
                target,
                trigger,
                seen: 0,
                events: Vec::new(),
            };
            let ref_res = parse_with_tier(doc, &mut ref_sink, IsaTier::Portable, opts);
            assert!(
                ref_res.is_ok(),
                "portable failed target={target}: {ref_res:?}"
            );

            for tier in supported_tiers() {
                let mut sink = ActionAtSink {
                    target,
                    trigger,
                    seen: 0,
                    events: Vec::new(),
                };
                let res = parse_with_tier(doc, &mut sink, tier, opts);
                assert_eq!(res, ref_res, "tier={tier:?} target={target}");
                assert_eq!(
                    sink.events, ref_sink.events,
                    "tier={tier:?} target={target}"
                );
            }
        }
    }
}
