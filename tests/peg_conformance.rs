//! Integration conformance suite for the linear-time regex engine, RFC 9485 I-Regexp,
//! Grok splicer, and cut-bounded `~peg` compiler + VM (`VectorBatch` and `TreeTape` sinks).

#![cfg(all(feature = "engine-peg", feature = "lang-peg"))]

use std::sync::Arc;
use std::time::Instant;

use stury::engine::MorselSource;
use stury::engine::auto::{
    CaptureBackendKind, CompiledRegex, GrokRegistry, PACKRAT_TABLE_BYTES, PegBatchOptions,
    PegBatchSource, PegEngine, PegError, PegLimits, PegScratch, RegexBackendKind, RegexCache,
    RegexError, RegexOptions, RegexScratch, SourceLoc, compile_iregexp, is_valid_iregexp,
    offset_to_line_col,
};
use stury::host::NeverCancel;
use stury::ir::auto::{CoerceKind, GrokError, PegInstr};
use stury::lang::CompileErrorKind;
use stury::lang::peg::{self, PegCompileOptions};
use stury::model::columnar::{ColumnData, LogicalType, TimeUnit, VectorBatch};
use stury::model::{NodeIdx, NodeKind, NodeRole, TreeTape};

// ===========================================================================
// 1. Linear-Time Regex Engine, Tiered Fallbacks, LRU Cache, RFC 9485 & Grok
// ===========================================================================

#[test]
fn regex_dense_dfa_ascii_unicode_and_prefilter() {
    let mut rs = RegexScratch::new();
    let re = CompiledRegex::compile(r"ERROR-[0-9]{4}: [a-z]+", &RegexOptions::default())
        .expect("compile dense DFA");
    assert_eq!(re.backend_kind(), RegexBackendKind::DenseDfa);
    assert!(
        re.has_prefilter(),
        "literal prefix should yield SIMD prefilter"
    );

    let hay = b"ok ERROR-4040: notfound trailing";
    assert!(re.is_match(hay, &mut rs));
    assert_eq!(re.find(hay, &mut rs), Some((3, 23)));
    assert_eq!(re.match_anchored_end(hay, 0, &mut rs), None);
    assert_eq!(re.match_anchored_end(hay, 3, &mut rs), Some(23));

    // ASCII default vs Unicode opt-in.
    let ascii_word = CompiledRegex::compile(r"\w+", &RegexOptions::default()).unwrap();
    assert_eq!(ascii_word.find("café".as_bytes(), &mut rs), Some((0, 3)));
    let uni_word = CompiledRegex::compile(
        r"\w+",
        &RegexOptions {
            unicode: true,
            ..RegexOptions::default()
        },
    )
    .unwrap();
    assert_eq!(
        uni_word.find("café".as_bytes(), &mut rs),
        Some((0, "café".len()))
    );
}

#[test]
fn regex_exceeding_128kib_falls_back_to_lazy_hybrid_dfa() {
    // `[01]*1[01]{14}` has >= 2^15 DFA states, blowing past the 128 KiB dense DFA cap!
    let re = CompiledRegex::compile(r"[01]*1[01]{14}", &RegexOptions::default())
        .expect("compile hybrid fallback");
    assert_eq!(
        re.backend_kind(),
        RegexBackendKind::HybridDfa,
        "state-exploding DFA >128 KiB must fall back cleanly to lazy hybrid DFA"
    );
    let mut rs = re.new_scratch();
    let mut hay = vec![b'0'; 64];
    hay[10] = b'1';
    assert!(re.is_match(&hay, &mut rs));
    assert_eq!(re.find(&hay, &mut rs), Some((0, 25)));
    assert_eq!(re.match_anchored_end(&hay, 10, &mut rs), Some(25));
}

#[test]
fn regex_onepass_and_pikevm_capture_backends() {
    // Unambiguous anchored capture pattern -> eligible for OnePass DFA.
    let re_op =
        CompiledRegex::compile(r"(?P<k>[a-z]+)=(?P<v>[0-9]+)", &RegexOptions::default()).unwrap();
    assert_eq!(re_op.capture_backend_kind(), CaptureBackendKind::OnePass);
    assert_eq!(re_op.group_name_index("k"), Some(1));
    assert_eq!(re_op.group_name_index("v"), Some(2));

    let mut rs = re_op.new_scratch();
    let mut caps = Vec::new();
    let hay = b"prefix port=8080 suffix";
    assert!(re_op.captures_at(hay, 0, false, &mut rs, &mut caps));
    assert_eq!(caps[0], Some((7, 16)));
    assert_eq!(&hay[caps[1].unwrap().0..caps[1].unwrap().1], b"port");
    assert_eq!(&hay[caps[2].unwrap().0..caps[2].unwrap().1], b"8080");

    // Ambiguous overlapping quantifiers -> not one-pass -> PikeVM linear-time captures!
    let re_pv = CompiledRegex::compile(r"(a+)(a+)", &RegexOptions::default()).unwrap();
    assert_eq!(re_pv.capture_backend_kind(), CaptureBackendKind::PikeVm);
    let mut rs2 = re_pv.new_scratch();
    assert!(re_pv.captures_at(b"aaaaa", 0, true, &mut rs2, &mut caps));
    assert_eq!(caps[0], Some((0, 5)));
    assert_eq!(caps[1], Some((0, 4)));
    assert_eq!(caps[2], Some((4, 5)));
}

#[test]
fn regex_redos_adversarial_inputs_finish_in_linear_time() {
    let patterns = [
        (r"(a+)+b", format!("{}c", "a".repeat(32))),
        (r"(a|aa)+b", format!("{}c", "a".repeat(32))),
        (r"([a-zA-Z]+)*!", format!("{}x", "a".repeat(32))),
        (
            r"a?a?a?a?a?a?a?a?a?a?a?a?a?a?a?a?a?a?a?a?a?a?a?a?a?aaaaaaaaaaaaaaaaaaaaaaaaa",
            "a".repeat(25),
        ),
    ];
    let start = Instant::now();
    for (pat, hay) in &patterns {
        let re = CompiledRegex::compile(pat, &RegexOptions::default()).unwrap();
        let mut rs = re.new_scratch();
        let _ = re.is_match(hay.as_bytes(), &mut rs);
        let mut caps = Vec::new();
        let _ = re.captures_at(hay.as_bytes(), 0, false, &mut rs, &mut caps);
    }
    assert!(
        start.elapsed().as_millis() < 2_000,
        "linear-time regex engine must not exhibit exponential ReDoS"
    );
}

#[test]
fn regex_lru_cache_eviction_and_reuse() {
    let mut cache = RegexCache::new(3);
    let opts = RegexOptions::default();

    let a1 = cache.get_or_compile("a+", &opts).unwrap();
    let _b = cache.get_or_compile("b+", &opts).unwrap();
    let _c = cache.get_or_compile("c+", &opts).unwrap();
    assert_eq!(cache.len(), 3);
    assert_eq!(cache.misses(), 3);
    assert_eq!(cache.hits(), 0);

    // Touch `a+` so `b+` becomes the LRU victim.
    let a2 = cache.get_or_compile("a+", &opts).unwrap();
    assert!(Arc::ptr_eq(&a1, &a2));
    assert_eq!(cache.hits(), 1);

    // Inserting `d+` evicts `b+`, keeping `a+` and `c+`.
    let _d = cache.get_or_compile("d+", &opts).unwrap();
    assert_eq!(cache.len(), 3);
    assert_eq!(cache.misses(), 4);

    let a3 = cache.get_or_compile("a+", &opts).unwrap();
    assert!(Arc::ptr_eq(&a1, &a3));
    assert_eq!(cache.hits(), 2);

    // `b+` was evicted so looking it up is a miss.
    let _b2 = cache.get_or_compile("b+", &opts).unwrap();
    assert_eq!(cache.misses(), 5);
}

#[test]
fn iregexp_rfc9485_validation_and_matching() {
    // Valid RFC 9485 patterns.
    let mut rs = RegexScratch::new();
    let re = compile_iregexp(r"^a.b$").expect("valid I-Regexp");
    // `^` and `$` are literals; `.` excludes `\r` and `\n`.
    assert!(re.is_full_match(b"^axb$", &mut rs));
    assert!(!re.is_full_match(b"axb", &mut rs));
    assert!(!re.is_full_match(b"^a\nb$", &mut rs));
    assert!(!re.is_full_match(b"^a\rb$", &mut rs));

    let uni = compile_iregexp(r"\p{Lu}\p{Ll}+-\p{Nd}{2,4}").unwrap();
    assert!(uni.is_full_match("Über-42".as_bytes(), &mut rs));
    assert!(!uni.is_full_match("über-42".as_bytes(), &mut rs));
    assert!(!uni.is_full_match("Über-4".as_bytes(), &mut rs));

    // Strictly forbidden constructs in RFC 9485.
    for bad in [
        r"(a)\1",    // backreference
        r"(?=a)a",   // lookahead
        r"(?!a)b",   // negative lookahead
        r"(?<=a)b",  // lookbehind
        r"(?<!a)b",  // negative lookbehind
        r"(?i)abc",  // inline flag
        r"(?:abc)",  // non-capturing group
        r"\Aabc\z",  // anchors
        r"\bword\b", // word boundary
        r"\d+",      // Perl shorthand
        r"\w+",      // Perl shorthand
        r"\s+",      // Perl shorthand
        r"a*?",      // lazy quantifier
        r"\p{Cs}",   // surrogate category forbidden by RFC 9485
        r"[]",       // empty char class
        r"[a--b]",   // invalid range
        r"a{5,2}",   // inverted range quantifier
    ] {
        assert!(
            !is_valid_iregexp(bad),
            "expected RFC 9485 rejection for {bad:?}"
        );
        assert!(matches!(
            compile_iregexp(bad),
            Err(RegexError::InvalidIRegexp(..))
        ));
    }
}

#[test]
fn grok_builtin_custom_cycle_and_depth_caps() {
    let mut reg = GrokRegistry::new();
    let grok = reg
        .compile(
            "%{TIMESTAMP_ISO8601:ts:timestamp} %{LOGLEVEL:lvl} %{IPV4:ip} %{INT:status:int} %{URIPATH:path}",
            &RegexOptions::default(),
        )
        .expect("compile Grok");
    assert_eq!(grok.captures.len(), 5);
    assert_eq!(grok.captures[0].coerce, CoerceKind::Timestamp);
    assert_eq!(grok.captures[3].coerce, CoerceKind::Int);

    let line = b"2026-05-01T12:34:56Z ERROR 192.168.1.42 503 /api/v1/items";
    let mut rs = grok.regex.new_scratch();
    let fields = grok.match_fields(line, &mut rs).expect("match Grok line");
    assert_eq!(fields[0], ("ts", b"2026-05-01T12:34:56Z".as_slice()));
    assert_eq!(fields[1], ("lvl", b"ERROR".as_slice()));
    assert_eq!(fields[2], ("ip", b"192.168.1.42".as_slice()));
    assert_eq!(fields[3], ("status", b"503".as_slice()));
    assert_eq!(fields[4], ("path", b"/api/v1/items".as_slice()));

    // Custom fragment expansion.
    reg.add_fragment("SVC", r"[a-z]+-[0-9]+");
    let custom = reg
        .compile("svc=%{SVC:service}", &RegexOptions::default())
        .unwrap();
    let mut rs2 = custom.regex.new_scratch();
    let cf = custom.match_fields(b"svc=auth-07", &mut rs2).unwrap();
    assert_eq!(cf, vec![("service", b"auth-07".as_slice())]);

    // Cycle detection.
    reg.add_fragment("LOOP_A", "%{LOOP_B}");
    reg.add_fragment("LOOP_B", "%{LOOP_A}");
    assert!(matches!(reg.expand("%{LOOP_A}"), Err(GrokError::Cycle(..))));

    // Depth cap.
    reg.set_max_depth(2);
    reg.add_fragment("D1", "%{D2}");
    reg.add_fragment("D2", "%{D3}");
    reg.add_fragment("D3", "ok");
    assert!(matches!(reg.expand("%{D1}"), Err(GrokError::DepthExceeded)));
}

#[test]
fn regex_for_each_matching_line_differential_parity_and_early_break() {
    fn naive_matching_lines<'a>(re: &CompiledRegex, buf: &'a [u8]) -> Vec<&'a [u8]> {
        let mut sc = re.new_scratch();
        let mut out = Vec::new();
        let mut pos = 0usize;
        while pos < buf.len() {
            let nl = buf[pos..]
                .iter()
                .position(|&b| b == b'\n')
                .map_or(buf.len(), |r| pos + r);
            let line = &buf[pos..nl];
            if re.is_match(line, &mut sc) {
                out.push(line);
            }
            pos = (nl + 1).min(buf.len());
        }
        out
    }

    let corpora: &[&[u8]] = &[
        b"",
        b"\n",
        b"\n\n\n",
        b"single_line_no_newline",
        b"foo\n",
        b"foo\r\nbar\r\nfoo\r\n\r\n",
        b"no_hit_1\nfoo bar foo1 baz foo2\nfoo nope foo\nfoo999\nno_hit_2",
        b"\"GET /api/v2/checkout/1 HTTP/1.1\" 200 \n\
          prefix \"GET /api/v2/checkout/2 HTTP/1.1\" 502 \"POST /api/v2/checkout/3 HTTP/1.1\" 504 \n\
          \"PUT /api/v2/checkout/9 HTTP/1.1\" 503 \r\n\
          \"DELETE /api/v2/checkout/42 HTTP/1.1\" 500 ",
        "ascii\ncafé 日本語 🚀\nCAFÉ 日本語\nstraße\nSTRASSE\ncafé only\n日本語 multi 日本語 hit\n"
            .as_bytes(),
        b"a\nb\nfoo\nbar\n\n00000000001000000000000000\n",
    ];

    let ml_opts = RegexOptions {
        multi_line: true,
        ..RegexOptions::default()
    };
    let uni_opts = RegexOptions {
        unicode: true,
        ..RegexOptions::default()
    };
    let uni_ci_opts = RegexOptions {
        unicode: true,
        case_insensitive: true,
        ..RegexOptions::default()
    };
    let pv_opts = RegexOptions {
        dense_dfa_limit: 0,
        hybrid_cache_capacity: 0,
        ..RegexOptions::default()
    };

    let specs: &[(&str, RegexOptions)] = &[
        // Inner-literal prefilter (nginx 4a pattern + multi-hit dedup).
        (
            r#""[A-Z]+ /api/v2/checkout/[0-9]+ HTTP/1\.1" 50[0234] "#,
            RegexOptions::default(),
        ),
        (r"foo[0-9]+", RegexOptions::default()),
        // Anchored `^`, `$`, `\A`, `\z`, CRLF, and multiline.
        (r"^foo", RegexOptions::default()),
        (r"^foo$", RegexOptions::default()),
        (r"foo$", RegexOptions::default()),
        (r"foo\r?$", RegexOptions::default()),
        (r"\Afoo\r?\z", RegexOptions::default()),
        (r"^foo\r?$", ml_opts),
        (r"^bar", ml_opts),
        (r"^$", RegexOptions::default()),
        (r"^$", ml_opts),
        // Nullable / empty-matching & no-prefilter fallbacks.
        (r"a*", RegexOptions::default()),
        (r"[0-9]{3}", RegexOptions::default()),
        (r"\b[0-9]+\b", RegexOptions::default()),
        // Prefix alternation & newline-containing alternation.
        (r"foo|bar", RegexOptions::default()),
        (r"foo\n|bar", RegexOptions::default()),
        (r"a\nb|b", RegexOptions::default()),
        (r"\n|foo999", RegexOptions::default()),
        // Non-ASCII UTF-8 (case-sensitive & Unicode case-insensitive).
        ("日本語", RegexOptions::default()),
        ("café", uni_opts),
        ("café", uni_ci_opts),
        ("straße", uni_ci_opts),
        ("🚀", uni_opts),
        // Hybrid DFA and PikeVmOnly backend tiers.
        (r"[01]*1[01]{14}", RegexOptions::default()),
        (r"foo[0-9]+", pv_opts),
    ];

    for (pat, opts) in specs {
        let re = CompiledRegex::compile(pat, opts).expect("compile regex");
        let mut sc = re.new_scratch();
        for &buf in corpora {
            let want = naive_matching_lines(&re, buf);
            let mut got: Vec<Vec<u8>> = Vec::new();
            re.for_each_matching_line::<core::convert::Infallible>(buf, &mut sc, |line| {
                got.push(line.to_vec());
                Ok(())
            })
            .unwrap();
            let want_owned: Vec<Vec<u8>> = want.iter().map(|l| l.to_vec()).collect();
            assert_eq!(
                got, want_owned,
                "for_each_matching_line mismatch for pat={pat:?}, opts={opts:?}, buf={buf:?}"
            );
            assert_eq!(
                re.count_matching_lines(buf, &mut sc),
                want.len(),
                "count_matching_lines mismatch for pat={pat:?}"
            );
        }
    }

    // Early termination (`Err(BrokenPipe)`) on BOTH prefilter fast path and fallback line scan.
    let buf = b"line0\nmatch-100\nmiss\nmatch-200\nmatch-300\nmatch-400";
    for (pat, opts) in [
        (r"match-[0-9]+", RegexOptions::default()), // inner/prefix prefilter fast path
        (r"[0-9]{3}", RegexOptions::default()),     // no-prefilter fallback path
        (r"a*", RegexOptions::default()),           // empty-match fallback path
    ] {
        let re = CompiledRegex::compile(pat, &opts).unwrap();
        let mut sc = re.new_scratch();
        for stop_after in [1usize, 2, 3] {
            let mut seen = Vec::new();
            let res: Result<(), std::io::Error> = re.for_each_matching_line(buf, &mut sc, |line| {
                seen.push(line.to_vec());
                if seen.len() == stop_after {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::BrokenPipe,
                        "downstream closed",
                    ));
                }
                Ok(())
            });
            let err = res.expect_err("expected BrokenPipe early break");
            assert_eq!(err.kind(), std::io::ErrorKind::BrokenPipe);
            assert_eq!(
                seen.len(),
                stop_after,
                "callback must stop immediately after returning Err for pat={pat:?}"
            );
        }
    }
}

// ===========================================================================
// 2. Cut-Bounded ~peg: Static Safety, Syntax, Provenance, Cuts & Packrat
// ===========================================================================

#[test]
fn peg_static_safety_rejects_left_recursion_and_nullable_loops() {
    // Direct left recursion.
    let err = peg::compile("expr <- expr '+' '1' / '1'").unwrap_err();
    assert_eq!(err.kind, CompileErrorKind::Semantic);
    assert!(err.message.contains("left-recursive"));

    // Mutual left recursion.
    let err = peg::compile("a <- b 'x'; b <- a 'y' / 'z'").unwrap_err();
    assert_eq!(err.kind, CompileErrorKind::Semantic);

    // Hidden left recursion behind nullable prefix.
    let err = peg::compile("a <- 'x'? a 'y' / 'z'").unwrap_err();
    assert_eq!(err.kind, CompileErrorKind::Semantic);

    // Nullable repetition bodies: `('x'?)*`, `('a'*)+`, `('x'?){2,}`, `(opt)+`.
    for bad in [
        "a <- ('x'?)*",
        "a <- ('a'*)+",
        "a <- ('x'?){2,}",
        "a <- opt+; opt <- 'x'?",
        "a <- (&'x')*",
        "a <- (!'x')+",
    ] {
        let err = peg::compile(bad).unwrap_err();
        assert_eq!(
            err.kind,
            CompileErrorKind::Semantic,
            "expected nullable-loop rejection for {bad:?}"
        );
    }

    // Undefined rule, duplicate rule, empty grammar.
    assert_eq!(
        peg::compile("a <- missing_rule").unwrap_err().kind,
        CompileErrorKind::Semantic
    );
    assert_eq!(
        peg::compile("a <- 'x'; a <- 'y'").unwrap_err().kind,
        CompileErrorKind::Semantic
    );
    assert_eq!(peg::compile("").unwrap_err().kind, CompileErrorKind::Syntax);
}

#[test]
fn peg_syntax_typed_captures_partial_and_rule_override() {
    let prog = peg::compile(
        r#"
        pair <- { key: ident, '=', val: num }
        ident := [a-z_][a-z0-9_]*
        num := [0-9]+ :int
    "#,
    )
    .expect("compile pair grammar");
    let eng = PegEngine::new(prog).unwrap();
    let mut scratch = PegScratch::new();

    // Full match -> TreeTape with exact spans + typed Int node!
    let res = eng
        .parse_to_tape(b"port=8080", false, &PegLimits::default(), &mut scratch)
        .expect("parse pair");
    assert_eq!(res.end_pos, 9);
    let nodes = res.tape.nodes();
    assert_eq!(nodes[0].kind(), Some(NodeKind::Object));
    assert_eq!(res.tape.container_len(0), Some(2));
    assert_eq!(nodes[1].role(), Some(NodeRole::Key));
    assert_eq!(res.tape.raw_bytes(nodes[1]), Some(b"key".as_slice()));
    assert_eq!(res.tape.src_bytes(nodes[2]), Some(b"port".as_slice()));
    assert_eq!(
        res.loc(2),
        Some(SourceLoc {
            offset: 0,
            len: 4,
            line: 1,
            col: 1
        })
    );
    assert_eq!(res.tape.raw_bytes(nodes[3]), Some(b"val".as_slice()));
    assert_eq!(nodes[4].kind(), Some(NodeKind::Int));
    assert_eq!(nodes[4].lo() as i64, 8080);
    assert_eq!(
        res.loc(4),
        Some(SourceLoc {
            offset: 5,
            len: 4,
            line: 1,
            col: 6
        })
    );

    // Partial match stops cleanly at end of matched prefix.
    let partial = eng
        .parse_to_tape(
            b"port=9000 trailing",
            true,
            &PegLimits::default(),
            &mut scratch,
        )
        .expect("partial parse");
    assert_eq!(partial.end_pos, 9);
    assert_eq!(partial.tape.nodes()[4].lo() as i64, 9000);

    // Rule override (`rule: 'num'`).
    let m = eng
        .parse_with_rule(b"42", "num", false, &PegLimits::default(), &mut scratch)
        .expect("parse num rule");
    assert_eq!(m.end_pos, 2);

    // `matches()` zero-materialization recognizer rejects trailing bytes and bad coercions.
    assert!(eng.matches(b"port=8080", &mut scratch));
    assert!(!eng.matches(b"port=8080 trailing", &mut scratch));
    assert!(!eng.matches(b"port=99999999999999999999999999", &mut scratch));
}

#[test]
fn peg_nginx_block_provenance_spans_line_col() {
    let conf = b"server {\n  listen 80;\n  proxy_pass http://insecure;\n}\n";
    let prog = peg::compile(
        r#"
        %skip     := ([ \t\r\n] / '#' [^\n]*)+
        file      <- @[ stmt* ] !.
        stmt      <- block / directive
        block     <- { kind = 'block', name: ident, args: @[ arg* ], '{' body: @[ stmt* ] '}' }
        directive <- { kind = 'directive', name: ident, args: @[ arg+ ] ';' }
        ident     := [a-zA-Z_][a-zA-Z0-9_-]*
        arg       := [^\s;{}#"]+
    "#,
    )
    .expect("compile nginx grammar");
    let eng = PegEngine::new(prog).unwrap();
    let mut scratch = PegScratch::new();
    let res = eng
        .parse_to_tape(conf, false, &PegLimits::default(), &mut scratch)
        .expect("parse nginx config");

    // Verify `proxy_pass` and `http://insecure` appear with exact line/col/byte offsets.
    let pp_off = conf
        .windows(b"proxy_pass".len())
        .position(|w| w == b"proxy_pass")
        .unwrap();
    let url_off = conf
        .windows(b"http://insecure".len())
        .position(|w| w == b"http://insecure")
        .unwrap();

    let pp_idx = res
        .tape
        .nodes()
        .iter()
        .enumerate()
        .find_map(|(i, &n)| {
            (res.tape.src_bytes(n) == Some(b"proxy_pass".as_slice())).then_some(i as u32)
        })
        .expect("proxy_pass node");
    let url_idx = res
        .tape
        .nodes()
        .iter()
        .enumerate()
        .find_map(|(i, &n)| {
            (res.tape.src_bytes(n) == Some(b"http://insecure".as_slice())).then_some(i as u32)
        })
        .expect("url node");

    assert_eq!(
        res.loc(pp_idx),
        Some(SourceLoc {
            offset: pp_off,
            len: b"proxy_pass".len(),
            line: 3,
            col: 3,
        })
    );
    assert_eq!(
        res.loc(url_idx),
        Some(SourceLoc {
            offset: url_off,
            len: b"http://insecure".len(),
            line: 3,
            col: 14,
        })
    );
}

#[test]
fn peg_auto_ll1_cuts_explicit_cuts_and_2phase_diagnostics() {
    // 1. Disjoint FIRST sets automatically synthesize LL(1) cuts.
    let prog = peg::compile(
        r#"
        stmt <- 'GET' ' ' path / 'POST' ' ' path / 'DELETE' ' ' path
        path := '/' [a-z0-9/]+
    "#,
    )
    .unwrap();
    assert!(
        prog.auto_cuts >= 2,
        "disjoint FIRST sets ('G','P','D') must synthesize LL(1) cuts"
    );
    assert!(
        prog.insts.iter().any(|i| matches!(i, PegInstr::Cut)),
        "expected emitted PegInstr::Cut"
    );

    let eng = PegEngine::new(prog).unwrap();
    let mut scratch = PegScratch::new();
    assert!(eng.matches(b"POST /users/42", &mut scratch));

    // Failure after committed prefix reports exact offset/line/col/rule/expected tokens.
    let err = eng
        .parse(b"POST bad", false, &PegLimits::default(), &mut scratch)
        .unwrap_err();
    let PegError::NoMatch(fail) = err else {
        panic!("expected NoMatch, got {err:?}");
    };
    assert_eq!(fail.offset, 5);
    assert_eq!(fail.line, 1);
    assert_eq!(fail.col, 6);
    assert_eq!(fail.rule, "path");
    assert!(
        fail.expected.iter().any(|e| e == "'/'"),
        "expected `'/'` in diagnostics, got {:?}",
        fail.expected
    );

    // 2. Explicit local cut `^` prevents backtracking to fallback alternative.
    let cut_prog = peg::compile("r <- 'let' ^ ' ' [a-z]+ / 'let' [0-9]+").unwrap();
    let cut_eng = PegEngine::new(cut_prog).unwrap();
    assert!(cut_eng.matches(b"let foo", &mut scratch));
    // Because `^` committed after `'let'`, input `"let123"` MUST fail rather than backtracking!
    let err = cut_eng
        .parse(b"let123", false, &PegLimits::default(), &mut scratch)
        .unwrap_err();
    let PegError::NoMatch(fail) = err else {
        panic!("expected NoMatch after cut");
    };
    assert_eq!(fail.offset, 3);
    assert!(fail.expected.iter().any(|e| e == "' '"));

    // 3. Multiline diagnostic line/col accuracy.
    let ml_prog = peg::compile(
        r#"
        doc <- line '\n' line
        line <- [a-z]+ '=' num
        num := [0-9]+ :int
    "#,
    )
    .unwrap();
    let ml_eng = PegEngine::new(ml_prog).unwrap();
    let err = ml_eng
        .parse(b"a=1\nb=xyz", false, &PegLimits::default(), &mut scratch)
        .unwrap_err();
    let PegError::NoMatch(fail) = err else {
        panic!("expected NoMatch");
    };
    assert_eq!((fail.line, fail.col), (2, 3));
    assert_eq!(fail.rule, "num");
}

#[test]
fn peg_packrat_sliding_window_linear_time_and_fixed_256kib_cap() {
    // Classic exponential-without-memo backtracking grammar:
    // `a` is invoked twice per recursion level inside overlapping choices!
    // Without Packrat memoization, depth 28 takes > 2^28 (~268M) steps and blows the step cap.
    // With our fixed 256 KiB sliding-window Packrat cache, it finishes in a few thousand steps!
    let prog = peg::compile(
        r#"
        s <- a '!' / a '?'
        a <- '(' a ')' / 'x' a 'x' / 'x'
    "#,
    )
    .unwrap();
    assert!(prog.memo_count >= 1, "shared choice rule must be memoized");
    let eng = PegEngine::new(prog).unwrap();
    let mut scratch = PegScratch::new();

    let mut input = String::new();
    for _ in 0..30 {
        input.push('(');
    }
    input.push('x');
    for _ in 0..30 {
        input.push(')');
    }
    input.push('?');

    let start = Instant::now();
    let m = eng
        .parse(input.as_bytes(), false, &PegLimits::default(), &mut scratch)
        .expect("Packrat must parse pathological grammar in linear time");
    assert_eq!(m.end_pos, input.len());
    assert!(
        m.steps_used < 50_000,
        "expected linear step count, got {}",
        m.steps_used
    );
    assert!(start.elapsed().as_millis() < 500);

    // Fixed 256 KiB Packrat ring-buffer ceiling even on > 16 KiB input!
    assert_eq!(scratch.packrat_allocated_bytes(), PACKRAT_TABLE_BYTES);
    assert_eq!(PACKRAT_TABLE_BYTES, 256 * 1024);

    let big_prog = peg::compile(
        r#"
        s <- (tok '!')+ / (tok '?')+
        tok := [a-z]+
    "#,
    )
    .unwrap();
    let big_eng = PegEngine::new(big_prog).unwrap();
    let mut big_in = Vec::new();
    for _ in 0..2000 {
        big_in.extend_from_slice(b"abcdefgh?");
    }
    assert!(big_in.len() > 16_384);
    let m2 = big_eng
        .parse(&big_in, false, &PegLimits::default(), &mut scratch)
        .expect("parse >16 KiB with ring-window Packrat");
    assert_eq!(m2.end_pos, big_in.len());
    assert_eq!(scratch.packrat_allocated_bytes(), PACKRAT_TABLE_BYTES);
}

#[test]
fn peg_grok_and_typed_captures_into_vector_batch_and_morsel_source() {
    // Combine Grok fragments (`%{TIMESTAMP_ISO8601:ts:timestamp}`, `%{IPV4:ip}`, `%{INT:status:int}`),
    // inline `(?<name:type> ...)`, and regex `/.../` into a single `~peg` log grammar!
    let prog = peg::compile(
        r#"
        log <- %{TIMESTAMP_ISO8601:ts:timestamp} ' ' (?<ok:bool> 'true' / 'false') ' ' %{IPV4:ip} ' ' %{INT:status:int} ' ' (?<lat:float> /[0-9]+\.[0-9]+/) ' ' (?<day:date> /[0-9]{4}-[0-9]{2}-[0-9]{2}/) ' ' (?<msg> [^\n]+)
    "#,
    )
    .expect("compile structured log PEG");
    let eng = Arc::new(PegEngine::new(prog).unwrap());

    let logs = concat!(
        "2026-05-01T10:00:00Z true 10.0.0.1 200 12.5 2026-05-01 short\n",
        "2026-05-01T10:00:01Z false 192.168.100.200 502 143.75 2026-05-02 this message exceeds twelve bytes zero copy\n",
        "malformed line to skip\n",
    )
    .as_bytes();

    let opts = PegBatchOptions {
        batch_size: 16,
        include_loc: true,
        skip_unmatched: true,
        partial: false,
        limits: PegLimits::default(),
    };

    let mut scratch = PegScratch::new();
    let batches = eng
        .parse_lines_to_batches(logs, &opts, &mut scratch)
        .expect("parse lines into VectorBatch");
    assert_eq!(batches.len(), 1);
    let b = &batches[0];
    assert_eq!(b.raw_len, 2);

    // Check exact columnar schema: ts, ok, ip, status, lat, day, msg, _loc.
    assert_eq!(b.columns.len(), 8);
    assert_eq!(
        b.columns[0].logical_type,
        LogicalType::Timestamp64 {
            unit: TimeUnit::Microsecond,
            tz_id: 0
        }
    );
    assert_eq!(b.columns[1].logical_type, LogicalType::Bool);
    assert_eq!(b.columns[2].logical_type, LogicalType::Utf8);
    assert_eq!(b.columns[3].logical_type, LogicalType::Int64);
    assert_eq!(b.columns[4].logical_type, LogicalType::Float64);
    assert_eq!(b.columns[5].logical_type, LogicalType::Date32);
    assert_eq!(b.columns[6].logical_type, LogicalType::Utf8);

    // Verify typed values.
    let ColumnData::FlatI64(ref ts) = b.columns[0].data else {
        panic!("expected FlatI64 timestamp");
    };
    assert_eq!(ts[1] - ts[0], 1_000_000); // 1 second = 1_000_000 us

    let ColumnData::FlatBool(ref ok) = b.columns[1].data else {
        panic!("expected FlatBool");
    };
    assert_eq!(ok.as_slice(), &[1, 0]);

    let ColumnData::FlatI64(ref status) = b.columns[3].data else {
        panic!("expected FlatI64 status");
    };
    assert_eq!(status.as_slice(), &[200, 502]);

    let ColumnData::FlatF64(ref lat) = b.columns[4].data else {
        panic!("expected FlatF64 latency");
    };
    assert_eq!(lat.as_slice(), &[12.5, 143.75]);

    let ColumnData::FlatI32(ref days) = b.columns[5].data else {
        panic!("expected FlatI32 Date32");
    };
    assert_eq!(days[1] - days[0], 1);

    let ColumnData::StringView {
        ref views,
        ref buffers,
    } = b.columns[6].data
    else {
        panic!("expected StringView msg");
    };
    assert!(views[0].is_inline());
    assert_eq!(views[0].as_bytes(buffers.as_slice()), b"short");
    assert!(
        !views[1].is_inline(),
        "long message must be zero-copy outline view"
    );
    assert_eq!(
        views[1].as_bytes(buffers.as_slice()),
        b"this message exceeds twelve bytes zero copy"
    );

    // Verify `_loc` struct provenance column (`offset`, `len`, `line`, `col`).
    let ColumnData::Struct { ref fields, len } = b.columns[7].data else {
        panic!("expected Struct _loc");
    };
    assert_eq!(len, 2);
    let ColumnData::FlatI64(ref offsets) = fields[0].1.data else {
        panic!();
    };
    let ColumnData::FlatI64(ref lines) = fields[2].1.data else {
        panic!();
    };
    assert_eq!(offsets[0], 0);
    assert_eq!(lines.as_slice(), &[1, 2]);

    // Also verify `PegBatchSource` implements `MorselSource` cleanly!
    let src = PegBatchSource::new(Arc::clone(&eng), logs, opts);
    let mut state = src.new_worker_state();
    let mut out = VectorBatch::new_with_schema(src.schema(), 16);
    let mut total_rows = 0usize;
    while let Some(mut morsel) = src.claim_morsel() {
        while src
            .next_batch(&mut morsel, &mut state, &mut out, &NeverCancel)
            .unwrap()
        {
            total_rows += out.raw_len;
        }
    }
    assert_eq!(total_rows, 2);

    // Verify `compile_with_options` with custom Grok fragment inside `~peg`.
    let mut copts = PegCompileOptions::default();
    copts
        .custom_grok
        .insert(String::from("TAG"), String::from(r"[A-Z]{3}[0-9]{2}"));
    let cp = peg::compile_with_options("r <- %{TAG:code}", &copts).unwrap();
    let ce = PegEngine::new(cp).unwrap();
    assert!(ce.matches(b"ABC42", &mut scratch));
    assert!(!ce.matches(b"abc42", &mut scratch));
    assert_eq!(offset_to_line_col(b"a\nb\nc", 4), (3, 1));
}

#[test]
fn peg_optional_nulls_predicates_unicode_and_repeats() {
    // Optional captures produce SQL NULL validity bits in VectorBatch; predicates `&`/`!`
    // suppress captures inside lookahead without corrupting enclosing containers; `{m,n}` works.
    let prog = peg::compile(
        r#"
        row <- { tag = 'v1', key: [a-z]{2,4}, ('=' val: [0-9]+ :int)?, &[;!] ';' }
    "#,
    )
    .unwrap();
    let eng = PegEngine::new(prog).unwrap();
    let mut scratch = PegScratch::new();

    let input = b"ab=42;\ncde;\n";
    let batches = eng
        .parse_lines_to_batches(input, &PegBatchOptions::default(), &mut scratch)
        .unwrap();
    assert_eq!(batches.len(), 1);
    let b = &batches[0];
    assert_eq!(b.raw_len, 2);
    // Column 0 = tag ('v1'), Column 1 = key, Column 2 = val (42, NULL).
    assert!(b.columns[2].is_valid(0));
    assert!(!b.columns[2].is_valid(1));
    let ColumnData::FlatI64(ref vals) = b.columns[2].data else {
        panic!("expected FlatI64");
    };
    assert_eq!(vals[0], 42);

    // Unicode character class + `~r/.../i` regex atom + `~` local cut.
    let uprog = peg::compile(
        r#"
        r <- 'hi' ~ ' ' word: [\u{00C0}-\u{00FF}a-z]+ ' ' ~r/ok/i
    "#,
    )
    .unwrap();
    let ueng = PegEngine::new(uprog).unwrap();
    let res = ueng
        .parse_to_tape(
            "hi café OK".as_bytes(),
            false,
            &PegLimits::default(),
            &mut scratch,
        )
        .unwrap();
    let word_node = res.tape.nodes()[2];
    assert_eq!(res.tape.src_bytes(word_node), Some("café".as_bytes()));
    assert_eq!(
        res.loc(2),
        Some(SourceLoc {
            offset: 3,
            len: "café".len(),
            line: 1,
            col: 4,
        })
    );
}

// ===========================================================================
// 3. Regression & Hardening Tests (Cut Balance, Owner Tracking, RFC 9485,
//    TreeTape Well-Formedness, Phase-2 Diagnostics, Grok, Regex & Limits)
// ===========================================================================

fn assert_tape_well_formed(tape: &TreeTape<'_>) {
    let nodes = tape.nodes();
    assert!(!nodes.is_empty(), "tape must have a root node");
    fn walk(tape: &TreeTape<'_>, idx: NodeIdx) -> usize {
        let nodes = tape.nodes();
        let n = nodes[idx as usize];
        let end = idx as usize + n.n() as usize;
        assert!(end <= nodes.len(), "node {idx} span {end} exceeds tape len");
        match n.kind() {
            Some(NodeKind::Object) => {
                let mut cur = idx as usize + 1;
                let mut pairs = 0u32;
                while cur < end {
                    assert_eq!(
                        nodes[cur].role(),
                        Some(NodeRole::Key),
                        "Object child at {cur} must have NodeRole::Key"
                    );
                    cur += 1;
                    assert!(cur < end, "dangling Key without Value at {cur}");
                    assert_eq!(
                        nodes[cur].role(),
                        Some(NodeRole::Value),
                        "Object value at {cur} must have NodeRole::Value"
                    );
                    cur = walk(tape, cur as NodeIdx);
                    pairs += 1;
                }
                assert_eq!(tape.container_len(idx), Some(pairs));
                end
            }
            Some(NodeKind::Array) => {
                let mut cur = idx as usize + 1;
                let mut elems = 0u32;
                while cur < end {
                    assert_eq!(
                        nodes[cur].role(),
                        Some(NodeRole::Value),
                        "Array child at {cur} must never be NodeRole::Key"
                    );
                    cur = walk(tape, cur as NodeIdx);
                    elems += 1;
                }
                assert_eq!(tape.container_len(idx), Some(elems));
                end
            }
            _ => idx as usize + 1,
        }
    }
    let root_end = walk(tape, 0);
    assert_eq!(
        root_end,
        nodes.len(),
        "root node must span entire tape with no orphan trailing nodes"
    );
}

#[test]
fn peg_cut_commit_choice_stack_balance() {
    let mut sc = PegScratch::new();
    for (grammar, good, bad) in [
        (
            "top <- r 'd' / 'a' 'b' 'e'; r <- 'a' ^ 'b' / 'a' 'c'",
            b"abe".as_slice(),
            Some(b"acd".as_slice()),
        ),
        (
            "top <- ('a' ^ 'b' / 'a' 'c')* 'e'",
            b"abe".as_slice(),
            Some(b"ace".as_slice()),
        ),
        (
            "top <- &('a' ^ 'b' / 'a' 'c') 'a' 'b'",
            b"ab".as_slice(),
            Some(b"ac".as_slice()),
        ),
        ("top <- ('a' ^ 'b' / 'c') / 'a' 'x'", b"ax".as_slice(), None),
        (
            "top <- ('a' ^ 'b')*",
            b"abab".as_slice(),
            Some(b"abac".as_slice()),
        ),
        (
            "top <- ('a' ^ 'b' ^ 'c' / 'd') / 'a' 'b' 'x'",
            b"abx".as_slice(),
            None,
        ),
    ] {
        let eng = PegEngine::new(peg::compile(grammar).expect(grammar)).unwrap();
        assert!(
            eng.matches(good, &mut sc),
            "expected {grammar:?} to match {:?}",
            String::from_utf8_lossy(good)
        );
        if let Some(b) = bad {
            assert!(
                !eng.matches(b, &mut sc),
                "expected {grammar:?} to reject {:?}",
                String::from_utf8_lossy(b)
            );
        }
    }
}

#[test]
fn regex_scratch_owner_tracking_hybrid_and_captures() {
    // 1. Two distinct hybrid-DFA regexes sharing one RegexScratch (direct + inside PegEngine).
    let re1 = CompiledRegex::compile(r"[01]*1[01]{14}", &RegexOptions::default()).unwrap();
    let re2 = CompiledRegex::compile(r"[ab]*b[ab]{14}", &RegexOptions::default()).unwrap();
    assert_eq!(re1.backend_kind(), RegexBackendKind::HybridDfa);
    assert_eq!(re2.backend_kind(), RegexBackendKind::HybridDfa);

    let mut rs = re1.new_scratch();
    let mut h1 = vec![b'0'; 32];
    h1[5] = b'1';
    let mut h2 = vec![b'a'; 32];
    h2[5] = b'b';
    assert_eq!(re1.find(&h1, &mut rs), Some((0, 20)));
    assert_eq!(re2.find(&h2, &mut rs), Some((0, 20)));
    assert_eq!(re1.find(&h1, &mut rs), Some((0, 20)));

    let peg_eng =
        PegEngine::new(peg::compile(r"r <- ~r/[01]*1[01]{14}/ ' ' ~r/[ab]*b[ab]{14}/").unwrap())
            .unwrap();
    let mut combined = Vec::new();
    combined.extend_from_slice(&h1[..20]);
    combined.push(b' ');
    combined.extend_from_slice(&h2[..20]);
    let mut psc = PegScratch::new();
    assert!(peg_eng.matches(&combined, &mut psc));

    // 2. Shared RegexScratch across regexes with 0, 2, and 3 explicit capture groups.
    let r0 = CompiledRegex::compile(r"[a-z]+", &RegexOptions::default()).unwrap();
    let r2 =
        CompiledRegex::compile(r"(?P<k>[a-z]+)=(?P<v>[0-9]+)", &RegexOptions::default()).unwrap();
    let r3 =
        CompiledRegex::compile(r"([a-z]+):([0-9]+):([a-z]+)", &RegexOptions::default()).unwrap();
    let mut shared = RegexScratch::new();
    let mut caps = Vec::new();
    assert!(r0.captures_at(b"hello", 0, true, &mut shared, &mut caps));
    assert_eq!(caps, vec![Some((0, 5))]);
    assert!(r2.captures_at(b"k=42", 0, true, &mut shared, &mut caps));
    assert_eq!(caps, vec![Some((0, 4)), Some((0, 1)), Some((2, 4))]);
    assert!(r3.captures_at(b"ab:12:cd", 0, true, &mut shared, &mut caps));
    assert_eq!(
        caps,
        vec![Some((0, 8)), Some((0, 2)), Some((3, 5)), Some((6, 8))]
    );
}

#[test]
fn regex_and_iregexp_full_match_prefix_overlapping_alternations() {
    let mut rs = RegexScratch::new();
    for (pat, yes, no) in [
        ("a|ab", b"ab".as_slice(), b"abc".as_slice()),
        ("foo|foobar", b"foobar".as_slice(), b"foobaz".as_slice()),
    ] {
        let ir = compile_iregexp(pat).unwrap();
        assert!(
            ir.is_full_match(yes, &mut rs),
            "I-Regexp {pat:?} on {yes:?}"
        );
        assert!(!ir.is_full_match(no, &mut rs), "I-Regexp {pat:?} on {no:?}");

        let re = CompiledRegex::compile(pat, &RegexOptions::default()).unwrap();
        assert!(re.is_full_match(yes, &mut rs), "Regex {pat:?} on {yes:?}");
        assert!(!re.is_full_match(no, &mut rs), "Regex {pat:?} on {no:?}");
    }
    let opt = CompiledRegex::compile("|ab", &RegexOptions::default()).unwrap();
    assert!(opt.is_full_match(b"ab", &mut rs));
    assert!(opt.is_full_match(b"", &mut rs));
    assert!(!opt.is_full_match(b"a", &mut rs));
}

#[test]
fn peg_batch_source_unique_seq_and_reuse() {
    let eng = Arc::new(PegEngine::new(peg::compile("r <- id: [0-9]+ :int").unwrap()).unwrap());
    let mut input = String::new();
    for i in 0..50 {
        input.push_str(&format!("{i}\n"));
    }
    let opts = PegBatchOptions {
        batch_size: 8,
        ..PegBatchOptions::default()
    };
    let src = PegBatchSource::new(eng, input.as_bytes(), opts);
    let mut state = src.new_worker_state();
    let mut out = VectorBatch::new_with_schema(src.schema(), 8);
    let mut seqs = Vec::new();
    let mut total_rows = 0usize;
    while let Some(mut m) = src.claim_morsel() {
        while src
            .next_batch(&mut m, &mut state, &mut out, &NeverCancel)
            .unwrap()
        {
            seqs.push(out.batch_seq);
            total_rows += out.raw_len;
        }
    }
    assert_eq!(total_rows, 50);
    assert_eq!(seqs.len(), 7);
    let mut sorted = seqs.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(
        sorted.len(),
        seqs.len(),
        "batch_seq must be unique per batch"
    );
    assert_eq!(seqs, vec![0, 1, 2, 3, 4, 5, 6]);
}

#[test]
fn peg_caps_to_tape_well_formed_structures() {
    let mut sc = PegScratch::new();
    for (grammar, inp) in [
        ("r <- { a: '1' } b: '2'", b"12".as_slice()),
        ("r <- a: { x: '1' }", b"1".as_slice()),
        ("r <- a: { x: '1' } b: '2'", b"12".as_slice()),
        ("r <- { a: (b: '1' ' ' c: '2') }", b"1 2".as_slice()),
        ("r <- { a: '' b: '' }", b"".as_slice()),
        ("r <- @[ a: '1' b: '2' ]", b"12".as_slice()),
    ] {
        let eng = PegEngine::new(peg::compile(grammar).unwrap()).unwrap();
        let res = eng
            .parse_to_tape(inp, false, &PegLimits::default(), &mut sc)
            .unwrap_or_else(|e| panic!("failed {grammar:?}: {e}"));
        assert_tape_well_formed(&res.tape);
    }

    // Specifically verify nested captures inside a named capture do not leak as siblings.
    let eng = PegEngine::new(peg::compile("r <- { a: (b: '1' ' ' c: '2') }").unwrap()).unwrap();
    let res = eng
        .parse_to_tape(b"1 2", false, &PegLimits::default(), &mut sc)
        .unwrap();
    assert_eq!(res.tape.nodes()[0].kind(), Some(NodeKind::Object));
    assert_eq!(res.tape.container_len(0), Some(1));
    assert_eq!(
        res.tape.raw_bytes(res.tape.nodes()[1]),
        Some(b"a".as_slice())
    );
    assert_eq!(res.tape.nodes()[2].kind(), Some(NodeKind::Object));
    assert_eq!(res.tape.container_len(2), Some(2));
    assert_eq!(
        res.tape.raw_bytes(res.tape.nodes()[3]),
        Some(b"b".as_slice())
    );
    assert_eq!(
        res.tape.raw_bytes(res.tape.nodes()[5]),
        Some(b"c".as_slice())
    );

    // Verify `a: { x: '1' }` wraps in Object, never Array.
    let eng2 = PegEngine::new(peg::compile("r <- a: { x: '1' }").unwrap()).unwrap();
    let res2 = eng2
        .parse_to_tape(b"1", false, &PegLimits::default(), &mut sc)
        .unwrap();
    assert_eq!(res2.tape.nodes()[0].kind(), Some(NodeKind::Object));
    assert_eq!(res2.tape.container_len(0), Some(1));
}

#[test]
fn peg_deep_regex_nesting_returns_depth_error_without_overflow() {
    let deep = format!("r <- /{}/", "(".repeat(100_000));
    let err = peg::compile(&deep).unwrap_err();
    assert_eq!(err.kind, CompileErrorKind::Depth);
}

#[test]
fn iregexp_char_class_hardening() {
    let mut rs = RegexScratch::new();
    // `&` and `~` are literal inside `[...]`, not set intersection/diff.
    let amp = compile_iregexp("[a&&b]").unwrap();
    assert!(amp.is_full_match(b"a", &mut rs));
    assert!(amp.is_full_match(b"&", &mut rs));
    assert!(amp.is_full_match(b"b", &mut rs));
    assert!(!amp.is_full_match(b"c", &mut rs));

    let tilde = compile_iregexp("[a~~b]").unwrap();
    assert!(tilde.is_full_match(b"a", &mut rs));
    assert!(tilde.is_full_match(b"~", &mut rs));
    assert!(tilde.is_full_match(b"b", &mut rs));

    // Leading/trailing `-` remain valid per RFC 9485.
    for ok in ["[-a]", "[a-]", "[a-b-]", r"[\p{L}-]", "[-]"] {
        assert!(is_valid_iregexp(ok), "expected valid I-Regexp: {ok:?}");
        assert!(compile_iregexp(ok).is_ok(), "expected compile ok: {ok:?}");
    }

    // Chained `-`, category escapes in ranges, and reversed ranges are strictly rejected.
    for bad in ["[a-b-c]", r"[\p{L}-z]", r"[a-\p{L}]", "[z-a]"] {
        assert!(!is_valid_iregexp(bad), "expected invalid I-Regexp: {bad:?}");
        assert!(matches!(
            compile_iregexp(bad),
            Err(RegexError::InvalidIRegexp(..))
        ));
    }
}

#[test]
fn peg_regex_may_be_empty_and_skip_left_rec_accuracy() {
    for bad in [
        "r <- /(?i:a*)/+",
        "r <- /a{00}/+",
        r"r <- /\b{start}/+",
        r"r <- /\p{Lu}*/+",
    ] {
        let err = peg::compile(bad).unwrap_err();
        assert_eq!(
            err.kind,
            CompileErrorKind::Semantic,
            "expected reject {bad:?}"
        );
    }
    let mut sc = PegScratch::new();
    for ok in ["r <- /(?<x>a)/+", "r <- /(?i:a)/+", "r <- /a{01}/+"] {
        let eng = PegEngine::new(peg::compile(ok).expect(ok)).unwrap();
        assert!(eng.matches(b"aa", &mut sc));
    }

    // Indirect left recursion through `%skip`.
    let err = peg::compile("%skip := ws; ws <- ' '? 'a'; r <- 'a' 'b'").unwrap_err();
    assert_eq!(err.kind, CompileErrorKind::Semantic);
    assert!(err.message.contains("left-recursive"));

    let err2 = peg::compile("%skip := ws; ws <- (' '?){2}; r <- 'a'").unwrap_err();
    assert_eq!(err2.kind, CompileErrorKind::Semantic);
}

#[test]
fn peg_phase2_diagnostics_consistency_and_packrat_mismatch_linear_time() {
    let mut sc = PegScratch::new();
    // Phase-1 memo hit must not diverge from Phase-2 cut tracking.
    let eng =
        PegEngine::new(peg::compile("s <- a '!' / a '?'; a <- 'x' 'y' / 'z'").unwrap()).unwrap();
    let Err(PegError::NoMatch(fail)) = eng.parse(b"xy.", false, &PegLimits::default(), &mut sc)
    else {
        panic!("expected NoMatch");
    };
    assert_eq!(fail.offset, 2);
    assert!(
        fail.expected.iter().any(|e| e == "'!'") && fail.expected.iter().any(|e| e == "'?'"),
        "expected both '!' and '?', got {:?}",
        fail.expected
    );

    // 30-paren Packrat mismatch must stay linear in BOTH `matches()` and `parse()` (Phase 2).
    let p_eng = PegEngine::new(
        peg::compile("s <- a '!' / a '?'; a <- '(' a ')' / 'x' a 'x' / 'x'").unwrap(),
    )
    .unwrap();
    let bad_in = format!("{}x{}.", "(".repeat(30), ")".repeat(30));
    let start = Instant::now();
    assert!(!p_eng.matches(bad_in.as_bytes(), &mut sc));
    let Err(PegError::NoMatch(pfail)) =
        p_eng.parse(bad_in.as_bytes(), false, &PegLimits::default(), &mut sc)
    else {
        panic!("expected NoMatch");
    };
    assert!(
        start.elapsed().as_millis() < 500,
        "Packrat mismatch + Phase-2 replay must finish in linear time"
    );
    assert_eq!(pfail.offset, bad_in.len() - 1);
    assert!(
        pfail.expected.iter().any(|e| e == "'!'") && pfail.expected.iter().any(|e| e == "'?'"),
        "expected both '!' and '?', got {:?}",
        pfail.expected
    );
}

#[test]
fn grok_capture_validation_in_lex_regex_escapes_and_phase2_limits() {
    // 1. Grok capture name validation blocks regex injection.
    let mut reg = GrokRegistry::new();
    for bad in ["%{INT:bad-name}", "%{INT:1abc}", "%{INT:a>.*(?P<x}"] {
        assert!(
            matches!(reg.expand(bad), Err(GrokError::InvalidCaptureName(..))),
            "expected InvalidCaptureName for {bad:?}"
        );
        assert!(peg::compile(&format!("r <- {bad}")).is_err());
    }
    // `set_max_output_bytes` cap.
    reg.set_max_output_bytes(8);
    assert!(matches!(
        reg.expand("%{IPV4}"),
        Err(GrokError::OutputLimitExceeded)
    ));

    // 2. Named captures forbidden inside lexical `:=` rules (Grok and `(?<name>...)`).
    assert_eq!(
        peg::compile("tok := %{INT:n}").unwrap_err().kind,
        CompileErrorKind::Semantic
    );
    assert_eq!(
        peg::compile("tok := (?<n> [0-9]+)").unwrap_err().kind,
        CompileErrorKind::Semantic
    );
    assert!(peg::compile("tok := %{INT}").is_ok());

    // 3. `read_slash_regex` backslash handling: `/[a\\/]/` preserves literal `\` and `/`.
    let mut sc = PegScratch::new();
    let re_eng = PegEngine::new(peg::compile(r"r <- /[a\\/]+/").unwrap()).unwrap();
    assert!(re_eng.matches(br"a\/", &mut sc));
    let re_eng2 = PegEngine::new(peg::compile(r"r <- /a\/b/ ' ' ~r/c\\/").unwrap()).unwrap();
    assert!(re_eng2.matches(br"a/b c\", &mut sc));

    // 4. `CloseContainer` enforces `max_captures`.
    let obj_eng = PegEngine::new(peg::compile("r <- { a: '1' }").unwrap()).unwrap();
    let tight = PegLimits {
        max_captures: 2,
        ..PegLimits::default()
    };
    assert!(matches!(
        obj_eng.parse(b"1", false, &tight, &mut sc),
        Err(PegError::LimitExceeded(_))
    ));

    // 5. `#` comment between rule name and `<-` in `at_seq_end`.
    let c_eng = PegEngine::new(peg::compile("a <- 'x'\nb # comment\n<- 'y'").unwrap()).unwrap();
    assert!(c_eng.matches(b"x", &mut sc));
    assert!(
        c_eng
            .parse_with_rule(b"y", "b", false, &PegLimits::default(), &mut sc)
            .is_ok()
    );
}

#[test]
fn regex_is_full_match_pikevm_only_and_unicode_word_boundary() {
    let mut rs = RegexScratch::new();

    // PikeVmOnly fallback: leftmost-first prefix `a` must not hide full match `ab`.
    let pv_opts = RegexOptions {
        dense_dfa_limit: 0,
        hybrid_cache_capacity: 0,
        ..RegexOptions::default()
    };
    let pv_re = CompiledRegex::compile("a|ab", &pv_opts).unwrap();
    assert_eq!(pv_re.backend_kind(), RegexBackendKind::PikeVmOnly);
    assert!(pv_re.is_full_match(b"a", &mut rs));
    assert!(pv_re.is_full_match(b"ab", &mut rs));
    assert!(!pv_re.is_full_match(b"abc", &mut rs));
    assert!(!pv_re.is_full_match(b"ac", &mut rs));

    // Unicode `\b` triggers DFA quit on non-ASCII bytes (`é`); full-match must still succeed.
    let uni_opts = RegexOptions {
        unicode: true,
        ..RegexOptions::default()
    };
    let uni_re = CompiledRegex::compile(r"\bfoo\b|\bfoo café\b", &uni_opts).unwrap();
    assert!(uni_re.is_full_match("foo".as_bytes(), &mut rs));
    assert!(uni_re.is_full_match("foo café".as_bytes(), &mut rs));
    assert!(!uni_re.is_full_match("foo café!".as_bytes(), &mut rs));
    assert!(!uni_re.is_full_match("foo caf".as_bytes(), &mut rs));
}

#[test]
fn peg_shufti_skip_to_byte_and_linear_plan_edge_cases() {
    let mut sc = PegScratch::new();

    // 1. SIMD Shufti SimdSpan across short (<16B), 16B, 32B, 64B+, and non-ASCII stop boundaries.
    let shufti_eng = PegEngine::new(peg::compile("r <- tok: [0-9a-zA-Z._/-]+ '!'").unwrap())
        .expect("compile shufti grammar");
    for len in [1usize, 7, 15, 16, 17, 31, 32, 33, 64, 95] {
        let mut s = "a0._/-Z9".repeat((len / 8) + 1);
        s.truncate(len);
        s.push('!');
        let m = shufti_eng
            .parse(s.as_bytes(), false, &PegLimits::default(), &mut sc)
            .expect("shufti match");
        assert_eq!(m.end_pos, len + 1);
        assert_eq!(sc.captures()[0].lo, 0);
        assert_eq!(sc.captures()[0].hi, len as u32);
    }
    // Non-ASCII byte stops ASCII Shufti span cleanly (never matches UTF-8 lead bytes).
    assert!(!shufti_eng.matches("abcdefé!".as_bytes(), &mut sc));

    // 2. SkipToByte1/2/3 (`[^ ]+`, `[^ \t]+`, `[^ \t\r]+`) and fused `(!delim .)*` loops
    //    over ASCII, valid multi-byte UTF-8, and invalid UTF-8 boundaries.
    let skip_eng = PegEngine::new(
        peg::compile(
            "r <- a: [^ ]+ ' ' b: [^ \t]+ '\t' c: [^ \t\r]+ '\r' d: (!';' .)* ';' e: (![|!] .)* '|'",
        )
        .unwrap(),
    )
    .expect("compile skip grammar");
    let ascii_in = b"/api/v2/orders/12345678901234567890 mid_token_with_length\tcol3_tail\rloop_payload_exceeding_16_bytes;after_semi_long_payload|";
    let m = skip_eng
        .parse(ascii_in, false, &PegLimits::default(), &mut sc)
        .expect("ascii skip match");
    assert_eq!(m.end_pos, ascii_in.len());
    assert_eq!(sc.captures().len(), 5);

    // Valid multi-byte UTF-8 inside negated spans and `(!delim .)*`.
    let utf8_in = "/café/日本語/🚀 mid_é\tcol_αβγ\r日本語_loop;αβγ|".as_bytes();
    assert!(skip_eng.matches(utf8_in, &mut sc));

    // Invalid UTF-8 inside negated span or `(!delim .)*` must NOT match.
    let bad_utf8_span = b"/bad\xFFpath mid\tcol\rloop;tail|";
    assert!(!skip_eng.matches(bad_utf8_span, &mut sc));
    let bad_utf8_loop = b"/ok mid\tcol\rloop\xFFbad;tail|";
    assert!(!skip_eng.matches(bad_utf8_loop, &mut sc));

    // 3. LinearPlan batch extraction parity: `:int`, `:float`, `:timestamp`, `skip_unmatched`,
    //    `include_loc`, and exact Phase-2 error diagnostics on malformed lines.
    let log_gram = r#"
        line <- ip: [0-9.]+ ' [' ts: [0-9TZ:-]+ :timestamp '] ' path: [^ ]+ ' ' st: [0-9]+ :int ' ' lat: [0-9.]+ :float
    "#;
    let log_eng = PegEngine::new(peg::compile(log_gram).unwrap()).unwrap();
    let src = b"10.0.0.1 [2026-12-24T12:00:01Z] /ok/path 200 12.5\n\
                malformed line\n\
                10.0.0.2 [2026-12-24T12:00:02Z] /err/path 503 99.25\n";
    let opts_skip = PegBatchOptions {
        skip_unmatched: true,
        include_loc: true,
        ..PegBatchOptions::default()
    };
    let batches = log_eng
        .parse_lines_to_batches(src, &opts_skip, &mut sc)
        .expect("skip_unmatched batch parse");
    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0].raw_len, 2);
    let ColumnData::FlatI64(ts_vals) = &batches[0].columns[1].data else {
        panic!("expected Timestamp64 FlatI64");
    };
    assert_eq!(ts_vals[1] - ts_vals[0], 1_000_000);
    let ColumnData::FlatI64(st_vals) = &batches[0].columns[3].data else {
        panic!("expected Int64 FlatI64");
    };
    assert_eq!(st_vals.as_slice(), &[200, 503]);

    // Strict mode must return exact Phase-2 failure diagnostics on the malformed line.
    let err = log_eng
        .parse_lines_to_batches(src, &PegBatchOptions::default(), &mut sc)
        .unwrap_err();
    assert!(
        matches!(err, PegError::NoMatch(ref fail) if !fail.expected.is_empty()),
        "expected Phase-2 NoMatch with expected terminals, got {err:?}"
    );
}
