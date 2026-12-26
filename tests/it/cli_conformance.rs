//! End-to-end real-binary CLI conformance, cold-start latency, SIGPIPE, jq 1.8.2 flag matrix,
//! multi-language query, validate/check, lossless edit, and streaming seam tests.

use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_stury")
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("stury-cli-test-{tag}-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn write(&self, name: &str, data: impl AsRef<[u8]>) -> PathBuf {
        let p = self.path(name);
        fs::write(&p, data.as_ref()).expect("write temp fixture");
        p
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run_cli(args: &[&str], stdin: Option<&[u8]>) -> Output {
    let mut cmd = Command::new(bin());
    cmd.args(args);
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    if stdin.is_some() {
        cmd.stdin(Stdio::piped());
    } else {
        cmd.stdin(Stdio::null());
    }
    let mut child = cmd.spawn().expect("spawn stury");
    if let Some(input) = stdin {
        let mut sin = child.stdin.take().expect("stdin pipe");
        if let Err(err) = sin.write_all(input)
            && err.kind() != std::io::ErrorKind::BrokenPipe
        {
            panic!("write stdin: {err}");
        }
    }
    child.wait_with_output().expect("wait stury")
}

fn stdout_str(out: &Output) -> String {
    String::from_utf8(out.stdout.clone()).expect("utf8 stdout")
}

fn stderr_str(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn code_of(out: &Output) -> i32 {
    out.status.code().unwrap_or(-1)
}

fn duckdb_bin() -> Option<PathBuf> {
    if Command::new("duckdb")
        .arg("--version")
        .output()
        .is_ok_and(|out| out.status.success())
    {
        return Some(PathBuf::from("duckdb"));
    }
    let brew = Path::new("/opt/homebrew/bin/duckdb");
    if brew.exists() {
        return Some(brew.to_path_buf());
    }
    assert!(
        std::env::var("STURY_REQUIRE_DUCKDB").as_deref() != Ok("1"),
        "STURY_REQUIRE_DUCKDB=1 set, but `duckdb` CLI was not found on PATH"
    );
    None
}

fn parquet_fixture() -> PathBuf {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    // Locate any shipped parquet fixture, or synthesize a tiny valid Parquet file if absent.
    for cand in [
        p.join("sample.parquet"),
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/parquet/sample.parquet"),
    ] {
        if cand.exists() {
            return cand;
        }
    }
    PathBuf::new()
}

#[test]
fn cold_start_latency_gate() {
    let measure = |args: &[&str], stdin: Option<&[u8]>| -> f64 {
        // Warmup once to avoid cold filesystem/dyld page-fault skew.
        let warm = run_cli(args, stdin);
        assert_eq!(code_of(&warm), 0, "warmup failed: {}", stderr_str(&warm));
        let mut times_ms = Vec::with_capacity(20);
        for _ in 0..20 {
            let t0 = Instant::now();
            let out = run_cli(args, stdin);
            let dt = t0.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(code_of(&out), 0);
            times_ms.push(dt);
        }
        times_ms.sort_by(f64::total_cmp);
        times_ms[times_ms.len() / 2]
    };

    let v_med = measure(&["--version"], None);
    let h_med = measure(&["--help"], None);
    let q_med = measure(&["--jq", "."], Some(b"1"));
    let sq_med = measure(&["input"], Some(b"1"));

    let v_out = run_cli(&["--version"], None);
    assert!(stdout_str(&v_out).starts_with("stury "));
    assert!(stdout_str(&v_out).contains("(isa="));

    let h_out = run_cli(&["--help"], None);
    assert!(stdout_str(&h_out).contains("USAGE:"));

    let q_out = run_cli(&["--jq", "."], Some(b"1"));
    assert_eq!(stdout_str(&q_out), "1\n");

    let sq_out = run_cli(&["input"], Some(b"1"));
    assert_eq!(stdout_str(&sq_out), "1\n");

    #[cfg(not(debug_assertions))]
    {
        assert!(
            v_med < 2.5,
            "stury --version cold start median {v_med:.3} ms >= 2.5 ms"
        );
        assert!(
            h_med < 2.5,
            "stury --help cold start median {h_med:.3} ms >= 2.5 ms"
        );
        assert!(
            q_med < 2.5,
            "stury --jq '.' <<< '1' cold start median {q_med:.3} ms >= 2.5 ms"
        );
        assert!(
            sq_med < 2.5,
            "stury 'input' <<< '1' cold start median {sq_med:.3} ms >= 2.5 ms"
        );
    }
    #[cfg(debug_assertions)]
    let _ = (v_med, h_med, q_med, sq_med);
}

#[test]
fn exit_codes_0_to_5_and_halt_error() {
    let dir = TempDir::new("exits");
    let good_json = dir.write("good.json", r#"{"a": 1}"#);
    let bad_json = dir.write("bad.json", r#"{"a": 01}"#);

    // Exit 0
    assert_eq!(code_of(&run_cli(&["--jq", ".a"], Some(b"{\"a\":1}"))), 0);
    assert_eq!(code_of(&run_cli(&["--jq", "."], Some(b""))), 0);
    assert_eq!(
        code_of(&run_cli(&["validate", good_json.to_str().unwrap()], None)),
        0
    );
    assert_eq!(code_of(&run_cli(&["--jq", "-ne", "true"], None)), 0);

    // Exit 1
    assert_eq!(code_of(&run_cli(&["--jq", "-ne", "false"], None)), 1);
    assert_eq!(code_of(&run_cli(&["--jq", "-ne", "null"], None)), 1);

    // Exit 2 (usage / flag errors)
    for bad_args in [
        &["--no-such-flag"][..],
        &["--jq", "--sql", "."][..],
        &["--jq", "--indent", "9", "."][..],
        &["--jq", "--to", "ndjson", "--tab", "."][..],
        &["--jq", "--to", "ndjson", "--indent", "2", "."][..],
        &["--jq", ".", "/nonexistent/stury_missing_file_xyz.json"][..],
        &["--jq", "-n", "--argjson", "x", "notjson", "$x"][..],
        &["--jq", "--threads", "0", "-n", "1"][..],
        &["--jq", "--argfile", "a", "b", "-n", "1"][..],
        &["--peg"][..],
        &[
            "edit",
            "--in-place",
            "--check",
            ".a = 1",
            good_json.to_str().unwrap(),
        ][..],
    ] {
        let out = run_cli(bad_args, Some(b"{}"));
        assert_eq!(
            code_of(&out),
            2,
            "expected exit 2 for {bad_args:?}, got {} (stderr: {})",
            code_of(&out),
            stderr_str(&out)
        );
    }

    // Duplicate --with -> exit 2
    let p = good_json.to_str().unwrap();
    let w1 = format!("t={p}");
    let out = run_cli(&["--sql", "--with", &w1, "--with", &w1, "SELECT 1"], None);
    assert_eq!(code_of(&out), 2);

    // Exit 3 (compile errors across languages + caret snippet on stderr)
    for (lang, bad_q) in [
        ("--sq", "input |> count()"),
        ("--jq", "1 + * 2"),
        ("--sql", "SELECT FROM WHERE"),
        ("--jsonpath", "$[bad???]"),
        ("--xpath", "//*[unclosed"),
        ("--css", "div > > span"),
        ("--peg", "broken ==="),
    ] {
        let out = run_cli(&[lang, bad_q], Some(b"{}"));
        assert_eq!(
            code_of(&out),
            3,
            "expected exit 3 for {lang} {bad_q:?}, got {} (stderr: {})",
            code_of(&out),
            stderr_str(&out)
        );
        assert!(
            stderr_str(&out).contains('^'),
            "expected caret snippet on stderr for {lang}: {}",
            stderr_str(&out)
        );
    }

    // Exit 4 (-e with zero outputs)
    assert_eq!(code_of(&run_cli(&["--jq", "-ne", "empty"], None)), 4);

    // Exit 5 (parse / runtime errors)
    assert_eq!(code_of(&run_cli(&["--jq", "."], Some(b"{bad"))), 5);
    assert_eq!(
        code_of(&run_cli(&["validate", bad_json.to_str().unwrap()], None)),
        5
    );
    assert_eq!(
        code_of(&run_cli(&["--jq", "-n", r#"error("boom")"#], None)),
        5
    );
    // --stream --stream-errors: 0 valid events -> exit 5; >=1 valid event -> exit 0
    assert_eq!(
        code_of(&run_cli(&["--jq", "--stream-errors"], Some(b"x"))),
        5
    );
    let partial_stream = run_cli(&["--jq", "--stream-errors"], Some(b"[1,x]"));
    assert_eq!(code_of(&partial_stream), 0);
    assert!(
        stdout_str(&partial_stream).contains("[[0],1]")
            || stdout_str(&partial_stream).contains("[\n")
    );

    // halt_error(N) -> exit N
    assert_eq!(code_of(&run_cli(&["--jq", "-n", "halt_error(7)"], None)), 7);
}

#[test]
fn sigpipe_and_pipe_streaming() {
    let mut child = Command::new(bin())
        .args(["--jq", "-n", "range(1000000)"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn stury");

    {
        let stdout = child.stdout.take().expect("stdout");
        let mut reader = BufReader::new(stdout);
        let mut first_line = String::new();
        reader.read_line(&mut first_line).expect("read first line");
        assert_eq!(first_line, "0\n");
        // Drop `reader` and stdout pipe immediately to trigger BrokenPipe/SIGPIPE.
    }

    let out = child.wait_with_output().expect("wait");
    let err = stderr_str(&out);
    assert!(
        !err.contains("Broken pipe") && !err.contains("panic"),
        "unexpected stderr spam on SIGPIPE: {err}"
    );
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        assert!(
            out.status.signal() == Some(13) || out.status.code() == Some(141),
            "expected SIGPIPE (13) or exit 141, got {:?}",
            out.status
        );
    }

    // Piped stdin, explicit `-`, multi-file concat, -R, -R -s, -s, -n, --seq
    let dir = TempDir::new("pipes");
    let f1 = dir.write("f1.json", "1\n2\n");
    let f2 = dir.write("f2.json", "3\n");
    let cat = run_cli(
        &[
            "--jq",
            "-c",
            ".",
            f1.to_str().unwrap(),
            f2.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&cat), 0);
    assert_eq!(stdout_str(&cat), "1\n2\n3\n");

    let dash = run_cli(&["--jq", "-c", ".", "-"], Some(b"42"));
    assert_eq!(code_of(&dash), 0);
    assert_eq!(stdout_str(&dash), "42\n");

    let raw_lines = run_cli(&["--jq", "-Rc", "."], Some(b"alpha\nbeta\n"));
    assert_eq!(code_of(&raw_lines), 0);
    assert_eq!(stdout_str(&raw_lines), "\"alpha\"\n\"beta\"\n");

    let raw_slurp = run_cli(&["--jq", "-Rsc", "."], Some(b"a\nb\n"));
    assert_eq!(code_of(&raw_slurp), 0);
    assert_eq!(stdout_str(&raw_slurp), "\"a\\nb\\n\"\n");

    let slurp = run_cli(&["--jq", "-sc", "."], Some(b"1\n2\n3\n"));
    assert_eq!(code_of(&slurp), 0);
    assert_eq!(stdout_str(&slurp), "[1,2,3]\n");

    // --seq in query mode skips corrupt record and warns on stderr; exit 0 (with 0x1E RS prefix)
    let seq_in = b"\x1e{\"a\":1}\n\x1e{bad\n\x1e{\"a\":2}\n";
    let seq_q = run_cli(&["--jq", "--seq", "-c", ".a"], Some(seq_in));
    assert_eq!(code_of(&seq_q), 0);
    assert_eq!(stdout_str(&seq_q), "\x1e1\n\x1e2\n");
    assert!(!stderr_str(&seq_q).is_empty());

    // --seq in validate mode fails exit 5 on corrupt record
    let seq_v = run_cli(&["validate", "--seq"], Some(seq_in));
    assert_eq!(code_of(&seq_v), 5);
}

#[test]
fn jq_182_full_flag_matrix() {
    let dir = TempDir::new("jq_flags");

    // -c, -r, -j, --raw-output0 (and NUL refusal -> exit 5)
    assert_eq!(
        stdout_str(&run_cli(
            &["--jq", "-c", "."],
            Some(b"{\"b\": 1, \"a\": 2}")
        )),
        "{\"b\":1,\"a\":2}\n"
    );
    assert_eq!(
        stdout_str(&run_cli(&["--jq", "-r", "."], Some(b"\"hello\""))),
        "hello\n"
    );
    assert_eq!(
        stdout_str(&run_cli(&["--jq", "-j", ".[]"], Some(b"[\"a\",\"b\"]"))),
        "ab"
    );
    let nul_ok = run_cli(&["--jq", "--raw-output0", ".[]"], Some(b"[\"a\",\"b\"]"));
    assert_eq!(code_of(&nul_ok), 0);
    assert_eq!(nul_ok.stdout, b"a\0b\0");
    let nul_bad = run_cli(&["--jq", "--raw-output0", "."], Some(br#""a\u0000b""#));
    assert_eq!(code_of(&nul_bad), 5);

    // -S, -a, --tab, --indent -1|0|2|4, last-wins with -c
    assert_eq!(
        stdout_str(&run_cli(&["--jq", "-cS", "."], Some(b"{\"z\":1,\"a\":2}"))),
        "{\"a\":2,\"z\":1}\n"
    );
    assert_eq!(
        stdout_str(&run_cli(&["--jq", "-ca", "."], Some("\"café\"".as_bytes()))),
        "\"caf\\u00e9\"\n"
    );
    assert_eq!(
        stdout_str(&run_cli(&["--jq", "--tab", "."], Some(b"[1]"))),
        "[\n\t1\n]\n"
    );
    assert_eq!(
        stdout_str(&run_cli(&["--jq", "--indent", "4", "."], Some(b"[1]"))),
        "[\n    1\n]\n"
    );
    assert_eq!(
        stdout_str(&run_cli(&["--jq", "--indent", "0", "."], Some(b"[1]"))),
        "[\n1\n]\n"
    );
    // Last-wins: --indent 4 -c -> compact; -c --indent 2 -> pretty
    assert_eq!(
        stdout_str(&run_cli(
            &["--jq", "--indent", "4", "-c", "."],
            Some(b"[1]")
        )),
        "[1]\n"
    );
    assert_eq!(
        stdout_str(&run_cli(
            &["--jq", "-c", "--indent", "2", "."],
            Some(b"[1]")
        )),
        "[\n  1\n]\n"
    );

    // -C / -M / $JQ_COLORS
    let colored = Command::new(bin())
        .args(["--jq", "-C", "-n", "1"])
        .env("JQ_COLORS", "1;30:0;39:0;39:1;35:0;32:1;39:1;39:1;34")
        .output()
        .expect("run -C");
    assert_eq!(code_of(&colored), 0);
    assert!(stdout_str(&colored).contains("\x1b[1;35m1\x1b[0m"));

    let mono = run_cli(&["--jq", "-C", "-M", "-n", "1"], None);
    assert_eq!(stdout_str(&mono), "1\n");

    // -f extension auto-select (.jq)
    let flt_file = dir.write("pick.jq", ".x + 1");
    let from_f = run_cli(&["-f", flt_file.to_str().unwrap()], Some(b"{\"x\":41}"));
    assert_eq!(code_of(&from_f), 0);
    assert_eq!(stdout_str(&from_f), "42\n");

    // -L module import
    let mod_dir = dir.path("mods");
    fs::create_dir_all(&mod_dir).unwrap();
    fs::write(mod_dir.join("math.jq"), "def double: . * 2;\n").unwrap();
    let mod_out = run_cli(
        &[
            "--jq",
            "-L",
            mod_dir.to_str().unwrap(),
            r#"import "math" as m; m::double"#,
        ],
        Some(b"21"),
    );
    assert_eq!(code_of(&mod_out), 0, "stderr: {}", stderr_str(&mod_out));
    assert_eq!(stdout_str(&mod_out), "42\n");

    // --arg, --argjson (with `-` values!), --rawfile, --slurpfile, --args, --jsonargs
    let raw_f = dir.write("raw.txt", "hello-raw");
    let slurp_f = dir.write("slurp.json", "10\n20\n");
    let bind_out = run_cli(
        &[
            "--jq",
            "-nc",
            "--arg",
            "s",
            "-dash-val",
            "--argjson",
            "n",
            "-42",
            "--rawfile",
            "rf",
            raw_f.to_str().unwrap(),
            "--slurpfile",
            "sf",
            slurp_f.to_str().unwrap(),
            "{s: $s, n: $n, rf: $rf, sf: $sf, named_n: $ARGS.named.n, pos: $ARGS.positional}",
            "--args",
            "first",
            "-second",
        ],
        None,
    );
    assert_eq!(code_of(&bind_out), 0, "stderr: {}", stderr_str(&bind_out));
    assert_eq!(
        stdout_str(&bind_out),
        "{\"s\":\"-dash-val\",\"n\":-42,\"rf\":\"hello-raw\",\"sf\":[10,20],\"named_n\":-42,\"pos\":[\"first\",\"-second\"]}\n"
    );

    let jargs_out = run_cli(
        &[
            "--jq",
            "-nc",
            "$ARGS.positional",
            "--jsonargs",
            "1",
            "-2",
            "\"ok\"",
        ],
        None,
    );
    assert_eq!(code_of(&jargs_out), 0, "stderr: {}", stderr_str(&jargs_out));
    assert_eq!(stdout_str(&jargs_out), "[1,-2,\"ok\"]\n");

    // --indent -1 (equivalent to --tab)
    assert_eq!(
        stdout_str(&run_cli(&["--jq", "--indent", "-1", "."], Some(b"[1]"))),
        "[\n\t1\n]\n"
    );

    // $ENV, $FILENAME, $DOCINDEX, $FILEINDEX, and `inputs`
    let env_out = Command::new(bin())
        .args(["--jq", "-nr", "$ENV.STURY_CLI_ENV_TEST"])
        .env("STURY_CLI_ENV_TEST", "hello_env")
        .output()
        .expect("run $ENV");
    assert_eq!(code_of(&env_out), 0);
    assert_eq!(stdout_str(&env_out), "hello_env\n");

    let mf1 = dir.write("m1.json", "10\n20\n");
    let mf2 = dir.write("m2.json", "30\n");
    let meta_out = run_cli(
        &[
            "--jq",
            "-c",
            "[., $DOCINDEX, $FILEINDEX]",
            mf1.to_str().unwrap(),
            mf2.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&meta_out), 0, "stderr: {}", stderr_str(&meta_out));
    assert_eq!(stdout_str(&meta_out), "[10,0,0]\n[20,1,0]\n[30,2,1]\n");

    let inputs_out = run_cli(&["--jq", "-nc", "[inputs]"], Some(b"1\n2\n3\n"));
    assert_eq!(
        code_of(&inputs_out),
        0,
        "stderr: {}",
        stderr_str(&inputs_out)
    );
    assert_eq!(stdout_str(&inputs_out), "[1,2,3]\n");
}

#[test]
fn all_query_languages_and_cross_format_streaming() {
    let dir = TempDir::new("langs");

    // Default positional `sq` runs without an explicit language flag
    let sq_out = run_cli(&["-c", "input"], Some(b"{\"ok\":true}"));
    assert_eq!(code_of(&sq_out), 0, "stderr: {}", stderr_str(&sq_out));
    assert_eq!(stdout_str(&sq_out), "{\"ok\":true}\n");

    // Multi-format SQL join (--with CSV x JSON) + --to csv / tsv / ndjson + --explain / --explain-analyze
    let users_csv = dir.write("users.csv", "id,name\n1,Alice\n2,Bob\n3,Carol\n");
    let scores_ndjson = dir.write(
        "scores.ndjson",
        "{\"id\":1,\"score\":95}\n{\"id\":2,\"score\":88}\n",
    );
    let with_scores = format!("scores={}", scores_ndjson.to_str().unwrap());

    let sql_csv = run_cli(
        &[
            "--sql",
            "--with",
            &with_scores,
            "--to",
            "csv",
            "SELECT u.name, s.score FROM input AS u JOIN scores AS s ON u.id = s.id ORDER BY u.id",
            users_csv.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&sql_csv), 0, "stderr: {}", stderr_str(&sql_csv));
    assert_eq!(stdout_str(&sql_csv), "name,score\nAlice,95\nBob,88\n");

    let sql_tsv = run_cli(
        &[
            "--sql",
            "--to",
            "tsv",
            "SELECT name FROM input WHERE id = 2",
            users_csv.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&sql_tsv), 0);
    assert_eq!(stdout_str(&sql_tsv), "name\nBob\n");

    // --explain & --explain-analyze on stderr
    let exp = run_cli(
        &[
            "--sql",
            "--explain",
            "SELECT id FROM input WHERE id > 1",
            users_csv.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&exp), 0);
    assert!(stdout_str(&exp).is_empty());
    assert!(stderr_str(&exp).contains("Optimized Physical Plan"));

    let exp_an = run_cli(
        &[
            "--sql",
            "--explain-analyze",
            "--to",
            "ndjson",
            "SELECT id FROM input WHERE id > 1 ORDER BY id",
            users_csv.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&exp_an), 0);
    assert_eq!(stdout_str(&exp_an), "{\"id\":2}\n{\"id\":3}\n");
    assert!(stderr_str(&exp_an).contains("Execution Profile"));

    // --null-missing-columns
    let nmc = run_cli(
        &[
            "--sql",
            "--null-missing-columns",
            "--to",
            "ndjson",
            "SELECT id, missing_col FROM input WHERE id = 1",
            users_csv.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&nmc), 0, "stderr: {}", stderr_str(&nmc));
    assert_eq!(stdout_str(&nmc), "{\"id\":1,\"missing_col\":null}\n");

    // --threads 1 vs --threads 4 byte-identical output determinism
    let mut big_csv = String::from("id,val\n");
    for i in 0..5000 {
        big_csv.push_str(&format!("{i},{}\n", i * 3));
    }
    let big_path = dir.write("big.csv", big_csv);
    let t1 = run_cli(
        &[
            "--sql",
            "--threads",
            "1",
            "--to",
            "csv",
            "SELECT id, val FROM input WHERE id < 50 ORDER BY id",
            big_path.to_str().unwrap(),
        ],
        None,
    );
    let t4 = run_cli(
        &[
            "--sql",
            "--threads",
            "4",
            "--to",
            "csv",
            "SELECT id, val FROM input WHERE id < 50 ORDER BY id",
            big_path.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&t1), 0);
    assert_eq!(code_of(&t4), 0);
    assert_eq!(t1.stdout, t4.stdout);

    // --jsonpath
    let jp = run_cli(
        &["--jsonpath", "-c", "$.items[?@.n > 5].name"],
        Some(br#"{"items":[{"name":"a","n":2},{"name":"b","n":8}]}"#),
    );
    assert_eq!(code_of(&jp), 0, "stderr: {}", stderr_str(&jp));
    assert_eq!(stdout_str(&jp), "\"b\"\n");

    // --xpath + --xpath-ns
    let xml = br#"<feed xmlns:a="http://example.com/atom"><a:entry><a:title>Hello</a:title></a:entry></feed>"#;
    let xp = run_cli(
        &[
            "--xpath",
            "--xpath-ns",
            "a=http://example.com/atom",
            "-r",
            "string(//a:entry/a:title)",
        ],
        Some(xml),
    );
    assert_eq!(code_of(&xp), 0, "stderr: {}", stderr_str(&xp));
    assert_eq!(stdout_str(&xp), "Hello\n");

    // --css (pup text{}, attr{}, json{})
    let html_xml = br#"<div><a class="story" href="https://stury.dev">Read</a></div>"#;
    let css_txt = run_cli(&["--css", "a.story text{}"], Some(html_xml));
    assert_eq!(code_of(&css_txt), 0, "stderr: {}", stderr_str(&css_txt));
    assert_eq!(stdout_str(&css_txt), "Read\n");

    let css_attr = run_cli(&["--css", "a.story attr{href}"], Some(html_xml));
    assert_eq!(code_of(&css_attr), 0, "stderr: {}", stderr_str(&css_attr));
    assert_eq!(stdout_str(&css_attr), "https://stury.dev\n");

    let css_json = run_cli(&["--css", "-c", "a.story json{}"], Some(html_xml));
    assert_eq!(code_of(&css_json), 0, "stderr: {}", stderr_str(&css_json));
    assert!(stdout_str(&css_json).contains("\"tag\":\"a\""));
    assert!(stdout_str(&css_json).contains("\"text\":\"Read\""));

    // --peg
    let peg_out = run_cli(
        &["--peg", "-c", "main <- [a-z]+ '=' [0-9]+"],
        Some(b"port=8080"),
    );
    assert_eq!(code_of(&peg_out), 0, "stderr: {}", stderr_str(&peg_out));
    assert_eq!(stdout_str(&peg_out), "\"port=8080\"\n");

    // CSV --delimiter, --no-header, --ragged
    let semi_csv = dir.write("semi.csv", "1;alpha\n2;beta\n");
    let semi_out = run_cli(
        &[
            "--sql",
            "--delimiter",
            ";",
            "--no-header",
            "--to",
            "ndjson",
            "SELECT column0, column1 FROM input ORDER BY column0",
            semi_csv.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&semi_out), 0, "stderr: {}", stderr_str(&semi_out));
    assert_eq!(
        stdout_str(&semi_out),
        "{\"column0\":1,\"column1\":\"alpha\"}\n{\"column0\":2,\"column1\":\"beta\"}\n"
    );

    let ragged_csv = dir.write("ragged.csv", "a,b\n1,2\n3\n");
    assert_eq!(
        code_of(&run_cli(
            &["validate", "--ragged", ragged_csv.to_str().unwrap()],
            None
        )),
        0
    );

    // Optional Parquet check if fixture exists or duckdb can synthesize one
    let pq = parquet_fixture();
    if !pq.as_os_str().is_empty() {
        let pq_out = run_cli(&["validate", pq.to_str().unwrap()], None);
        assert_eq!(code_of(&pq_out), 0);
    } else if let Some(duckdb) = duckdb_bin() {
        let pq_path = dir.path("gen.parquet");
        let gen_ok = Command::new(&duckdb)
            .args([
                "-c",
                &format!(
                    "COPY (SELECT 1 AS id, 'alice' AS name UNION ALL SELECT 2, 'bob') TO '{}' (FORMAT PARQUET)",
                    pq_path.display()
                ),
            ])
            .status()
            .is_ok_and(|s| s.success());
        if gen_ok {
            let pq_val = run_cli(&["validate", pq_path.to_str().unwrap()], None);
            assert_eq!(code_of(&pq_val), 0, "stderr: {}", stderr_str(&pq_val));
            let pq_sql = run_cli(
                &[
                    "--sql",
                    "--to",
                    "csv",
                    "SELECT name FROM input WHERE id = 2",
                    pq_path.to_str().unwrap(),
                ],
                None,
            );
            assert_eq!(code_of(&pq_sql), 0, "stderr: {}", stderr_str(&pq_sql));
            assert_eq!(stdout_str(&pq_sql), "name\nbob\n");
        }
    }
}

#[test]
fn validate_check_and_lossless_edit() {
    let dir = TempDir::new("edit_val");

    // Validate across JSON, NDJSON (empty ok), JSON (empty fails), CSV, YAML, XML
    assert_eq!(code_of(&run_cli(&["validate"], Some(b"{\"a\":1}"))), 0);
    assert_eq!(code_of(&run_cli(&["check"], Some(b""))), 5);
    assert_eq!(
        code_of(&run_cli(&["validate", "--from", "ndjson"], Some(b""))),
        0
    );
    assert_eq!(
        code_of(&run_cli(
            &["validate", "--from", "ndjson"],
            Some(b"{\"a\":1}\n{\"b\":2}\n")
        )),
        0
    );
    assert_eq!(
        code_of(&run_cli(
            &["validate", "--from", "ndjson"],
            Some(b"{\"a\":1}\n{bad}\n")
        )),
        5
    );
    let csv_ok = dir.write("ok.csv", "a,b\n1,2\n3,4\n");
    let csv_bad = dir.write("bad.csv", "a,b\n1,\"unclosed\n");
    assert_eq!(
        code_of(&run_cli(&["check", csv_ok.to_str().unwrap()], None)),
        0
    );
    assert_eq!(
        code_of(&run_cli(&["check", csv_bad.to_str().unwrap()], None)),
        5
    );
    let yaml_ok = dir.write("ok.yaml", "name: stury\nport: 8080\n");
    let xml_ok = dir.write("ok.xml", "<root><item id=\"1\">ok</item></root>");
    let xml_bad = dir.write("bad.xml", "<root><unclosed></root>");
    assert_eq!(
        code_of(&run_cli(&["validate", yaml_ok.to_str().unwrap()], None)),
        0
    );
    assert_eq!(
        code_of(&run_cli(&["validate", xml_ok.to_str().unwrap()], None)),
        0
    );
    assert_eq!(
        code_of(&run_cli(&["validate", xml_bad.to_str().unwrap()], None)),
        5
    );

    // Lossless JSONC edit with --check and --in-place preserving comments & untouched bytes
    let jsonc_src = "{\n  // keep this comment\n  \"port\": 8080,\n  \"host\": \"localhost\",\n}\n";
    let jsonc_file = dir.write("cfg.jsonc", jsonc_src);

    // --check when dirty -> exit 1, file untouched
    let chk_dirty = run_cli(
        &[
            "edit",
            "--check",
            ".port = 9090",
            jsonc_file.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&chk_dirty), 1, "stderr: {}", stderr_str(&chk_dirty));
    assert_eq!(fs::read_to_string(&jsonc_file).unwrap(), jsonc_src);

    // --check when clean -> exit 0
    let chk_clean = run_cli(
        &[
            "edit",
            "--check",
            ".port = 8080",
            jsonc_file.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&chk_clean), 0);

    // --in-place atomic write preserves comment & trailing comma
    let ip = run_cli(
        &["edit", "-i", ".port = 9090", jsonc_file.to_str().unwrap()],
        None,
    );
    assert_eq!(code_of(&ip), 0, "stderr: {}", stderr_str(&ip));
    let updated = fs::read_to_string(&jsonc_file).unwrap();
    assert!(updated.contains("// keep this comment"));
    assert!(updated.contains("\"port\": 9090,"));
    assert!(updated.contains("\"host\": \"localhost\","));

    // --in-place refuses `-` (exit 2)
    assert_eq!(
        code_of(&run_cli(&["edit", "-i", ".port = 1", "-"], Some(b"{}"))),
        2
    );

    // --in-place refuses symlinks (exit 5)
    #[cfg(unix)]
    {
        let link_path = dir.path("link.jsonc");
        std::os::unix::fs::symlink(&jsonc_file, &link_path).unwrap();
        let sym_out = run_cli(
            &["edit", "-i", ".port = 1234", link_path.to_str().unwrap()],
            None,
        );
        assert_eq!(code_of(&sym_out), 5);
    }

    // YAML lossless edit preserving comments
    let yaml_src = "# service config\nname: api\nreplicas: 2 # old\n";
    let yaml_file = dir.write("svc.yaml", yaml_src);
    let y_edit = run_cli(
        &["edit", "-i", ".replicas = 5", yaml_file.to_str().unwrap()],
        None,
    );
    assert_eq!(code_of(&y_edit), 0, "stderr: {}", stderr_str(&y_edit));
    let y_updated = fs::read_to_string(&yaml_file).unwrap();
    assert!(y_updated.contains("# service config"));
    assert!(y_updated.contains("replicas: 5"));

    // RFC 6902 JSON Patch edit on JSONC
    let patch_out = run_cli(
        &[
            "edit",
            r#"[{"op":"replace","path":"/port","value":7070}]"#,
            jsonc_file.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&patch_out), 0, "stderr: {}", stderr_str(&patch_out));
    assert!(stdout_str(&patch_out).contains("// keep this comment"));
    assert!(stdout_str(&patch_out).contains("\"port\": 7070,"));
}

#[test]
fn library_streaming_writers_and_execute_into_sink() {
    use std::sync::Arc;
    use stury::engine::WriterBatchSink;
    use stury::formats::{make_batch_writer, make_tree_writer};
    use stury::host::{
        ByteRead, ByteWrite, InlineExecutor, IoError, NeverCancel, NoopClock, ReadAtByteRead,
        SliceReadAt,
    };
    use stury::model::columnar::ScalarValue;
    use stury::model::format::{CapFlags, FormatId};
    use stury::model::write::{WriteError, WriteOptions};
    use stury::ops::query::{CsvTableSource, QueryEngine};

    // ByteRead / ReadAtByteRead / ByteWrite round-trip
    let ra = SliceReadAt::new(b"abcdef");
    let mut cursor = ReadAtByteRead::new(ra);
    let mut buf = [0u8; 4];
    assert_eq!(cursor.read(&mut buf).unwrap(), 4);
    assert_eq!(&buf, b"abcd");
    assert_eq!(cursor.read(&mut buf).unwrap(), 2);
    assert_eq!(&buf[..2], b"ef");
    assert_eq!(cursor.read(&mut buf).unwrap(), 0);

    // FormatCaps & make_tree_writer
    assert!(FormatId::Json.caps().flags.contains(CapFlags::WRITE_TREE));
    assert!(FormatId::Json.is_strict_subset_of(FormatId::Json5));
    let mut w = make_tree_writer(
        FormatId::Json,
        WriteOptions {
            compact: true,
            sort_keys: true,
            ..WriteOptions::default()
        },
    )
    .unwrap();
    let mut out_bytes = Vec::new();
    let tape = stury::formats::json::build(br#"{"b":1,"a":2}"#).unwrap();
    let rep = w.write_tree(&tape, None, &mut out_bytes).unwrap();
    assert_eq!(out_bytes, b"{\"a\":2,\"b\":1}\n");
    assert_eq!(rep.bytes_written as usize, out_bytes.len());

    // execute_into_sink + WriterBatchSink (zero Vec<OwnedBatch> materialization)
    let csv = CsvTableSource::from_bytes(b"k,v\na,10\nb,20\n".to_vec()).unwrap();
    let engine = QueryEngine::new().with_primary(Arc::new(csv));
    let plan = engine
        .compile_sql("SELECT k, v * 2 AS doubled FROM input ORDER BY k")
        .unwrap();
    let bw = make_batch_writer(FormatId::Ndjson, WriteOptions::default()).unwrap();
    let mut sink = WriterBatchSink::new(
        bw,
        Vec::<u8>::new(),
        plan.output_names.clone(),
        plan.output_schema.clone(),
    );
    let _stream_res = engine
        .execute_into_sink(&plan, &InlineExecutor, &NeverCancel, &NoopClock, &mut sink)
        .unwrap();
    assert_eq!(sink.rows_written(), 2);
    let (_, emitted_bytes) = sink.into_inner();
    assert_eq!(
        String::from_utf8(emitted_bytes).unwrap(),
        "{\"k\":\"a\",\"doubled\":20}\n{\"k\":\"b\",\"doubled\":40}\n"
    );

    // eval_jq_stream early exit on BrokenPipe
    let compiled = engine.compile_jq("range(100000)").unwrap();
    let mut store = stury::engine::vm::VmStore::new(b"");
    let mut session = stury::engine::vm::JqSession::new(&compiled.program);
    let mut hooks = stury::engine::vm::JqRuntimeHooks::default();
    let mut seen = 0u64;
    let outcome = engine.eval_jq_stream(
        &mut session,
        stury::engine::vm::ValueHandle::NULL,
        &mut store,
        stury::engine::vm::JqRunConfig::default(),
        &mut hooks,
        8,
        |_h, _st| {
            seen += 1;
            if seen >= 3 {
                Err(WriteError::Io(IoError::BrokenPipe))
            } else {
                Ok(())
            }
        },
    );
    assert!(outcome.broken_pipe);
    assert_eq!(seen, 3);

    // WriteScalar via ByteWrite Vec<u8>
    let mut out2 = Vec::new();
    let mut jw2 = make_tree_writer(
        FormatId::Json,
        WriteOptions {
            compact: true,
            ..WriteOptions::default()
        },
    )
    .unwrap();
    jw2.write_scalar(&ScalarValue::Int64(99), &mut out2)
        .unwrap();
    assert_eq!(out2, b"99\n");
    ByteWrite::flush(&mut out2).unwrap();
}

#[test]
fn cli_jq_hybrid_xml_scalar_and_explain_edge_cases() {
    let dir = TempDir::new("cli_jq_hybrid_edge_cases");

    // Nested JSON object/array in NDJSON must not stack-overflow.
    let nested_f = dir.write("nested.ndjson", "{\"a\":1,\"n\":{\"k\":1},\"arr\":[1,2]}\n");
    let nested_out = run_cli(
        &["--jq", "-c", "select(.a == 1)", nested_f.to_str().unwrap()],
        None,
    );
    assert_eq!(
        code_of(&nested_out),
        0,
        "stderr={}",
        stderr_str(&nested_out)
    );
    assert_eq!(
        stdout_str(&nested_out),
        "{\"a\":1,\"n\":{\"k\":1},\"arr\":[1,2]}\n"
    );

    // NDJSON late fields, late type changes, and non-object rows fall back losslessly.
    let mut late_field = String::new();
    for _ in 0..200 {
        late_field.push_str("{\"a\":1}\n");
    }
    late_field.push_str("{\"a\":2,\"b\":42}\n");
    let lf_path = dir.write("late_field.ndjson", &late_field);
    let lf_b = run_cli(&["--jq", "-c", ".b", lf_path.to_str().unwrap()], None);
    assert_eq!(code_of(&lf_b), 0);
    let lf_b_text = stdout_str(&lf_b);
    let lf_b_lines: Vec<&str> = lf_b_text.lines().collect();
    assert_eq!(lf_b_lines.len(), 201);
    assert_eq!(lf_b_lines[0], "null");
    assert_eq!(lf_b_lines[200], "42");
    let lf_sel = run_cli(
        &["--jq", "-c", "select(.a == 2)", lf_path.to_str().unwrap()],
        None,
    );
    assert_eq!(code_of(&lf_sel), 0);
    assert_eq!(stdout_str(&lf_sel), "{\"a\":2,\"b\":42}\n");

    let mut late_type = String::new();
    for _ in 0..200 {
        late_type.push_str("{\"a\":1}\n");
    }
    late_type.push_str("{\"a\":\"str\"}\n");
    let lt_path = dir.write("late_type.ndjson", &late_type);
    let lt_sel = run_cli(
        &[
            "--jq",
            "-c",
            "select(.a == \"str\")",
            lt_path.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&lt_sel), 0);
    assert_eq!(stdout_str(&lt_sel), "{\"a\":\"str\"}\n");
    let lt_proj = run_cli(
        &[
            "--jq",
            "-c",
            "select(.a == \"str\") | {a}",
            lt_path.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&lt_proj), 0);
    assert_eq!(stdout_str(&lt_proj), "{\"a\":\"str\"}\n");

    let mut non_obj = String::new();
    for _ in 0..200 {
        non_obj.push_str("{\"a\":1}\n");
    }
    non_obj.push_str("[1,2,3]\n");
    let no_path = dir.write("non_obj.ndjson", &non_obj);
    let no_sel = run_cli(
        &["--jq", "-c", "select(.a == 1)", no_path.to_str().unwrap()],
        None,
    );
    assert_eq!(code_of(&no_sel), 5);
    let no_proj = run_cli(&["--jq", "-c", ".a", no_path.to_str().unwrap()], None);
    assert_eq!(code_of(&no_proj), 5);

    // Absent keys not fabricated, key order preserved, >i64::MAX integers exact.
    let abs_f = dir.write("abs.ndjson", "{\"a\":1,\"b\":2}\n{\"a\":3}\n");
    let abs_out = run_cli(
        &["--jq", "-c", "select(.a == 3)", abs_f.to_str().unwrap()],
        None,
    );
    assert_eq!(code_of(&abs_out), 0);
    assert_eq!(stdout_str(&abs_out), "{\"a\":3}\n");

    let ord_f = dir.write("ord.ndjson", "{\"a\":1,\"b\":2}\n{\"b\":4,\"a\":3}\n");
    let ord_out = run_cli(
        &["--jq", "-c", "select(.a == 3)", ord_f.to_str().unwrap()],
        None,
    );
    assert_eq!(code_of(&ord_out), 0);
    assert_eq!(stdout_str(&ord_out), "{\"b\":4,\"a\":3}\n");

    let u64_f = dir.write(
        "u64.ndjson",
        "{\"a\":18446744073709551615}\n{\"a\":18446744073709551614}\n",
    );
    let u64_out = run_cli(&["--jq", "-c", ".a", u64_f.to_str().unwrap()], None);
    assert_eq!(code_of(&u64_out), 0);
    assert_eq!(
        stdout_str(&u64_out),
        "18446744073709551615\n18446744073709551614\n"
    );

    // `--jq --from xml` and `--sql --from xml` return structured XML document.
    let xml_jq = run_cli(
        &["--jq", "--from", "xml", "-c", "."],
        Some(br#"<root a="1"><b>hi</b></root>"#),
    );
    assert_eq!(code_of(&xml_jq), 0, "stderr={}", stderr_str(&xml_jq));
    assert_eq!(stdout_str(&xml_jq), "{\"@a\":\"1\",\"b\":\"hi\"}\n");

    let xml_sql = run_cli(
        &["--sql", "--from", "xml", "-c", "SELECT b FROM _"],
        Some(br#"<root a="1"><b>hi</b></root>"#),
    );
    assert_eq!(code_of(&xml_sql), 0, "stderr={}", stderr_str(&xml_sql));
    assert_eq!(stdout_str(&xml_sql), "{\"b\":\"hi\"}\n");

    // `--jq -c --max-memory 262144` streams large NDJSON in O(1) RAM without OOM.
    let mut mem_ndjson = String::with_capacity(30_000 * 20);
    for _ in 0..30_000 {
        mem_ndjson.push_str("{\"a\":1234567890}\n");
    }
    let mem_f = dir.write("mem.ndjson", &mem_ndjson);
    let mem_out = run_cli(
        &[
            "--jq",
            "-c",
            "--max-memory",
            "262144",
            ".a",
            mem_f.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&mem_out), 0, "stderr={}", stderr_str(&mem_out));
    assert_eq!(stdout_str(&mem_out).lines().count(), 30_000);

    // `input` loops over remaining unconsumed inputs matching `jq 1.8.2`.
    let inp_even = run_cli(&["--jq", "-c", "[., input]"], Some(b"1\n2\n3\n4\n"));
    assert_eq!(code_of(&inp_even), 0, "stderr={}", stderr_str(&inp_even));
    assert_eq!(stdout_str(&inp_even), "[1,2]\n[3,4]\n");

    let inp_odd = run_cli(&["--jq", "-c", "[., input]"], Some(b"1\n2\n3\n"));
    assert_eq!(code_of(&inp_odd), 5);
    assert_eq!(stdout_str(&inp_odd), "[1,2]\n");

    let inp_cond = run_cli(
        &["--jq", "-c", "if . == 1 then [., input] else [.] end"],
        Some(b"1\n2\n3\n"),
    );
    assert_eq!(code_of(&inp_cond), 0);
    assert_eq!(stdout_str(&inp_cond), "[1,2]\n[3]\n");

    // `--stream` honors `-f`, `--arg`, `-L`, `-s`, and `halt_error(N)`.
    let st_arg = run_cli(
        &[
            "--jq",
            "--stream",
            "-c",
            "--arg",
            "k",
            "a",
            "select(.[0][0] == $k)",
        ],
        Some(b"{\"a\":1,\"b\":2}\n"),
    );
    assert_eq!(code_of(&st_arg), 0, "stderr={}", stderr_str(&st_arg));
    assert_eq!(stdout_str(&st_arg), "[[\"a\"],1]\n");

    let st_halt = run_cli(
        &["--jq", "--stream", "-c", "halt_error(7)"],
        Some(b"{\"a\":1,\"b\":2}\n"),
    );
    assert_eq!(code_of(&st_halt), 7);

    let st_slurp = run_cli(
        &["--jq", "--stream", "-cs", "."],
        Some(b"{\"a\":1,\"b\":2}\n"),
    );
    assert_eq!(code_of(&st_slurp), 0, "stderr={}", stderr_str(&st_slurp));
    assert_eq!(
        stdout_str(&st_slurp),
        "[[[\"a\"],1],[[\"b\"],2],[[\"b\"]]]\n"
    );

    let flt_f = dir.write("st_flt.jq", "select(length == 2 and .[0][0] == \"b\")");
    let st_file = run_cli(
        &["--jq", "--stream", "-c", "-f", flt_f.to_str().unwrap()],
        Some(b"{\"a\":1,\"b\":2}\n"),
    );
    assert_eq!(code_of(&st_file), 0, "stderr={}", stderr_str(&st_file));
    assert_eq!(stdout_str(&st_file), "[[\"b\"],2]\n");

    // Invalid UTF-8 in `-R` / `validate --from ndjson`, `\r` preservation, bounded `read_text_file`.
    let raw_bad_utf8 = run_cli(&["--jq", "-R", "-c", "."], Some(b"ok\n\xff\xfe\n"));
    assert_eq!(
        code_of(&raw_bad_utf8),
        0,
        "stderr={}",
        stderr_str(&raw_bad_utf8)
    );
    assert_eq!(stdout_str(&raw_bad_utf8), "\"ok\"\n\"\u{fffd}\u{fffd}\"\n");

    let raw_crlf = run_cli(&["--jq", "-R", "-c", "."], Some(b"abc\r\n"));
    assert_eq!(code_of(&raw_crlf), 0);
    assert_eq!(stdout_str(&raw_crlf), "\"abc\"\n");

    let val_bad_utf8 = run_cli(
        &["validate", "--from", "ndjson"],
        Some(b"{\"a\":\"\xff\"}\n"),
    );
    assert_eq!(code_of(&val_bad_utf8), 5);

    let big_raw = dir.write("big_raw.txt", "x".repeat(128));
    let bounded_rf = run_cli(
        &[
            "--jq",
            "--max-memory",
            "32",
            "--rawfile",
            "big",
            big_raw.to_str().unwrap(),
            "-n",
            "$big",
        ],
        None,
    );
    assert_eq!(code_of(&bounded_rf), 5);

    // `stury edit` handles `|` in strings, `=` in keys, and RFC 6902 numeric object keys.
    let edit_pipe = run_cli(
        &["edit", ".a = \"foo|bar\" | .b = 2"],
        Some(b"{\"a\":\"old\",\"b\":1}"),
    );
    assert_eq!(code_of(&edit_pipe), 0, "stderr={}", stderr_str(&edit_pipe));
    assert_eq!(stdout_str(&edit_pipe), "{\"a\":\"foo|bar\",\"b\":2}");

    let edit_eq = run_cli(&["edit", ".[\"a=b\"] = 1"], Some(b"{\"a=b\":0}"));
    assert_eq!(code_of(&edit_eq), 0, "stderr={}", stderr_str(&edit_eq));
    assert_eq!(stdout_str(&edit_eq), "{\"a=b\":1}");

    // `rename()` JSON-unescapes quoted new keys (e.g. `\"`, `\n`) without double-escaping.
    let edit_rename_quote = run_cli(&["edit", "rename(.a; \"foo\\\"bar\")"], Some(b"{\"a\":1}"));
    assert_eq!(
        code_of(&edit_rename_quote),
        0,
        "stderr={}",
        stderr_str(&edit_rename_quote)
    );
    assert_eq!(stdout_str(&edit_rename_quote), "{\"foo\\\"bar\":1}");

    let edit_rename_nl = run_cli(
        &["edit", "rename(.a; \"line1\\nline2\")"],
        Some(b"{\"a\":1}"),
    );
    assert_eq!(
        code_of(&edit_rename_nl),
        0,
        "stderr={}",
        stderr_str(&edit_rename_nl)
    );
    assert_eq!(stdout_str(&edit_rename_nl), "{\"line1\\nline2\":1}");

    let edit_rename_bad = run_cli(&["edit", "rename(.a; \"bad\\q\")"], Some(b"{\"a\":1}"));
    assert_ne!(code_of(&edit_rename_bad), 0);

    let edit_num_obj = run_cli(
        &[
            "edit",
            "[{\"op\":\"replace\",\"path\":\"/0\",\"value\":\"one\"}]",
        ],
        Some(b"{\"0\":\"zero\"}"),
    );
    assert_eq!(
        code_of(&edit_num_obj),
        0,
        "stderr={}",
        stderr_str(&edit_num_obj)
    );
    assert_eq!(stdout_str(&edit_num_obj), "{\"0\":\"one\"}");

    let edit_num_arr = run_cli(
        &[
            "edit",
            "[{\"op\":\"replace\",\"path\":\"/0\",\"value\":\"one\"}]",
        ],
        Some(b"[\"zero\"]"),
    );
    assert_eq!(
        code_of(&edit_num_arr),
        0,
        "stderr={}",
        stderr_str(&edit_num_arr)
    );
    assert_eq!(stdout_str(&edit_num_arr), "[\"one\"]");

    // `--from html`, `--seq` 0x1E framing + pre-RS drop, SQL `--slurpfile` multi-doc.
    {
        let html_css = run_cli(
            &["--css", "--from", "html", "p text{}"],
            Some(b"<div><p>hi</p></div>"),
        );
        assert_eq!(code_of(&html_css), 0, "stderr={}", stderr_str(&html_css));
        assert_eq!(stdout_str(&html_css), "hi\n");
    }

    // RFC 7464 allows leading whitespace before 0x1E, but rejects unframed garbage and truncated numbers.
    let seq_ws = run_cli(&["--jq", "--seq", "-c", "."], Some(b"  \n\x1e{\"a\":1}\n"));
    assert_eq!(code_of(&seq_ws), 0, "stderr={}", stderr_str(&seq_ws));
    assert_eq!(seq_ws.stdout, b"\x1e{\"a\":1}\n");

    let seq_junk = run_cli(
        &["--jq", "--seq", "-c", "."],
        Some(b"junk-before-rs\x1e{\"a\":1}\n"),
    );
    assert_eq!(code_of(&seq_junk), 5, "stderr={}", stderr_str(&seq_junk));

    // RFC 7464: `validate --seq` rejects truncated numbers (exit 5), while query `--seq`
    // recovers and skips the truncated record (RFC 7464 §2.3 / jq `--seq` parity).
    let seq_trunc_v = run_cli(&["validate", "--seq"], Some(b"\x1e123\x1e456\n"));
    assert_eq!(
        code_of(&seq_trunc_v),
        5,
        "stderr={}",
        stderr_str(&seq_trunc_v)
    );
    let seq_trunc = run_cli(&["--jq", "--seq", "-c", "."], Some(b"\x1e123\x1e456\n"));
    assert_eq!(code_of(&seq_trunc), 0, "stderr={}", stderr_str(&seq_trunc));
    assert_eq!(seq_trunc.stdout, b"\x1e456\n");
    assert!(
        stderr_str(&seq_trunc).contains("skipping corrupt RFC 7464 record"),
        "stderr={}",
        stderr_str(&seq_trunc)
    );

    let slurp_nd = dir.write("multi.ndjson", "1\n2\n3\n");
    let sql_slurp = run_cli(
        &[
            "--sql",
            "--slurpfile",
            "x",
            slurp_nd.to_str().unwrap(),
            "-c",
            "SELECT $x AS vals",
        ],
        None,
    );
    assert_eq!(code_of(&sql_slurp), 0, "stderr={}", stderr_str(&sql_slurp));
    assert_eq!(stdout_str(&sql_slurp), "{\"vals\":[1,2,3]}\n");

    // Bonus: `--explain` & `--explain-analyze` for `jq`, `nav`, and `peg`.
    let clean_nd = dir.write("clean.ndjson", "{\"a\":1,\"b\":2}\n{\"a\":3,\"b\":4}\n");
    let jq_ex = run_cli(
        &[
            "--jq",
            "--explain",
            "-c",
            "select(.a > 0) | {b}",
            clean_nd.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&jq_ex), 0);
    let jq_ex_err = stderr_str(&jq_ex);
    assert!(jq_ex_err.contains("== jq Route =="), "{jq_ex_err}");
    assert!(
        jq_ex_err.contains("== jq Columnar Prefix =="),
        "{jq_ex_err}"
    );
    assert!(jq_ex_err.contains("Scan["), "{jq_ex_err}");

    let jq_ea = run_cli(
        &[
            "--jq",
            "--explain-analyze",
            "-c",
            "select(.a > 0) | {b}",
            clean_nd.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&jq_ea), 0);
    let jq_ea_err = stderr_str(&jq_ea);
    assert!(jq_ea_err.contains("== jq Analyze =="), "{jq_ea_err}");
    assert!(
        jq_ea_err.contains("route=hybrid-columnar-prefix"),
        "{jq_ea_err}"
    );
    assert!(jq_ea_err.contains("wall_ms="), "{jq_ea_err}");

    let nav_ea = run_cli(
        &["--jsonpath", "--explain-analyze", "-c", "$.items[*]"],
        Some(b"{\"items\":[10,20]}"),
    );
    assert_eq!(code_of(&nav_ea), 0);
    let nav_err = stderr_str(&nav_ea);
    assert!(nav_err.contains("== jsonpath NavPlan =="), "{nav_err}");
    assert!(nav_err.contains("== jsonpath Analyze =="), "{nav_err}");
    assert!(nav_err.contains("docs=1 matched=2"), "{nav_err}");

    let peg_ea = run_cli(
        &[
            "--peg",
            "--explain-analyze",
            "-c",
            "main <- { k: [a-z]+ '=' v: [0-9]+:int }",
        ],
        Some(b"age=42"),
    );
    assert_eq!(code_of(&peg_ea), 0, "stderr={}", stderr_str(&peg_ea));
    let peg_err = stderr_str(&peg_ea);
    assert!(peg_err.contains("== peg Program =="), "{peg_err}");
    assert!(peg_err.contains("captures=["), "{peg_err}");
    assert!(peg_err.contains("== peg Analyze =="), "{peg_err}");
    assert!(peg_err.contains("matches=1"), "{peg_err}");
}

#[test]
fn sq_cli_queries_formats_and_peg_embed() {
    let dir = TempDir::new("sq_cli");

    // Default positional `sq`, explicit `--sq`, `-n`, `-c`, `-r`, `-e`, `--arg`, `--argjson`
    let bare = run_cli(&["input.a + 1"], Some(b"{\"a\":41}"));
    assert_eq!(code_of(&bare), 0, "stderr: {}", stderr_str(&bare));
    assert_eq!(stdout_str(&bare), "42\n");

    let explicit = run_cli(
        &[
            "--sq",
            "-r",
            "--arg",
            "suffix",
            "!",
            "--argjson",
            "n",
            "2",
            "f\"{input.name}:{input.x + args.n}{args.suffix}\"",
        ],
        Some(br#"{"name":"ada","x":40}"#),
    );
    assert_eq!(code_of(&explicit), 0, "stderr: {}", stderr_str(&explicit));
    assert_eq!(stdout_str(&explicit), "ada:42!\n");

    assert_eq!(stdout_str(&run_cli(&["-n", "2 * 21"], None)), "42\n");
    assert_eq!(code_of(&run_cli(&["-ne", "false"], None)), 1);
    assert_eq!(code_of(&run_cli(&["-ne", "absent"], None)), 4);
    assert_eq!(code_of(&run_cli(&["-ne", "true"], None)), 0);

    // `-f script.sq` with relative `import` and `-L` module search path
    let mod_dir = dir.path("sq_mods");
    fs::create_dir_all(&mod_dir).unwrap();
    fs::write(mod_dir.join("math.sq"), "def dbl(x) = x * 2;\n").unwrap();
    let script = dir.write("calc.sq", "import \"math\" as m;\nm.dbl(input.v)\n");
    let mod_res = run_cli(
        &[
            "-L",
            mod_dir.to_str().unwrap(),
            "-f",
            script.to_str().unwrap(),
        ],
        Some(br#"{"v":21}"#),
    );
    assert_eq!(code_of(&mod_res), 0, "stderr: {}", stderr_str(&mod_res));
    assert_eq!(stdout_str(&mod_res), "42\n");

    // `--sq-shadowing-keywords enforce` rejects builtin shadow with exit 3
    let sh_err = run_cli(
        &[
            "--sq",
            "--sq-shadowing-keywords",
            "enforce",
            "-n",
            "let lower = 1; lower",
        ],
        None,
    );
    assert_eq!(code_of(&sh_err), 3, "stderr: {}", stderr_str(&sh_err));

    // NDJSON streaming per-record and `inputs` / `-s` aggregation
    let nd = dir.write("recs.ndjson", "{\"a\":1}\n{\"a\":2}\n{\"a\":3}\n");
    let nd_stream = run_cli(&["--sq", "input.a * 10", nd.to_str().unwrap()], None);
    assert_eq!(code_of(&nd_stream), 0, "stderr: {}", stderr_str(&nd_stream));
    assert_eq!(stdout_str(&nd_stream), "10\n20\n30\n");

    let nd_slurp = run_cli(&["--sq", "-s", "count(inputs)", nd.to_str().unwrap()], None);
    assert_eq!(code_of(&nd_slurp), 0, "stderr: {}", stderr_str(&nd_slurp));
    assert_eq!(stdout_str(&nd_slurp), "3\n");

    // CSV relational query (both scalar yield and object yield + `--to csv`) and `--with` join
    let users = dir.write(
        "users.csv",
        "id,name,score\n1,Alice,95\n2,Bob,70\n3,Carol,88\n",
    );
    let csv_scalar = run_cli(
        &[
            "--sq",
            "-r",
            "for u in input { where u.score >= 80; order by u.id; yield u.name }",
            users.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(
        code_of(&csv_scalar),
        0,
        "stderr: {}",
        stderr_str(&csv_scalar)
    );
    assert_eq!(stdout_str(&csv_scalar), "Alice\nCarol\n");

    let csv_obj = run_cli(
        &[
            "--sq",
            "--to",
            "csv",
            "for u in input { where u.score >= 80; order by u.score desc; yield { name: u.name, score: u.score } }",
            users.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&csv_obj), 0, "stderr: {}", stderr_str(&csv_obj));
    assert_eq!(stdout_str(&csv_obj), "name,score\nAlice,95\nCarol,88\n");

    let with_users = format!("users={}", users.to_str().unwrap());
    let with_q = run_cli(
        &[
            "--sq",
            "-n",
            "-c",
            "--with",
            &with_users,
            "[sources.users[*].name]",
        ],
        None,
    );
    assert_eq!(code_of(&with_q), 0, "stderr: {}", stderr_str(&with_q));
    assert_eq!(stdout_str(&with_q), "[\"Alice\",\"Bob\",\"Carol\"]\n");

    // YAML & XML documents with CST provenance (attributes & text)
    let yaml_f = dir.write(
        "services.yaml",
        "services:\n  - name: api\n    replicas: 3\n  - name: worker\n    replicas: 1\n",
    );
    let yaml_q = run_cli(
        &[
            "--sq",
            "-c",
            "for s in input.services { where s.replicas > 1; yield { name: s.name, replicas: s.replicas } }",
            yaml_f.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&yaml_q), 0, "stderr: {}", stderr_str(&yaml_q));
    assert_eq!(stdout_str(&yaml_q), "{\"name\":\"api\",\"replicas\":3}\n");

    let xml_f = dir.write(
        "cfg.xml",
        r#"<root><db host="db1" port="5432"/><name>stury</name></root>"#,
    );
    let xml_q = run_cli(
        &[
            "--sq",
            "-c",
            "[input.root.db.&host, input.root.db.&port, text(input.root.name)]",
            xml_f.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&xml_q), 0, "stderr: {}", stderr_str(&xml_q));
    assert_eq!(stdout_str(&xml_q), "[\"db1\",\"5432\",\"stury\"]\n");

    // `sq` `~peg` embed (`parse` and `search`)
    let peg_sq = run_cli(
        &[
            "--sq",
            "-nc",
            "let kv = ~peg{ pair <- { k: [a-z]+, '=', v: [0-9]+ :int } }; [for m in search('host=1 port=8080', kv) { yield { k: m.value.k, v: m.value.v } }]",
        ],
        None,
    );
    assert_eq!(code_of(&peg_sq), 0, "stderr: {}", stderr_str(&peg_sq));
    assert_eq!(
        stdout_str(&peg_sq),
        "[{\"k\":\"host\",\"v\":1},{\"k\":\"port\",\"v\":8080}]\n"
    );

    // Parquet via `sq` when fixture or duckdb is available
    let pq = parquet_fixture();
    let pq_path = if !pq.as_os_str().is_empty() {
        Some(pq)
    } else if let Some(duckdb) = duckdb_bin() {
        let gen_p = dir.path("sq.parquet");
        let ok = Command::new(&duckdb)
            .args([
                "-c",
                &format!(
                    "COPY (SELECT 1 AS id, 'alice' AS name UNION ALL SELECT 2, 'bob') TO '{}' (FORMAT PARQUET)",
                    gen_p.display()
                ),
            ])
            .status()
            .is_ok_and(|s| s.success());
        ok.then_some(gen_p)
    } else {
        None
    };
    if let Some(pq_file) = pq_path {
        let pq_sq = run_cli(
            &[
                "--sq",
                "-c",
                "for r in input { where r.id == 2; yield { name: r.name } }",
                pq_file.to_str().unwrap(),
            ],
            None,
        );
        assert_eq!(code_of(&pq_sq), 0, "stderr: {}", stderr_str(&pq_sq));
        assert_eq!(stdout_str(&pq_sq), "{\"name\":\"bob\"}\n");
    }
}

#[test]
fn sq_cli_explain_and_explain_analyze() {
    let dir = TempDir::new("sq_explain");
    let csv = dir.write("sales.csv", "id,amt\n1,10\n2,25\n3,5\n");

    // Relational `PlanArena` lowering on CSV
    let rel_ex = run_cli(
        &[
            "--sq",
            "--explain",
            "for r in input { where r.amt >= 10; order by r.amt desc; yield { id: r.id, amt: r.amt } }",
            csv.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&rel_ex), 0, "stderr: {}", stderr_str(&rel_ex));
    assert!(stdout_str(&rel_ex).is_empty());
    let rel_err = stderr_str(&rel_ex);
    assert!(rel_err.contains("== sq Route =="), "{rel_err}");
    assert!(rel_err.contains("mode=relational-plan"), "{rel_err}");
    assert!(rel_err.contains("== Logical Plan =="), "{rel_err}");
    assert!(
        rel_err.contains("== Optimized Physical Plan =="),
        "{rel_err}"
    );

    let rel_ea = run_cli(
        &[
            "--sq",
            "--explain-analyze",
            "-c",
            "for r in input { where r.amt >= 10; order by r.amt desc; yield { id: r.id, amt: r.amt } }",
            csv.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&rel_ea), 0, "stderr: {}", stderr_str(&rel_ea));
    assert_eq!(
        stdout_str(&rel_ea),
        "{\"id\":2,\"amt\":25}\n{\"id\":1,\"amt\":10}\n"
    );
    let rel_ea_err = stderr_str(&rel_ea);
    assert!(rel_ea_err.contains("mode=relational-plan"), "{rel_ea_err}");
    assert!(
        rel_ea_err.contains("== Execution Profile =="),
        "{rel_ea_err}"
    );
    assert!(rel_ea_err.contains("== sq Analyze =="), "{rel_ea_err}");
    assert!(
        rel_ea_err.contains("route=relational-plan outputs=2"),
        "{rel_ea_err}"
    );

    // Unified `JqSession` VM path on JSON
    let vm_ex = run_cli(&["--explain", "input.x + 1"], Some(br#"{"x":41}"#));
    assert_eq!(code_of(&vm_ex), 0, "stderr: {}", stderr_str(&vm_ex));
    assert!(stdout_str(&vm_ex).is_empty());
    let vm_err = stderr_str(&vm_ex);
    assert!(vm_err.contains("== sq Route =="), "{vm_err}");
    assert!(vm_err.contains("mode=jq-vm"), "{vm_err}");
    assert!(vm_err.contains("instructions="), "{vm_err}");

    let vm_ea = run_cli(&["--explain-analyze", "input.x + 1"], Some(br#"{"x":41}"#));
    assert_eq!(code_of(&vm_ea), 0, "stderr: {}", stderr_str(&vm_ea));
    assert_eq!(stdout_str(&vm_ea), "42\n");
    let vm_ea_err = stderr_str(&vm_ea);
    assert!(vm_ea_err.contains("mode=jq-vm"), "{vm_ea_err}");
    assert!(vm_ea_err.contains("== sq Analyze =="), "{vm_ea_err}");
    assert!(
        vm_ea_err.contains("route=jq-vm inputs=1 outputs=1"),
        "{vm_ea_err}"
    );
}

#[test]
fn sq_cli_check_findings_and_lossless_doc_update() {
    let dir = TempDir::new("sq_check_edit");

    // `stury check --sq` with `assert` errors + `loc` provenance -> exit 1
    let bad_json = dir.write(
        "bad.json",
        "{\n  \"name\": \"\",\n  \"services\": [\n    {\"name\": \"api\", \"replicas\": 0}\n  ]\n}\n",
    );
    let chk_fail = run_cli(
        &[
            "check",
            "--sq",
            "check { assert on input.name: input.name != '' else 'name empty'; for s in input.services { assert on s: s.replicas >= 1 else 'bad replicas' } }",
            bad_json.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&chk_fail), 1, "stderr: {}", stderr_str(&chk_fail));
    let fail_err = stderr_str(&chk_fail);
    assert!(fail_err.contains(": error: name empty"), "{fail_err}");
    assert!(fail_err.contains(": error: bad replicas"), "{fail_err}");
    assert!(fail_err.contains(":2:"), "{fail_err}");
    assert!(fail_err.contains(bad_json.to_str().unwrap()), "{fail_err}");

    // Standalone `stury 'check { ... }'` also works
    let standalone_chk = run_cli(
        &[
            "check { assert input.name != '' else 'name empty' }",
            bad_json.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&standalone_chk), 1);

    // Warning-only findings exit 0
    let chk_warn = run_cli(
        &[
            "check",
            "--sq",
            "check { warn on input.name: input.name != '' else 'just a warning' }",
            bad_json.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&chk_warn), 0, "stderr: {}", stderr_str(&chk_warn));
    assert!(
        stderr_str(&chk_warn).contains(": warning: just a warning"),
        "{}",
        stderr_str(&chk_warn)
    );

    // Passing check exits 0 with silent stderr
    let chk_pass = run_cli(
        &[
            "check",
            "--sq",
            "check { assert 1 + 1 == 2 }",
            bad_json.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&chk_pass), 0);
    assert!(stderr_str(&chk_pass).is_empty());

    // `stury check -f rules.sq` on NDJSON reports line-adjusted provenance
    let rules_sq = dir.write(
        "rules.sq",
        "assert on input.v: input.v > 0 else 'non-positive'\n",
    );
    let nd = dir.write("vals.ndjson", "{\"v\":1}\n{\"v\":0}\n");
    let nd_chk = run_cli(
        &[
            "check",
            "-f",
            rules_sq.to_str().unwrap(),
            nd.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&nd_chk), 1, "stderr: {}", stderr_str(&nd_chk));
    assert!(
        stderr_str(&nd_chk).contains(":2:") && stderr_str(&nd_chk).contains("non-positive"),
        "{}",
        stderr_str(&nd_chk)
    );

    // Lossless CST `doc update` on JSONC (stdout, --check, and --in-place)
    let jsonc_src =
        "{\n  // keep header comment\n  \"port\": 8080,\n  \"host\": \"localhost\",\n}\n";
    let jsonc_f = dir.write("app.jsonc", jsonc_src);

    let jsonc_out = run_cli(
        &[
            "edit",
            "--sq",
            "update { set input.port = 9090 }",
            jsonc_f.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&jsonc_out), 0, "stderr: {}", stderr_str(&jsonc_out));
    let jsonc_txt = stdout_str(&jsonc_out);
    assert!(jsonc_txt.contains("// keep header comment"), "{jsonc_txt}");
    assert!(jsonc_txt.contains("\"port\": 9090,"), "{jsonc_txt}");
    assert_eq!(fs::read_to_string(&jsonc_f).unwrap(), jsonc_src);

    // `--check` exits 1 when dirty, 0 when clean
    assert_eq!(
        code_of(&run_cli(
            &[
                "edit",
                "--sq",
                "--check",
                "set input.port = 9090",
                jsonc_f.to_str().unwrap(),
            ],
            None,
        )),
        1
    );
    assert_eq!(
        code_of(&run_cli(
            &[
                "edit",
                "--sq",
                "--check",
                "set input.port = 8080",
                jsonc_f.to_str().unwrap(),
            ],
            None,
        )),
        0
    );

    // `--in-place` with unwrapped `sq` edit statement preserves comments & trailing comma
    let jsonc_ip = run_cli(
        &[
            "edit",
            "--sq",
            "-i",
            "set input.port = 9090",
            jsonc_f.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&jsonc_ip), 0, "stderr: {}", stderr_str(&jsonc_ip));
    let jsonc_saved = fs::read_to_string(&jsonc_f).unwrap();
    assert!(jsonc_saved.contains("// keep header comment"));
    assert!(jsonc_saved.contains("\"port\": 9090,"));

    // YAML lossless `update { ... }` preserving comments via default `stury` invocation
    let yaml_src = "# service config\nname: api\nreplicas: 2\n";
    let yaml_f = dir.write("svc.yaml", yaml_src);
    let yaml_ip = run_cli(
        &[
            "--sq",
            "-i",
            "update { set input.replicas = 5 }",
            yaml_f.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&yaml_ip), 0, "stderr: {}", stderr_str(&yaml_ip));
    let yaml_saved = fs::read_to_string(&yaml_f).unwrap();
    assert!(yaml_saved.contains("# service config"), "{yaml_saved}");
    assert!(yaml_saved.contains("replicas: 5"), "{yaml_saved}");

    // XML lossless `input update { ... }` preserving comments & attributes
    let xml_src = "<!-- cfg --><root><port>80</port></root>";
    let xml_f = dir.write("srv.xml", xml_src);
    let xml_ed = run_cli(
        &[
            "edit",
            "--sq",
            "input update { set input.root.port = '443' }",
            xml_f.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&xml_ed), 0, "stderr: {}", stderr_str(&xml_ed));
    let xml_out = stdout_str(&xml_ed);
    assert!(xml_out.contains("<!-- cfg -->"), "{xml_out}");
    assert!(xml_out.contains("443"), "{xml_out}");
}

#[test]
fn sq_cli_edge_cases_tabular_vm_fallback_rfc7464_and_flags() {
    let dir = TempDir::new("sq_cli_edges");
    let simple = dir.write("simple.json", r#"{"a":1,"b":"hi"}"#);
    let ab_csv = dir.write("ab.csv", "a,b\n1,x\n2,y\n");

    // 1. `stury check '<expr>' --sq <file>` and `--sq-shadowing-keywords` without `--sq`.
    let chk_after = run_cli(
        &[
            "check",
            "assert on input.a: input.a == 2 else 'bad'",
            "--sq",
            simple.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&chk_after), 1, "stderr: {}", stderr_str(&chk_after));
    assert!(
        stderr_str(&chk_after).contains(": error: bad"),
        "stderr: {}",
        stderr_str(&chk_after)
    );

    let chk_shadow_err = run_cli(
        &[
            "check",
            "--sq-shadowing-keywords",
            "enforce",
            "let lower = 1; assert input.a == lower",
            simple.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(
        code_of(&chk_shadow_err),
        3,
        "stderr: {}",
        stderr_str(&chk_shadow_err)
    );
    let chk_shadow_run = run_cli(
        &[
            "check",
            "--sq-shadowing-keywords",
            "enforce",
            "assert on input.a: input.a == 2 else 'bad'",
            simple.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(
        code_of(&chk_shadow_run),
        1,
        "stderr: {}",
        stderr_str(&chk_shadow_run)
    );
    assert!(stderr_str(&chk_shadow_run).contains(": error: bad"));

    // 2. Tabular `for r in input` VM fallback on CSV, NDJSON, multi-file CSV, and Parquet.
    let csv_vm = run_cli(
        &[
            "-c",
            "for r in input { yield f\"{r.a}:{r.b}\" }",
            ab_csv.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&csv_vm), 0, "stderr: {}", stderr_str(&csv_vm));
    assert_eq!(stdout_str(&csv_vm), "\"1:x\"\n\"2:y\"\n");

    let csv_let_vm = run_cli(
        &[
            "-c",
            "let prefix = 'hi:'; for r in input { yield f\"{prefix}{r.a}\" }",
            ab_csv.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(
        code_of(&csv_let_vm),
        0,
        "stderr: {}",
        stderr_str(&csv_let_vm)
    );
    assert_eq!(stdout_str(&csv_let_vm), "\"hi:1\"\n\"hi:2\"\n");

    let csv_multi = run_cli(
        &[
            "-c",
            "for r in input { yield r.a }",
            ab_csv.to_str().unwrap(),
            ab_csv.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&csv_multi), 0, "stderr: {}", stderr_str(&csv_multi));
    assert_eq!(stdout_str(&csv_multi), "1\n2\n1\n2\n");

    let recs_nd = dir.write("recs.ndjson", "{\"a\":1}\n{\"a\":2}\n");
    let nd_for = run_cli(
        &[
            "-c",
            "for r in input { yield f\"{r.a}\" }",
            recs_nd.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&nd_for), 0, "stderr: {}", stderr_str(&nd_for));
    assert_eq!(stdout_str(&nd_for), "\"1\"\n\"2\"\n");

    let nd_arr = dir.write("arrs.ndjson", "[1,2]\n[3,4]\n");
    let nd_arr_for = run_cli(
        &[
            "-c",
            "for x in input { yield x * 2 }",
            nd_arr.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(
        code_of(&nd_arr_for),
        0,
        "stderr: {}",
        stderr_str(&nd_arr_for)
    );
    assert_eq!(stdout_str(&nd_arr_for), "2\n4\n6\n8\n");

    if let Some(duckdb) = duckdb_bin() {
        let pq_file = dir.path("vm_fallback.parquet");
        if Command::new(&duckdb)
            .args([
                "-c",
                &format!(
                    "COPY (SELECT 1 AS id, 'alice' AS name UNION ALL SELECT 2, 'bob') TO '{}' (FORMAT PARQUET)",
                    pq_file.display()
                ),
            ])
            .status()
            .is_ok_and(|s| s.success())
        {
            let pq_vm = run_cli(
                &[
                    "-c",
                    "for r in input { yield f\"{r.id}:{r.name}\" }",
                    pq_file.to_str().unwrap(),
                ],
                None,
            );
            assert_eq!(code_of(&pq_vm), 0, "stderr: {}", stderr_str(&pq_vm));
            assert_eq!(stdout_str(&pq_vm), "\"1:alice\"\n\"2:bob\"\n");
        }
    }

    // 3. `sq` RFC 7464 skips JSON parse errors only, propagating runtime errors (exit 5).
    let seq_ok = dir.write("seq.json-seq", "\x1e{\"a\":1}\n\x1e{\"a\":2}\n");
    let seq_rt = run_cli(
        &[
            "--from",
            "json-seq",
            "input.a + \"x\"",
            seq_ok.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&seq_rt), 5, "stderr: {}", stderr_str(&seq_rt));

    let seq_corrupt = dir.write(
        "seq_bad.json-seq",
        "\x1e{\"a\":1}\n\x1e{bad\n\x1e{\"a\":3}\n",
    );
    let seq_skip = run_cli(
        &[
            "--from",
            "json-seq",
            "input.a",
            seq_corrupt.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&seq_skip), 0, "stderr: {}", stderr_str(&seq_skip));
    assert_eq!(stdout_str(&seq_skip), "1\n3\n");
    assert!(stderr_str(&seq_skip).contains("skipping corrupt RFC 7464 record"));

    // 4. `stury check --sq` accurate RFC 7464 line numbers and multi-doc JSON support.
    let seq_lines = dir.write(
        "check_lines.json-seq",
        "\x1e{\"a\":1}\n\x1e{\"a\":2}\n\x1e{\"a\":3}\n",
    );
    let chk_seq = run_cli(
        &[
            "check",
            "--sq",
            "assert on input.a: input.a != 3 else 'no threes'",
            seq_lines.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&chk_seq), 1, "stderr: {}", stderr_str(&chk_seq));
    assert!(
        stderr_str(&chk_seq).contains(":3:6: error: no threes"),
        "stderr: {}",
        stderr_str(&chk_seq)
    );

    let multi_json = dir.write("multi.json", "{\"a\":1}\n{\"a\":2}\n");
    let chk_multi = run_cli(
        &[
            "check",
            "--sq",
            "assert on input.a: input.a != 2 else 'no twos'",
            multi_json.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&chk_multi), 1, "stderr: {}", stderr_str(&chk_multi));
    assert!(
        stderr_str(&chk_multi).contains(":2:6: error: no twos"),
        "stderr: {}",
        stderr_str(&chk_multi)
    );

    // 5. Reject `--stream` without `--jq` (exit 2) while keeping `--jq --stream` working.
    for args in [
        &["--stream", "input", simple.to_str().unwrap()][..],
        &["--sq", "--stream", "input", simple.to_str().unwrap()][..],
    ] {
        let out = run_cli(args, None);
        assert_eq!(code_of(&out), 2, "stderr: {}", stderr_str(&out));
        assert!(
            stderr_str(&out).contains("--stream requires --jq"),
            "stderr: {}",
            stderr_str(&out)
        );
    }
    let jq_stream = run_cli(
        &["--jq", "--stream", "-c", ".", simple.to_str().unwrap()],
        None,
    );
    assert_eq!(code_of(&jq_stream), 0, "stderr: {}", stderr_str(&jq_stream));

    // 6. `--to csv`/`--to tsv` on `sq` VM output AND `-e` on relational `yield false` with `--to csv`.
    let vm_csv = run_cli(&["--to", "csv", "input", simple.to_str().unwrap()], None);
    assert_eq!(code_of(&vm_csv), 0, "stderr: {}", stderr_str(&vm_csv));
    assert_eq!(stdout_str(&vm_csv), "a,b\n1,hi\n");

    let vm_tsv = run_cli(&["--to", "tsv", "input", simple.to_str().unwrap()], None);
    assert_eq!(code_of(&vm_tsv), 0, "stderr: {}", stderr_str(&vm_tsv));
    assert_eq!(stdout_str(&vm_tsv), "a\tb\n1\thi\n");

    let vm_tab_csv = run_cli(
        &[
            "--to",
            "csv",
            "for r in input { yield { tag: f\"{r.a}:{r.b}\" } }",
            ab_csv.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(
        code_of(&vm_tab_csv),
        0,
        "stderr: {}",
        stderr_str(&vm_tab_csv)
    );
    assert_eq!(stdout_str(&vm_tab_csv), "tag\n1:x\n2:y\n");

    let rel_csv_false = run_cli(
        &[
            "--to",
            "csv",
            "-e",
            "for r in input { yield false }",
            ab_csv.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(
        code_of(&rel_csv_false),
        1,
        "stderr: {}",
        stderr_str(&rel_csv_false)
    );
    let rel_csv_true = run_cli(
        &[
            "--to",
            "csv",
            "-e",
            "for r in input { yield true }",
            ab_csv.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&rel_csv_true), 0);
    let rel_csv_empty = run_cli(
        &[
            "--to",
            "csv",
            "-e",
            "for r in input { where false; yield true }",
            ab_csv.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&rel_csv_empty), 4);

    // 7. `--args` / `--jsonargs` wired into `sq` `args.positional`.
    let sq_args = run_cli(&["-n", "-c", "--args", "args", "foo", "bar"], None);
    assert_eq!(code_of(&sq_args), 0, "stderr: {}", stderr_str(&sq_args));
    assert_eq!(stdout_str(&sq_args), "{\"positional\":[\"foo\",\"bar\"]}\n");

    let sq_jsonargs = run_cli(
        &[
            "-n",
            "-c",
            "--jsonargs",
            "args.positional",
            "1",
            "\"hi\"",
            "true",
        ],
        None,
    );
    assert_eq!(
        code_of(&sq_jsonargs),
        0,
        "stderr: {}",
        stderr_str(&sq_jsonargs)
    );
    assert_eq!(stdout_str(&sq_jsonargs), "[1,\"hi\",true]\n");

    let sq_mixed_args = run_cli(
        &["-n", "-c", "--arg", "k", "v", "--args", "args", "a", "b"],
        None,
    );
    assert_eq!(
        code_of(&sq_mixed_args),
        0,
        "stderr: {}",
        stderr_str(&sq_mixed_args)
    );
    assert_eq!(
        stdout_str(&sq_mixed_args),
        "{\"k\":\"v\",\"positional\":[\"a\",\"b\"]}\n"
    );

    // 8. YAML non-finite float keys in `JsonWriter::write_tree` preserve distinct names.
    let sb =
        stury::model::cst::SourceBuf::from_utf8(b".nan: 1\n.inf: 2\n-.inf: 3\nnull: 4\n".to_vec())
            .unwrap();
    let tree = stury::formats::yaml::cst::parse_yaml_cst(sb).unwrap();
    let (tape, _, _) = stury::formats::yaml::cst::project_yaml_tape(&tree).unwrap();
    let mut jw = stury::formats::json::write::JsonWriter::new(
        stury::model::format::FormatId::Json,
        stury::model::write::WriteOptions {
            compact: true,
            ..Default::default()
        },
    )
    .unwrap();
    let mut json_out = Vec::new();
    stury::model::write::FormatWriter::write_tree(&mut jw, &tape, None, &mut json_out).unwrap();
    assert_eq!(
        std::str::from_utf8(&json_out).unwrap(),
        "{\"NaN\":1,\"Infinity\":2,\"-Infinity\":3,\"null\":4}\n"
    );
}

#[test]
fn cli_jq_stream_null_input_and_fused_fromstream() {
    let arr = br#"[{"a":1,"b":"x"},{"a":2,"b":[3,4]}]"#;
    let fused1 = run_cli(
        &[
            "--jq",
            "-c",
            "-n",
            "--stream",
            "fromstream(1|truncate_stream(inputs))",
        ],
        Some(arr),
    );
    assert_eq!(code_of(&fused1), 0, "stderr: {}", stderr_str(&fused1));
    assert_eq!(
        stdout_str(&fused1),
        "{\"a\":1,\"b\":\"x\"}\n{\"a\":2,\"b\":[3,4]}\n"
    );

    // Depth 2 truncation and empty-array emission parity with jq 1.8.2.
    let fused2 = run_cli(
        &[
            "--jq",
            "-c",
            "-n",
            "--stream",
            "fromstream( 2 | truncate_stream( inputs ) )",
        ],
        Some(br#"[[{"a":1},{"a":2}],[{"b":3}]]"#),
    );
    assert_eq!(code_of(&fused2), 0, "stderr: {}", stderr_str(&fused2));
    assert_eq!(stdout_str(&fused2), "{\"a\":1}\n{\"a\":2}\n{\"b\":3}\n");

    let empty_e = run_cli(
        &[
            "--jq",
            "-c",
            "-n",
            "-e",
            "--stream",
            "fromstream(1|truncate_stream(inputs))",
        ],
        Some(b"[]\n"),
    );
    assert_eq!(code_of(&empty_e), 4);
    assert_eq!(stdout_str(&empty_e), "");

    let top_scalar = run_cli(
        &["--jq", "-c", "-n", "--stream", "fromstream(inputs)"],
        Some(b"42\n"),
    );
    assert_eq!(
        code_of(&top_scalar),
        0,
        "stderr: {}",
        stderr_str(&top_scalar)
    );
    assert_eq!(stdout_str(&top_scalar), "42\n");

    // Non-fused `-n --stream` with `inputs`, `input`, piped `fromstream`, and `-s`.
    let all_inputs = run_cli(
        &["--jq", "-c", "-n", "--stream", "[inputs]"],
        Some(b"{\"a\":1,\"b\":[2,3]}\n"),
    );
    assert_eq!(
        code_of(&all_inputs),
        0,
        "stderr: {}",
        stderr_str(&all_inputs)
    );
    assert_eq!(
        stdout_str(&all_inputs),
        "[[[\"a\"],1],[[\"b\",0],2],[[\"b\",1],3],[[\"b\",1]],[[\"b\"]]]\n"
    );

    let one_input = run_cli(
        &["--jq", "-c", "-n", "--stream", "input"],
        Some(b"{\"a\":1,\"b\":2}\n"),
    );
    assert_eq!(code_of(&one_input), 0, "stderr: {}", stderr_str(&one_input));
    assert_eq!(stdout_str(&one_input), "[[\"a\"],1]\n");

    let piped_fromstream = run_cli(
        &[
            "--jq",
            "-c",
            "-n",
            "--stream",
            "fromstream(1|truncate_stream(inputs)) | .a",
        ],
        Some(arr),
    );
    assert_eq!(
        code_of(&piped_fromstream),
        0,
        "stderr: {}",
        stderr_str(&piped_fromstream)
    );
    assert_eq!(stdout_str(&piped_fromstream), "1\n2\n");

    let non_null_inputs = run_cli(
        &["--jq", "-c", "--stream", "[., inputs]"],
        Some(b"{\"a\":1,\"b\":2}\n"),
    );
    assert_eq!(
        code_of(&non_null_inputs),
        0,
        "stderr: {}",
        stderr_str(&non_null_inputs)
    );
    assert_eq!(
        stdout_str(&non_null_inputs),
        "[[[\"a\"],1],[[\"b\"],2],[[\"b\"]]]\n"
    );
}

#[test]
fn cli_streaming_validate_nonroot_tape_pretty_incremental_lines_and_table_jq() {
    let dir = TempDir::new("m1m2-perf-bugs");

    // 1. Streaming `stury validate` for CSV, TSV, and Parquet (valid + malformed + --max-memory).
    let csv_ok = dir.write("ok.csv", "id,name,val\n1,alice,10\n2,bob,20\n");
    let tsv_ok = dir.write("ok.tsv", "id\tname\tval\n1\talice\t10\n2\tbob\t20\n");
    let csv_bad = dir.write("bad.csv", "id,name\n1,alice\n2,bob,extra\n");
    let pq_ok = dir.path("ok.parquet");
    let gen_pq = run_cli(
        &[
            "--sql",
            "--to",
            "parquet",
            "SELECT * FROM input",
            csv_ok.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(
        code_of(&gen_pq),
        0,
        "failed to synthesize parquet: {}",
        stderr_str(&gen_pq)
    );
    std::fs::write(&pq_ok, &gen_pq.stdout).unwrap();

    for p in [&csv_ok, &tsv_ok, &pq_ok] {
        let out = run_cli(
            &["validate", "--max-memory", "67108864", p.to_str().unwrap()],
            None,
        );
        assert_eq!(
            code_of(&out),
            0,
            "validate failed on {p:?}: {}",
            stderr_str(&out)
        );
    }
    let bad_out = run_cli(&["validate", csv_bad.to_str().unwrap()], None);
    assert_ne!(code_of(&bad_out), 0, "malformed CSV must fail validation");
    let pq_jq = run_cli(
        &[
            "--jq",
            "-c",
            "select(.id == 2) | .name",
            pq_ok.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&pq_jq), 0, "stderr: {}", stderr_str(&pq_jq));
    assert_eq!(stdout_str(&pq_jq), "\"bob\"\n");

    // 2. Incremental line counting in `for_each_json_doc` matches exact 1-based line numbers
    //    across blank lines, multi-line objects, and many concatenated docs.
    let mut multi = String::from("{\"i\":0}\n\n{\n  \"i\": 1\n}\n");
    for i in 2..600 {
        multi.push_str(&format!("{{\"i\":{i}}}\n"));
    }
    let ln_out = run_cli(
        &["--jq", "-c", "[.i, input_line_number]"],
        Some(multi.as_bytes()),
    );
    assert_eq!(code_of(&ln_out), 0, "stderr: {}", stderr_str(&ln_out));
    let ln_text = stdout_str(&ln_out);
    let lines: Vec<&str> = ln_text.lines().collect();
    assert_eq!(lines.len(), 600);
    assert_eq!(lines[0], "[0,1]");
    assert_eq!(lines[1], "[1,3]");
    assert_eq!(lines[2], "[2,6]");
    assert_eq!(lines[599], "[599,603]");

    // 3. Non-root TreeNode streaming via `write_tape_json_at` under pretty-print, -S, -r, --raw-output0.
    let nested = br#"{"items":[{"b":1,"a":"hi"},{"b":2,"a":"ok"}]}"#;
    let pretty = run_cli(&["--jq", "-S", ".items[]"], Some(nested));
    assert_eq!(code_of(&pretty), 0, "stderr: {}", stderr_str(&pretty));
    assert_eq!(
        stdout_str(&pretty),
        "{\n  \"a\": \"hi\",\n  \"b\": 1\n}\n{\n  \"a\": \"ok\",\n  \"b\": 2\n}\n"
    );
    let raw_nonroot = run_cli(&["--jq", "-r", ".items[].a"], Some(nested));
    assert_eq!(code_of(&raw_nonroot), 0);
    assert_eq!(stdout_str(&raw_nonroot), "hi\nok\n");

    // 4. CLI `run_jq` on CSV / TSV / Parquet routed through `query_jq_table_into_json` with full parity.
    let jq_csv = run_cli(
        &[
            "--jq",
            "--explain-analyze",
            "-c",
            "select(.id > 1) | {name, doubled: (.val * 2)}",
            csv_ok.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&jq_csv), 0, "stderr: {}", stderr_str(&jq_csv));
    assert_eq!(stdout_str(&jq_csv), "{\"name\":\"bob\",\"doubled\":40}\n");
    assert!(
        stderr_str(&jq_csv).contains("route=hybrid-columnar-prefix"),
        "expected tabular CSV jq to take hybrid-columnar-prefix route, got stderr:\n{}",
        stderr_str(&jq_csv)
    );

    let jq_tsv_nd = run_cli(
        &[
            "--jq",
            "--explain-analyze",
            "--to",
            "ndjson",
            ".name",
            tsv_ok.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&jq_tsv_nd), 0, "stderr: {}", stderr_str(&jq_tsv_nd));
    assert_eq!(stdout_str(&jq_tsv_nd), "\"alice\"\n\"bob\"\n");
    assert!(
        stderr_str(&jq_tsv_nd).contains("route=hybrid-columnar-prefix"),
        "expected tabular TSV jq to take hybrid-columnar-prefix route, got stderr:\n{}",
        stderr_str(&jq_tsv_nd)
    );

    // `-e` exit status on empty filter output over CSV must return exit code 4.
    let jq_csv_e = run_cli(
        &[
            "--jq",
            "-c",
            "-e",
            "select(.id > 99)",
            csv_ok.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&jq_csv_e), 4);

    // Non-compatible CLI hooks (`--argjson`, `$ARGS`, `--with`, `input_line_number`) still fall
    // back cleanly to jq-vm with exact parity.
    let jq_csv_arg = run_cli(
        &[
            "--jq",
            "--explain-analyze",
            "-c",
            "--argjson",
            "k",
            "5",
            "[input_line_number, .val + $k]",
            csv_ok.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(
        code_of(&jq_csv_arg),
        0,
        "stderr: {}",
        stderr_str(&jq_csv_arg)
    );
    assert_eq!(stdout_str(&jq_csv_arg), "[1,15]\n[2,25]\n");
    assert!(
        stderr_str(&jq_csv_arg).contains("route=jq-vm"),
        "expected CLI-hook query to fall back to jq-vm, got stderr:\n{}",
        stderr_str(&jq_csv_arg)
    );

    let jq_csv_arg_only = run_cli(
        &[
            "--jq",
            "--explain-analyze",
            "-c",
            "--argjson",
            "k",
            "5",
            "{name, shifted: (.val + $k)}",
            csv_ok.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(
        code_of(&jq_csv_arg_only),
        0,
        "stderr: {}",
        stderr_str(&jq_csv_arg_only)
    );
    assert_eq!(
        stdout_str(&jq_csv_arg_only),
        "{\"name\":\"alice\",\"shifted\":15}\n{\"name\":\"bob\",\"shifted\":25}\n"
    );
    assert!(
        stderr_str(&jq_csv_arg_only).contains("route=jq-vm"),
        "expected $k LoadGlobal query to fall back to jq-vm, got stderr:\n{}",
        stderr_str(&jq_csv_arg_only)
    );

    let jq_csv_with = run_cli(
        &[
            "--jq",
            "--explain-analyze",
            "-c",
            "--with",
            &format!("other={}", csv_ok.to_str().unwrap()),
            "{name, n: ($other | length)}",
            csv_ok.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(
        code_of(&jq_csv_with),
        0,
        "stderr: {}",
        stderr_str(&jq_csv_with)
    );
    assert_eq!(
        stdout_str(&jq_csv_with),
        "{\"name\":\"alice\",\"n\":2}\n{\"name\":\"bob\",\"n\":2}\n"
    );
    assert!(
        stderr_str(&jq_csv_with).contains("route=jq-vm"),
        "expected --with query to fall back to jq-vm, got stderr:\n{}",
        stderr_str(&jq_csv_with)
    );

    // Parquet `--jq --explain-analyze -c` routes through hybrid-columnar-prefix and emits compact JSON.
    let jq_pq_hybrid = run_cli(
        &[
            "--jq",
            "--explain-analyze",
            "-c",
            "select(.id > 1) | {name}",
            pq_ok.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(
        code_of(&jq_pq_hybrid),
        0,
        "stderr: {}",
        stderr_str(&jq_pq_hybrid)
    );
    assert_eq!(stdout_str(&jq_pq_hybrid), "{\"name\":\"bob\"}\n");
    assert!(
        stderr_str(&jq_pq_hybrid).contains("route=hybrid-columnar-prefix"),
        "expected tabular Parquet jq to take hybrid-columnar-prefix route, got stderr:\n{}",
        stderr_str(&jq_pq_hybrid)
    );

    let jq_pq = run_cli(&["--jq", "-c", ".", pq_ok.to_str().unwrap()], None);
    assert_eq!(code_of(&jq_pq), 0, "stderr: {}", stderr_str(&jq_pq));
    assert!(!stdout_str(&jq_pq).trim().is_empty());
}

#[test]
fn cli_all_formats_query_convert_and_sniff() {
    let dir = TempDir::new("all-formats");

    // TOML: jq, sq, validate, fmt --to json, and stdin auto-sniffing.
    let toml_src = "[server]\nhost = \"localhost\"\nport = 8080\n";
    let toml_file = dir.write("cfg.toml", toml_src);
    let toml_jq = run_cli(
        &["--jq", "-c", ".server.port", toml_file.to_str().unwrap()],
        None,
    );
    assert_eq!(code_of(&toml_jq), 0, "stderr: {}", stderr_str(&toml_jq));
    assert_eq!(stdout_str(&toml_jq), "8080\n");

    let toml_sq = run_cli(
        &["-c", "input.server.host", toml_file.to_str().unwrap()],
        None,
    );
    assert_eq!(code_of(&toml_sq), 0, "stderr: {}", stderr_str(&toml_sq));
    assert_eq!(stdout_str(&toml_sq), "\"localhost\"\n");

    let toml_val = run_cli(&["validate", toml_file.to_str().unwrap()], None);
    assert_eq!(code_of(&toml_val), 0, "stderr: {}", stderr_str(&toml_val));

    let toml_sniff = run_cli(&["--jq", "-c", ".server.port"], Some(toml_src.as_bytes()));
    assert_eq!(
        code_of(&toml_sniff),
        0,
        "stderr: {}",
        stderr_str(&toml_sniff)
    );
    assert_eq!(stdout_str(&toml_sniff), "8080\n");

    // HCL: jq, validate, fmt --to json.
    let hcl_file = dir.write("main.hcl", "region = \"us-east-1\"\nreplicas = 3\n");
    let hcl_jq = run_cli(
        &["--jq", "-c", ".replicas", hcl_file.to_str().unwrap()],
        None,
    );
    assert_eq!(code_of(&hcl_jq), 0, "stderr: {}", stderr_str(&hcl_jq));
    assert_eq!(stdout_str(&hcl_jq), "3\n");
    assert_eq!(
        code_of(&run_cli(&["validate", hcl_file.to_str().unwrap()], None)),
        0
    );

    // HTML5: WHATWG tolerant parsing (unclosed <p>, void <br>/<img> that strict XML rejects) + stdin sniff.
    let html_src = "<!DOCTYPE html><html><body><div class=\"card\"><p>hello<br><img src=\"a.png\"><p>world</div></body></html>";
    let html_css = run_cli(
        &["--from", "html", "--css", "p text{}"],
        Some(html_src.as_bytes()),
    );
    assert_eq!(code_of(&html_css), 0, "stderr: {}", stderr_str(&html_css));
    assert_eq!(stdout_str(&html_css), "hello\nworld\n");

    let html_sniff = run_cli(&["--css", "div.card p text{}"], Some(html_src.as_bytes()));
    assert_eq!(
        code_of(&html_sniff),
        0,
        "stderr: {}",
        stderr_str(&html_sniff)
    );
    assert_eq!(stdout_str(&html_sniff), "hello\nworld\n");

    // INI: jq, validate, fmt --to json.
    let ini_file = dir.write("app.ini", "[db]\nhost = pg.local\nport = 5432\n");
    let ini_jq = run_cli(
        &["--jq", "-r", ".db.host", ini_file.to_str().unwrap()],
        None,
    );
    assert_eq!(code_of(&ini_jq), 0, "stderr: {}", stderr_str(&ini_jq));
    assert_eq!(stdout_str(&ini_jq), "pg.local\n");
    assert_eq!(
        code_of(&run_cli(&["validate", ini_file.to_str().unwrap()], None)),
        0
    );

    // Dotenv: `.env` basename auto-detection without `--from`.
    let env_file = dir.write(".env", "APP_ENV=prod\nPORT=9000\n");
    let env_jq = run_cli(
        &["--jq", "-r", ".APP_ENV", env_file.to_str().unwrap()],
        None,
    );
    assert_eq!(code_of(&env_jq), 0, "stderr: {}", stderr_str(&env_jq));
    assert_eq!(stdout_str(&env_jq), "prod\n");
    assert_eq!(
        code_of(&run_cli(&["validate", env_file.to_str().unwrap()], None)),
        0
    );

    // Java Properties: jq, validate, fmt --to json.
    let prop_file = dir.write(
        "app.properties",
        "service.name = billing\nservice.port = 7070\n",
    );
    let prop_jq = run_cli(
        &[
            "--jq",
            "-r",
            ".\"service.name\"",
            prop_file.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&prop_jq), 0, "stderr: {}", stderr_str(&prop_jq));
    assert_eq!(stdout_str(&prop_jq), "billing\n");
    assert_eq!(
        code_of(&run_cli(&["validate", prop_file.to_str().unwrap()], None)),
        0
    );

    // Lua table: jq, validate, fmt --to json.
    let lua_file = dir.write("cfg.lua", "return { name = \"stury\", workers = 4 }\n");
    let lua_jq = run_cli(
        &["--jq", "-c", ".workers", lua_file.to_str().unwrap()],
        None,
    );
    assert_eq!(code_of(&lua_jq), 0, "stderr: {}", stderr_str(&lua_jq));
    assert_eq!(stdout_str(&lua_jq), "4\n");
    assert_eq!(
        code_of(&run_cli(&["validate", lua_file.to_str().unwrap()], None)),
        0
    );

    // CBOR: JSON -> CBOR -> NDJSON + jq + validate.
    let cbor_enc = run_cli(
        &["fmt", "--from", "json", "--to", "cbor"],
        Some(b"{\"k\":\"v\",\"n\":42}"),
    );
    assert_eq!(code_of(&cbor_enc), 0, "stderr: {}", stderr_str(&cbor_enc));
    let cbor_bytes = cbor_enc.stdout;
    assert!(!cbor_bytes.is_empty());

    let cbor_to_nd = run_cli(
        &["fmt", "--from", "cbor", "--to", "ndjson"],
        Some(&cbor_bytes),
    );
    assert_eq!(
        code_of(&cbor_to_nd),
        0,
        "stderr: {}",
        stderr_str(&cbor_to_nd)
    );
    assert_eq!(stdout_str(&cbor_to_nd).trim(), "{\"k\":\"v\",\"n\":42}");

    let cbor_jq = run_cli(&["--jq", "-c", "--from", "cbor", ".n"], Some(&cbor_bytes));
    assert_eq!(code_of(&cbor_jq), 0, "stderr: {}", stderr_str(&cbor_jq));
    assert_eq!(stdout_str(&cbor_jq), "42\n");
    assert_eq!(
        code_of(&run_cli(&["validate", "--from", "cbor"], Some(&cbor_bytes))),
        0
    );

    // MessagePack: JSON -> MsgPack -> JSON + jq + validate.
    let mp_enc = run_cli(
        &["fmt", "--from", "json", "--to", "msgpack"],
        Some(b"{\"flag\":true,\"score\":99}"),
    );
    assert_eq!(code_of(&mp_enc), 0, "stderr: {}", stderr_str(&mp_enc));
    let mp_bytes = mp_enc.stdout;
    let mp_jq = run_cli(
        &["--jq", "-c", "--from", "msgpack", ".score"],
        Some(&mp_bytes),
    );
    assert_eq!(code_of(&mp_jq), 0, "stderr: {}", stderr_str(&mp_jq));
    assert_eq!(stdout_str(&mp_jq), "99\n");
    assert_eq!(
        code_of(&run_cli(
            &["validate", "--from", "msgpack"],
            Some(&mp_bytes)
        )),
        0
    );

    // Tabular seed CSV -> Arrow IPC, XLSX, ODS -> query via --sql, --jq, --sq, validate, fmt.
    let csv_file = dir.write(
        "sales.csv",
        "id,name,amt\n1,alice,10\n2,bob,25\n3,carol,15\n",
    );

    // Arrow IPC round-trip + SQL + jq + stdin magic sniff (`ARROW1`).
    let arrow_out = run_cli(
        &[
            "--sql",
            "--to",
            "arrow",
            "SELECT * FROM _",
            csv_file.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&arrow_out), 0, "stderr: {}", stderr_str(&arrow_out));
    let arrow_file = dir.write("sales.arrow", &arrow_out.stdout);
    let arrow_sql = run_cli(
        &[
            "--sql",
            "--to",
            "csv",
            "SELECT name, amt FROM _ WHERE amt >= 15 ORDER BY id",
            arrow_file.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&arrow_sql), 0, "stderr: {}", stderr_str(&arrow_sql));
    assert_eq!(stdout_str(&arrow_sql), "name,amt\nbob,25\ncarol,15\n");

    let arrow_sniff = run_cli(
        &["--sql", "-c", "SELECT SUM(amt) AS total FROM _"],
        Some(&arrow_out.stdout),
    );
    assert_eq!(
        code_of(&arrow_sniff),
        0,
        "stderr: {}",
        stderr_str(&arrow_sniff)
    );
    assert_eq!(stdout_str(&arrow_sniff), "{\"total\":50}\n");
    assert_eq!(
        code_of(&run_cli(&["validate", arrow_file.to_str().unwrap()], None)),
        0
    );

    // XLSX & ODS round-trip + SQL + fmt --to csv / --to json + jq + validate.
    for (ext, fmt_name) in [("xlsx", "xlsx"), ("ods", "ods")] {
        let built = run_cli(
            &[
                "--sql",
                "--to",
                fmt_name,
                "SELECT * FROM _",
                csv_file.to_str().unwrap(),
            ],
            None,
        );
        assert_eq!(
            code_of(&built),
            0,
            "{fmt_name} write stderr: {}",
            stderr_str(&built)
        );
        let sheet_file = dir.write(&format!("sales.{ext}"), &built.stdout);

        let sql_q = run_cli(
            &[
                "--sql",
                "--to",
                "csv",
                "SELECT name FROM _ WHERE amt > 12 ORDER BY id",
                sheet_file.to_str().unwrap(),
            ],
            None,
        );
        assert_eq!(
            code_of(&sql_q),
            0,
            "{fmt_name} sql stderr: {}",
            stderr_str(&sql_q)
        );
        assert_eq!(stdout_str(&sql_q), "name\nbob\ncarol\n");

        let to_csv = run_cli(&["fmt", "--to", "csv", sheet_file.to_str().unwrap()], None);
        assert_eq!(
            code_of(&to_csv),
            0,
            "{fmt_name} to csv stderr: {}",
            stderr_str(&to_csv)
        );
        assert!(stdout_str(&to_csv).contains("alice"));

        let to_json = run_cli(
            &["fmt", "-c", "--to", "json", sheet_file.to_str().unwrap()],
            None,
        );
        assert_eq!(
            code_of(&to_json),
            0,
            "{fmt_name} to json stderr: {}",
            stderr_str(&to_json)
        );
        assert!(stdout_str(&to_json).contains("\"bob\""));

        assert_eq!(
            code_of(&run_cli(&["validate", sheet_file.to_str().unwrap()], None)),
            0
        );
    }
}

#[test]
fn cli_lossless_edit_all_cst_formats() {
    let dir = TempDir::new("cst-edit-all");
    let cases: &[(&str, &str, &str, &str, &str)] = &[
        (
            "cfg.toml",
            "# keep header\n[server]\nport = 8080 # keep inline\n",
            ".server.port = 9090",
            "# keep header",
            "9090",
        ),
        (
            "main.hcl",
            "# hcl comment\nreplicas = 2\n",
            ".replicas = 5",
            "# hcl comment",
            "5",
        ),
        (
            "app.ini",
            "; ini comment\n[db]\nport = 5432\n",
            ".db.port = \"5433\"",
            "; ini comment",
            "5433",
        ),
        (
            ".env",
            "# env comment\nPORT=3000\n",
            ".PORT = \"4000\"",
            "# env comment",
            "4000",
        ),
        (
            "app.properties",
            "# prop comment\nport = 7000\n",
            ".port = \"7001\"",
            "# prop comment",
            "7001",
        ),
        (
            "cfg.lua",
            "-- lua comment\nreturn { workers = 2 }\n",
            ".workers = 8",
            "-- lua comment",
            "8",
        ),
    ];

    for &(fname, src, expr, comment, updated) in cases {
        let p = dir.write(fname, src);
        let out = run_cli(&["edit", expr, p.to_str().unwrap()], None);
        assert_eq!(code_of(&out), 0, "{fname} stderr: {}", stderr_str(&out));
        let rendered = stdout_str(&out);
        assert!(
            rendered.contains(comment),
            "{fname} lost comment:\n{rendered}"
        );
        assert!(
            rendered.contains(updated),
            "{fname} missing edit:\n{rendered}"
        );

        // `--check` reports dirty (exit 1), then `-i` applies cleanly and re-checking reports clean (exit 0).
        let chk_dirty = run_cli(&["edit", "--check", expr, p.to_str().unwrap()], None);
        assert_eq!(code_of(&chk_dirty), 1, "{fname} expected dirty");

        let ip = run_cli(&["edit", "-i", expr, p.to_str().unwrap()], None);
        assert_eq!(code_of(&ip), 0, "{fname} -i stderr: {}", stderr_str(&ip));
        let on_disk = fs::read_to_string(&p).expect("read edited file");
        assert!(on_disk.contains(comment) && on_disk.contains(updated));

        let chk_clean = run_cli(&["edit", "--check", expr, p.to_str().unwrap()], None);
        assert_eq!(code_of(&chk_clean), 0, "{fname} expected clean after -i");
    }
}

#[test]
fn cli_diff_and_merge_subcommands() {
    let dir = TempDir::new("diff-merge");

    // 1. Semantic diff: equal -> exit 0, different -> exit 1, cross-format JSON vs YAML.
    let j1 = dir.write("old.json", "{\"a\":1,\"b\":2}\n");
    let j2 = dir.write("new.json", "{\"a\":1,\"b\":3,\"c\":4}\n");
    let y1 = dir.write("old.yaml", "a: 1\nb: 2\n");

    let eq = run_cli(&["diff", j1.to_str().unwrap(), y1.to_str().unwrap()], None);
    assert_eq!(code_of(&eq), 0, "stderr: {}", stderr_str(&eq));
    assert!(stdout_str(&eq).is_empty());

    let diff = run_cli(&["diff", j1.to_str().unwrap(), j2.to_str().unwrap()], None);
    assert_eq!(code_of(&diff), 1, "stderr: {}", stderr_str(&diff));
    let diff_txt = stdout_str(&diff);
    assert!(
        diff_txt.contains("/b") && diff_txt.contains("/c"),
        "{diff_txt}"
    );

    // 1b. Tape fast-path removals resolve old values via RFC 6901 pointers (incl. escaped keys & arrays).
    let r_old = dir.write(
        "rem_old.json",
        "{\"a/b~c\":{\"arr\":[10,20,30]},\"keep\":1}\n",
    );
    let r_new = dir.write("rem_new.json", "{\"a/b~c\":{\"arr\":[10,30]}}\n");
    let r_txt = run_cli(
        &["diff", r_old.to_str().unwrap(), r_new.to_str().unwrap()],
        None,
    );
    assert_eq!(code_of(&r_txt), 1, "stderr: {}", stderr_str(&r_txt));
    let r_txt_s = stdout_str(&r_txt);
    assert!(
        r_txt_s.contains("- /keep: 1") && r_txt_s.contains("- /a~1b~0c/arr/1: 20"),
        "expected tape-resolved old values in text diff:\n{r_txt_s}"
    );
    let r_json = run_cli(
        &[
            "diff",
            "--to",
            "json",
            r_old.to_str().unwrap(),
            r_new.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&r_json), 1, "stderr: {}", stderr_str(&r_json));
    let r_json_s = stdout_str(&r_json);
    assert!(
        r_json_s.contains("\"old_value\":1") && r_json_s.contains("\"old_value\":20"),
        "expected old_value in --to json diff:\n{r_json_s}"
    );

    // 2. `--emit-patch`: valid RFC 6902 JSON Patch that round-trips through `stury edit`.
    let patch_out = run_cli(
        &[
            "diff",
            "--emit-patch",
            j1.to_str().unwrap(),
            j2.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&patch_out), 1, "stderr: {}", stderr_str(&patch_out));
    let patch_json = stdout_str(&patch_out);
    assert!(patch_json.trim().starts_with('['), "{patch_json}");

    let applied = run_cli(&["edit", patch_json.trim(), j1.to_str().unwrap()], None);
    assert_eq!(
        code_of(&applied),
        0,
        "apply patch stderr: {}",
        stderr_str(&applied)
    );
    let patched_file = dir.write("patched.json", &applied.stdout);
    let verify_eq = run_cli(
        &["diff", patched_file.to_str().unwrap(), j2.to_str().unwrap()],
        None,
    );
    assert_eq!(
        code_of(&verify_eq),
        0,
        "patched != new: {}",
        stdout_str(&verify_eq)
    );

    // 3. Columnar `--key` diff on CSV.
    let c1 = dir.write(
        "left.csv",
        "id,name,val\n1,alice,10\n2,bob,20\n3,carol,30\n",
    );
    let c2 = dir.write(
        "right.csv",
        "id,name,val\n1,alice,10\n2,bob,99\n4,dave,40\n",
    );
    let cdiff = run_cli(
        &[
            "diff",
            "--key",
            "id",
            c1.to_str().unwrap(),
            c2.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&cdiff), 1, "stderr: {}", stderr_str(&cdiff));
    let cjson = stdout_str(&cdiff);
    assert!(
        cjson.contains("\"added\":[2]") && cjson.contains("\"removed\":[2]"),
        "{cjson}"
    );
    assert!(
        cjson.contains("\"changed_columns\":[\"val\"]") && cjson.contains("\"unchanged\":1"),
        "{cjson}"
    );

    let ceq = run_cli(
        &[
            "diff",
            "--key",
            "id",
            c1.to_str().unwrap(),
            c1.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&ceq), 0, "stderr: {}", stderr_str(&ceq));

    // 4. Lossless 3-way CST `stury merge`: clean merge preserves comments on TOML & JSONC.
    let base_t = dir.write("base.toml", "# cfg\na = 1\nb = 2\n");
    let ours_t = dir.write("ours.toml", "# cfg\na = 10 # ours edit\nb = 2\n");
    let theirs_t = dir.write("theirs.toml", "# cfg\na = 1\nb = 20\n");
    let clean = run_cli(
        &[
            "merge",
            base_t.to_str().unwrap(),
            ours_t.to_str().unwrap(),
            theirs_t.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(
        code_of(&clean),
        0,
        "merge clean stderr: {}",
        stderr_str(&clean)
    );
    let merged = stdout_str(&clean);
    assert!(
        merged.contains("# cfg") && merged.contains("# ours edit"),
        "{merged}"
    );
    assert!(
        merged.contains("a = 10") && merged.contains("b = 20"),
        "{merged}"
    );

    // 5. Conflicting merge strategies: strict (exit 1), ours (exit 0), theirs (exit 0), conflict-markers (exit 1).
    let base_j = dir.write("base.jsonc", "{\n  // keep\n  \"x\": 1\n}\n");
    let ours_j = dir.write("ours.jsonc", "{\n  // keep\n  \"x\": 2\n}\n");
    let theirs_j = dir.write("theirs.jsonc", "{\n  // keep\n  \"x\": 3\n}\n");

    let m_strict = run_cli(
        &[
            "merge",
            "--strategy",
            "strict",
            base_j.to_str().unwrap(),
            ours_j.to_str().unwrap(),
            theirs_j.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&m_strict), 1, "strict conflict expected exit 1");
    assert!(
        stderr_str(&m_strict).contains("conflict"),
        "stderr: {}",
        stderr_str(&m_strict)
    );

    let m_ours = run_cli(
        &[
            "merge",
            "--strategy",
            "ours",
            base_j.to_str().unwrap(),
            ours_j.to_str().unwrap(),
            theirs_j.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&m_ours), 0, "ours stderr: {}", stderr_str(&m_ours));
    assert!(stdout_str(&m_ours).contains("// keep") && stdout_str(&m_ours).contains("\"x\": 2"));

    let m_theirs = run_cli(
        &[
            "merge",
            "--strategy",
            "theirs",
            base_j.to_str().unwrap(),
            ours_j.to_str().unwrap(),
            theirs_j.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(
        code_of(&m_theirs),
        0,
        "theirs stderr: {}",
        stderr_str(&m_theirs)
    );
    assert!(
        stdout_str(&m_theirs).contains("// keep") && stdout_str(&m_theirs).contains("\"x\": 3")
    );

    let m_mark = run_cli(
        &[
            "merge",
            "--strategy",
            "conflict-markers",
            base_j.to_str().unwrap(),
            ours_j.to_str().unwrap(),
            theirs_j.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&m_mark), 1, "conflict-markers expected exit 1");
    let mark_out = stdout_str(&m_mark);
    assert!(
        mark_out.contains("<<<<<<<")
            && mark_out.contains("=======")
            && mark_out.contains(">>>>>>>"),
        "{mark_out}"
    );
}

#[test]
fn cli_facts_policy_preserve_drop_strict() {
    let dir = TempDir::new("facts-policy");
    let y_comment = dir.write("with_comment.yaml", "# top comment\na: 1\n");
    let y_plain = dir.write("plain.yaml", "a: 1\n");
    let jc_comment = dir.write("c.jsonc", "{\n  // note\n  \"a\": 1\n}\n");

    let keep = run_cli(
        &[
            "fmt",
            "--facts-policy",
            "preserve",
            "--to",
            "yaml",
            y_comment.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&keep), 0, "preserve stderr: {}", stderr_str(&keep));
    assert!(
        stdout_str(&keep).contains("# top comment"),
        "{}",
        stdout_str(&keep)
    );

    let drop_y = run_cli(
        &[
            "fmt",
            "--facts-policy",
            "drop",
            "--to",
            "yaml",
            y_comment.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&drop_y), 0, "drop stderr: {}", stderr_str(&drop_y));
    assert!(
        !stdout_str(&drop_y).contains("# top comment"),
        "{}",
        stdout_str(&drop_y)
    );

    let drop_j = run_cli(
        &[
            "fmt",
            "--facts-policy",
            "drop",
            "--to",
            "json",
            "-c",
            y_comment.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(
        code_of(&drop_j),
        0,
        "drop->json stderr: {}",
        stderr_str(&drop_j)
    );
    assert_eq!(stdout_str(&drop_j), "{\"a\":1}\n");

    let strict_fail = run_cli(
        &[
            "fmt",
            "--facts-policy",
            "strict",
            "--to",
            "json",
            y_comment.to_str().unwrap(),
        ],
        None,
    );
    assert_ne!(
        code_of(&strict_fail),
        0,
        "strict should reject dropped comment"
    );
    assert!(
        stderr_str(&strict_fail).contains("--facts-policy strict"),
        "{}",
        stderr_str(&strict_fail)
    );

    let strict_ok = run_cli(
        &[
            "fmt",
            "--facts-policy",
            "strict",
            "--to",
            "yaml",
            y_plain.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(
        code_of(&strict_ok),
        0,
        "strict yaml->yaml stderr: {}",
        stderr_str(&strict_ok)
    );

    let plain_json = dir.write("plain.json", "{\"a\":1}\n");
    let strict_json_ok = run_cli(
        &[
            "fmt",
            "--facts-policy",
            "strict",
            "--to",
            "json",
            "-c",
            plain_json.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(
        code_of(&strict_json_ok),
        0,
        "strict json->json stderr: {}",
        stderr_str(&strict_json_ok)
    );
    assert_eq!(stdout_str(&strict_json_ok), "{\"a\":1}\n");

    let edit_strict = run_cli(
        &[
            "edit",
            "--facts-policy",
            "strict",
            "--to",
            "json",
            ".a = 2",
            jc_comment.to_str().unwrap(),
        ],
        None,
    );
    assert_ne!(
        code_of(&edit_strict),
        0,
        "edit strict should reject dropped JSONC comment"
    );
    assert!(
        stderr_str(&edit_strict).contains("--facts-policy strict"),
        "{}",
        stderr_str(&edit_strict)
    );
}

#[test]
fn ndjson_large_u64_table_conversion_and_tsv_error_format() {
    use stury::{FormatId, WriteOptions};

    let ndjson = b"{\"a\":18446744073709551615}\n{\"a\":1}\n";
    let wo = WriteOptions::default();

    let csv = stury::convert(ndjson, FormatId::Ndjson, FormatId::Csv, &wo).expect("ndjson->csv");
    assert_eq!(
        std::str::from_utf8(&csv).unwrap(),
        "a\n18446744073709551615\n1\n"
    );

    for target in [
        FormatId::Parquet,
        FormatId::ArrowIpc,
        FormatId::Xlsx,
        FormatId::Ods,
    ] {
        let out = stury::convert(ndjson, FormatId::Ndjson, target, &wo)
            .unwrap_or_else(|e| panic!("ndjson->{target}: {e}"));
        stury::validate(&out, target).unwrap_or_else(|e| panic!("validate {target}: {e}"));
        if matches!(target, FormatId::Parquet | FormatId::ArrowIpc) {
            let round = stury::convert(&out, target, FormatId::Csv, &wo).expect("roundtrip csv");
            assert_eq!(
                std::str::from_utf8(&round).unwrap(),
                "a\n18446744073709551615\n1\n",
                "roundtrip via {target}"
            );
        }
    }

    let tsv_err = stury::validate(b"a\tb\n\"unterminated", FormatId::Tsv).unwrap_err();
    assert_eq!(tsv_err.format(), Some(FormatId::Tsv));
}

#[test]
fn facts_policy_refuse_enforced_across_tree_writers_and_tree_to_batch() {
    use stury::formats::dispatch::{ReadOptions, with_doc_tape};
    use stury::formats::make_tree_writer;
    use stury::model::SourceError;
    use stury::{FactsPolicy, FormatId, WriteOptions};

    let refuse = WriteOptions {
        facts_policy: FactsPolicy::Refuse,
        ..WriteOptions::default()
    };

    assert!(
        stury::convert(b"# cmt\na = 1\n", FormatId::Toml, FormatId::Csv, &refuse).is_err(),
        "Toml(comment) -> Csv under FactsPolicy::Refuse must fail"
    );
    assert!(
        stury::convert(b"# cmt\na: 1\n", FormatId::Yaml, FormatId::Parquet, &refuse).is_err(),
        "Yaml(comment) -> Parquet under FactsPolicy::Refuse must fail"
    );

    // Direct make_tree_writer enforces FactsPolicy::Refuse across all tree writers.
    let ro = ReadOptions {
        preserve_facts: true,
        ..Default::default()
    };
    for target in [
        FormatId::Json,
        FormatId::Ndjson,
        FormatId::Cbor,
        FormatId::MsgPack,
    ] {
        let res =
            with_doc_tape::<(), SourceError>(b"# cmt\na = 1\n", FormatId::Toml, &ro, |t, fa| {
                let mut w = make_tree_writer(target, refuse.clone()).unwrap();
                let mut out = Vec::new();
                assert!(
                    w.write_tree(t, fa, &mut out).is_err(),
                    "direct make_tree_writer({target}) must refuse dropped comments"
                );
                Ok(())
            });
        assert!(res.is_ok());
    }

    // Native comment targets still succeed when comments are supported.
    with_doc_tape::<(), SourceError>(b"# cmt\na = 1\n", FormatId::Toml, &ro, |t, fa| {
        let mut w = make_tree_writer(FormatId::Toml, refuse.clone()).unwrap();
        let mut out = Vec::new();
        w.write_tree(t, fa, &mut out).unwrap();
        w.finish(&mut out).unwrap();
        assert!(std::str::from_utf8(&out).unwrap().contains("# cmt"));
        Ok(())
    })
    .unwrap();
}

#[test]
fn cli_fmt_tabular_streaming_and_typed_scalar_tables() {
    let dir = TempDir::new("fmt-tabular");
    let csv_bytes = "id,name,amt\n1,alice,10\n2,bob,20\n";
    let csv_f = dir.write("sales.csv", csv_bytes);

    // 1. Streaming CSV -> Parquet -> CSV preserves exact tabular output.
    let pq_out = run_cli(&["fmt", "--to", "parquet", csv_f.to_str().unwrap()], None);
    assert_eq!(code_of(&pq_out), 0, "csv->pq: {}", stderr_str(&pq_out));
    let pq_f = dir.write("sales.parquet", &pq_out.stdout);
    let back_csv = run_cli(&["fmt", "--to", "csv", pq_f.to_str().unwrap()], None);
    assert_eq!(code_of(&back_csv), 0, "pq->csv: {}", stderr_str(&back_csv));
    assert_eq!(stdout_str(&back_csv), csv_bytes);

    // 2. XLSX & ODS -> CSV route through native READ_TABLE, never JSON blob.
    for (ext, fmt_name) in [("xlsx", "xlsx"), ("ods", "ods")] {
        let sh = run_cli(&["fmt", "--to", fmt_name, csv_f.to_str().unwrap()], None);
        assert_eq!(code_of(&sh), 0, "csv->{ext}: {}", stderr_str(&sh));
        let sh_f = dir.write(&format!("sales.{ext}"), &sh.stdout);
        let sh_csv = run_cli(&["fmt", "--to", "csv", sh_f.to_str().unwrap()], None);
        assert_eq!(code_of(&sh_csv), 0, "{ext}->csv: {}", stderr_str(&sh_csv));
        assert_eq!(stdout_str(&sh_csv), csv_bytes, "{ext} -> csv corrupted");
    }

    // 3. JSON array -> Parquet/Arrow/Xlsx/Ods via fmt, --jq, and --sq preserves real column types.
    let rows_f = dir.write(
        "rows.json",
        r#"[{"id":1,"name":"alice"},{"id":2,"name":"bob"}]"#,
    );
    for (ext, target) in [
        ("parquet", "parquet"),
        ("arrow", "arrow"),
        ("xlsx", "xlsx"),
        ("ods", "ods"),
    ] {
        let fmt_out = run_cli(&["fmt", "--to", target, rows_f.to_str().unwrap()], None);
        assert_eq!(
            code_of(&fmt_out),
            0,
            "fmt->{target}: {}",
            stderr_str(&fmt_out)
        );
        let out_f = dir.write(&format!("fmt_rows.{ext}"), &fmt_out.stdout);
        let sql = run_cli(
            &[
                "--sql",
                "SELECT id, name FROM _ ORDER BY id",
                "--to",
                "csv",
                out_f.to_str().unwrap(),
            ],
            None,
        );
        assert_eq!(code_of(&sql), 0, "sql {target}: {}", stderr_str(&sql));
        assert_eq!(
            stdout_str(&sql),
            "id,name\n1,alice\n2,bob\n",
            "fmt->{target}"
        );

        let jq_out = run_cli(
            &["--jq", "--to", target, ".[]", rows_f.to_str().unwrap()],
            None,
        );
        assert_eq!(code_of(&jq_out), 0, "jq->{target}: {}", stderr_str(&jq_out));
        let jq_f = dir.write(&format!("jq_rows.{ext}"), &jq_out.stdout);
        let jq_sql = run_cli(
            &[
                "--sql",
                "SELECT id, name FROM _ ORDER BY id",
                "--to",
                "csv",
                jq_f.to_str().unwrap(),
            ],
            None,
        );
        assert_eq!(
            code_of(&jq_sql),
            0,
            "jq sql {target}: {}",
            stderr_str(&jq_sql)
        );
        assert_eq!(
            stdout_str(&jq_sql),
            "id,name\n1,alice\n2,bob\n",
            "jq->{target}"
        );
    }
}

#[test]
fn cli_facts_policy_multi_doc_guard_and_multi_doc_diff() {
    let dir = TempDir::new("multidoc-guards");
    let nd1 = dir.write("a.ndjson", "{\"a\":1}\n{\"a\":2}\n");
    let nd2 = dir.write("b.ndjson", "{\"a\":1}\n{\"a\":3}\n");

    // 1. MULTI_DOC guard rejects single-doc non-JSON targets uniformly, while `--to json` wraps into an array.
    for policy in ["preserve", "drop", "strict"] {
        let to_toml = run_cli(
            &[
                "fmt",
                "--facts-policy",
                policy,
                "--from",
                "ndjson",
                "--to",
                "toml",
                nd1.to_str().unwrap(),
            ],
            None,
        );
        assert_ne!(
            code_of(&to_toml),
            0,
            "expected multi-doc rejection for policy={policy} to=toml, got stdout={}",
            stdout_str(&to_toml)
        );

        let to_json = run_cli(
            &[
                "fmt",
                "-c",
                "--facts-policy",
                policy,
                "--from",
                "ndjson",
                "--to",
                "json",
                nd1.to_str().unwrap(),
            ],
            None,
        );
        assert_eq!(
            code_of(&to_json),
            0,
            "expected multi-doc JSON array for policy={policy}, stderr={}",
            stderr_str(&to_json)
        );
        assert_eq!(stdout_str(&to_json), "[{\"a\":1},{\"a\":2}]\n");
    }

    // 2. --facts-policy strict rejects TOML comments -> CSV.
    let toml_cmt = dir.write("cmt.toml", "# header\na = 1\n");
    let strict_csv = run_cli(
        &[
            "fmt",
            "--facts-policy",
            "strict",
            "--to",
            "csv",
            toml_cmt.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&strict_csv), 5);
    assert!(
        stderr_str(&strict_csv).contains("--facts-policy strict"),
        "{}",
        stderr_str(&strict_csv)
    );

    // 3. Multi-doc `stury diff` works on NDJSON, YAML, RFC 7464, CBOR, and MsgPack.
    let nd_diff = run_cli(
        &["diff", nd1.to_str().unwrap(), nd2.to_str().unwrap()],
        None,
    );
    assert_eq!(
        code_of(&nd_diff),
        1,
        "ndjson diff stderr: {}",
        stderr_str(&nd_diff)
    );
    assert!(
        stdout_str(&nd_diff).contains("/1/a"),
        "{}",
        stdout_str(&nd_diff)
    );

    let nd_patch = run_cli(
        &[
            "diff",
            "--emit-patch",
            nd1.to_str().unwrap(),
            nd2.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(
        code_of(&nd_patch),
        1,
        "ndjson patch stderr: {}",
        stderr_str(&nd_patch)
    );
    assert!(
        stdout_str(&nd_patch).contains("\"/1/a\""),
        "{}",
        stdout_str(&nd_patch)
    );

    let nd_eq = run_cli(
        &["diff", nd1.to_str().unwrap(), nd1.to_str().unwrap()],
        None,
    );
    assert_eq!(code_of(&nd_eq), 0);

    let y1 = dir.write("a.yaml", "---\na: 1\n---\nb: 2\n");
    let y2 = dir.write("b.yaml", "---\na: 1\n---\nb: 9\n");
    let y_diff = run_cli(&["diff", y1.to_str().unwrap(), y2.to_str().unwrap()], None);
    assert_eq!(
        code_of(&y_diff),
        1,
        "yaml multi-doc diff: {}",
        stderr_str(&y_diff)
    );

    let r1 = dir.write("a.json-seq", "\x1e{\"k\":1}\n\x1e{\"k\":2}\n");
    let r2 = dir.write("b.json-seq", "\x1e{\"k\":1}\n\x1e{\"k\":9}\n");
    let r_diff = run_cli(
        &[
            "diff",
            "--from",
            "json-seq",
            r1.to_str().unwrap(),
            r2.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&r_diff), 1, "rfc7464 diff: {}", stderr_str(&r_diff));

    for fmt_name in ["cbor", "msgpack"] {
        let b1 = run_cli(&["fmt", "--to", fmt_name, nd1.to_str().unwrap()], None);
        let b2 = run_cli(&["fmt", "--to", fmt_name, nd2.to_str().unwrap()], None);
        assert_eq!(code_of(&b1), 0);
        assert_eq!(code_of(&b2), 0);
        let f1 = dir.write(&format!("a.{fmt_name}"), &b1.stdout);
        let f2 = dir.write(&format!("b.{fmt_name}"), &b2.stdout);
        let bd = run_cli(
            &[
                "diff",
                "--from",
                fmt_name,
                f1.to_str().unwrap(),
                f2.to_str().unwrap(),
            ],
            None,
        );
        assert_eq!(
            code_of(&bd),
            1,
            "{fmt_name} multi-doc diff: {}",
            stderr_str(&bd)
        );
    }

    // 4. `stury edit . --to yaml ed.xml` succeeds cleanly.
    let ed_xml = dir.write("ed.xml", "<root><a>1</a><b>hi</b></root>");
    let xml_yaml = run_cli(
        &["edit", ".", "--to", "yaml", ed_xml.to_str().unwrap()],
        None,
    );
    assert_eq!(
        code_of(&xml_yaml),
        0,
        "edit xml->yaml: {}",
        stderr_str(&xml_yaml)
    );
    assert!(
        stdout_str(&xml_yaml).contains("hi"),
        "{}",
        stdout_str(&xml_yaml)
    );
}

#[test]
fn cli_html_css_raw_output_toml_jq_and_config_merge_add() {
    let dir = TempDir::new("html-toml-merge");

    // 1. `-r --from html --css` unwraps elements to raw text matching explicit `text{}`.
    let html = dir.write(
        "page.html",
        "<!doctype html><html><body><article class=\"card\"><h3>Service Card 00000</h3></article><article class=\"card\"><h3>Service Card 00001</h3></article></body></html>",
    );
    let raw_css = run_cli(
        &[
            "-r",
            "--from",
            "html",
            "--css",
            "article.card > h3",
            html.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&raw_css), 0, "stderr: {}", stderr_str(&raw_css));
    assert_eq!(
        stdout_str(&raw_css),
        "Service Card 00000\nService Card 00001\n"
    );

    let json_css = run_cli(
        &[
            "--from",
            "html",
            "--css",
            "article.card > h3",
            html.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&json_css), 0);
    assert!(
        stdout_str(&json_css).contains("\"tag\": \"h3\""),
        "{}",
        stdout_str(&json_css)
    );

    // 2. Zero-copy TOML `--jq -c` query.
    let toml_f = dir.write(
        "items.toml",
        "[[items]]\nname = \"alpha\"\nactive = true\n[[items]]\nname = \"beta\"\nactive = false\n[[items]]\nname = \"gamma\"\nactive = true\n",
    );
    let toml_jq = run_cli(
        &[
            "--from",
            "toml",
            "--jq",
            "-c",
            ".items[] | select(.active) | .name",
            toml_f.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&toml_jq), 0, "stderr: {}", stderr_str(&toml_jq));
    assert_eq!(stdout_str(&toml_jq), "\"alpha\"\n\"gamma\"\n");

    // 3. `stury merge` adding keys on TOML & HCL via CLI.
    let bt = dir.write("b.toml", "a = 1\n");
    let ot = dir.write("o.toml", "a = 10\n");
    let tt = dir.write("t.toml", "a = 1\nc = 3\n");
    let mt = run_cli(
        &[
            "merge",
            bt.to_str().unwrap(),
            ot.to_str().unwrap(),
            tt.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&mt), 0, "toml merge stderr: {}", stderr_str(&mt));
    assert!(
        stdout_str(&mt).contains("a = 10") && stdout_str(&mt).contains("c = 3"),
        "{}",
        stdout_str(&mt)
    );

    let bh = dir.write("b.hcl", "a = 1\n");
    let oh = dir.write("o.hcl", "a = 10\n");
    let th = dir.write("t.hcl", "a = 1\nc = 3\n");
    let mh = run_cli(
        &[
            "merge",
            bh.to_str().unwrap(),
            oh.to_str().unwrap(),
            th.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&mh), 0, "hcl merge stderr: {}", stderr_str(&mh));
    assert!(
        stdout_str(&mh).contains("a = 10") && stdout_str(&mh).contains("c = 3"),
        "{}",
        stdout_str(&mh)
    );
}

#[test]
fn cli_strict_root_comments_toml_aot_merge_and_wide_uint_conversion() {
    let dir = TempDir::new("polish_cfg_ops");

    // 1. `--facts-policy strict --to toml|hcl` preserves root comments from Lua and JSONC.
    let lua_f = dir.write("root.lua", "-- leading comment\nreturn { a = 1 }\n");
    let jsonc_f = dir.write("root.jsonc", "// leading comment\n{\"a\": 1}\n");
    for src in [&lua_f, &jsonc_f] {
        for to in ["toml", "hcl"] {
            let out = run_cli(
                &[
                    "fmt",
                    "--facts-policy",
                    "strict",
                    "--to",
                    to,
                    src.to_str().unwrap(),
                ],
                None,
            );
            assert_eq!(
                code_of(&out),
                0,
                "fmt {:?} -> {to} stderr: {}",
                src,
                stderr_str(&out)
            );
            let s = stdout_str(&out);
            assert!(
                s.contains("leading comment") && s.contains("a = 1"),
                "missing root comment in {to}:\n{s}"
            );
        }
    }

    // 2. `stury merge` on TOML `[[items]]` (keyed and unkeyed).
    let kb = dir.write("kb.toml", "[[items]]\nid = 1\nv = 10\n");
    let ko = dir.write("ko.toml", "[[items]]\nid = 1\nv = 20\n");
    let kt = dir.write("kt.toml", "[[items]]\nid = 1\nv = 10\nextra = 30\n");
    let km = run_cli(
        &[
            "merge",
            "--key",
            "id",
            kb.to_str().unwrap(),
            ko.to_str().unwrap(),
            kt.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&km), 0, "keyed merge stderr: {}", stderr_str(&km));
    let kms = stdout_str(&km);
    assert!(
        kms.contains("v = 20") && kms.contains("extra = 30"),
        "keyed merge output:\n{kms}"
    );

    let ub = dir.write("ub.toml", "root = 1\n[[items]]\na = 1\n");
    let uo = dir.write("uo.toml", "root = 2\n[[items]]\na = 1\n");
    let ut = dir.write("ut.toml", "root = 1\n[[items]]\na = 1\nb = 2\n");
    let um = run_cli(
        &[
            "merge",
            ub.to_str().unwrap(),
            uo.to_str().unwrap(),
            ut.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&um), 0, "unkeyed merge stderr: {}", stderr_str(&um));
    let ums = stdout_str(&um);
    assert!(
        ums.contains("root = 2") && ums.contains("a = 1") && ums.contains("b = 2"),
        "unkeyed merge output:\n{ums}"
    );

    // 3. JSON array mixing `u64 > i64::MAX` and `i64` converts losslessly to tabular targets.
    let u64_json = dir.write(
        "u64_arr.json",
        "[{\"a\":18446744073709551615},{\"a\":1},{\"a\":-5}]\n",
    );
    let csv_direct = run_cli(&["fmt", "--to", "csv", u64_json.to_str().unwrap()], None);
    assert_eq!(
        code_of(&csv_direct),
        0,
        "stderr: {}",
        stderr_str(&csv_direct)
    );
    assert_eq!(stdout_str(&csv_direct), "a\n18446744073709551615\n1\n-5\n");

    for target in ["parquet", "arrow", "xlsx", "ods"] {
        let conv = run_cli(&["fmt", "--to", target, u64_json.to_str().unwrap()], None);
        assert_eq!(
            code_of(&conv),
            0,
            "fmt json -> {target} stderr: {}",
            stderr_str(&conv)
        );
        let out_file = dir.write(&format!("out.{target}"), &conv.stdout);
        let back = run_cli(&["fmt", "--to", "csv", out_file.to_str().unwrap()], None);
        assert_eq!(
            code_of(&back),
            0,
            "fmt {target} -> csv stderr: {}",
            stderr_str(&back)
        );
        let csv_out = stdout_str(&back);
        if matches!(target, "parquet" | "arrow") {
            assert_eq!(
                csv_out, "a\n18446744073709551615\n1\n-5\n",
                "lossy {target} round-trip:\n{csv_out}"
            );
        } else {
            let lines: Vec<&str> = csv_out.lines().collect();
            assert_eq!(lines.len(), 4, "dropped rows in {target}:\n{csv_out}");
            assert_eq!(lines[0], "a");
            assert!(
                lines[1].starts_with("1844674407370955"),
                "bad u64 in {target}:\n{csv_out}"
            );
            assert_eq!(lines[2], "1");
            assert_eq!(lines[3], "-5");
        }
    }

    // Mixed `u64 > i64::MAX` + `f64` widens cleanly to float without dropping rows.
    let u64_f64_json = dir.write(
        "u64_f64.json",
        "[{\"a\":18446744073709551615},{\"a\":1.5}]\n",
    );
    let c2 = run_cli(
        &["fmt", "--to", "parquet", u64_f64_json.to_str().unwrap()],
        None,
    );
    assert_eq!(code_of(&c2), 0, "stderr: {}", stderr_str(&c2));
    let pq_f64 = dir.write("u64_f64.parquet", &c2.stdout);
    let b2 = run_cli(&["fmt", "--to", "csv", pq_f64.to_str().unwrap()], None);
    assert_eq!(code_of(&b2), 0, "stderr: {}", stderr_str(&b2));
    assert!(stdout_str(&b2).contains("1.5"), "{}", stdout_str(&b2));
}

#[test]
fn cli_diff_rejects_in_place_with_usage_error() {
    let dir = TempDir::new("diff-in-place");
    let a = dir.write("a.json", "{\"x\":1}\n");
    let b = dir.write("b.json", "{\"x\":2}\n");
    for flag in ["-i", "--in-place"] {
        let out = run_cli(
            &["diff", flag, a.to_str().unwrap(), b.to_str().unwrap()],
            None,
        );
        assert_eq!(
            code_of(&out),
            2,
            "diff {flag} must exit 2, got {} stderr: {}",
            code_of(&out),
            stderr_str(&out)
        );
        assert!(
            stderr_str(&out).contains("--in-place"),
            "stderr: {}",
            stderr_str(&out)
        );
    }
    assert_eq!(fs::read_to_string(&a).unwrap(), "{\"x\":1}\n");
    assert_eq!(fs::read_to_string(&b).unwrap(), "{\"x\":2}\n");
}

fn make_gzip(raw: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; zlib_rs::compress_bound(raw.len()).saturating_add(64)];
    let (written, rc) = zlib_rs::compress_slice(
        &mut out,
        raw,
        zlib_rs::DeflateConfig {
            window_bits: 16 + 15,
            ..zlib_rs::DeflateConfig::default()
        },
    );
    assert_eq!(rc, zlib_rs::ReturnCode::Ok);
    written.to_vec()
}

fn make_lz4_frame_uncompressed_and_compressed(raw: &[u8]) -> Vec<u8> {
    // Valid LZ4 Frame: magic + FLG(v01, B.Indep=1) + BD(64KB) + HC + compressed block + EndMark.
    let mut frame = vec![0x04, 0x22, 0x4D, 0x18, 0x60, 0x40, 0x82];
    if !raw.is_empty() {
        // Encode raw as a single literal-only LZ4 block (works for any small payload).
        let mut blk = Vec::new();
        let mut rem = raw.len();
        if rem < 15 {
            blk.push((rem as u8) << 4);
        } else {
            blk.push(0xF0);
            rem -= 15;
            while rem >= 255 {
                blk.push(255);
                rem -= 255;
            }
            blk.push(rem as u8);
        }
        blk.extend_from_slice(raw);
        frame.extend_from_slice(&(blk.len() as u32).to_le_bytes());
        frame.extend_from_slice(&blk);
    }
    frame.extend_from_slice(&0u32.to_le_bytes());
    frame
}

fn encode_utf16(s: &str, be: bool, bom: bool) -> Vec<u8> {
    let mut out = Vec::new();
    if bom {
        out.extend_from_slice(if be { &[0xFE, 0xFF] } else { &[0xFF, 0xFE] });
    }
    for u in s.encode_utf16() {
        out.extend_from_slice(&if be { u.to_be_bytes() } else { u.to_le_bytes() });
    }
    out
}

fn encode_utf32(s: &str, be: bool, bom: bool) -> Vec<u8> {
    let mut out = Vec::new();
    if bom {
        out.extend_from_slice(if be {
            &[0x00, 0x00, 0xFE, 0xFF]
        } else {
            &[0xFF, 0xFE, 0x00, 0x00]
        });
    }
    for ch in s.chars() {
        let cp = ch as u32;
        out.extend_from_slice(&if be {
            cp.to_be_bytes()
        } else {
            cp.to_le_bytes()
        });
    }
    out
}

#[test]
fn cli_transparent_decompression_and_utf16_utf32_transcoding() {
    let dir = TempDir::new("decomp-tx");
    let json_bytes = br#"{"user":"ada","score":42}"#;
    let ndjson_bytes = b"{\"k\":1}\n{\"k\":2}\n";

    // Gzip file (.json.gz + .ndjson.gz suffix stripping) and piped gzip stdin.
    let gz_json = dir.write("sample.json.gz", make_gzip(json_bytes));
    let out_gz = run_cli(&["--jq", "-r", ".user", gz_json.to_str().unwrap()], None);
    assert_eq!(code_of(&out_gz), 0, "stderr: {}", stderr_str(&out_gz));
    assert_eq!(stdout_str(&out_gz), "ada\n");

    let gz_nd = dir.write("rows.ndjson.gz", make_gzip(ndjson_bytes));
    let out_nd = run_cli(&["--jq", ".k", gz_nd.to_str().unwrap()], None);
    assert_eq!(code_of(&out_nd), 0, "stderr: {}", stderr_str(&out_nd));
    assert_eq!(stdout_str(&out_nd), "1\n2\n");

    let gz_stdin = run_cli(&["--jq", ".score"], Some(&make_gzip(json_bytes)));
    assert_eq!(code_of(&gz_stdin), 0, "stderr: {}", stderr_str(&gz_stdin));
    assert_eq!(stdout_str(&gz_stdin), "42\n");

    // Zstd file (.json.zst) and piped zstd stdin.
    #[cfg(all(feature = "io-zstd-c", not(target_family = "wasm")))]
    {
        let zst_bytes = zstd::bulk::compress(json_bytes, 1).unwrap();
        let zst_file = dir.write("sample.json.zst", &zst_bytes);
        let out_zst = run_cli(&["--jq", "-r", ".user", zst_file.to_str().unwrap()], None);
        assert_eq!(code_of(&out_zst), 0, "stderr: {}", stderr_str(&out_zst));
        assert_eq!(stdout_str(&out_zst), "ada\n");

        let zst_stdin = run_cli(&["--jq", ".score"], Some(&zst_bytes));
        assert_eq!(code_of(&zst_stdin), 0, "stderr: {}", stderr_str(&zst_stdin));
        assert_eq!(stdout_str(&zst_stdin), "42\n");
    }

    // LZ4 frame file (.json.lz4) and piped lz4 stdin.
    let lz4_bytes = make_lz4_frame_uncompressed_and_compressed(json_bytes);
    let lz4_file = dir.write("sample.json.lz4", &lz4_bytes);
    let out_lz4 = run_cli(&["--jq", "-r", ".user", lz4_file.to_str().unwrap()], None);
    assert_eq!(code_of(&out_lz4), 0, "stderr: {}", stderr_str(&out_lz4));
    assert_eq!(stdout_str(&out_lz4), "ada\n");

    let lz4_stdin = run_cli(&["--jq", ".score"], Some(&lz4_bytes));
    assert_eq!(code_of(&lz4_stdin), 0, "stderr: {}", stderr_str(&lz4_stdin));
    assert_eq!(stdout_str(&lz4_stdin), "42\n");

    // Decompression memory cap rejects oversized expanded payload cleanly with exit 5.
    let big_json = format!("{{\"s\":\"{}\"}}", "a".repeat(32_768));
    let bomb_gz = dir.write("bomb.json.gz", make_gzip(big_json.as_bytes()));
    let capped = run_cli(
        &[
            "--max-memory",
            "1024",
            "--jq",
            ".",
            bomb_gz.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&capped), 5, "stderr: {}", stderr_str(&capped));

    // UTF-16LE/BE & UTF-32LE/BE transparent transcoding (files, stdin, and gzipped UTF-16LE).
    let text = "{\"city\":\"Zürich\",\"n\":7}\n";
    for (name, bytes) in [
        ("u16le.json", encode_utf16(text, false, true)),
        ("u16be.json", encode_utf16(text, true, true)),
        ("u32le.json", encode_utf32(text, false, true)),
        ("u32be.json", encode_utf32(text, true, true)),
    ] {
        let p = dir.write(name, &bytes);
        let q = run_cli(&["--jq", "-r", ".city", p.to_str().unwrap()], None);
        assert_eq!(code_of(&q), 0, "{name} stderr: {}", stderr_str(&q));
        assert_eq!(stdout_str(&q), "Zürich\n", "{name}");

        let q_in = run_cli(&["--jq", ".n"], Some(&bytes));
        assert_eq!(
            code_of(&q_in),
            0,
            "{name} stdin stderr: {}",
            stderr_str(&q_in)
        );
        assert_eq!(stdout_str(&q_in), "7\n", "{name} stdin");
    }

    let gz_u16 = dir.write("combo.json.gz", make_gzip(&encode_utf16(text, false, true)));
    let combo = run_cli(&["--jq", "-r", ".city", gz_u16.to_str().unwrap()], None);
    assert_eq!(code_of(&combo), 0, "stderr: {}", stderr_str(&combo));
    assert_eq!(stdout_str(&combo), "Zürich\n");
}

#[test]
fn cli_fmt_jsonc_json5_preserves_comments_and_multidoc_to_json_array() {
    let dir = TempDir::new("fmt-jsonc-multi");

    // `stury fmt` and `stury fmt -i` preserve comments in JSONC & JSON5.
    let jc = dir.write(
        "cfg.jsonc",
        "// top comment\n{\"a\":1,/* inline */\"b\":2}\n",
    );
    let fmt_jc = run_cli(&["fmt", jc.to_str().unwrap()], None);
    assert_eq!(code_of(&fmt_jc), 0, "stderr: {}", stderr_str(&fmt_jc));
    let s_jc = stdout_str(&fmt_jc);
    assert!(
        s_jc.contains("// top comment") && s_jc.contains("/* inline */"),
        "{s_jc}"
    );

    let fmt_jc_i = run_cli(&["fmt", "-i", jc.to_str().unwrap()], None);
    assert_eq!(code_of(&fmt_jc_i), 0, "stderr: {}", stderr_str(&fmt_jc_i));
    let on_disk = fs::read_to_string(&jc).unwrap();
    assert!(
        on_disk.contains("// top comment") && on_disk.contains("/* inline */"),
        "{on_disk}"
    );
    // Formatted file passes `stury fmt --check` idempotently.
    let chk = run_cli(&["fmt", "--check", jc.to_str().unwrap()], None);
    assert_eq!(code_of(&chk), 0, "stderr: {}", stderr_str(&chk));

    let j5 = dir.write("cfg.json5", "// header\n{key: 'val', num: 0x10,}\n");
    let fmt_j5 = run_cli(&["fmt", j5.to_str().unwrap()], None);
    assert_eq!(code_of(&fmt_j5), 0, "stderr: {}", stderr_str(&fmt_j5));
    let s_j5 = stdout_str(&fmt_j5);
    assert!(
        s_j5.contains("// header") && s_j5.contains("'val'"),
        "{s_j5}"
    );

    // Multi-doc streams convert cleanly to a valid JSON array under `stury fmt --to json`.
    let nd = dir.write("docs.ndjson", "{\"a\":1}\n{\"a\":2}\n");
    let nd_json = run_cli(&["fmt", "-c", "--to", "json", nd.to_str().unwrap()], None);
    assert_eq!(code_of(&nd_json), 0, "stderr: {}", stderr_str(&nd_json));
    assert_eq!(stdout_str(&nd_json), "[{\"a\":1},{\"a\":2}]\n");

    let ym = dir.write("docs.yaml", "---\na: 1\n---\na: 2\n");
    let ym_json = run_cli(&["fmt", "-c", "--to", "json", ym.to_str().unwrap()], None);
    assert_eq!(code_of(&ym_json), 0, "stderr: {}", stderr_str(&ym_json));
    assert_eq!(stdout_str(&ym_json), "[{\"a\":1},{\"a\":2}]\n");

    // INI supports `--tab` via `CapFlags::WRITE_PRETTY`.
    let ini = dir.write("a.ini", "[sec]\nk = v\n");
    let ini_tab = run_cli(&["fmt", "--tab", ini.to_str().unwrap()], None);
    assert_eq!(code_of(&ini_tab), 0, "stderr: {}", stderr_str(&ini_tab));
}

#[test]
fn cli_nav_peg_batch_outputs_and_empty_stream_tables() {
    let dir = TempDir::new("nav-peg-batch");
    let items = dir.write(
        "items.json",
        r#"{"items":[{"id":1,"name":"a"},{"id":2,"name":"b"}]}"#,
    );

    // JSONPath -> CSV and Parquet.
    let jp_csv = run_cli(
        &[
            "--jsonpath",
            "--to",
            "csv",
            "$.items[*]",
            items.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&jp_csv), 0, "stderr: {}", stderr_str(&jp_csv));
    assert_eq!(stdout_str(&jp_csv), "id,name\n1,a\n2,b\n");

    let pq_path = dir.path("nav.parquet");
    let jp_pq = run_cli(
        &[
            "--jsonpath",
            "--to",
            "parquet",
            "-o",
            pq_path.to_str().unwrap(),
            "$.items[*]",
            items.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&jp_pq), 0, "stderr: {}", stderr_str(&jp_pq));
    assert!(fs::read(&pq_path).unwrap().starts_with(b"PAR1"));

    // XPath -> CSV and CSS -> Arrow IPC.
    let xml = dir.write("doc.xml", "<root><item>x</item><item>y</item></root>");
    let xp_csv = run_cli(
        &[
            "--xpath",
            "--to",
            "csv",
            "//item/text()",
            xml.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&xp_csv), 0, "stderr: {}", stderr_str(&xp_csv));
    assert_eq!(stdout_str(&xp_csv), "value\nx\ny\n");

    let html = dir.write("p.html", "<div><p>one</p><p>two</p></div>");
    let css_arrow = run_cli(
        &["--css", "--to", "arrow", "p text{}", html.to_str().unwrap()],
        None,
    );
    assert_eq!(code_of(&css_arrow), 0, "stderr: {}", stderr_str(&css_arrow));
    assert!(css_arrow.stdout.starts_with(b"ARROW1\0\0"));

    // PEG -> CSV.
    let peg_in = dir.write("kv.txt", "host=db01");
    let peg_csv = run_cli(
        &[
            "--peg",
            "--to",
            "csv",
            "main <- { k: [a-z]+ '=' v: [a-z0-9]+ }",
            peg_in.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&peg_csv), 0, "stderr: {}", stderr_str(&peg_csv));
    assert_eq!(stdout_str(&peg_csv), "k,v\nhost,db01\n");

    // Empty streams emit valid Arrow/XLSX/ODS/CSV and cleanly error (exit 5) on 0-column Parquet.
    let empty_arrow = run_cli(&["--jq", "-n", "--to", "arrow", "empty"], None);
    assert_eq!(
        code_of(&empty_arrow),
        0,
        "stderr: {}",
        stderr_str(&empty_arrow)
    );
    assert!(empty_arrow.stdout.starts_with(b"ARROW1\0\0"));
    assert!(empty_arrow.stdout.ends_with(b"ARROW1"));

    for fmt in ["xlsx", "ods"] {
        let empty_sh = run_cli(&["--jq", "-n", "--to", fmt, "empty"], None);
        assert_eq!(
            code_of(&empty_sh),
            0,
            "{fmt} stderr: {}",
            stderr_str(&empty_sh)
        );
        assert!(
            empty_sh.stdout.starts_with(b"PK\x03\x04"),
            "{fmt} must emit valid ZIP"
        );
    }

    let empty_csv = run_cli(&["--jq", "-n", "--to", "csv", "empty"], None);
    assert_eq!(code_of(&empty_csv), 0, "stderr: {}", stderr_str(&empty_csv));
    assert!(empty_csv.stdout.is_empty());

    let empty_pq = run_cli(&["--jq", "-n", "--to", "parquet", "empty"], None);
    assert_eq!(code_of(&empty_pq), 5, "stderr: {}", stderr_str(&empty_pq));
    assert!(empty_pq.stdout.is_empty());
}

#[test]
fn cli_ux_limits_crlf_raw_input_and_tty_guards() {
    let dir = TempDir::new("ux-guards");

    // `-R` strips both `\r\n` and `\n`.
    let crlf = run_cli(
        &["--jq", "-R", "-c", "."],
        Some(b"alpha\r\nbeta\r\ngamma\n"),
    );
    assert_eq!(code_of(&crlf), 0, "stderr: {}", stderr_str(&crlf));
    assert_eq!(stdout_str(&crlf), "\"alpha\"\n\"beta\"\n\"gamma\"\n");

    // `--max-depth` and `--max-nodes` enforced consistently across validate, fmt, and query.
    let deep_yaml = dir.write("deep.yaml", "a:\n  b:\n    c: 1\n");
    let v_depth = run_cli(
        &["validate", "--max-depth", "2", deep_yaml.to_str().unwrap()],
        None,
    );
    assert_eq!(code_of(&v_depth), 5, "stderr: {}", stderr_str(&v_depth));
    let f_depth = run_cli(
        &["fmt", "--max-depth", "2", deep_yaml.to_str().unwrap()],
        None,
    );
    assert_eq!(code_of(&f_depth), 5, "stderr: {}", stderr_str(&f_depth));
    let q_depth = run_cli(
        &["--jq", "--max-depth", "2", ".", deep_yaml.to_str().unwrap()],
        None,
    );
    assert_eq!(code_of(&q_depth), 5, "stderr: {}", stderr_str(&q_depth));

    let many_json = dir.write("many.json", r#"{"a":1,"b":2,"c":3,"d":4}"#);
    let v_nodes = run_cli(
        &["validate", "--max-nodes", "4", many_json.to_str().unwrap()],
        None,
    );
    assert_eq!(code_of(&v_nodes), 5, "stderr: {}", stderr_str(&v_nodes));
    let f_nodes = run_cli(
        &["fmt", "--max-nodes", "4", many_json.to_str().unwrap()],
        None,
    );
    assert_eq!(code_of(&f_nodes), 5, "stderr: {}", stderr_str(&f_nodes));
    let q_nodes = run_cli(
        &["--jq", "--max-nodes", "4", ".", many_json.to_str().unwrap()],
        None,
    );
    assert_eq!(code_of(&q_nodes), 5, "stderr: {}", stderr_str(&q_nodes));

    // Real PTY tests on Unix: binary stdout refusal (exit 2) + `--force` override + TTY stdin refusal on `check`/`fmt`.
    #[cfg(unix)]
    if Command::new("python3")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
    {
        let py_pty = |args: &[&str]| -> (i32, String) {
            let py = r#"
import os, pty, select, subprocess, sys
m, s = pty.openpty()
p = subprocess.Popen(sys.argv[1:], stdin=s, stdout=s, stderr=s, close_fds=True)
os.close(s)
buf = bytearray()
while True:
    r, _, _ = select.select([m], [], [], 5.0)
    if not r:
        p.kill()
        break
    try:
        chunk = os.read(m, 4096)
        if not chunk:
            break
        buf.extend(chunk)
    except OSError:
        break
os.close(m)
rc = p.wait(timeout=5)
sys.stdout.buffer.write(f"{rc}\n".encode() + buf)
"#;
            let mut cmd = Command::new("python3");
            cmd.arg("-c").arg(py).arg(bin()).args(args);
            let out = cmd.output().expect("python3 pty harness");
            let text = String::from_utf8_lossy(&out.stdout).into_owned();
            let (code_s, body) = text.split_once('\n').unwrap_or(("-1", ""));
            (code_s.trim().parse().unwrap_or(-1), body.to_owned())
        };

        let sample = dir.write("s.json", "{\"a\":1}\n");
        let (rc_bin, msg_bin) = py_pty(&["fmt", "--to", "cbor", sample.to_str().unwrap()]);
        assert_eq!(rc_bin, 2, "binary stdout to TTY must exit 2: {msg_bin}");
        assert!(
            msg_bin.contains("--output") && msg_bin.contains("--force"),
            "{msg_bin}"
        );

        let (rc_force, msg_force) =
            py_pty(&["fmt", "--force", "--to", "cbor", sample.to_str().unwrap()]);
        assert_eq!(
            rc_force, 0,
            "binary stdout with --force must succeed: {msg_force}"
        );

        let (rc_chk, msg_chk) = py_pty(&["check"]);
        assert_eq!(
            rc_chk, 2,
            "check with no files on TTY stdin must exit 2: {msg_chk}"
        );

        let (rc_fmt, msg_fmt) = py_pty(&["fmt"]);
        assert_eq!(
            rc_fmt, 2,
            "fmt with no files on TTY stdin must exit 2: {msg_fmt}"
        );
    }
}

#[test]
fn explain_ux_polish_contracts() {
    let dir = TempDir::new("explain_ux_polish");
    let nd = dir.write("a.ndjson", "{\"a\":1,\"b\":2}\n{\"a\":3,\"b\":4}\n");
    let nd2 = dir.write("b.ndjson", "{\"a\":5,\"b\":6}\n");
    let js = dir.write("doc.json", "{\"a\":1,\"b\":2}\n");
    let csv = dir.write("sales.csv", "id,amt,dept\n1,10,eng\n2,25,ops\n");
    let nd_s = nd.to_str().unwrap();
    let nd2_s = nd2.to_str().unwrap();
    let js_s = js.to_str().unwrap();
    let csv_s = csv.to_str().unwrap();

    // 1. `--jq --explain` reports ACTUAL runtime route & exact `hybrid_skipped=` reason.
    for (args, expected_skip) in [
        (
            vec![
                "--jq",
                "--explain",
                "-c",
                "-s",
                "select(.a > 0) | {b}",
                nd_s,
            ],
            "slurp",
        ),
        (
            vec![
                "--jq",
                "--explain",
                "-c",
                "-R",
                "select(.a > 0) | {b}",
                nd_s,
            ],
            "raw-input",
        ),
        (
            vec![
                "--jq",
                "--explain",
                "-c",
                "--stream",
                "select(.a > 0) | {b}",
                nd_s,
            ],
            "stream",
        ),
        (
            vec!["--jq", "--explain", "select(.a > 0) | {b}", nd_s],
            "pretty-output",
        ),
        (
            vec!["--jq", "--explain", "-c", "-r", ".a", nd_s],
            "raw-output",
        ),
        (
            vec![
                "--jq",
                "--explain",
                "-c",
                "-C",
                "select(.a > 0) | {b}",
                nd_s,
            ],
            "color-output",
        ),
        (
            vec![
                "--jq",
                "--explain",
                "-c",
                "select(.a > 0) | {b}",
                nd_s,
                nd2_s,
            ],
            "multi-file",
        ),
        (
            vec!["--jq", "--explain", "-c", "select(.a > 0) | {b}", js_s],
            "non-tabular-format",
        ),
    ] {
        let out = run_cli(&args, None);
        assert_eq!(code_of(&out), 0, "args={args:?} err={}", stderr_str(&out));
        let err = stderr_str(&out);
        assert!(err.contains("mode=jq-vm"), "args={args:?} err={err}");
        assert!(
            err.contains(&format!("hybrid_skipped={expected_skip}")),
            "expected hybrid_skipped={expected_skip} for {args:?}, got:\n{err}"
        );
        assert!(
            !err.contains("mode=hybrid-columnar-prefix")
                && !err.contains("== jq Columnar Prefix =="),
            "must not claim hybrid route when skipped for {args:?}:\n{err}"
        );
    }

    // 2. Columnar-lowering decline reasons on `--jq` and `--sq`.
    for (flt, why) in [
        ("..", "recursive-descent"),
        ("def f: .; f", "closure-or-def"),
        (".a = 1", "update-assignment"),
        ("{(.k): .v}", "dynamic-key"),
    ] {
        let out = run_cli(&["--jq", "--explain", "-c", flt, nd_s], None);
        assert_eq!(code_of(&out), 0, "flt={flt} err={}", stderr_str(&out));
        let err = stderr_str(&out);
        assert!(
            err.contains(&format!("mode=jq-vm reason={why} instructions=")),
            "expected reason={why} for `{flt}`, got:\n{err}"
        );
    }
    let sq_doc = run_cli(&["--sq", "--explain", "input.x + 1"], Some(br#"{"x":1}"#));
    assert!(
        stderr_str(&sq_doc).contains("mode=jq-vm reason=document-root"),
        "{}",
        stderr_str(&sq_doc)
    );
    let sq_no_tbl = run_cli(
        &["--sq", "--explain", "for r in input { yield r.x }"],
        Some(br#"{"x":1}"#),
    );
    assert!(
        stderr_str(&sq_no_tbl).contains("mode=jq-vm reason=no-tabular-schema"),
        "{}",
        stderr_str(&sq_no_tbl)
    );
    let sq_def = run_cli(
        &[
            "--sq",
            "--explain",
            "def f(x) = x + 1; for r in input { yield r.id }",
            csv_s,
        ],
        None,
    );
    assert!(
        stderr_str(&sq_def).contains("mode=jq-vm reason=closure-or-def"),
        "{}",
        stderr_str(&sq_def)
    );

    // 3. `--sql --explain` and relational `--sq --explain` print `== Optimizer Stats ==`.
    let sql_ex = run_cli(
        &[
            "--sql",
            "--explain",
            "SELECT id FROM input WHERE amt >= 10",
            csv_s,
        ],
        None,
    );
    assert_eq!(code_of(&sql_ex), 0, "{}", stderr_str(&sql_ex));
    let sql_err = stderr_str(&sql_ex);
    assert!(sql_err.contains("== Logical Plan =="), "{sql_err}");
    assert!(
        sql_err.contains("== Optimized Physical Plan =="),
        "{sql_err}"
    );
    assert!(sql_err.contains("== Optimizer Stats =="), "{sql_err}");
    assert!(sql_err.contains("predicates_pushed="), "{sql_err}");

    let sq_rel = run_cli(
        &[
            "--sq",
            "--explain",
            "for r in input { where r.amt >= 10; yield { id: r.id } }",
            csv_s,
        ],
        None,
    );
    assert_eq!(code_of(&sq_rel), 0, "{}", stderr_str(&sq_rel));
    assert!(
        stderr_str(&sq_rel).contains("== Optimizer Stats =="),
        "{}",
        stderr_str(&sq_rel)
    );

    // 4. Readable `NavPlan` formatting (`--css`, `--jsonpath`, `--xpath`) without raw Debug dumps.
    for (flag, query, expected_strategy, expected_step) in [
        (
            "--css",
            "div > p.intro",
            "strategy=BitParallelAsta",
            "Descendant::div",
        ),
        (
            "--css",
            "div:has(> span)",
            "strategy=SiblingFold",
            "has(Child:",
        ),
        (
            "--xpath",
            "//a/ancestor::b",
            "strategy=GrustStaircase",
            "Ancestor::b",
        ),
        (
            "--jsonpath",
            "$.items[*]",
            "strategy=Eval",
            "Child::key(\"items\")",
        ),
    ] {
        let out = run_cli(&[flag, "--explain", query], None);
        assert_eq!(code_of(&out), 0, "flag={flag} err={}", stderr_str(&out));
        let err = stderr_str(&out);
        assert!(
            err.contains(expected_strategy),
            "expected {expected_strategy} for {flag} `{query}`:\n{err}"
        );
        assert!(
            err.contains(expected_step),
            "expected {expected_step} for {flag} `{query}`:\n{err}"
        );
        assert!(
            !err.contains("NavPlan {")
                && !err.contains("NameTest {")
                && !err.contains("Step { axis:"),
            "raw Debug dump leaked for {flag} `{query}`:\n{err}"
        );
    }

    // 5. `--sql --explain-analyze` clearly distinguishes per-operator CPU time vs total wall time.
    let sql_ea = run_cli(
        &[
            "--sql",
            "--explain-analyze",
            "--to",
            "ndjson",
            "SELECT id FROM input WHERE amt >= 10",
            csv_s,
        ],
        None,
    );
    assert_eq!(code_of(&sql_ea), 0, "{}", stderr_str(&sql_ea));
    let ea_err = stderr_str(&sql_ea);
    assert!(ea_err.contains("== Execution Profile =="), "{ea_err}");
    assert!(ea_err.contains("CPU Time"), "{ea_err}");
    assert!(
        ea_err.contains("(wall; summed operator CPU time:"),
        "{ea_err}"
    );
}

#[test]
fn cli_safety_atomic_output_color_guard_compressed_in_place_and_flag_matrix() {
    let dir = TempDir::new("cli-safety");

    // 1. Lazy atomic `-o a.json a.json` overwrites safely without 0-byte wipe.
    let f = dir.write("a.json", "{\"b\":2,\"a\":1}\n");
    let fs = f.to_str().unwrap();
    let self_out = run_cli(&["fmt", "-S", "-c", "-o", fs, fs], None);
    assert_eq!(code_of(&self_out), 0, "stderr={}", stderr_str(&self_out));
    assert_eq!(std::fs::read_to_string(&f).unwrap(), "{\"a\":1,\"b\":2}\n");

    // 2. Parse error with `-o existing.json` must NOT truncate `existing.json`.
    let keep = dir.write("keep.json", "{\"preserved\":true}\n");
    let bad = dir.write("bad.json", "{broken");
    let fail_out = run_cli(
        &["fmt", "-o", keep.to_str().unwrap(), bad.to_str().unwrap()],
        None,
    );
    assert_eq!(code_of(&fail_out), 5);
    assert_eq!(
        std::fs::read_to_string(&keep).unwrap(),
        "{\"preserved\":true}\n"
    );

    // 3. Strict merge conflict with `-o existing.json` must NOT truncate target.
    let base = dir.write("base.json", "{\"x\":1}\n");
    let ours = dir.write("ours.json", "{\"x\":2}\n");
    let theirs = dir.write("theirs.json", "{\"x\":3}\n");
    let m_out = run_cli(
        &[
            "merge",
            "-o",
            keep.to_str().unwrap(),
            base.to_str().unwrap(),
            ours.to_str().unwrap(),
            theirs.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&m_out), 1);
    let m_err = stderr_str(&m_out);
    assert!(m_err.contains("modify/modify"), "{m_err}");
    assert!(
        m_err.contains("base:") && m_err.contains("ours:") && m_err.contains("theirs:"),
        "{m_err}"
    );
    assert_eq!(
        std::fs::read_to_string(&keep).unwrap(),
        "{\"preserved\":true}\n"
    );

    // 4. `fmt -i -C` and `fmt --check -C` force color=false (no ANSI written; clean exits 0).
    let clean = dir.write("clean.json", "{\n  \"a\": 1\n}\n");
    let chk_c = run_cli(&["fmt", "--check", "-C", clean.to_str().unwrap()], None);
    assert_eq!(code_of(&chk_c), 0, "stderr={}", stderr_str(&chk_c));
    let dirty = dir.write("dirty.json", "{\"a\":1}\n");
    let chk_d = run_cli(&["fmt", "--check", "-C", dirty.to_str().unwrap()], None);
    assert_eq!(code_of(&chk_d), 1);
    assert!(
        stderr_str(&chk_d).contains("would reformat:"),
        "{}",
        stderr_str(&chk_d)
    );
    let ip_c = run_cli(&["fmt", "-i", "-C", dirty.to_str().unwrap()], None);
    assert_eq!(code_of(&ip_c), 0, "stderr={}", stderr_str(&ip_c));
    let after = std::fs::read_to_string(&dirty).unwrap();
    assert!(
        !after.contains('\x1b'),
        "ANSI leaked into -i file: {after:?}"
    );
    assert_eq!(after, "{\n  \"a\": 1\n}\n");

    // 5. Refuse `--in-place` on compressed `.gz` files in fmt/edit/patch/merge (exit 2 + hint).
    let gz_bytes = make_gzip(b"{\"a\":1}\n");
    let gz_path = dir.write("comp.json.gz", &gz_bytes);
    let gzs = gz_path.to_str().unwrap();
    for argv in [
        vec!["fmt", "-i", gzs],
        vec!["edit", "-i", ".a = 2", gzs],
        vec![
            "patch",
            "-i",
            "[{\"op\":\"replace\",\"path\":\"/a\",\"value\":2}]",
            gzs,
        ],
        vec!["merge", "-i", gzs, gzs, gzs],
    ] {
        let out = run_cli(&argv, None);
        assert_eq!(
            code_of(&out),
            2,
            "argv={argv:?} stderr={}",
            stderr_str(&out)
        );
        assert!(
            stderr_str(&out).contains("(use -o FILE)"),
            "argv={argv:?} stderr={}",
            stderr_str(&out)
        );
    }

    // 6. Flag-vs-subcommand validation matrix (exit 2).
    let csv_a = dir.write("a.csv", "id,v\n1,a\n");
    let csv_b = dir.write("b.csv", "id,v\n1,b\n");
    let csv_c = dir.write("c.csv", "id,v\n1,c\n");
    for argv in [
        vec![
            "merge",
            "--check",
            base.to_str().unwrap(),
            ours.to_str().unwrap(),
            theirs.to_str().unwrap(),
        ],
        vec![
            "diff",
            "--check",
            base.to_str().unwrap(),
            ours.to_str().unwrap(),
        ],
        vec!["validate", "-i", base.to_str().unwrap()],
        vec![
            "validate",
            "-o",
            keep.to_str().unwrap(),
            base.to_str().unwrap(),
        ],
        vec!["validate", "--check", base.to_str().unwrap()],
        vec![
            "fmt",
            "--to",
            "parquet",
            csv_a.to_str().unwrap(),
            csv_b.to_str().unwrap(),
        ],
        vec![
            "diff",
            "--key",
            "a,b",
            base.to_str().unwrap(),
            ours.to_str().unwrap(),
        ],
        vec![
            "merge",
            "--key",
            "a,b",
            base.to_str().unwrap(),
            ours.to_str().unwrap(),
            theirs.to_str().unwrap(),
        ],
        vec![
            "merge",
            "--strategy",
            "conflict-markers",
            csv_a.to_str().unwrap(),
            csv_b.to_str().unwrap(),
            csv_c.to_str().unwrap(),
        ],
    ] {
        let out = run_cli(&argv, None);
        assert_eq!(
            code_of(&out),
            2,
            "expected exit 2 for {argv:?}, got stderr={}",
            stderr_str(&out)
        );
    }

    // 7. Fast-fail with hints on unsupported containers (bzip2, xz, OLE2 .xls, generic ZIP).
    let bz = dir.write("x.bz2", b"BZh91AY&SY\x00\x00\x00\x01");
    assert_eq!(
        code_of(&run_cli(&["validate", bz.to_str().unwrap()], None)),
        5
    );
    let xz = dir.write("x.xz", b"\xFD7zXZ\x00\x00\x04\xE6\xD6\xB4F");
    assert_eq!(
        code_of(&run_cli(&["validate", xz.to_str().unwrap()], None)),
        5
    );
    let xls = dir.write(
        "old.xls",
        b"\xD0\xCF\x11\xE0\xA1\xB1\x1A\xE1\x00\x00\x00\x00",
    );
    let xls_out = run_cli(&["validate", xls.to_str().unwrap()], None);
    assert_eq!(code_of(&xls_out), 5);
    assert!(
        stderr_str(&xls_out).contains(".xls"),
        "{}",
        stderr_str(&xls_out)
    );
}

#[test]
fn cli_streaming_patch_union_sql_inspect_table_and_ux_polish() {
    let dir = TempDir::new("cli-ux");

    // 1. `diff --emit-patch` -> `stury patch` round-trip preserving comments on JSONC.
    let jc_old = dir.write("cfg.jsonc", "// keep comment\n{\"a\": 1, \"b\": 2}\n");
    let jc_new = dir.write("cfg_new.json", "{\"a\": 10, \"c\": 3}\n");
    let dp = run_cli(
        &[
            "diff",
            "--emit-patch",
            jc_old.to_str().unwrap(),
            jc_new.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&dp), 1, "stderr={}", stderr_str(&dp));
    let patch_file = dir.write("changes.patch.json", &dp.stdout);
    let patched = run_cli(
        &[
            "patch",
            patch_file.to_str().unwrap(),
            jc_old.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&patched), 0, "stderr={}", stderr_str(&patched));
    let ps = stdout_str(&patched);
    assert!(
        ps.contains("// keep comment") && ps.contains("10") && ps.contains("\"c\""),
        "{ps}"
    );

    // 2. Multi-file `--sql` with `--with-filename` and `--sql -r` 1-col scalar unwrapping.
    let c1 = dir.write("p1.csv", "id,name\n1,alice\n");
    let c2 = dir.write("p2.csv", "id,name\n2,bob\n");
    let msql = run_cli(
        &[
            "--sql",
            "--with-filename",
            "-c",
            "SELECT id, name, _filename FROM _ ORDER BY id",
            c1.to_str().unwrap(),
            c2.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&msql), 0, "stderr={}", stderr_str(&msql));
    let msql_s = stdout_str(&msql);
    assert!(
        msql_s.contains("alice") && msql_s.contains("p1.csv"),
        "{msql_s}"
    );
    assert!(
        msql_s.contains("bob") && msql_s.contains("p2.csv"),
        "{msql_s}"
    );

    let sql_raw = run_cli(
        &[
            "--sql",
            "-r",
            "SELECT name FROM _ ORDER BY id",
            c1.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&sql_raw), 0, "stderr={}", stderr_str(&sql_raw));
    assert_eq!(stdout_str(&sql_raw), "alice\n");

    // 3. `--table` aligned rendering + `stury inspect` on Parquet & CSV.
    let tbl_out = run_cli(
        &[
            "--sql",
            "--table",
            "SELECT id, name FROM _ ORDER BY id",
            c1.to_str().unwrap(),
            c2.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&tbl_out), 0, "stderr={}", stderr_str(&tbl_out));
    let ts = stdout_str(&tbl_out);
    assert!(
        ts.contains("alice") && ts.contains("bob") && ts.contains("(2 rows)"),
        "{ts}"
    );

    let pq = dir.path("out.parquet");
    let nd = dir.write(
        "rows.ndjson",
        "{\"id\":1,\"k\":\"a\"}\n{\"id\":2,\"k\":\"b\"}\n",
    );
    let fmt_pq = run_cli(
        &[
            "fmt",
            "--to",
            "parquet",
            "-o",
            pq.to_str().unwrap(),
            nd.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&fmt_pq), 0, "stderr={}", stderr_str(&fmt_pq));
    let insp = run_cli(&["inspect", "-c", pq.to_str().unwrap()], None);
    assert_eq!(code_of(&insp), 0, "stderr={}", stderr_str(&insp));
    let ins = stdout_str(&insp);
    assert!(
        ins.contains("\"format\":\"parquet\"")
            && ins.contains("\"rows\":2")
            && ins.contains("\"row_groups\":1"),
        "{ins}"
    );

    // 4. `--sheet` and `--eval-formulas` on XLSX.
    use stury::formats::sheet::{
        CellData, CellValue, SheetData, SheetFormat, WorkbookData, write_xlsx_workbook,
    };
    let mut s1 = SheetData::new("Summary");
    s1.set(0, 0, CellData::value(CellValue::Str("k".into())));
    s1.set(1, 0, CellData::value(CellValue::Int(1)));
    let mut s2 = SheetData::new("Calc");
    s2.set(0, 0, CellData::value(CellValue::Str("val".into())));
    s2.set(1, 0, CellData::formula("6*7", CellValue::Int(0)));
    let wb = WorkbookData {
        format: SheetFormat::Xlsx,
        sheets: vec![s1, s2],
        date_1904: false,
    };
    let xlsx_p = dir.write("book.xlsx", write_xlsx_workbook(&wb).unwrap());
    let xlsx_q = run_cli(
        &[
            "--sql",
            "-r",
            "--sheet",
            "Calc",
            "--eval-formulas",
            "SELECT val FROM _",
            xlsx_p.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&xlsx_q), 0, "stderr={}", stderr_str(&xlsx_q));
    assert_eq!(stdout_str(&xlsx_q).trim(), "42");
    let xlsx_insp = run_cli(&["inspect", "-c", xlsx_p.to_str().unwrap()], None);
    assert_eq!(code_of(&xlsx_insp), 0, "stderr={}", stderr_str(&xlsx_insp));
    assert!(stdout_str(&xlsx_insp).contains("\"sheet_count\":2"));

    // 5. `--expand-env` on Dotenv, CSV `--comment` & `--all-strings`, `--from toml:1.0`, `--to arrow:stream`.
    let env_f = dir.write("app.env", "BASE=hello\nGREET=${BASE}_world\n");
    let env_out = run_cli(
        &[
            "--jq",
            "-r",
            "--expand-env",
            ".GREET",
            env_f.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&env_out), 0, "stderr={}", stderr_str(&env_out));
    assert_eq!(stdout_str(&env_out), "hello_world\n");

    let csv_cm = dir.write("cm.csv", "# comment\nid,zip\n1,00123\n");
    let csv_out = run_cli(
        &[
            "--sql",
            "-c",
            "--comment",
            "#",
            "--all-strings",
            "SELECT zip FROM _",
            csv_cm.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&csv_out), 0, "stderr={}", stderr_str(&csv_out));
    assert!(
        stdout_str(&csv_out).contains("\"00123\""),
        "{}",
        stdout_str(&csv_out)
    );

    // TOML 1.0 rejects multiline inline tables, while default 1.1 accepts them.
    let toml11 = dir.write("t11.toml", "a = {\n  x = 1,\n}\n");
    assert_eq!(
        code_of(&run_cli(&["validate", toml11.to_str().unwrap()], None)),
        0
    );
    assert_eq!(
        code_of(&run_cli(
            &["validate", "--from", "toml:1.0", toml11.to_str().unwrap()],
            None
        )),
        5
    );

    let arr_s = run_cli(&["fmt", "--to", "arrow:stream", c1.to_str().unwrap()], None);
    assert_eq!(code_of(&arr_s), 0, "stderr={}", stderr_str(&arr_s));
    assert!(
        !arr_s.stdout.starts_with(b"ARROW1"),
        "stream framing must not start with ARROW1"
    );

    // 6. `--peg -R` line-by-line streaming.
    let peg_r = run_cli(
        &["--peg", "-R", "-c", "main <- k:[a-z]+ '=' v:[0-9]+:int"],
        Some(b"foo=1\nbar=2\n"),
    );
    assert_eq!(code_of(&peg_r), 0, "stderr={}", stderr_str(&peg_r));
    assert_eq!(
        stdout_str(&peg_r),
        "{\"k\":\"foo\",\"v\":1}\n{\"k\":\"bar\",\"v\":2}\n"
    );

    // 7. CSS `table{}` HTML table-to-rows extraction.
    let html_tbl = b"<table><thead><tr><th>Name</th><th>Age</th></tr></thead><tbody><tr><td>Ada</td><td>36</td></tr><tr><td>Bob</td><td>40</td></tr></tbody></table>";
    let css_tbl = run_cli(
        &["--css", "--from", "html", "-c", "table table{}"],
        Some(html_tbl),
    );
    assert_eq!(code_of(&css_tbl), 0, "stderr={}", stderr_str(&css_tbl));
    let ctbl_s = stdout_str(&css_tbl);
    assert!(
        ctbl_s.contains("{\"Name\":\"Ada\",\"Age\":\"36\"}")
            && ctbl_s.contains("{\"Name\":\"Bob\",\"Age\":\"40\"}"),
        "{ctbl_s}"
    );

    // 8. `edit --diff`, `."quoted"`, negative index `[-1]`, `--create`, and path-aware `did_you_mean`.
    let ed_f = dir.write("ed.json", "{\"a.b\": [1, 2], \"name\": \"old\"}\n");
    let ed_diff = run_cli(
        &[
            "edit",
            "--diff",
            ".\"a.b\"[-1] = 99",
            ed_f.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&ed_diff), 1, "stderr={}", stderr_str(&ed_diff));
    let eds = stdout_str(&ed_diff);
    assert!(
        eds.contains("---") && eds.contains("+++") && eds.contains("99"),
        "{eds}"
    );

    let ed_create = run_cli(
        &["edit", "--create", ".extra = true", ed_f.to_str().unwrap()],
        None,
    );
    assert_eq!(code_of(&ed_create), 0, "stderr={}", stderr_str(&ed_create));
    assert!(stdout_str(&ed_create).contains("\"extra\": true"));

    let ed_typo = run_cli(&["edit", ".naem = \"x\"", ed_f.to_str().unwrap()], None);
    assert_eq!(code_of(&ed_typo), 5);
    assert!(
        stderr_str(&ed_typo).contains("did you mean 'name'"),
        "{}",
        stderr_str(&ed_typo)
    );

    // 9. `--facts-policy warn`, `diff --stat` + removed values, batch `validate`, cross-dialect hints, XML xmlns hint, per-subcommand `--help`.
    let jc_warn = dir.write("w.jsonc", "// hi\n{\"a\": 1}\n");
    let fw = run_cli(
        &[
            "fmt",
            "--to",
            "json",
            "--facts-policy",
            "warn",
            jc_warn.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&fw), 0, "stderr={}", stderr_str(&fw));
    assert!(stderr_str(&fw).contains("comment"), "{}", stderr_str(&fw));

    let d1 = dir.write("d1.json", "{\"keep\":1,\"gone\":42}\n");
    let d2 = dir.write("d2.json", "{\"keep\":1,\"added\":9}\n");
    let dstat = run_cli(
        &["diff", "--stat", d1.to_str().unwrap(), d2.to_str().unwrap()],
        None,
    );
    assert_eq!(code_of(&dstat), 1);
    let ds = stdout_str(&dstat);
    assert!(
        ds.contains("- /gone: 42") && ds.contains("+1 added, -1 removed"),
        "{ds}"
    );

    let bad1 = dir.write("bad1.json", "{\"a\": bad}");
    let bad2 = dir.write("bad2.json", "{\"b\": [1,]}");
    let batch_v = run_cli(
        &["validate", bad1.to_str().unwrap(), bad2.to_str().unwrap()],
        None,
    );
    assert_eq!(code_of(&batch_v), 5);
    let bv_err = stderr_str(&batch_v);
    assert!(
        bv_err.contains("bad1.json") && bv_err.contains("bad2.json") && bv_err.contains(" | "),
        "{bv_err}"
    );

    let sq_hint = run_cli(&["SELECT * FROM _", c1.to_str().unwrap()], None);
    assert_eq!(code_of(&sq_hint), 3);
    assert!(
        stderr_str(&sq_hint).contains("--sql"),
        "{}",
        stderr_str(&sq_hint)
    );

    let xml_ns = b"<root xmlns=\"http://example.com/ns\"><item>hi</item></root>";
    let x_zero = run_cli(&["--xpath", "--from", "xml", "//item"], Some(xml_ns));
    assert_eq!(code_of(&x_zero), 0);
    assert!(
        stderr_str(&x_zero).contains("--xpath-ns"),
        "{}",
        stderr_str(&x_zero)
    );

    let sub_h = run_cli(&["edit", "--help"], None);
    assert_eq!(code_of(&sub_h), 0);
    assert!(
        stdout_str(&sub_h).contains("EDIT GRAMMAR"),
        "{}",
        stdout_str(&sub_h)
    );

    let bad_flag = run_cli(&["--compct-output"], None);
    assert_eq!(code_of(&bad_flag), 2);
    assert!(
        stderr_str(&bad_flag).contains("--compact-output"),
        "{}",
        stderr_str(&bad_flag)
    );
}

#[test]
fn cli_audit_subwave_b_p0_p1_p2_regressions() {
    let dir = TempDir::new("cli-subwave-b");

    // P0-1: `--sql` / relational `sq` writing `-o` to an EXISTING file must flush & commit atomically.
    let src_csv = dir.write("in.csv", "id,name\n1,alice\n2,bob\n");
    let existing_csv = dir.write("out.csv", "stale,data\n");
    let sql_ov = run_cli(
        &[
            "--sql",
            "--to",
            "csv",
            "-o",
            existing_csv.to_str().unwrap(),
            "SELECT id, name FROM _ ORDER BY id",
            src_csv.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&sql_ov), 0, "stderr={}", stderr_str(&sql_ov));
    let written_csv = fs::read_to_string(&existing_csv).unwrap();
    assert!(
        written_csv.contains("1,alice")
            && written_csv.contains("2,bob")
            && !written_csv.contains("stale"),
        "P0-1 stale output: {written_csv}"
    );

    let existing_nd = dir.write("out.ndjson", "{\"stale\":true}\n");
    let sq_ov = run_cli(
        &[
            "--to",
            "ndjson",
            "-o",
            existing_nd.to_str().unwrap(),
            "for r in input { where r.id == 2; yield { id: r.id, name: r.name } }",
            src_csv.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&sq_ov), 0, "stderr={}", stderr_str(&sq_ov));
    let written_nd = fs::read_to_string(&existing_nd).unwrap();
    assert!(
        written_nd.contains("\"bob\"") && !written_nd.contains("stale"),
        "P0-1 sq stale output: {written_nd}"
    );

    // P0-2: Multi-file `-o` must NOT clobber earlier files (and must not commit on later parse failure).
    let j1 = dir.write("m1.json", "{\"k\":1}\n");
    let j2 = dir.write("m2.json", "{\"k\":2}\n");
    let jbad = dir.write("mbad.json", "{bad");
    let multi_out = dir.write("multi.json", "ORIGINAL");
    let fmt_multi = run_cli(
        &[
            "fmt",
            "-c",
            "-o",
            multi_out.to_str().unwrap(),
            j1.to_str().unwrap(),
            j2.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&fmt_multi), 0, "stderr={}", stderr_str(&fmt_multi));
    assert_eq!(
        fs::read_to_string(&multi_out).unwrap(),
        "{\"k\":1}\n{\"k\":2}\n"
    );

    let fmt_fail = run_cli(
        &[
            "fmt",
            "-c",
            "-o",
            multi_out.to_str().unwrap(),
            j1.to_str().unwrap(),
            jbad.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&fmt_fail), 5);
    assert_eq!(
        fs::read_to_string(&multi_out).unwrap(),
        "{\"k\":1}\n{\"k\":2}\n",
        "P0-2 atomic rollback failed"
    );

    let edit_multi_out = dir.path("edit_multi.json");
    let ed_multi = run_cli(
        &[
            "edit",
            ".k = 9",
            "-o",
            edit_multi_out.to_str().unwrap(),
            j1.to_str().unwrap(),
            j2.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&ed_multi), 0, "stderr={}", stderr_str(&ed_multi));
    assert_eq!(
        fs::read_to_string(&edit_multi_out).unwrap(),
        "{\"k\":9}\n{\"k\":9}\n"
    );

    // P0-3: `-o /dev/null` succeeds, and `-o symlink` preserves symlink & target permissions.
    #[cfg(unix)]
    {
        use std::os::unix::fs::{PermissionsExt, symlink};
        let devnull = run_cli(
            &["--jq", "-c", "-o", "/dev/null", "."],
            Some(b"{\"a\":1}\n"),
        );
        assert_eq!(code_of(&devnull), 0, "stderr={}", stderr_str(&devnull));

        let real_f = dir.write("real_target.json", "{\"old\":1}\n");
        fs::set_permissions(&real_f, fs::Permissions::from_mode(0o600)).unwrap();
        let sym_f = dir.path("link_out.json");
        symlink(&real_f, &sym_f).unwrap();
        let sym_run = run_cli(
            &["--jq", "-c", "-o", sym_f.to_str().unwrap(), "."],
            Some(b"{\"new\":2}\n"),
        );
        assert_eq!(code_of(&sym_run), 0, "stderr={}", stderr_str(&sym_run));
        assert!(
            fs::symlink_metadata(&sym_f)
                .unwrap()
                .file_type()
                .is_symlink(),
            "P0-3 symlink was replaced with regular file"
        );
        assert_eq!(fs::read_to_string(&real_f).unwrap(), "{\"new\":2}\n");
        assert_eq!(
            fs::metadata(&real_f).unwrap().permissions().mode() & 0o777,
            0o600,
            "P0-3 target permissions corrupted"
        );
    }

    // P0-4 & P1-8: Streaming `.ndjson.gz` / `.ndjson.zst` / `.ndjson.lz4` enforce `--max-memory`
    // and report exit 5 on corrupt compressed streams.
    let big_nd: Vec<u8> = "{\"a\":1}\n".repeat(4096).into_bytes();
    let gz_p = dir.write("big.ndjson.gz", make_gzip(&big_nd));
    let gz_lim = run_cli(
        &[
            "--jq",
            "--max-memory",
            "1024",
            "-c",
            ".a",
            gz_p.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&gz_lim), 5, "stderr={}", stderr_str(&gz_lim));

    let zst_bytes = zstd::stream::encode_all(big_nd.as_slice(), 1).unwrap();
    let zst_p = dir.write("big.ndjson.zst", &zst_bytes);
    let zst_lim = run_cli(
        &[
            "--jq",
            "--max-memory",
            "1024",
            "-c",
            ".a",
            zst_p.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&zst_lim), 5, "stderr={}", stderr_str(&zst_lim));

    let mut lz4_bytes = Vec::new();
    stury::io::compress::compress_lz4_frame(&big_nd, &mut lz4_bytes).unwrap();
    let lz4_p = dir.write("big.ndjson.lz4", &lz4_bytes);
    let lz4_lim = run_cli(
        &[
            "--jq",
            "--max-memory",
            "1024",
            "-c",
            ".a",
            lz4_p.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&lz4_lim), 5, "stderr={}", stderr_str(&lz4_lim));

    // Corrupt `.ndjson.gz` / `.ndjson.zst` must exit 5 (runtime), not 2 (usage).
    let bad_gz = dir.write(
        "bad.ndjson.gz",
        b"\x1F\x8B\x08\x00\x00\x00\x00\x00\x00\xFFbad!",
    );
    assert_eq!(
        code_of(&run_cli(
            &["--jq", "-c", ".", bad_gz.to_str().unwrap()],
            None
        )),
        5
    );
    let bad_zst = dir.write("bad.ndjson.zst", b"\x28\xB5\x2F\xFD\x00\x00\xFF\xFFbad!");
    assert_eq!(
        code_of(&run_cli(
            &["--jq", "-c", ".", bad_zst.to_str().unwrap()],
            None
        )),
        5
    );

    // P1-5: `fmt --diff -C` must NOT inject ANSI escapes into JSON before diffing.
    let clean_j = dir.write("clean.json", "{\n  \"a\": 1\n}\n");
    let fd_clean = run_cli(&["fmt", "--diff", "-C", clean_j.to_str().unwrap()], None);
    assert_eq!(code_of(&fd_clean), 0, "stdout={}", stdout_str(&fd_clean));
    assert!(stdout_str(&fd_clean).is_empty());

    // P1-6: Default `--sq` & `check --sq` honor `--expand-env` (Dotenv) and `--from toml:1.0`.
    let env_f = dir.write("sq.env", "A=hello\nB=${A}_sq\n");
    let sq_env = run_cli(
        &["-r", "--expand-env", "input.B", env_f.to_str().unwrap()],
        None,
    );
    assert_eq!(code_of(&sq_env), 0, "stderr={}", stderr_str(&sq_env));
    assert_eq!(stdout_str(&sq_env), "hello_sq\n");

    let chk_env = run_cli(
        &[
            "check",
            "--sq",
            "--expand-env",
            "assert input.B == 'hello_sq'",
            env_f.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&chk_env), 0, "stderr={}", stderr_str(&chk_env));

    let t11 = dir.write("sq_t11.toml", "a = {\n  x = 1,\n}\n");
    assert_eq!(
        code_of(&run_cli(
            &["--from", "toml:1.0", "input.a.x", t11.to_str().unwrap()],
            None
        )),
        5
    );
    assert_eq!(
        code_of(&run_cli(
            &[
                "check",
                "--sq",
                "--from",
                "toml:1.0",
                "assert input.a.x == 1",
                t11.to_str().unwrap()
            ],
            None
        )),
        5
    );

    // P1-7: `--sheet` honored on `fmt --to json`, `validate`, and `--jsonpath` for XLSX.
    use stury::formats::sheet::{
        CellData, CellValue, SheetData, SheetFormat, WorkbookData, write_xlsx_workbook,
    };
    let mut sh1 = SheetData::new("First");
    sh1.set(0, 0, CellData::value(CellValue::Str("k".into())));
    sh1.set(1, 0, CellData::value(CellValue::Int(1)));
    let mut sh2 = SheetData::new("Second");
    sh2.set(0, 0, CellData::value(CellValue::Str("v".into())));
    sh2.set(1, 0, CellData::formula("6*7", CellValue::Int(0)));
    let book = dir.write(
        "sheets.xlsx",
        write_xlsx_workbook(&WorkbookData {
            format: SheetFormat::Xlsx,
            sheets: vec![sh1, sh2],
            date_1904: false,
        })
        .unwrap(),
    );
    let fmt_sh2 = run_cli(
        &[
            "fmt",
            "--sheet",
            "Second",
            "--eval-formulas",
            "--to",
            "json",
            "-c",
            book.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&fmt_sh2), 0, "stderr={}", stderr_str(&fmt_sh2));
    let fmt_sh2_s = stdout_str(&fmt_sh2);
    assert!(
        fmt_sh2_s.contains("42") && !fmt_sh2_s.contains("\"k\""),
        "{fmt_sh2_s}"
    );
    assert_eq!(
        code_of(&run_cli(
            &["validate", "--sheet", "Missing", book.to_str().unwrap()],
            None
        )),
        5
    );
    let jp_sh2 = run_cli(
        &[
            "--jsonpath",
            "--sheet",
            "Second",
            "--eval-formulas",
            "-c",
            "$.Second[0].v",
            book.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&jp_sh2), 0, "stderr={}", stderr_str(&jp_sh2));
    assert_eq!(stdout_str(&jp_sh2).trim(), "42");

    // P1-10 & P2s: `diff --key --stat` piped, `diff --table` without `--key`, `diff -o` equal case,
    // `add()` array insert, `--to json --table` conflict, `--peg -R` line number, `inspect` Arrow IPC stream.
    let c1 = dir.write("dk1.csv", "id,v\n1,10\n2,20\n");
    let c2 = dir.write("dk2.csv", "id,v\n1,10\n2,99\n");
    let dk_stat = run_cli(
        &[
            "diff",
            "--key",
            "id",
            "--stat",
            c1.to_str().unwrap(),
            c2.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&dk_stat), 1);
    assert!(
        stdout_str(&dk_stat).contains("~1 modified"),
        "{}",
        stdout_str(&dk_stat)
    );

    let dtbl = run_cli(
        &[
            "diff",
            "--table",
            j1.to_str().unwrap(),
            j2.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&dtbl), 1);
    assert!(
        stdout_str(&dtbl).contains("replace") && stdout_str(&dtbl).contains("(1 row)"),
        "{}",
        stdout_str(&dtbl)
    );

    let diff_stale = dir.write("diff_eq.txt", "STALE");
    let deq = run_cli(
        &[
            "diff",
            "-o",
            diff_stale.to_str().unwrap(),
            j1.to_str().unwrap(),
            j1.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&deq), 0);
    assert_eq!(fs::read_to_string(&diff_stale).unwrap(), "");

    // `add()` array insert vs overwrite.
    let arr_ins = run_cli(&["edit", "add(.[0]; \"x\")"], Some(b"[\"a\", \"b\"]"));
    assert_eq!(code_of(&arr_ins), 0, "stderr={}", stderr_str(&arr_ins));
    assert_eq!(stdout_str(&arr_ins), "[\"x\", \"a\", \"b\"]");
    let arr_end = run_cli(&["edit", "add(.[2]; \"c\")"], Some(b"[\"a\", \"b\"]"));
    assert_eq!(code_of(&arr_end), 0, "stderr={}", stderr_str(&arr_end));
    assert_eq!(stdout_str(&arr_end), "[\"a\", \"b\", \"c\"]");

    // `--to json --table` conflict rejected with exit 2.
    assert_eq!(
        code_of(&run_cli(&["--to", "json", "--table", "."], Some(b"{}"))),
        2
    );
    assert_eq!(
        code_of(&run_cli(&["--table", "--to", "json", "."], Some(b"{}"))),
        2
    );

    // `--peg -R` NoMatch reports accurate file line number.
    let peg_log = dir.write("lines.log", "k=1\nk=2\nbadline\n");
    let peg_err = run_cli(
        &[
            "--peg",
            "-R",
            "main <- { k: [a-z]+ '=' v: [0-9]+:int }",
            peg_log.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&peg_err), 5);
    assert!(
        stderr_str(&peg_err).contains(":3:") && stderr_str(&peg_err).contains(" 3 | badline"),
        "{}",
        stderr_str(&peg_err)
    );

    // `inspect` Arrow IPC stream includes schema columns.
    let arrows_p = dir.path("stream.arrows");
    let to_as = run_cli(
        &[
            "fmt",
            "--to",
            "arrow:stream",
            "-o",
            arrows_p.to_str().unwrap(),
            src_csv.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&to_as), 0, "stderr={}", stderr_str(&to_as));
    let insp_as = run_cli(&["inspect", "-c", arrows_p.to_str().unwrap()], None);
    assert_eq!(code_of(&insp_as), 0, "stderr={}", stderr_str(&insp_as));
    let insp_s = stdout_str(&insp_as);
    assert!(
        insp_s.contains("\"arrow_framing\":\"stream\"")
            && insp_s.contains("\"columns\"")
            && !insp_s.contains("\"name\":\"alice\"")
            && insp_s.contains("\"name\":\"id\""),
        "{insp_s}"
    );
}

#[test]
fn dbsty_cli_lifecycle_sql_sq_inspect_export_and_verify() {
    let dir = TempDir::new("dbsty");
    let db_dir = dir.path("app.dbsty");
    let db_arg = db_dir.to_str().unwrap();
    let db_arg_slash = format!("{db_arg}/");

    // 1. Help & usage error checks.
    let h_db = run_cli(&["help", "db"], None);
    assert_eq!(code_of(&h_db), 0);
    assert!(stdout_str(&h_db).contains("stury db init"));
    let h_db2 = run_cli(&["db", "--help"], None);
    assert_eq!(code_of(&h_db2), 0);
    assert!(stdout_str(&h_db2).contains("stury db verify"));
    assert_eq!(code_of(&run_cli(&["db"], None)), 2);
    let bad_sub = run_cli(&["db", "stauts", db_arg], None);
    assert_eq!(code_of(&bad_sub), 2);
    assert!(
        stderr_str(&bad_sub).contains("status"),
        "expected did-you-mean hint: {}",
        stderr_str(&bad_sub)
    );
    assert_eq!(
        code_of(&run_cli(
            &["--budget-bytes", "4096", "--jq", "."],
            Some(b"1")
        )),
        2
    );

    // 2. Init + duplicate init rejection.
    let init = run_cli(&["db", "init", "-c", db_arg], None);
    assert_eq!(code_of(&init), 0, "stderr={}", stderr_str(&init));
    assert!(stdout_str(&init).contains("\"status\":\"initialized\""));
    assert!(db_dir.join("CURRENT").is_file());
    assert_eq!(code_of(&run_cli(&["db", "init", db_arg], None)), 5);

    // 3. Import CSV -> `users` (creates table) + upsert NDJSON into existing `users`.
    let users_csv = dir.write(
        "users.csv",
        "id,name,dept\n1,alice,eng\n2,bob,ops\n3,carol,eng\n",
    );
    let imp1 = run_cli(
        &[
            "db",
            "import",
            "-c",
            db_arg,
            "users",
            users_csv.to_str().unwrap(),
            "--key",
            "id",
        ],
        None,
    );
    assert_eq!(code_of(&imp1), 0, "stderr={}", stderr_str(&imp1));
    let imp1_s = stdout_str(&imp1);
    assert!(
        imp1_s.contains("\"rows_imported\":3") && imp1_s.contains("\"created_table\":true"),
        "{imp1_s}"
    );

    // Single-table DB supports primary `_` in SQL AND default `sq`!
    let sql_primary = run_cli(
        &["--sql", "-c", "SELECT COUNT(*) AS n FROM _", &db_arg_slash],
        None,
    );
    assert_eq!(
        code_of(&sql_primary),
        0,
        "stderr={}",
        stderr_str(&sql_primary)
    );
    assert_eq!(stdout_str(&sql_primary).trim(), "{\"n\":3}");

    let sq_single = run_cli(
        &[
            "-c",
            "for r in input { where r.id == 2; yield { name: r.name } }",
            &db_arg_slash,
        ],
        None,
    );
    assert_eq!(code_of(&sq_single), 0, "stderr={}", stderr_str(&sq_single));
    assert_eq!(stdout_str(&sq_single).trim(), "{\"name\":\"bob\"}");

    // Upsert/append NDJSON into existing `users`.
    let users_ndj = dir.write(
        "more_users.ndjson",
        "{\"id\":2,\"name\":\"bobby\",\"dept\":\"ops\"}\n{\"id\":4,\"name\":\"dave\",\"dept\":\"sec\"}\n",
    );
    let imp2 = run_cli(
        &[
            "db",
            "import",
            "-c",
            db_arg,
            "users",
            users_ndj.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&imp2), 0, "stderr={}", stderr_str(&imp2));
    assert!(
        stdout_str(&imp2).contains("\"rows_imported\":2")
            && stdout_str(&imp2).contains("\"created_table\":false"),
        "{}",
        stdout_str(&imp2)
    );

    // 4. Import Parquet into second table `orders`.
    let orders_csv = dir.write("orders.csv", "oid,uid,total\n10,1,100\n11,2,250\n12,4,50\n");
    let orders_pq = dir.path("orders.parquet");
    let mk_pq = run_cli(
        &[
            "fmt",
            "--to",
            "parquet",
            "-o",
            orders_pq.to_str().unwrap(),
            orders_csv.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&mk_pq), 0, "stderr={}", stderr_str(&mk_pq));
    let imp3 = run_cli(
        &[
            "db",
            "import",
            "-c",
            db_arg,
            "orders",
            orders_pq.to_str().unwrap(),
            "--key",
            "oid",
        ],
        None,
    );
    assert_eq!(code_of(&imp3), 0, "stderr={}", stderr_str(&imp3));
    assert!(stdout_str(&imp3).contains("\"rows_imported\":3"));

    // 5. SQL queries directly against `.dbsty/` directory (point lookup + multi-table JOIN).
    let sql_pk = run_cli(
        &[
            "--sql",
            "-c",
            "SELECT name, dept FROM users WHERE id = 2",
            &db_arg_slash,
        ],
        None,
    );
    assert_eq!(code_of(&sql_pk), 0, "stderr={}", stderr_str(&sql_pk));
    assert_eq!(
        stdout_str(&sql_pk).trim(),
        "{\"name\":\"bobby\",\"dept\":\"ops\"}"
    );

    let sql_join = run_cli(
        &[
            "--sql",
            "-c",
            "SELECT u.name, o.total FROM users u JOIN orders o ON u.id = o.uid ORDER BY o.oid",
            &db_arg_slash,
        ],
        None,
    );
    assert_eq!(code_of(&sql_join), 0, "stderr={}", stderr_str(&sql_join));
    assert_eq!(
        stdout_str(&sql_join),
        "{\"name\":\"alice\",\"total\":100}\n{\"name\":\"bobby\",\"total\":250}\n{\"name\":\"dave\",\"total\":50}\n"
    );

    // 6. Export to CSV, Parquet, STY, and terminal table.
    let exp_csv = run_cli(&["db", "export", db_arg, "users", "--to", "csv"], None);
    assert_eq!(code_of(&exp_csv), 0, "stderr={}", stderr_str(&exp_csv));
    let csv_s = stdout_str(&exp_csv);
    assert!(
        csv_s.starts_with("id,name,dept\n")
            && csv_s.contains("1,alice,eng")
            && csv_s.contains("2,bobby,ops")
            && csv_s.contains("4,dave,sec"),
        "{csv_s}"
    );

    let exp_pq_path = dir.path("exported_users.parquet");
    let exp_pq = run_cli(
        &[
            "db",
            "export",
            db_arg,
            "users",
            "--to",
            "parquet",
            "-o",
            exp_pq_path.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&exp_pq), 0, "stderr={}", stderr_str(&exp_pq));
    let cnt_pq = run_cli(
        &[
            "--sql",
            "-c",
            "SELECT COUNT(*) AS n FROM _",
            exp_pq_path.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&cnt_pq), 0, "stderr={}", stderr_str(&cnt_pq));
    assert_eq!(stdout_str(&cnt_pq).trim(), "{\"n\":4}");

    let exp_tbl = run_cli(&["db", "export", db_arg, "orders", "--table"], None);
    assert_eq!(code_of(&exp_tbl), 0, "stderr={}", stderr_str(&exp_tbl));
    assert!(stdout_str(&exp_tbl).contains("(3 rows)"));

    // 7. `stury inspect my.dbsty/` and `stury db status` (JSON + YAML).
    let insp = run_cli(&["inspect", "-c", &db_arg_slash], None);
    assert_eq!(code_of(&insp), 0, "stderr={}", stderr_str(&insp));
    let insp_s = stdout_str(&insp);
    assert!(
        insp_s.contains("\"format\":\"dbsty\"")
            && insp_s.contains("\"published_commit_seq\":3")
            && insp_s.contains("\"name\":\"users\"")
            && insp_s.contains("\"name\":\"orders\"")
            && insp_s.contains("\"primary_key\":[\"id\"]")
            && insp_s.contains("\"segment_count\":"),
        "{insp_s}"
    );

    let st_yaml = run_cli(&["db", "status", db_arg, "--to", "yaml"], None);
    assert_eq!(code_of(&st_yaml), 0, "stderr={}", stderr_str(&st_yaml));
    assert!(
        stdout_str(&st_yaml).contains("published_commit_seq: 3"),
        "{}",
        stdout_str(&st_yaml)
    );

    // 8. Compact (budgeted + full) and verify clean -> corrupt detection (exit 5).
    let cmp_step = run_cli(
        &["db", "compact", "-c", db_arg, "--budget-bytes", "8192"],
        None,
    );
    assert_eq!(code_of(&cmp_step), 0, "stderr={}", stderr_str(&cmp_step));
    let cmp_all = run_cli(&["db", "compact", "-c", db_arg], None);
    assert_eq!(code_of(&cmp_all), 0, "stderr={}", stderr_str(&cmp_all));
    assert!(stdout_str(&cmp_all).contains("\"merged_segments\":"));

    let ver_ok = run_cli(&["db", "verify", "-c", db_arg], None);
    assert_eq!(code_of(&ver_ok), 0, "stderr={}", stderr_str(&ver_ok));
    assert!(
        stdout_str(&ver_ok).contains("\"status\":\"ok\"")
            && stdout_str(&ver_ok).contains("\"live_tables\":2"),
        "{}",
        stdout_str(&ver_ok)
    );

    // Corrupt a live SEG-*.sty file -> `db verify` must exit 5!
    let seg_file = fs::read_dir(&db_dir)
        .unwrap()
        .filter_map(Result::ok)
        .map(|e| e.path())
        .find(|p| p.extension().is_some_and(|e| e == "sty"))
        .expect("live .sty segment");
    let mut raw = fs::read(&seg_file).unwrap();
    let mid = raw.len() / 2;
    raw[mid] ^= 0xFF;
    fs::write(&seg_file, &raw).unwrap();
    let ver_bad = run_cli(&["db", "verify", db_arg], None);
    assert_eq!(
        code_of(&ver_bad),
        5,
        "expected exit 5 on corrupt segment; stdout={} stderr={}",
        stdout_str(&ver_bad),
        stderr_str(&ver_bad)
    );
}

#[test]
fn dbsty_cli_import_safety_chunking_decimal_and_zero_row_validation() {
    use std::fmt::Write as _;
    use std::sync::Arc;
    use stury::host::OsStoreVfs;
    use stury::model::columnar::{LogicalType, ScalarValue};
    use stury::ops::store::{ColumnSpec, DbEngine, DbOptions};

    let dir = TempDir::new("dbsty_import_safety");
    let db_dir = dir.path("safety.dbsty");
    let db_arg = db_dir.to_str().unwrap();

    assert_eq!(code_of(&run_cli(&["db", "init", db_arg], None)), 0);

    // 1. Seed `users (id, email, name)`.
    let seed = dir.write(
        "seed.csv",
        "id,email,name\n1,a@ex.com,alice\n2,b@ex.com,bob\n",
    );
    let r = run_cli(
        &[
            "db",
            "import",
            db_arg,
            "users",
            seed.to_str().unwrap(),
            "--key",
            "id",
        ],
        None,
    );
    assert_eq!(code_of(&r), 0, "stderr={}", stderr_str(&r));

    // 2. Column-name mismatch MUST fail loudly naming missing columns unless `--no-header` is set.
    let mismatch = dir.write("mismatch.csv", "id,name,dept\n3,carol,eng\n");
    let r_bad_cols = run_cli(
        &["db", "import", db_arg, "users", mismatch.to_str().unwrap()],
        None,
    );
    assert_eq!(
        code_of(&r_bad_cols),
        5,
        "expected failure on mismatched columns; stdout={} stderr={}",
        stdout_str(&r_bad_cols),
        stderr_str(&r_bad_cols)
    );
    let err_cols = stderr_str(&r_bad_cols);
    assert!(
        err_cols.contains("email") && err_cols.contains("--no-header"),
        "expected missing column name and --no-header hint: {err_cols}"
    );

    // With `--no-header`, positional mapping is explicitly allowed.
    let no_hdr = dir.write("no_hdr.csv", "3,c@ex.com,carol\n");
    let r_pos = run_cli(
        &[
            "db",
            "import",
            db_arg,
            "users",
            no_hdr.to_str().unwrap(),
            "--no-header",
        ],
        None,
    );
    assert_eq!(code_of(&r_pos), 0, "stderr={}", stderr_str(&r_pos));

    // 3. `--key` mismatch on existing table MUST reject with exit 2.
    let extra = dir.write("extra.csv", "id,email,name\n4,d@ex.com,dave\n");
    let r_bad_key = run_cli(
        &[
            "db",
            "import",
            db_arg,
            "users",
            extra.to_str().unwrap(),
            "--key",
            "email",
        ],
        None,
    );
    assert_eq!(
        code_of(&r_bad_key),
        2,
        "expected exit 2 on --key mismatch; stderr={}",
        stderr_str(&r_bad_key)
    );
    assert!(
        stderr_str(&r_bad_key).contains("primary key"),
        "{}",
        stderr_str(&r_bad_key)
    );
    // Matching `--key` succeeds (also via stdin `-`).
    let r_ok_key = run_cli(
        &[
            "db", "import", db_arg, "users", "-", "--from", "csv", "--key", "id",
        ],
        Some(b"id,email,name\n4,d@ex.com,dave\n"),
    );
    assert_eq!(code_of(&r_ok_key), 0, "stderr={}", stderr_str(&r_ok_key));

    // 4. 0-row import still validates schema compatibility (wrong type rejected!).
    let bad_zero_csv = dir.write("bad_zero.csv", "id,email,name\n");
    let r_bad_zero = run_cli(
        &[
            "db",
            "import",
            db_arg,
            "users",
            bad_zero_csv.to_str().unwrap(),
            "--header",
        ],
        None,
    );
    assert_eq!(
        code_of(&r_bad_zero),
        5,
        "expected 0-row schema type mismatch rejection (id: utf8 vs int64); stderr={}",
        stderr_str(&r_bad_zero)
    );
    assert!(
        stderr_str(&r_bad_zero).contains("incompatible"),
        "{}",
        stderr_str(&r_bad_zero)
    );

    // 5. Arbitrary Decimal scale coercion (Int64 -> Decimal(10, 2) rescaled by 10^2).
    {
        let vfs = Arc::new(OsStoreVfs::new(db_dir.clone()));
        let db = DbEngine::open(vfs, DbOptions::read_write()).unwrap();
        let mut tx = db.begin_write().unwrap();
        tx.create_table(
            "ledger",
            vec![
                ColumnSpec {
                    name: "id".into(),
                    logical_type: LogicalType::Int64,
                    nullable: false,
                },
                ColumnSpec {
                    name: "amount".into(),
                    logical_type: LogicalType::Decimal {
                        precision: 10,
                        scale: 2,
                    },
                    nullable: false,
                },
            ],
            vec![0],
        )
        .unwrap();
        tx.commit().unwrap();
        db.close().unwrap();
    }
    let ledger_csv = dir.write("ledger.csv", "id,amount\n1,42\n2,-7\n");
    let r_dec = run_cli(
        &[
            "db",
            "import",
            db_arg,
            "ledger",
            ledger_csv.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&r_dec), 0, "stderr={}", stderr_str(&r_dec));
    {
        let vfs = Arc::new(OsStoreVfs::new(db_dir.clone()));
        let db = DbEngine::open_read_only(vfs, DbOptions::read_only()).unwrap();
        let rtx = db.begin_read().unwrap();
        assert_eq!(
            rtx.get("ledger", &[ScalarValue::Int64(1)]).unwrap(),
            Some(vec![
                ScalarValue::Int64(1),
                ScalarValue::Decimal128 {
                    value: 4200,
                    precision: 10,
                    scale: 2,
                },
            ])
        );
        assert_eq!(
            rtx.get("ledger", &[ScalarValue::Int64(2)]).unwrap(),
            Some(vec![
                ScalarValue::Int64(2),
                ScalarValue::Decimal128 {
                    value: -700,
                    precision: 10,
                    scale: 2,
                },
            ])
        );
    }

    // 6. Chunked multi-thousand-row import (> 4_096 rows splits across multiple WriteTx commits).
    let mut big_csv = String::from("id,v\n");
    for i in 0..5_000u64 {
        let _ = writeln!(big_csv, "{i},row_{i}");
    }
    let big_path = dir.write("big.csv", &big_csv);
    let before_seq: u64 = {
        let vfs = Arc::new(OsStoreVfs::new(db_dir.clone()));
        DbEngine::open_read_only(vfs, DbOptions::read_only())
            .unwrap()
            .status()
            .published_commit_seq
    };
    let r_big = run_cli(
        &[
            "db",
            "import",
            "-c",
            db_arg,
            "big",
            big_path.to_str().unwrap(),
            "--key",
            "id",
        ],
        None,
    );
    assert_eq!(code_of(&r_big), 0, "stderr={}", stderr_str(&r_big));
    assert!(
        stdout_str(&r_big).contains("\"rows_imported\":5000"),
        "{}",
        stdout_str(&r_big)
    );
    let after_seq: u64 = {
        let vfs = Arc::new(OsStoreVfs::new(db_dir.clone()));
        DbEngine::open_read_only(vfs, DbOptions::read_only())
            .unwrap()
            .status()
            .published_commit_seq
    };
    assert!(
        after_seq >= before_seq + 2,
        "expected chunked import to commit across >=2 transactions (before={before_seq}, after={after_seq})"
    );
    let cnt_big = run_cli(
        &["--sql", "-c", "SELECT COUNT(*) AS n FROM big", db_arg],
        None,
    );
    assert_eq!(code_of(&cnt_big), 0, "stderr={}", stderr_str(&cnt_big));
    assert_eq!(stdout_str(&cnt_big).trim(), "{\"n\":5000}");
    assert_eq!(code_of(&run_cli(&["db", "verify", db_arg], None)), 0);
}

#[test]
fn dbsty_cli_routing_exit_codes_rocksdb_guard_and_flag_validation() {
    use std::sync::Arc;
    use stury::host::OsStoreVfs;
    use stury::model::columnar::LogicalType;
    use stury::ops::store::{ColumnSpec, DbEngine, DbOptions};

    let dir = TempDir::new("routing");

    // 1. Missing <DB_DIR> returns exit 2 across db subcommands.
    let missing = dir.path("does_not_exist.dbsty");
    let missing_s = missing.to_str().unwrap();
    for args in [
        vec!["db", "status", missing_s],
        vec!["db", "verify", missing_s],
        vec!["db", "compact", missing_s],
        vec!["db", "export", missing_s, "users"],
    ] {
        let out = run_cli(&args, None);
        assert_eq!(
            code_of(&out),
            2,
            "expected exit 2 for missing DB_DIR on {args:?}; stderr={}",
            stderr_str(&out)
        );
    }

    // 2. Flag validation: empty `--key` component, inapplicable `--in-place`/`--check` on `db`,
    //    and top-level `--help` documents `db import` on `--key` and `--budget-bytes`.
    assert_eq!(
        code_of(&run_cli(
            &["db", "import", missing_s, "t", "f.csv", "--key", "a,,b"],
            None
        )),
        2
    );
    assert_eq!(
        code_of(&run_cli(&["db", "status", "--in-place", missing_s], None)),
        2
    );
    assert_eq!(
        code_of(&run_cli(&["db", "status", "--check", missing_s], None)),
        2
    );
    let help_top = run_cli(&["--help"], None);
    assert_eq!(code_of(&help_top), 0);
    let help_s = stdout_str(&help_top);
    assert!(
        help_s.contains("db import") && help_s.contains("--budget-bytes"),
        "expected --help to document db import --key & --budget-bytes"
    );

    // 3. RocksDB-like `CURRENT` non-dbsty dir MUST NOT be misclassified as `.dbsty/`.
    let rocks_dir = dir.path("rocksdb_like");
    fs::create_dir_all(&rocks_dir).unwrap();
    fs::write(rocks_dir.join("CURRENT"), b"MANIFEST-000001\n").unwrap();
    let insp_rocks = run_cli(&["inspect", rocks_dir.to_str().unwrap()], None);
    assert_ne!(code_of(&insp_rocks), 0);
    let rocks_err = stderr_str(&insp_rocks).to_ascii_lowercase();
    assert!(
        !rocks_err.contains("dbsty") && !rocks_err.contains("superblock"),
        "RocksDB-like dir was misclassified as dbsty: {rocks_err}"
    );

    // Non-`.dbsty`-named dir with an 8 KiB non-magic CURRENT is also rejected.
    let fake8k_dir = dir.path("fake8k");
    fs::create_dir_all(&fake8k_dir).unwrap();
    fs::write(fake8k_dir.join("CURRENT"), vec![0u8; 8192]).unwrap();
    let insp_fake = run_cli(&["inspect", fake8k_dir.to_str().unwrap()], None);
    assert_ne!(code_of(&insp_fake), 0);
    assert!(
        !stderr_str(&insp_fake)
            .to_ascii_lowercase()
            .contains("superblock"),
        "fake 8KiB CURRENT was misclassified as dbsty: {}",
        stderr_str(&insp_fake)
    );

    // Valid `.dbsty` dir renamed without `.dbsty` suffix + uppercase `.DBSTY/` ARE detected!
    let renamed_dir = dir.path("renamed_store");
    assert_eq!(
        code_of(&run_cli(
            &["db", "init", renamed_dir.to_str().unwrap()],
            None
        )),
        0
    );
    let insp_ren = run_cli(&["inspect", "-c", renamed_dir.to_str().unwrap()], None);
    assert_eq!(code_of(&insp_ren), 0, "stderr={}", stderr_str(&insp_ren));
    assert!(
        stdout_str(&insp_ren).contains("\"format\":\"dbsty\""),
        "{}",
        stdout_str(&insp_ren)
    );

    let upper_dir = dir.path("UPPER.DBSTY");
    assert_eq!(
        code_of(&run_cli(&["db", "init", upper_dir.to_str().unwrap()], None)),
        0
    );
    let insp_up = run_cli(&["inspect", "-c", upper_dir.to_str().unwrap()], None);
    assert_eq!(code_of(&insp_up), 0, "stderr={}", stderr_str(&insp_up));
    assert!(stdout_str(&insp_up).contains("\"format\":\"dbsty\""));

    // 4. `-e`/`--exit-status` on `db export`: exit 4 on 0 rows, exit 0 on non-empty table.
    let db_dir = dir.path("multi.dbsty");
    let db_arg = db_dir.to_str().unwrap();
    assert_eq!(code_of(&run_cli(&["db", "init", db_arg], None)), 0);
    {
        let vfs = Arc::new(OsStoreVfs::new(db_dir.clone()));
        let db = DbEngine::open(vfs, DbOptions::read_write()).unwrap();
        let mut tx = db.begin_write().unwrap();
        tx.create_table(
            "empty_t",
            vec![ColumnSpec {
                name: "id".into(),
                logical_type: LogicalType::Int64,
                nullable: false,
            }],
            vec![0],
        )
        .unwrap();
        tx.commit().unwrap();
        db.close().unwrap();
    }
    let exp_empty = run_cli(&["db", "export", "-e", db_arg, "empty_t"], None);
    assert_eq!(
        code_of(&exp_empty),
        4,
        "expected exit 4 on empty db export -e; stdout={} stderr={}",
        stdout_str(&exp_empty),
        stderr_str(&exp_empty)
    );

    let u_csv = dir.write("u.csv", "id,name\n1,alice\n2,bob\n");
    let o_csv = dir.write("o.csv", "oid,uid\n10,1\n");
    assert_eq!(
        code_of(&run_cli(
            &["db", "import", db_arg, "users", u_csv.to_str().unwrap()],
            None
        )),
        0
    );
    assert_eq!(
        code_of(&run_cli(
            &["db", "import", db_arg, "orders", o_csv.to_str().unwrap()],
            None
        )),
        0
    );
    let exp_non_empty = run_cli(&["db", "export", "-e", db_arg, "users"], None);
    assert_eq!(
        code_of(&exp_non_empty),
        0,
        "stderr={}",
        stderr_str(&exp_non_empty)
    );

    // 5. `sq` fallback error on multi-table `.dbsty/` (NOT raw `Is a directory`!) + `--jq` hint.
    let sq_fb = run_cli(&["input", db_arg], None);
    assert_eq!(
        code_of(&sq_fb),
        2,
        "expected crisp exit 2 on sq fallback against multi-table .dbsty/; stderr={}",
        stderr_str(&sq_fb)
    );
    let sq_err = stderr_str(&sq_fb);
    assert!(
        !sq_err.contains("Is a directory") && sq_err.contains("--sql"),
        "expected actionable hint without OS Is a directory: {sq_err}"
    );

    let jq_fb = run_cli(&["--jq", ".", db_arg], None);
    assert_eq!(
        code_of(&jq_fb),
        2,
        "expected exit 2 on --jq against .dbsty/; stderr={}",
        stderr_str(&jq_fb)
    );
    assert!(
        !stderr_str(&jq_fb).contains("Is a directory") && stderr_str(&jq_fb).contains("--sql"),
        "{}",
        stderr_str(&jq_fb)
    );

    // 6. `--with users=multi.dbsty/` resolves matching table; colliding table names across two
    //    `.dbsty/` dirs fail loudly with exit 2 instead of silently overwriting.
    let with_sql = run_cli(
        &[
            "--sql",
            "-c",
            "--with",
            &format!("users={db_arg}"),
            "SELECT COUNT(*) AS n FROM users",
        ],
        None,
    );
    assert_eq!(code_of(&with_sql), 0, "stderr={}", stderr_str(&with_sql));
    assert_eq!(stdout_str(&with_sql).trim(), "{\"n\":2}");

    let db2_dir = dir.path("collide.dbsty");
    let db2_arg = db2_dir.to_str().unwrap();
    assert_eq!(code_of(&run_cli(&["db", "init", db2_arg], None)), 0);
    assert_eq!(
        code_of(&run_cli(
            &["db", "import", db2_arg, "users", u_csv.to_str().unwrap()],
            None
        )),
        0
    );
    let collide = run_cli(&["--sql", "SELECT * FROM users", db_arg, db2_arg], None);
    assert_eq!(
        code_of(&collide),
        2,
        "expected exit 2 on colliding table names across .dbsty/ dirs; stderr={}",
        stderr_str(&collide)
    );
    assert!(
        stderr_str(&collide).contains("duplicate table 'users'"),
        "{}",
        stderr_str(&collide)
    );
}

#[test]
fn dbsty_cli_index_create_list_drop() {
    let dir = TempDir::new("dbsty_idx_cli");
    let db_dir = dir.path("idx.dbsty");
    let db_arg = db_dir.to_str().unwrap();
    let docs_csv = dir.write(
        "docs.csv",
        b"id,email,tag,title,body\n1,a@x.io,rust,Rust Engine,fast storage\n2,b@x.io,rust,SQL Guide,query engine\n",
    );
    let users_csv = dir.write("users.csv", b"id,name\n1,alice\n");

    assert_eq!(code_of(&run_cli(&["db", "init", db_arg], None)), 0);
    assert_eq!(
        code_of(&run_cli(
            &["db", "import", db_arg, "docs", docs_csv.to_str().unwrap()],
            None
        )),
        0
    );
    assert_eq!(
        code_of(&run_cli(
            &["db", "import", db_arg, "users", users_csv.to_str().unwrap()],
            None
        )),
        0
    );

    // 1. Default `--unique` index, explicit `--secondary`, and weighted `--search`.
    let c_uniq = run_cli(
        &[
            "db",
            "index",
            "create",
            "-c",
            db_arg,
            "docs",
            "idx_email",
            "--cols",
            "email",
        ],
        None,
    );
    assert_eq!(code_of(&c_uniq), 0, "stderr={}", stderr_str(&c_uniq));
    let u_out = stdout_str(&c_uniq);
    assert!(
        u_out.contains("\"status\":\"created\"")
            && u_out.contains("\"kind\":\"unique\"")
            && u_out.contains("\"columns\":[\"email\"]"),
        "{u_out}"
    );

    let c_sec = run_cli(
        &[
            "db",
            "index",
            "create",
            "-c",
            db_arg,
            "docs",
            "idx_tag",
            "--cols",
            "tag",
            "--secondary",
        ],
        None,
    );
    assert_eq!(code_of(&c_sec), 0, "stderr={}", stderr_str(&c_sec));
    assert!(stdout_str(&c_sec).contains("\"kind\":\"secondary\""));

    let c_srch = run_cli(
        &[
            "db",
            "index",
            "create",
            "-c",
            db_arg,
            "docs",
            "idx_ft",
            "--cols",
            "title,body",
            "--search",
            "--weights",
            "2.5,1.0",
        ],
        None,
    );
    assert_eq!(code_of(&c_srch), 0, "stderr={}", stderr_str(&c_srch));
    let s_out = stdout_str(&c_srch);
    assert!(
        s_out.contains("\"kind\":\"search\"")
            && s_out.contains("\"columns\":[\"title\",\"body\"]")
            && s_out.contains("\"weights\":[2.5,1"),
        "{s_out}"
    );

    // 2. `db index list` (all tables + filtered by table).
    let list_all = run_cli(&["db", "index", "list", "-c", db_arg], None);
    assert_eq!(code_of(&list_all), 0, "stderr={}", stderr_str(&list_all));
    let la_s = stdout_str(&list_all);
    assert!(
        la_s.contains("\"name\":\"idx_email\"")
            && la_s.contains("\"name\":\"idx_tag\"")
            && la_s.contains("\"name\":\"idx_ft\""),
        "{la_s}"
    );

    let list_users = run_cli(&["db", "index", "list", "-c", db_arg, "users"], None);
    assert_eq!(
        code_of(&list_users),
        0,
        "stderr={}",
        stderr_str(&list_users)
    );
    assert!(
        stdout_str(&list_users).contains("\"indexes\":[]"),
        "{}",
        stdout_str(&list_users)
    );

    // 3. `db status`, `inspect`, and `db verify` surface `indexes`, `live_sidx_segments`,
    //    and `verified_sidx_segments`.
    for args in [
        vec!["db", "status", "-c", db_arg],
        vec!["inspect", "-c", db_arg],
    ] {
        let r = run_cli(&args, None);
        assert_eq!(code_of(&r), 0, "stderr={}", stderr_str(&r));
        let out = stdout_str(&r);
        assert!(
            out.contains("\"live_sidx_segments\":")
                && out.contains("\"indexes\":[")
                && out.contains("\"name\":\"idx_ft\""),
            "{out}"
        );
    }
    let ver = run_cli(&["db", "verify", "-c", db_arg], None);
    assert_eq!(code_of(&ver), 0, "stderr={}", stderr_str(&ver));
    assert!(
        stdout_str(&ver).contains("\"verified_sidx_segments\":"),
        "{}",
        stdout_str(&ver)
    );

    // 4. Usage error guards (missing subcommand, conflicting kinds, --weights without --search).
    assert_eq!(code_of(&run_cli(&["db", "index"], None)), 2);
    assert_eq!(
        code_of(&run_cli(
            &[
                "db", "index", "create", db_arg, "docs", "bad", "--cols", "email", "--unique",
                "--search",
            ],
            None
        )),
        2
    );
    assert_eq!(
        code_of(&run_cli(
            &[
                "db",
                "index",
                "create",
                db_arg,
                "docs",
                "badw",
                "--cols",
                "email",
                "--weights",
                "2.0",
            ],
            None
        )),
        2
    );

    // 5. `db index drop` removes index cleanly and updates `db index list`.
    let drop_res = run_cli(&["db", "index", "drop", "-c", db_arg, "idx_tag"], None);
    assert_eq!(code_of(&drop_res), 0, "stderr={}", stderr_str(&drop_res));
    assert!(stdout_str(&drop_res).contains("\"status\":\"dropped\""));
    let list_after = run_cli(&["db", "index", "list", "-c", db_arg, "docs"], None);
    assert_eq!(code_of(&list_after), 0);
    let after_s = stdout_str(&list_after);
    assert!(
        after_s.contains("\"name\":\"idx_email\"")
            && after_s.contains("\"name\":\"idx_ft\"")
            && !after_s.contains("\"name\":\"idx_tag\""),
        "{after_s}"
    );
}
