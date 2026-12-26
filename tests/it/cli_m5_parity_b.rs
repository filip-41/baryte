//! End-to-end integration tests for M5 CLI Parity Chunk B:
//! - Shell completions (`bash`, `zsh`, `fish`, `powershell`, `elvish`) & tiered `--help`
//! - Interactive cancellable REPL (`stury repl` / `stury --repl`)
//! - Budget-bound incremental `--follow` (NDJSON, partial lines, truncation, multi-file, `--max-memory`)
//! - Persistent daemon `stury serve` (`--stdio` + Unix `--socket` with `0600` perms & cleanup)
//! - Model Context Protocol `stury --mcp` / `stury mcp` (newline & Content-Length JSON-RPC 2.0)

use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;
#[cfg(unix)]
use std::time::Instant;

use stury::formats::json as fjson;
use stury::model::columnar::ScalarValue;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_stury")
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("stury-cli-m5b-{tag}-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self, rel: &str) -> PathBuf {
        self.0.join(rel)
    }

    fn write(&self, rel: &str, data: impl AsRef<[u8]>) -> PathBuf {
        let p = self.path(rel);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).expect("create parent dirs");
        }
        fs::write(&p, data.as_ref()).expect("write fixture");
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
    cmd.args(args)
        .env_remove("STURY_CONFIG")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if stdin.is_some() {
        cmd.stdin(Stdio::piped());
    } else {
        cmd.stdin(Stdio::null());
    }
    let mut child = cmd.spawn().expect("spawn stury");
    if let Some(input) = stdin {
        let mut sin = child.stdin.take().expect("stdin pipe");
        let _ = sin.write_all(input);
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

fn parse_json(s: &str) -> ScalarValue {
    let tape = fjson::build_with_options(s.as_bytes(), fjson::ParseOptions::default())
        .unwrap_or_else(|e| panic!("invalid JSON ({e:?}):\n{s}"));
    tape.to_scalar(0)
}

fn field<'a>(v: &'a ScalarValue, key: &str) -> &'a ScalarValue {
    let ScalarValue::Struct(fs) = v else {
        panic!("expected JSON object, got {v:?}");
    };
    &fs.iter()
        .find(|(k, _)| k.as_ref() == key)
        .unwrap_or_else(|| panic!("missing key '{key}' in {v:?}"))
        .1
}

// ============================================================================
// 1. Shell Completions & Tiered --help
// ============================================================================

#[test]
fn completions_all_shells_and_errors() {
    for (shell, marker) in [
        ("bash", "_stury_completions()"),
        ("zsh", "#compdef stury"),
        ("fish", "complete -c stury"),
        ("powershell", "Register-ArgumentCompleter"),
        ("elvish", "edit:completion:arg-completer[stury]"),
    ] {
        let out = run_cli(&["completions", shell], None);
        assert_eq!(
            code_of(&out),
            0,
            "shell={shell} stderr={}",
            stderr_str(&out)
        );
        let s = stdout_str(&out);
        assert!(s.contains(marker), "shell={shell} missing marker {marker}");
        for expected in [
            "validate",
            "schema",
            "repl",
            "serve",
            "mcp",
            "completions",
            "parquet",
            "yaml",
            "follow",
            "stdio",
        ] {
            assert!(s.contains(expected), "shell={shell} missing '{expected}'");
        }
        if shell != "fish" {
            for flag in ["--follow", "--mcp", "--stdio"] {
                assert!(s.contains(flag), "shell={shell} missing '{flag}'");
            }
        } else {
            for flag in ["-l follow", "-l mcp", "-l stdio"] {
                assert!(s.contains(flag), "shell=fish missing '{flag}'");
            }
        }
    }

    // Syntax-check generated bash and zsh completion scripts when available.
    #[cfg(unix)]
    {
        for (shell, cmd, flag) in [("bash", "bash", "-n"), ("zsh", "zsh", "-n")] {
            let script = stdout_str(&run_cli(&["completions", shell], None));
            if let Ok(mut child) = Command::new(cmd)
                .arg(flag)
                .stdin(Stdio::piped())
                .stdout(Stdio::null())
                .stderr(Stdio::piped())
                .spawn()
            {
                let _ = child.stdin.take().unwrap().write_all(script.as_bytes());
                let res = child.wait_with_output().unwrap();
                assert!(
                    res.status.success(),
                    "{cmd} {flag} rejected {shell} completions:\n{}",
                    String::from_utf8_lossy(&res.stderr)
                );
            }
        }
    }

    // Verify Elvish uses UTF-8-safe `str:has-prefix` (never byte-indexing `$cur[0]`) and
    // both PowerShell & Elvish include sub-verbs, short flags, and value completions.
    let elv = stdout_str(&run_cli(&["completions", "elvish"], None));
    assert!(elv.contains("str:has-prefix $cur '-'"), "{elv}");
    assert!(
        !elv.contains("$cur[0]"),
        "unsafe UTF-8 byte index in elvish:\n{elv}"
    );
    for needle in [
        "&'schema'=",
        "&'db'=",
        "&'config'=",
        "&'--color'=",
        "&'--facts-policy'=",
        "-F",
    ] {
        assert!(elv.contains(needle), "elvish missing '{needle}'");
    }
    let pwsh = stdout_str(&run_cli(&["completions", "powershell"], None));
    for needle in [
        "'schema' =",
        "'db' =",
        "'config' =",
        "'--color' =",
        "'--strategy' =",
        "'-F'",
    ] {
        assert!(pwsh.contains(needle), "pwsh missing '{needle}'");
    }

    // Missing or unknown shell returns usage error (exit 2) with did-you-mean.
    assert_eq!(code_of(&run_cli(&["completions"], None)), 2);
    let bad = run_cli(&["completions", "bas"], None);
    assert_eq!(code_of(&bad), 2);
    assert!(stderr_str(&bad).contains("did you mean 'bash'?"));
}

#[test]
fn tiered_help_concise_and_topics() {
    let concise = run_cli(&["--help"], None);
    assert_eq!(code_of(&concise), 0);
    let cs = stdout_str(&concise);
    assert!(
        cs.lines().count() <= 55,
        "default --help should stay concise ({} lines)",
        cs.lines().count()
    );
    assert!(cs.contains("stury help <subcommand|formats|languages|config|exit-codes|all>"));

    let all = run_cli(&["help", "all"], None);
    assert_eq!(code_of(&all), 0);
    let alls = stdout_str(&all);
    assert!(alls.len() > cs.len());
    assert!(alls.contains("--follow-poll-ms") && alls.contains("--max-request-bytes"));

    for (args, needle) in [
        (&["help", "formats"][..], "parquet"),
        (&["help", "languages"][..], "--jsonpath"),
        (&["help", "exit-codes"][..], "130"),
        (&["help", "config"][..], "stury.toml"),
        (&["help", "repl"][..], ":lang"),
        (&["help", "follow"][..], "--follow-max-events"),
        (&["help", "serve"][..], "--socket"),
        (&["help", "mcp"][..], "tools/call"),
        (&["help", "completions"][..], "powershell"),
        (&["repl", "--help"][..], ":quit"),
        (&["serve", "--help"][..], "--stdio"),
        (&["mcp", "--help"][..], "stury_query"),
        (&["completions", "--help"][..], "elvish"),
        (&["--follow", "--help"][..], "--from-start"),
    ] {
        let out = run_cli(args, None);
        assert_eq!(
            code_of(&out),
            0,
            "args={args:?} stderr={}",
            stderr_str(&out)
        );
        assert!(
            stdout_str(&out).contains(needle),
            "args={args:?} missing '{needle}' in:\n{}",
            stdout_str(&out)
        );
    }
}

// ============================================================================
// 2. Interactive Cancellable REPL (`stury repl` / `stury --repl`)
// ============================================================================

#[test]
fn repl_piped_session_languages_formats_schema_and_error_recovery() {
    let tmp = TempDir::new("repl");
    let f1 = tmp.write(
        "data.json",
        r#"{"items":[{"name":"alice","score":95},{"name":"bob","score":70}],"tag":"v1"}"#,
    );
    let f2 = tmp.write("other.json", r#"{"x":42,"msg":"hi"}"#);

    let script = format!(
        concat!(
            "input.tag\n",
            ":lang jq\n",
            ".items | length\n",
            ":lang jsonpath\n",
            "$.items[0].name\n",
            ":lang sq\n",
            "1 + + * 2\n",
            ":to yaml\n",
            "{{a: 1, b: \"ok\"}}\n",
            ":to raw\n",
            "input.tag\n",
            ":schema\n",
            ":load {other}\n",
            ":to json\n",
            ":lang sql\n",
            "SELECT x FROM _\n",
            ":lang sq\n",
            "(\n",
            "  input.x + 8\n",
            ")\n",
            ":history\n",
            ":quit\n"
        ),
        other = f2.to_str().unwrap()
    );

    let out = run_cli(&["repl", f1.to_str().unwrap()], Some(script.as_bytes()));
    assert_eq!(code_of(&out), 0, "stderr={}", stderr_str(&out));
    let so = stdout_str(&out);
    let se = stderr_str(&out);

    assert!(so.contains("\"v1\""), "sq query output missing:\n{so}");
    assert!(so.contains("\n2\n"), "jq length output missing:\n{so}");
    assert!(so.contains("\"alice\""), "jsonpath output missing:\n{so}");
    assert!(
        so.contains("a: 1") && so.contains("b: ok"),
        "yaml output missing:\n{so}"
    );
    assert!(so.contains("\nv1\n"), "raw unquoted output missing:\n{so}");
    assert!(
        so.contains("\"properties\""),
        ":schema output missing:\n{so}"
    );
    assert!(so.contains("\"x\": 42"), "sql after :load missing:\n{so}");
    assert!(so.contains("50"), "multi-line expr 42 + 8 missing:\n{so}");
    assert!(
        se.contains("error:"),
        "expected recovered error on stderr:\n{se}"
    );

    // Also verify `stury --repl FILE` alias and empty/null context `stury repl`.
    let out2 = run_cli(
        &["--repl", f2.to_str().unwrap()],
        Some(b"input.msg\n:quit\n"),
    );
    assert_eq!(code_of(&out2), 0);
    assert_eq!(stdout_str(&out2).trim(), "\"hi\"");

    let out_null = run_cli(&["repl"], Some(b"1 + 2\n:quit\n"));
    assert_eq!(code_of(&out_null), 0);
    assert_eq!(stdout_str(&out_null).trim(), "3");
}

// ============================================================================
// 3. Budget-Bound Incremental `--follow`
// ============================================================================

#[test]
fn follow_ndjson_partial_line_reassembly_and_max_events() {
    let tmp = TempDir::new("follow-partial");
    let log = tmp.write("events.ndjson", "");

    let child = Command::new(bin())
        .args([
            "--follow",
            "--from-start",
            "--follow-poll-ms",
            "10",
            "--follow-max-events",
            "3",
            "--jq",
            ".n",
            log.to_str().unwrap(),
        ])
        .env_remove("STURY_CONFIG")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn follow");

    let mut f = OpenOptions::new().append(true).open(&log).unwrap();
    writeln!(f, r#"{{"n":1}}"#).unwrap();
    f.flush().unwrap();
    std::thread::sleep(Duration::from_millis(35));

    // Write partial line across two flushes to verify carry buffer reassembly.
    write!(f, r#"{{"n":"#).unwrap();
    f.flush().unwrap();
    std::thread::sleep(Duration::from_millis(40));
    writeln!(f, "2}}").unwrap();
    writeln!(f, r#"{{"n":3}}"#).unwrap();
    f.flush().unwrap();

    let out = child.wait_with_output().expect("wait follow");
    assert_eq!(code_of(&out), 0, "stderr={}", stderr_str(&out));
    assert_eq!(stdout_str(&out), "1\n2\n3\n");
}

#[test]
fn follow_truncation_detection_and_multi_file() {
    let tmp = TempDir::new("follow-trunc");
    let log = tmp.write("trunc.ndjson", "{\"v\":\"before\"}\n");

    let mut child = Command::new(bin())
        .args([
            "-F",
            "--from-start",
            "--follow-poll-ms",
            "10",
            "--follow-max-events",
            "2",
            "input.v",
            log.to_str().unwrap(),
        ])
        .env_remove("STURY_CONFIG")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn follow trunc");

    let mut reader = BufReader::new(child.stdout.take().unwrap());
    let mut first = String::new();
    reader.read_line(&mut first).expect("read first line");
    assert_eq!(first.trim(), "\"before\"");

    // Truncate file to smaller size and write a shorter record.
    let mut f = OpenOptions::new()
        .write(true)
        .truncate(true)
        .open(&log)
        .unwrap();
    writeln!(f, r#"{{"v":"a"}}"#).unwrap();
    f.flush().unwrap();

    let mut second = String::new();
    reader.read_line(&mut second).expect("read second line");
    assert_eq!(second.trim(), "\"a\"");

    let status = child.wait().expect("wait child");
    assert_eq!(status.code(), Some(0));

    // Multi-file follow across two files.
    let a = tmp.write("a.ndjson", "{\"src\":\"a\"}\n");
    let b = tmp.write("b.ndjson", "");
    let child2 = Command::new(bin())
        .args([
            "--follow",
            "--from-start",
            "--follow-poll-ms",
            "10",
            "--follow-max-events",
            "2",
            "-r",
            "input.src",
            a.to_str().unwrap(),
            b.to_str().unwrap(),
        ])
        .env_remove("STURY_CONFIG")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn multi follow");

    std::thread::sleep(Duration::from_millis(30));
    let mut fb = OpenOptions::new().append(true).open(&b).unwrap();
    writeln!(fb, r#"{{"src":"b"}}"#).unwrap();
    fb.flush().unwrap();

    let out2 = child2.wait_with_output().expect("wait multi follow");
    assert_eq!(code_of(&out2), 0, "stderr={}", stderr_str(&out2));
    assert_eq!(stdout_str(&out2), "a\nb\n");
}

#[test]
fn follow_enforces_max_memory_on_unterminated_line() {
    let tmp = TempDir::new("follow-mem");
    let huge = "a".repeat(2048);
    let log = tmp.write("huge.ndjson", huge.as_bytes());

    let out = run_cli(
        &[
            "--follow",
            "--from-start",
            "--max-memory",
            "256",
            "--follow-poll-ms",
            "10",
            "input",
            log.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&out), 5, "stderr={}", stderr_str(&out));
    assert!(stderr_str(&out).contains("--max-memory"));
}

// ============================================================================
// 4. Persistent Daemon `stury serve` (--stdio and Unix --socket)
// ============================================================================

#[test]
fn serve_stdio_all_ops_cache_and_errors() {
    let reqs = concat!(
        r#"{"id":1,"op":"ping"}"#,
        "\n",
        r#"{"id":2,"op":"query","lang":"jq","filter":".a + 1","data":{"a":41}}"#,
        "\n",
        r#"{"id":3,"op":"query","lang":"jq","filter":".a + 1","data":{"a":9}}"#,
        "\n",
        r#"{"id":4,"op":"stats"}"#,
        "\n",
        r#"{"id":5,"op":"validate","data":"{\"ok\":true}","format":"json"}"#,
        "\n",
        r#"{"id":6,"op":"validate","data":"{bad","format":"json"}"#,
        "\n",
        r#"{"id":7,"op":"convert","from":"json","to":"yaml","data":{"k":"v"}}"#,
        "\n",
        r#"{"id":8,"op":"diff","old":{"a":1,"b":2},"new":{"a":1,"b":3}}"#,
        "\n",
        r#"{"id":9,"op":"edit","data":"{\"a\":1}","format":"json","patch":[{"op":"replace","path":"/a","value":99}]}"#,
        "\n",
        r#"{"id":10,"op":"inspect","data":{"x":1,"y":2}}"#,
        "\n",
        r#"{"id":11,"op":"schema.check","schema":{"type":"object","required":["id"],"properties":{"id":{"type":"integer"}}},"data":{"id":7}}"#,
        "\n",
        r#"{"id":12,"op":"schema.check","schema":{"type":"object","required":["id"],"properties":{"id":{"type":"integer"}}},"data":{"id":"nope"}}"#,
        "\n",
        r#"{"id":13,"op":"schema.infer","data":{"name":"ada","age":36}}"#,
        "\n",
        r#"{"id":14,"op":"no_such_op"}"#,
        "\n",
        "{not json\n",
    );

    let out = run_cli(&["serve", "--stdio"], Some(reqs.as_bytes()));
    assert_eq!(code_of(&out), 0, "stderr={}", stderr_str(&out));
    let lines: Vec<ScalarValue> = stdout_str(&out).lines().map(parse_json).collect();
    assert_eq!(lines.len(), 15, "stdout:\n{}", stdout_str(&out));

    // 1. ping
    assert_eq!(field(&lines[0], "ok"), &ScalarValue::Bool(true));
    assert!(matches!(field(&lines[0], "version"), ScalarValue::Utf8(_)));

    // 2 & 3. query + LRU cache hit
    assert_eq!(field(&lines[1], "cached"), &ScalarValue::Bool(false));
    assert_eq!(
        field(&lines[1], "results"),
        &ScalarValue::List(vec![ScalarValue::Int64(42)])
    );
    assert_eq!(field(&lines[2], "cached"), &ScalarValue::Bool(true));
    assert_eq!(
        field(&lines[2], "results"),
        &ScalarValue::List(vec![ScalarValue::Int64(10)])
    );

    // 4. stats shows cache hit
    let cache = field(&lines[3], "cache");
    assert_eq!(field(cache, "hits"), &ScalarValue::Int64(1));

    // 5 & 6. validate
    assert_eq!(field(&lines[4], "valid"), &ScalarValue::Bool(true));
    assert_eq!(field(&lines[5], "valid"), &ScalarValue::Bool(false));

    // 7. convert json -> yaml
    let ScalarValue::Utf8(yaml) = field(&lines[6], "output") else {
        panic!("expected string output");
    };
    assert!(yaml.contains("k: v"), "{yaml}");

    // 8. diff
    assert_eq!(field(&lines[7], "equal"), &ScalarValue::Bool(false));

    // 9. edit
    assert_eq!(field(&lines[8], "changed"), &ScalarValue::Bool(true));
    let ScalarValue::Utf8(edited) = field(&lines[8], "output") else {
        panic!("expected string output");
    };
    assert!(edited.contains("99"), "{edited}");

    // 10. inspect
    assert_eq!(
        field(&lines[9], "root_kind"),
        &ScalarValue::Utf8("object".into())
    );

    // 11 & 12. schema.check (second hits schema cache!)
    assert_eq!(field(&lines[10], "valid"), &ScalarValue::Bool(true));
    assert_eq!(field(&lines[10], "cached"), &ScalarValue::Bool(false));
    assert_eq!(field(&lines[11], "valid"), &ScalarValue::Bool(false));
    assert_eq!(field(&lines[11], "cached"), &ScalarValue::Bool(true));

    // 13. schema.infer
    assert_eq!(field(&lines[12], "ok"), &ScalarValue::Bool(true));

    // 14 & 15. unknown op & malformed JSON
    assert_eq!(field(&lines[13], "ok"), &ScalarValue::Bool(false));
    assert_eq!(
        field(field(&lines[13], "error"), "code"),
        &ScalarValue::Utf8("UNKNOWN_OP".into())
    );
    assert_eq!(field(&lines[14], "ok"), &ScalarValue::Bool(false));
    assert_eq!(
        field(field(&lines[14], "error"), "code"),
        &ScalarValue::Utf8("PARSE_ERROR".into())
    );

    // Oversized request cap check
    let big = format!(r#"{{"id":1,"op":"ping","pad":"{}"}}"#, "x".repeat(512));
    let cap_out = run_cli(
        &["serve", "--stdio", "--max-request-bytes", "128"],
        Some(big.as_bytes()),
    );
    assert_eq!(code_of(&cap_out), 0);
    let cap_j = parse_json(stdout_str(&cap_out).trim());
    assert_eq!(
        field(field(&cap_j, "error"), "code"),
        &ScalarValue::Utf8("REQUEST_TOO_LARGE".into())
    );
}

#[cfg(unix)]
#[test]
fn serve_unix_socket_permissions_rpc_and_cleanup() {
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::net::UnixStream;

    let tmp = TempDir::new("serve-sock");
    let sock = tmp.path("stury.sock");

    let mut child = Command::new(bin())
        .args(["serve", "--socket", sock.to_str().unwrap()])
        .env_remove("STURY_CONFIG")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn serve --socket");

    let deadline = Instant::now() + Duration::from_secs(5);
    while !sock.exists() {
        assert!(Instant::now() < deadline, "socket never appeared");
        std::thread::sleep(Duration::from_millis(10));
    }

    let mode = fs::metadata(&sock).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o600, "socket permissions must be 0600, got {mode:o}");

    let mut stream = UnixStream::connect(&sock).expect("connect unix socket");
    writeln!(
        stream,
        r#"{{"id":1,"op":"query","lang":"sq","filter":"input.x * 2","data":{{"x":21}}}}"#
    )
    .unwrap();
    stream.flush().unwrap();
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let mut line = String::new();
    reader.read_line(&mut line).expect("read socket reply");
    let resp = parse_json(line.trim());
    assert_eq!(field(&resp, "ok"), &ScalarValue::Bool(true));
    assert_eq!(
        field(&resp, "results"),
        &ScalarValue::List(vec![ScalarValue::Int64(42)])
    );
    drop(reader);
    drop(stream);

    // Send SIGINT and verify clean exit + socket file removal.
    let pid = child.id().to_string();
    let _ = Command::new("kill").args(["-INT", &pid]).status();
    let status = child.wait().expect("wait serve");
    assert_eq!(status.code(), Some(0));
    assert!(
        !sock.exists(),
        "socket file should be removed on clean shutdown"
    );
}

// ============================================================================
// 5. Model Context Protocol (`stury --mcp` / `stury mcp`)
// ============================================================================

#[test]
fn mcp_handshake_tools_and_jsonrpc_error_codes() {
    let msgs = concat!(
        r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"test","version":"1.0"}}}"#,
        "\n",
        r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
        "\n",
        r#"{"jsonrpc":"2.0","id":2,"method":"ping"}"#,
        "\n",
        r#"{"jsonrpc":"2.0","id":3,"method":"tools/list"}"#,
        "\n",
        r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"stury_query","arguments":{"filter":"input.a + input.b","data":{"a":10,"b":32}}}}"#,
        "\n",
        r#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"stury_validate","arguments":{"data":"{\"ok\":1}","format":"json"}}}"#,
        "\n",
        r#"{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"stury_diff","arguments":{"old":{"a":1},"new":{"a":2}}}}"#,
        "\n",
        r#"{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"stury_schema_check","arguments":{"schema":{"type":"object","required":["k"]},"data":{"k":1}}}}"#,
        "\n",
        r#"{"jsonrpc":"2.0","id":8,"method":"unknown/method"}"#,
        "\n",
        r#"{"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"nonexistent_tool","arguments":{}}}"#,
        "\n",
        "{broken_json\n",
    );

    let out = run_cli(&["--mcp"], Some(msgs.as_bytes()));
    assert_eq!(code_of(&out), 0, "stderr={}", stderr_str(&out));
    // 11 messages sent, 1 notification -> exactly 10 responses.
    let resps: Vec<ScalarValue> = stdout_str(&out).lines().map(parse_json).collect();
    assert_eq!(resps.len(), 10, "stdout:\n{}", stdout_str(&out));

    // initialize
    let init_res = field(&resps[0], "result");
    assert_eq!(
        field(init_res, "protocolVersion"),
        &ScalarValue::Utf8("2024-11-05".into())
    );
    assert_eq!(
        field(field(init_res, "serverInfo"), "name"),
        &ScalarValue::Utf8("stury".into())
    );

    // ping
    assert_eq!(field(&resps[1], "id"), &ScalarValue::Int64(2));

    // tools/list
    let ScalarValue::List(tools) = field(field(&resps[2], "result"), "tools") else {
        panic!("expected tools array");
    };
    let tool_names: Vec<&str> = tools
        .iter()
        .filter_map(|t| match field(t, "name") {
            ScalarValue::Utf8(s) => Some(s.as_str()),
            _ => None,
        })
        .collect();
    for expected in [
        "stury_query",
        "stury_validate",
        "stury_convert",
        "stury_diff",
        "stury_inspect",
        "stury_schema_check",
        "stury_schema_infer",
    ] {
        assert!(
            tool_names.contains(&expected),
            "missing MCP tool {expected}"
        );
    }

    // tools/call results (query, validate, diff, schema_check)
    for (idx, resp) in resps[3..=6].iter().enumerate() {
        let r = field(resp, "result");
        assert_eq!(
            field(r, "isError"),
            &ScalarValue::Bool(false),
            "idx={} resp={r:?}",
            idx + 3
        );
    }
    let ScalarValue::List(q_content) = field(field(&resps[3], "result"), "content") else {
        panic!("expected content array");
    };
    let ScalarValue::Utf8(q_text) = field(&q_content[0], "text") else {
        panic!("expected text content");
    };
    assert!(q_text.contains("42"), "stury_query result={q_text}");

    // Error codes: -32601 (method not found), -32602 (unknown tool), -32700 (parse error)
    assert_eq!(
        field(field(&resps[7], "error"), "code"),
        &ScalarValue::Int64(-32601)
    );
    assert_eq!(
        field(field(&resps[8], "error"), "code"),
        &ScalarValue::Int64(-32602)
    );
    assert_eq!(
        field(field(&resps[9], "error"), "code"),
        &ScalarValue::Int64(-32700)
    );

    // Also verify Content-Length framing on `stury mcp`.
    let body = r#"{"jsonrpc":"2.0","id":99,"method":"ping"}"#;
    let framed = format!("Content-Length: {}\r\n\r\n{body}", body.len());
    let cl_out = run_cli(&["mcp"], Some(framed.as_bytes()));
    assert_eq!(code_of(&cl_out), 0);
    let cl_s = stdout_str(&cl_out);
    assert!(cl_s.starts_with("Content-Length: "), "{cl_s}");
    assert!(cl_s.contains("\"id\":99"), "{cl_s}");
}

// ============================================================================
// 6. Adversarial Regressions (Wave 2 Hardening)
// ============================================================================

#[test]
fn serve_json_string_scalar_and_raw_field_and_budgets() {
    let reqs = concat!(
        r#"{"id":1,"op":"query","lang":"jq","filter":".","data":"[INFO] hello"}"#,
        "\n",
        r#"{"id":2,"op":"query","lang":"jq","filter":".","format":"json","data":"hello"}"#,
        "\n",
        r#"{"id":3,"op":"query","lang":"jq","filter":".a","raw":"{\"a\":7}"}"#,
        "\n",
    );
    let out = run_cli(&["serve", "--stdio"], Some(reqs.as_bytes()));
    assert_eq!(code_of(&out), 0, "stderr={}", stderr_str(&out));
    let lines: Vec<ScalarValue> = stdout_str(&out).lines().map(parse_json).collect();
    assert_eq!(lines.len(), 3, "stdout:\n{}", stdout_str(&out));
    assert_eq!(field(&lines[0], "ok"), &ScalarValue::Bool(true));
    assert_eq!(
        field(&lines[0], "results"),
        &ScalarValue::List(vec![ScalarValue::Utf8("[INFO] hello".into())])
    );
    assert_eq!(field(&lines[1], "ok"), &ScalarValue::Bool(true));
    assert_eq!(
        field(&lines[1], "results"),
        &ScalarValue::List(vec![ScalarValue::Utf8("hello".into())])
    );
    assert_eq!(field(&lines[2], "ok"), &ScalarValue::Bool(true));
    assert_eq!(
        field(&lines[2], "results"),
        &ScalarValue::List(vec![ScalarValue::Int64(7)])
    );

    // `--max-depth` enforced on request JSON parse and `--max-memory < 64 KiB` works cleanly.
    let deep = format!(
        r#"{{"id":1,"op":"query","filter":".","data":{}"#,
        "[[[[[[[[1]]]]]]]]}"
    );
    let out_d = run_cli(
        &[
            "serve",
            "--stdio",
            "--max-depth",
            "4",
            "--max-memory",
            "4096",
        ],
        Some(format!("{deep}\n").as_bytes()),
    );
    assert_eq!(code_of(&out_d), 0);
    let r = parse_json(stdout_str(&out_d).trim());
    assert_eq!(field(&r, "ok"), &ScalarValue::Bool(false));
}

#[test]
fn mcp_header_order_jsonrpc_validation_and_version_negotiation() {
    // 1. Content-Type before Content-Length must NOT emit a spurious -32700 error.
    let body = r#"{"jsonrpc":"2.0","id":7,"method":"ping"}"#;
    let reordered = format!(
        "Content-Type: application/vscode-jsonrpc; charset=utf-8\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    let out = run_cli(&["mcp"], Some(reordered.as_bytes()));
    assert_eq!(code_of(&out), 0, "stderr={}", stderr_str(&out));
    let s = stdout_str(&out);
    assert!(s.starts_with("Content-Length: "), "{s}");
    assert!(
        !s.contains("-32700"),
        "spurious parse error on reordered headers:\n{s}"
    );
    assert!(s.contains("\"id\":7"), "{s}");

    // 2. Missing/wrong jsonrpc, invalid id types, and bogus protocolVersion negotiation.
    let msgs = concat!(
        r#"{"id":1,"method":"ping"}"#,
        "\n",
        r#"{"jsonrpc":"1.0","id":2,"method":"ping"}"#,
        "\n",
        r#"{"jsonrpc":"2.0","id":{"bad":1},"method":"ping"}"#,
        "\n",
        r#"{"jsonrpc":"2.0","id":true,"method":"ping"}"#,
        "\n",
        r#"{"jsonrpc":"2.0","id":5,"method":"initialize","params":{"protocolVersion":"bogus-9999"}}"#,
        "\n",
    );
    let out2 = run_cli(&["--mcp"], Some(msgs.as_bytes()));
    assert_eq!(code_of(&out2), 0, "stderr={}", stderr_str(&out2));
    let resps: Vec<ScalarValue> = stdout_str(&out2).lines().map(parse_json).collect();
    assert_eq!(resps.len(), 5, "stdout:\n{}", stdout_str(&out2));
    for (idx, r) in resps[0..4].iter().enumerate() {
        assert_eq!(
            field(field(r, "error"), "code"),
            &ScalarValue::Int64(-32600),
            "expected -32600 at idx={idx}: {r:?}"
        );
    }
    assert_eq!(
        field(field(&resps[4], "result"), "protocolVersion"),
        &ScalarValue::Utf8("2024-11-05".into())
    );
}

#[cfg(unix)]
#[test]
fn serve_unix_socket_refuses_live_hijack_and_long_path() {
    use std::os::unix::net::UnixStream;

    let tmp = TempDir::new("serve-hijack");
    let sock = tmp.path("live.sock");

    let mut first = Command::new(bin())
        .args(["serve", "--socket", sock.to_str().unwrap()])
        .env_remove("STURY_CONFIG")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn first serve");

    let deadline = Instant::now() + Duration::from_secs(5);
    while !sock.exists() {
        assert!(Instant::now() < deadline, "socket never appeared");
        std::thread::sleep(Duration::from_millis(10));
    }

    // Launching a second server on the SAME live socket must fail and NOT hijack it.
    let second = run_cli(&["serve", "--socket", sock.to_str().unwrap()], None);
    assert_eq!(code_of(&second), 2, "stderr={}", stderr_str(&second));
    assert!(
        stderr_str(&second).contains("already in use"),
        "expected live-socket error:\n{}",
        stderr_str(&second)
    );

    // First daemon must still be alive and serving on the original socket!
    let mut stream = UnixStream::connect(&sock).expect("first daemon should still accept");
    writeln!(stream, r#"{{"id":1,"op":"ping"}}"#).unwrap();
    stream.flush().unwrap();
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let mut line = String::new();
    reader.read_line(&mut line).expect("read ping reply");
    assert_eq!(
        field(&parse_json(line.trim()), "ok"),
        &ScalarValue::Bool(true)
    );
    drop(reader);
    drop(stream);

    let pid = first.id().to_string();
    let _ = Command::new("kill").args(["-INT", &pid]).status();
    let _ = first.wait();

    // Overlong sun_path must fail upfront with a clear usage error.
    let too_long = format!("/tmp/{}.sock", "a".repeat(120));
    let long_out = run_cli(&["serve", "--socket", &too_long], None);
    assert_eq!(code_of(&long_out), 2);
    assert!(
        stderr_str(&long_out).contains("sun_path"),
        "expected sun_path error:\n{}",
        stderr_str(&long_out)
    );
}

#[test]
fn follow_from_start_eof_default_max_events_filter_large_chunk_and_args() {
    let tmp = TempDir::new("follow-adv");

    // 1. Default (without --from-start) skips pre-existing lines and tails only newly appended ones.
    let eof_log = tmp.write("eof.ndjson", "{\"n\":1}\n{\"n\":2}\n");
    let child = Command::new(bin())
        .args([
            "--follow",
            "--follow-poll-ms",
            "10",
            "--follow-max-events",
            "1",
            "--jq",
            ".n",
            eof_log.to_str().unwrap(),
        ])
        .env_remove("STURY_CONFIG")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn follow eof");
    std::thread::sleep(Duration::from_millis(60));
    let mut f = OpenOptions::new().append(true).open(&eof_log).unwrap();
    writeln!(f, r#"{{"n":3}}"#).unwrap();
    f.flush().unwrap();
    let out = child.wait_with_output().expect("wait follow eof");
    assert_eq!(code_of(&out), 0, "stderr={}", stderr_str(&out));
    assert_eq!(stdout_str(&out), "3\n");

    // 2. `--follow-max-events 1` with `select(.keep)` counts emitted events, not filtered-out lines.
    let filt_log = tmp.write(
        "filt.ndjson",
        "{\"keep\":false,\"id\":1}\n{\"keep\":false,\"id\":2}\n{\"keep\":true,\"id\":3}\n",
    );
    let out_f = run_cli(
        &[
            "--follow",
            "--from-start",
            "--follow-poll-ms",
            "10",
            "--follow-max-events",
            "1",
            "--jq",
            "select(.keep) | .id",
            filt_log.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&out_f), 0, "stderr={}", stderr_str(&out_f));
    assert_eq!(stdout_str(&out_f), "3\n");

    // 3. Large multi-line chunk exercises O(N) cursor (4000 lines in one chunk).
    let mut bulk = String::with_capacity(4000 * 12);
    for i in 0..4000 {
        bulk.push_str(&format!("{{\"i\":{i}}}\n"));
    }
    let bulk_log = tmp.write("bulk.ndjson", bulk.as_bytes());
    let out_b = run_cli(
        &[
            "--follow",
            "--from-start",
            "--follow-poll-ms",
            "5",
            "--follow-max-events",
            "4000",
            "--jq",
            ".i",
            bulk_log.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_of(&out_b), 0, "stderr={}", stderr_str(&out_b));
    assert_eq!(stdout_str(&out_b).lines().count(), 4000);

    // 4. Arg parsing: missing file reports ENOENT; `--follow --jq file.ndjson` works; `--follow .` rejects missing file.
    let missing = tmp.path("does_not_exist.ndjson");
    let out_miss = run_cli(&["--follow", missing.to_str().unwrap()], None);
    assert_eq!(code_of(&out_miss), 2);
    assert!(
        stderr_str(&out_miss).contains("does_not_exist.ndjson"),
        "expected ENOENT for missing file:\n{}",
        stderr_str(&out_miss)
    );

    let one_log = tmp.write("one.ndjson", "{\"ok\":1}\n");
    let out_jq_only = run_cli(
        &[
            "--follow",
            "--from-start",
            "--follow-max-events",
            "1",
            "--jq",
            one_log.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(
        code_of(&out_jq_only),
        0,
        "stderr={}",
        stderr_str(&out_jq_only)
    );
    assert_eq!(stdout_str(&out_jq_only).trim(), "{\"ok\":1}");

    let out_dot = run_cli(&["--follow", "."], None);
    assert_eq!(code_of(&out_dot), 2);
    assert!(stderr_str(&out_dot).contains("requires at least one file path"));
}

#[cfg(unix)]
#[test]
fn follow_sigint_exits_130() {
    let tmp = TempDir::new("follow-sigint");
    let log = tmp.write("idle.ndjson", "");

    let mut child = Command::new(bin())
        .args([
            "--follow",
            "--follow-poll-ms",
            "10",
            "input",
            log.to_str().unwrap(),
        ])
        .env_remove("STURY_CONFIG")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn follow sigint");

    std::thread::sleep(Duration::from_millis(60));
    let pid = child.id().to_string();
    let _ = Command::new("kill").args(["-INT", &pid]).status();
    let status = child.wait().expect("wait follow sigint");
    assert_eq!(
        status.code(),
        Some(130),
        "follow must exit 130 on SIGINT, got {status:?}"
    );
}

#[test]
fn repl_load_enforces_max_memory_and_max_depth() {
    let tmp = TempDir::new("repl-budget");
    let deep = tmp.write("deep.json", "[[[[[[[[1]]]]]]]]");
    let csv = tmp.write(
        "big.csv",
        "a,b\n1,aaaaaaaaaaaa\n2,bbbbbbbbbbbb\n3,cccccccccccc\n",
    );

    let script = format!(
        ":load {}\n:load {}\n:quit\n",
        deep.to_str().unwrap(),
        csv.to_str().unwrap()
    );
    let out = run_cli(
        &["repl", "--max-depth", "4", "--max-memory", "64"],
        Some(script.as_bytes()),
    );
    assert_eq!(code_of(&out), 0);
    let se = stderr_str(&out);
    assert!(
        se.contains("error:"),
        "expected depth/memory errors on stderr:\n{se}"
    );
}
