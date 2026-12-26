#!/usr/bin/env python3
"""Executable smoke check for documented CLI verbs and workflows across docs/cli.md, docs/guide.md, and docs/stury.1."""

from __future__ import annotations

import argparse
import pathlib
import re
import subprocess
import sys
import tempfile

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
LEAK_TOKENS = (
    "panicked at",
    "RUST_BACKTRACE",
    "thread 'main' panicked",
    "Segmentation fault",
    "ParseErrorKind::",
    "WriteError::",
)


def default_bin() -> pathlib.Path | None:
    for cand in (
        REPO_ROOT / "target" / "release-cli" / "stury",
        REPO_ROOT / "target" / "release" / "stury",
        REPO_ROOT / "target" / "debug" / "stury",
        REPO_ROOT / "target" / "release-cli" / "stury.exe",
        REPO_ROOT / "target" / "debug" / "stury.exe",
    ):
        if cand.is_file():
            return cand
    return None


def check_stderr_clean(label: str, stderr: str) -> None:
    for tok in LEAK_TOKENS:
        if tok in stderr:
            raise AssertionError(
                f"{label}: stderr leaked internal token {tok!r}: {stderr!r}"
            )


def run_cmd(
    bin_path: pathlib.Path,
    label: str,
    args: list[str],
    *,
    stdin_data: bytes = b"",
    expect_rc: int = 0,
    expect_substr: str = "",
    expect_stderr_substr: str = "",
    cwd: pathlib.Path | None = None,
) -> str:
    res = subprocess.run(
        [str(bin_path), *args], input=stdin_data, capture_output=True, cwd=cwd
    )
    out = res.stdout.decode("utf-8", errors="replace")
    err = res.stderr.decode("utf-8", errors="replace")
    check_stderr_clean(label, err)
    if res.returncode != expect_rc:
        raise AssertionError(
            f"{label}: exit={res.returncode} want={expect_rc}\nargs={args}\nstdout={out!r}\nstderr={err!r}"
        )
    if expect_substr and expect_substr not in out:
        raise AssertionError(f"{label}: missing {expect_substr!r} in stdout={out!r}")
    if expect_stderr_substr and expect_stderr_substr not in err:
        raise AssertionError(
            f"{label}: missing {expect_stderr_substr!r} in stderr={err!r}"
        )
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Smoke-test documented stury CLI examples.")
    ap.add_argument(
        "--bin",
        type=pathlib.Path,
        default=default_bin(),
        help="Path to stury CLI binary",
    )
    args = ap.parse_args()
    if args.bin is None or not args.bin.is_file():
        raise SystemExit(
            "stury binary not found; build with `cargo build --bin stury` or pass --bin"
        )

    bin_path = args.bin.resolve()
    print(f"== checking CLI docs against {bin_path}")

    # 1. Verify documented top-level verbs appear in `--help` and key doc files.
    all_verbs = (
        "validate",
        "check",
        "fmt",
        "edit",
        "patch",
        "diff",
        "merge",
        "inspect",
        "schema",
        "config",
        "db",
        "repl",
        "serve",
        "mcp",
        "completions",
        "help",
    )
    help_out = run_cmd(bin_path, "help", ["--help"])
    for verb in all_verbs:
        if not re.search(rf"(?m)(?:^\s*|\|\s*){re.escape(verb)}\b", help_out):
            raise AssertionError(f"--help missing documented verb {verb!r}:\n{help_out}")

    doc_verbs = {
        "docs/cli.md": all_verbs,
        "docs/stury.1": all_verbs,
        "docs/guide.md": ("validate", "convert", "edit", "diff", "merge", "schema"),
    }
    for doc_name, verbs in doc_verbs.items():
        p = REPO_ROOT / doc_name
        if not p.is_file():
            raise AssertionError(f"missing doc file: {p}")
        text = p.read_text(encoding="utf-8")
        for verb in verbs:
            if not re.search(rf"\b{re.escape(verb)}\b", text):
                raise AssertionError(f"{doc_name} missing documented verb {verb!r}")

    # 2. Run representative documented CLI workflows in an isolated temp dir.
    with tempfile.TemporaryDirectory(prefix="stury-docs-smoke-") as tmp_str:
        tmp = pathlib.Path(tmp_str)
        data_json = tmp / "data.json"
        data2_json = tmp / "data2.json"
        base_json = tmp / "base.json"
        ours_json = tmp / "ours.json"
        theirs_json = tmp / "theirs.json"
        users_csv = tmp / "users.csv"
        cfg_toml = tmp / "config.toml"
        deploy_yaml = tmp / "deploy.yaml"
        page_html = tmp / "page.html"
        doc_xml = tmp / "doc.xml"
        schema_json = tmp / "schema.json"

        data_json.write_text('{"id":1,"name":"ada","items":[1,2,3]}\n', encoding="utf-8")
        data2_json.write_text('{"id":1,"name":"grace","items":[1,2,3]}\n', encoding="utf-8")
        base_json.write_text('{"a":1,"b":2}\n', encoding="utf-8")
        ours_json.write_text('{"a":10,"b":2}\n', encoding="utf-8")
        theirs_json.write_text('{"a":1,"b":20}\n', encoding="utf-8")
        users_csv.write_text("id,name,score\n1,ada,95\n2,bob,70\n", encoding="utf-8")
        cfg_toml.write_text('[server]\nhost = "localhost"\nport = 8080\n', encoding="utf-8")
        deploy_yaml.write_text("kind: Deployment\nmetadata:\n  name: web\n", encoding="utf-8")
        page_html.write_text(
            '<!doctype html><html><body><p class="hi">hello</p></body></html>\n',
            encoding="utf-8",
        )
        doc_xml.write_text(
            '<catalog><book id="1"><title>Stury</title></book></catalog>\n',
            encoding="utf-8",
        )
        schema_json.write_text(
            '{"type":"object","required":["id","name"],"properties":{"id":{"type":"integer"},"name":{"type":"string"}}}\n',
            encoding="utf-8",
        )

        checks = [
            ("jq -c", ["--jq", "-c", ".name", str(data_json)], b"", 0, '"ada"'),
            (
                "sql",
                ["--sql", "SELECT name FROM input WHERE score > 80", str(users_csv)],
                b"",
                0,
                "ada",
            ),
            ("sq", ["--sq", "input.metadata.name", str(deploy_yaml)], b"", 0, '"web"'),
            ("xpath", ["--xpath", "string(//title)", "-r", str(doc_xml)], b"", 0, "Stury"),
            ("css", ["--css", "p.hi", "-r", str(page_html)], b"", 0, "hello"),
            ("jsonpath", ["--jsonpath", "$.items[1]", str(data_json)], b"", 0, "2"),
            ("fmt toml->json", ["fmt", "--to", "json", str(cfg_toml)], b"", 0, '"localhost"'),
            ("edit", ["edit", "--jq", ".id = 2", str(data_json)], b"", 0, '"id":2'),
            ("diff", ["diff", str(data_json), str(data2_json)], b"", 1, "grace"),
            ("merge", ["merge", str(base_json), str(ours_json), str(theirs_json)], b"", 0, '"a":10'),
            ("check ok", ["check", "--schema", str(schema_json), str(data_json)], b"", 0, ""),
            ("inspect", ["inspect", str(users_csv)], b"", 0, "csv"),
            ("schema infer", ["schema", "infer", str(data_json)], b"", 0, '"properties"'),
            ("completions bash", ["completions", "bash"], b"", 0, "stury"),
            ("help formats", ["help", "formats"], b"", 0, "json"),
            (
                "piped json jq",
                ["--jq", "-c", ".name"],
                b'{"name":"ada"}\n',
                0,
                '"ada"',
            ),
        ]
        for label, cmd_args, stdin_data, rc, want in checks:
            run_cmd(
                bin_path,
                label,
                cmd_args,
                stdin_data=stdin_data,
                expect_rc=rc,
                expect_substr=want,
            )
            print(f"  ok  {label}")

        # 3. Smoke `stury db` workflow (init, import, export, status, verify, index, compact).
        db_dir = tmp / "smoke.dbsty"
        db_checks = [
            ("db init", ["db", "init", str(db_dir)], 0, ""),
            ("db import csv", ["db", "import", str(db_dir), "users", str(users_csv), "--key", "id"], 0, ""),
            ("db export json", ["db", "export", str(db_dir), "users", "--to", "json"], 0, "ada"),
            ("db status", ["db", "status", str(db_dir)], 0, "users"),
            ("db verify", ["db", "verify", str(db_dir)], 0, ""),
            ("db index create", ["db", "index", "create", str(db_dir), "users", "idx_name", "--cols", "name", "--secondary"], 0, ""),
            ("db index list", ["db", "index", "list", str(db_dir)], 0, "idx_name"),
            ("db compact", ["db", "compact", str(db_dir)], 0, ""),
        ]
        for label, cmd_args, rc, want in db_checks:
            run_cmd(bin_path, label, cmd_args, expect_rc=rc, expect_substr=want)
            print(f"  ok  {label}")

    print(f"== {len(checks) + len(db_checks)} CLI doc smoke checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
