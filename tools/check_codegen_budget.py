#!/usr/bin/env python3
"""Inspect release binary `.text` size and top symbols with optional budget checks."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys


def parse_text_section_bytes(binary: str) -> int:
    """Return the size of the executable `.text` / `__text` section in bytes."""
    if sys.platform == "darwin":
        out = subprocess.check_output(["size", "-m", binary], text=True)
        for line in out.splitlines():
            m = re.match(r"^\s*Section __text:\s+(\d+)", line)
            if m:
                return int(m.group(1))
    else:
        out = subprocess.check_output(["size", "-A", binary], text=True)
        for line in out.splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0] == ".text":
                return int(parts[1])
    raise RuntimeError(f"could not determine .text/__text section size for {binary}")


def parse_text_symbols(binary: str) -> list[tuple[int, str]]:
    """Return `(size_bytes, symbol_name)` pairs for defined text symbols, largest first."""
    if sys.platform == "darwin":
        out = subprocess.check_output(["nm", "-n", "--defined-only", binary], text=True)
        lines = out.splitlines()
        syms: list[tuple[int, str]] = []
        for i in range(len(lines) - 1):
            cur = lines[i].split()
            nxt = lines[i + 1].split()
            if len(cur) >= 3 and len(nxt) >= 3 and cur[1] in ("T", "t"):
                try:
                    a1 = int(cur[0], 16)
                    a2 = int(nxt[0], 16)
                except ValueError:
                    continue
                if a2 > a1:
                    syms.append((a2 - a1, cur[2]))
        syms.sort(key=lambda item: item[0], reverse=True)
        return syms

    out = subprocess.check_output(["nm", "-S", "--size-sort", "--defined-only", binary], text=True)
    syms = []
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 4 and parts[2] in ("T", "t"):
            try:
                sz = int(parts[1], 16)
            except ValueError:
                continue
            if sz > 0:
                syms.append((sz, parts[3]))
    syms.sort(key=lambda item: item[0], reverse=True)
    return syms


def demangle(names: list[str]) -> list[str]:
    if not names:
        return []
    if shutil.which("rustfilt"):
        proc = subprocess.run(
            ["rustfilt"],
            input="\n".join(names),
            text=True,
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0:
            lines = proc.stdout.splitlines()
            if len(lines) == len(names):
                return lines
    return names


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Report release `.text` size and top symbols with optional budget checks."
    )
    parser.add_argument(
        "--bin",
        default="target/release/stury",
        help="Path to release binary (default: target/release/stury)",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=20,
        help="Number of largest text symbols to print (default: 20)",
    )
    parser.add_argument(
        "--max-text-mb",
        type=float,
        default=None,
        help="Fail if total .text/__text size exceeds this many MiB",
    )
    parser.add_argument(
        "--max-fn-kb",
        type=float,
        default=None,
        help="Fail if the largest text symbol exceeds this many KiB",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON summary",
    )
    args = parser.parse_args()

    if not os.path.isfile(args.bin):
        print(f"error: binary not found: {args.bin}", file=sys.stderr)
        return 2

    text_bytes = parse_text_section_bytes(args.bin)
    syms = parse_text_symbols(args.bin)
    top = syms[: max(0, args.top)]
    demangled = demangle([name for _, name in top])

    text_mb = text_bytes / (1024 * 1024)
    max_fn_bytes = syms[0][0] if syms else 0
    max_fn_kb = max_fn_bytes / 1024

    failures: list[str] = []
    if args.max_text_mb is not None and text_mb > args.max_text_mb:
        failures.append(
            f".text budget exceeded: {text_mb:.2f} MiB > {args.max_text_mb:.2f} MiB"
        )
    if args.max_fn_kb is not None and max_fn_kb > args.max_fn_kb:
        top_name = demangled[0] if demangled else (syms[0][1] if syms else "<none>")
        failures.append(
            f"max function budget exceeded: {max_fn_kb:.1f} KiB > {args.max_fn_kb:.1f} KiB ({top_name})"
        )

    if args.json:
        payload = {
            "binary": args.bin,
            "text_bytes": text_bytes,
            "text_mib": round(text_mb, 3),
            "max_fn_bytes": max_fn_bytes,
            "max_fn_kib": round(max_fn_kb, 2),
            "top": [
                {"bytes": sz, "kib": round(sz / 1024, 2), "symbol": name}
                for (sz, _), name in zip(top, demangled)
            ],
            "failures": failures,
        }
        print(json.dumps(payload, indent=2))
    else:
        print(
            f"binary: {args.bin}\n"
            f"__text: {text_bytes:,} B ({text_bytes / 1024:.1f} KiB / {text_mb:.2f} MiB)\n"
            f"top {len(top)} symbols:"
        )
        for idx, ((sz, _), name) in enumerate(zip(top, demangled), 1):
            print(f"  {idx:2d}. {sz:8d} B ({sz / 1024:6.1f} KiB)  {name}")
        for msg in failures:
            print(f"FAIL: {msg}", file=sys.stderr)

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
