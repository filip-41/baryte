# Third-Party Notices

`stury` is licensed under the [MIT License](LICENSE). This file records all direct and transitive Rust crate dependencies (generated from `cargo metadata --format-version 1 --all-features`), third-party test fixtures, and published format/algorithm attributions.

---

## Rust Crate Dependencies

### Direct Dependencies (`Cargo.toml`)

| Crate | Version | License | Feature Scope | Repository |
| --- | --- | --- | --- | --- |
| `base64` | `0.22.1` | `MIT OR Apache-2.0` | `query-core` | https://github.com/marshallpierce/rust-base64 |
| `lexopt` | `0.3.2` | `MIT` | `cli` | https://github.com/blyxxyz/lexopt |
| `libm` | `0.2.16` | `MIT` | `__sketches`, `fmt-sheet` | https://github.com/rust-lang/compiler-builtins |
| `memchr` | `2.8.4` | `Unlicense OR MIT` | unconditional | https://github.com/BurntSushi/memchr |
| `miniz_oxide` | `0.8.9` | `MIT OR Zlib OR Apache-2.0` | `io-gzip` | https://github.com/Frommi/miniz_oxide/tree/master/miniz_oxide |
| `regex-automata` | `0.4.19` | `MIT OR Apache-2.0` | `__regex` | https://github.com/rust-lang/regex |
| `ruzstd` | `0.8.3` | `MIT` | `io-zstd` | https://github.com/KillingSpark/zstd-rs |
| `serde` | `1.0.230` | `MIT OR Apache-2.0` | `serde` (opt-in only) | https://github.com/serde-rs/serde |
| `zlib-rs` | `0.6.10` | `Zlib` | `io-gzip` (non-Wasm) | https://github.com/trifectatechfoundation/zlib-rs |
| `zstd` | `0.14.6` | `BSD-3-Clause` | `io-zstd-c` (non-Wasm) | https://github.com/gyscos/zstd-rs |

### Transitive Dependencies (`Cargo.lock`)

| Crate | Version | License | Pulled In By | Repository |
| --- | --- | --- | --- | --- |
| `adler2` | `2.0.1` | `0BSD OR MIT OR Apache-2.0` | `miniz_oxide` | https://github.com/oyvindln/adler2 |
| `aho-corasick` | `1.1.5` | `Unlicense OR MIT` | `regex-automata` | https://github.com/BurntSushi/aho-corasick |
| `cc` | `1.15.0` | `MIT OR Apache-2.0` | `zstd-sys` (build) | https://github.com/rust-lang/cc-rs |
| `cfg-if` | `1.0.5` | `MIT OR Apache-2.0` | `getrandom` | https://github.com/rust-lang/cfg-if |
| `find-msvc-tools` | `0.1.18` | `MIT OR Apache-2.0` | `cc` (build) | https://github.com/rust-lang/cc-rs |
| `getrandom` | `0.4.4` | `MIT OR Apache-2.0` | `ruzstd` | https://github.com/rust-random/getrandom |
| `jobserver` | `0.1.36` | `MIT OR Apache-2.0` | `cc` (build) | https://github.com/rust-lang/jobserver-rs |
| `libc` | `0.2.192` | `MIT OR Apache-2.0` | `getrandom`, `zstd-sys` | https://github.com/rust-lang/libc |
| `pkg-config` | `0.3.34` | `MIT OR Apache-2.0` | `zstd-sys` (build) | https://github.com/rust-lang/pkg-config-rs |
| `proc-macro2` | `1.0.109` | `MIT OR Apache-2.0` | `serde_derive` (opt-in `serde`) | https://github.com/dtolnay/proc-macro2 |
| `quote` | `1.0.47` | `MIT OR Apache-2.0` | `serde_derive` (opt-in `serde`) | https://github.com/dtolnay/quote |
| `r-efi` | `7.2.0` | `MIT OR Apache-2.0 OR LGPL-2.1-or-later` | `getrandom` (UEFI target) | https://github.com/r-efi/r-efi |
| `regex-syntax` | `0.8.12` | `MIT OR Apache-2.0` | `regex-automata` | https://github.com/rust-lang/regex |
| `serde_core` | `1.0.230` | `MIT OR Apache-2.0` | `serde` (opt-in) | https://github.com/serde-rs/serde |
| `serde_derive` | `1.0.230` | `MIT OR Apache-2.0` | `serde` (opt-in) | https://github.com/serde-rs/serde |
| `shlex` | `2.0.1` | `MIT OR Apache-2.0` | `cc` (build) | https://github.com/comex/rust-shlex |
| `syn` | `3.0.10` | `MIT OR Apache-2.0` | `serde_derive` (opt-in `serde`) | https://github.com/dtolnay/syn |
| `unicode-ident` | `1.0.27` | `(MIT OR Apache-2.0) AND Unicode-3.0` | `proc-macro2` (opt-in `serde`) | https://github.com/dtolnay/unicode-ident |
| `zstd-safe` | `8.5.0` | `BSD-3-Clause` | `zstd` (`io-zstd-c`) | https://github.com/gyscos/zstd-rs |
| `zstd-sys` | `2.2.1+zstd.1.6.0` | `BSD-3-Clause AND BSD-2-Clause` | `zstd` (`io-zstd-c`, bundles Meta Zstandard 1.6.0) | https://github.com/gyscos/zstd-rs |

*(Workspace crates `stury` and `stury-derive` are authored in this repository under the MIT License. `stury-derive` has zero external dependencies.)*

### License Summary

All external crates are redistributed under permissive open-source licenses compatible with `stury`'s MIT License:

- **MIT / Apache-2.0 / Unlicense / 0BSD / Zlib / Unicode-3.0:** Permissive licenses requiring preservation of copyright and permission notices in source or binary distributions.
- **BSD-2-Clause & BSD-3-Clause (`zstd`, `zstd-safe`, `zstd-sys` / Zstandard):** Requires preserving copyright notices, list of conditions, and disclaimer, and prohibits unauthorized endorsement using contributor names.
- **`r-efi`:** Used exclusively under the `MIT` or `Apache-2.0` option of its triple license (`MIT OR Apache-2.0 OR LGPL-2.1-or-later`).

---

## Published Specifications & Algorithm Attributions

`stury` contains clean-room Rust implementations informed by the following open specifications and peer-reviewed algorithms:

- **Apache Arrow C Data & C Stream Interface / IPC Format** — Apache Software Foundation (Apache-2.0 specification).
- **Apache Parquet Format, Page Index, Split Block Bloom Filter (`Sbbf256`), and VARIANT v1 Specification** — Apache Software Foundation (Apache-2.0 specification).
- **Vortex Encoding Cascades & ALP / ALP-RD** — Inspired by SpiralDB Vortex columnar encoding architecture and Afroozeh et al., *"ALP: Adaptive Lossless floating-Point Compression"* (SIGMOD 2024).
- **UltraLogLog** — Otmar Ertl, *"UltraLogLog: A Practical and More Space-Efficient Alternative to HyperLogLog for Approximate Distinct Counting"* (VLDB 2024).
- **KLL Quantile Sketch** — Karnin, Lang, Liberty, *"Optimal Quantile Approximation in Streams"* (FOCS 2016).
- **DDSketch** — Masson, Rim, Lee, *"DDSketch: A Fast and Fully-Mergeable Quantile Sketch with Relative-Error Guarantees"* (VLDB 2019).
- **Trigram Regular Expression Indexing** — Russ Cox, *"Regular Expression Matching with a Trigram Index"* (2012).
- **W3C XSD 1.0 Counting Glushkov Automata & UPA** — Kilpeläinen & Tuhkanen / W3C XML Schema 1.0 specification.

---

## Third-Party Test Fixtures

### JSONTestSuite

- **Source:** https://github.com/nst/JSONTestSuite
- **Location:** `tests/fixtures/JSONTestSuite/`
- **License:** MIT License
- **Copyright:** Copyright (c) 2016 Nicolas Seriot

```text
MIT License

Copyright (c) 2016 Nicolas Seriot

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
