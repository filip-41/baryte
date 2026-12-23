//! Simple JSON throughput benchmark for `validate` and `build`.
//!
//! Run on explicit files:
//! `cargo run --release --example bench_json -- file1.json file2.json`
//!
//! Or, when a fixture directory is available via `BARYTE_FIXTURES_DIR`:
//! `BARYTE_FIXTURES_DIR=/path/to/json-files cargo run --release --example bench_json`

use std::env;
use std::fs;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::process;
use std::time::Instant;

use baryte::formats::json::{build, validate};
use baryte::kern::detect_tier;

fn median_ns<F: FnMut() -> u64>(mut f: F, iters: usize) -> (f64, u64) {
    let mut chk = 0u64;
    for _ in 0..3 {
        chk ^= black_box(f());
    }
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        chk ^= black_box(f());
        times.push(t0.elapsed().as_nanos() as f64);
    }
    times.sort_by(|a, b| a.total_cmp(b));
    (times[iters / 2], chk)
}

fn gbps(bytes: usize, ns: f64) -> f64 {
    (bytes as f64) / ns
}

fn collect_inputs() -> Vec<(String, PathBuf)> {
    let cli: Vec<PathBuf> = env::args_os().skip(1).map(PathBuf::from).collect();
    if !cli.is_empty() {
        return cli
            .into_iter()
            .map(|p| {
                let name = p
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("input")
                    .to_owned();
                (name, p)
            })
            .collect();
    }

    if let Ok(dir) = env::var("BARYTE_FIXTURES_DIR") {
        let mut files = Vec::new();
        if let Ok(entries) = fs::read_dir(&dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.extension().is_some_and(|e| e == "json") {
                    let name = p
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("fixture")
                        .to_owned();
                    files.push((name, p));
                }
            }
        }
        files.sort_by(|a, b| a.0.cmp(&b.0));
        return files;
    }

    let sibling = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join("stury/bench/fixtures");
    let defaults = [
        ("logs", "logs.json"),
        ("twitter", "corpus/twitter.json"),
        ("citm", "corpus/citm_catalog.json"),
        ("canada", "corpus/canada.json"),
        ("wide", "wide.json"),
        ("pretty", "pretty.json"),
        ("nested", "nested.json"),
        ("deep", "deep.json"),
        ("escape", "escape.json"),
        ("utf8", "utf8.json"),
        ("longtext", "longtext.json"),
    ];
    defaults
        .into_iter()
        .filter_map(|(name, rel)| {
            let p = sibling.join(rel);
            p.exists().then(|| (name.to_owned(), p))
        })
        .collect()
}

fn main() {
    let inputs = collect_inputs();
    if inputs.is_empty() {
        eprintln!(
            "usage: cargo run --release --example bench_json -- <file1.json> [file2.json ...]"
        );
        eprintln!(
            "   or: BARYTE_FIXTURES_DIR=/path/to/dir cargo run --release --example bench_json"
        );
        process::exit(2);
    }

    println!("baryte JSON benchmark (isa={})", detect_tier().as_str());
    println!();
    println!(
        "{:<16} {:>8} {:>9} | {:>10} {:>10}",
        "fixture", "size", "nodes", "validate", "build"
    );
    println!("{}", "-".repeat(64));

    let mut sum_val = 0.0;
    let mut sum_bld = 0.0;

    for (name, path) in &inputs {
        let data = fs::read(path).unwrap_or_else(|e| {
            eprintln!("failed to read {}: {e}", path.display());
            process::exit(1);
        });
        let len = data.len();
        let iters_v = if len < 2_500_000 { 31 } else { 15 };
        let iters_b = if len < 2_500_000 { 25 } else { 11 };

        let nodes = build(&data).expect("valid JSON").nodes().len();
        let (ns_v, _) = median_ns(
            || {
                validate(black_box(&data)).unwrap();
                len as u64
            },
            iters_v,
        );
        let (ns_b, _) = median_ns(
            || {
                let t = build(black_box(&data)).unwrap();
                t.nodes().len() as u64 ^ t.root_close()
            },
            iters_b,
        );
        let gv = gbps(len, ns_v);
        let gb = gbps(len, ns_b);
        sum_val += gv;
        sum_bld += gb;

        println!(
            "{:<16} {:>6.2}MB {:>9} | {:>7.2} GB/s {:>7.2} GB/s",
            name,
            (len as f64) / (1024.0 * 1024.0),
            nodes,
            gv,
            gb
        );
    }
    let n = inputs.len() as f64;
    println!("{}", "-".repeat(64));
    println!(
        "{:<16} {:>8} {:>9} | {:>7.2} GB/s {:>7.2} GB/s",
        "MEAN",
        "",
        "",
        sum_val / n,
        sum_bld / n
    );
}
