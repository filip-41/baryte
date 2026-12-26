//! `stury-bench`: Unified, reproducible multi-format library & CLI benchmark harness for `stury`.
//!
//! Subcommands:
//! - `stury-bench fixtures [--check] [--generated-only] [--force] [--print-hashes]`
//! - `stury-bench lib [--suite NAME[,NAME...]] [--json OUT] [--md OUT] [--quick] [--rounds N]`
//! - `stury-bench cli [--suite NAME[,NAME...]] [--stury PATH] [--json OUT] [--md OUT] [--rounds N]`
//! - `stury-bench ab --base BASE.json --cand CAND.json [--md OUT]`
//! - `stury-bench report --in RUN.json [--md OUT]`

mod ab;
mod cli_bench;
mod counters;
mod r#gen;
mod lib_bench;
mod model;
mod report;
mod timing;

use std::fs;
use std::path::{Path, PathBuf};
use std::process;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::cli_bench::{ALL_CLI_SUITES, CliBenchConfig, run_cli_suites};
use crate::counters::read_hw_counters;
use crate::r#gen::{
    FixtureOpts, default_fixtures_dir, default_manifest_path, materialize_fixtures,
};
use crate::lib_bench::{ALL_SUITES, run_suites};
use crate::model::{HostInfo, RunReport};
use crate::timing::BenchConfig;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_usage();
        return;
    }

    let code = match args[0].as_str() {
        "fixtures" => cmd_fixtures(&args[1..]),
        "lib" => cmd_lib(&args[1..]),
        "cli" => cmd_cli(&args[1..]),
        "ab" => cmd_ab(&args[1..]),
        "report" => cmd_report(&args[1..]),
        other => {
            eprintln!("unknown subcommand `{other}`");
            print_usage();
            2
        }
    };
    process::exit(code);
}

fn print_usage() {
    eprintln!(
        "stury-bench — reproducible multi-format benchmark harness for stury\n\n\
USAGE:\n\
  stury-bench fixtures [--check] [--generated-only] [--force] [--print-hashes] [--dir DIR]\n\
  stury-bench lib [--suite LIST] [--json OUT] [--md OUT] [--quick] [--rounds N] [--dir DIR]\n\
  stury-bench cli [--suite LIST] [--stury PATH] [--json OUT] [--md OUT] [--quick] [--rounds N] [--dir DIR]\n\
  stury-bench ab --base BASE.json --cand CAND.json [--md OUT]\n\
  stury-bench report --in RUN.json [--md OUT]\n\n\
LIB SUITES: {}\n\
CLI SUITES: {}",
        ALL_SUITES.join(", "),
        ALL_CLI_SUITES.join(", "),
    );
}

fn cmd_fixtures(args: &[String]) -> i32 {
    let mut opts = FixtureOpts::default();
    let mut dir = default_fixtures_dir();
    let mut manifest = default_manifest_path();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--check" => opts.check_only = true,
            "--generated-only" => opts.generated_only = true,
            "--force" => opts.force = true,
            "--print-hashes" => opts.print_hashes = true,
            "--require-downloads" => opts.require_downloads = true,
            "--dir" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--dir requires a value");
                    return 2;
                }
                dir = PathBuf::from(&args[i]);
            }
            "--manifest" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--manifest requires a value");
                    return 2;
                }
                manifest = PathBuf::from(&args[i]);
            }
            other => {
                eprintln!("unknown flag `{other}`");
                return 2;
            }
        }
        i += 1;
    }

    match materialize_fixtures(&manifest, &dir, opts) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("error: {e}");
            1
        }
    }
}

fn cmd_lib(args: &[String]) -> i32 {
    let mut suites = Vec::new();
    let mut json_out: Option<PathBuf> = None;
    let mut md_out: Option<PathBuf> = None;
    let mut dir = default_fixtures_dir();
    let mut cfg = BenchConfig::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--suite" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--suite requires a value");
                    return 2;
                }
                for s in args[i].split(',') {
                    if !s.is_empty() {
                        suites.push(s.to_owned());
                    }
                }
            }
            "--json" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--json requires a path");
                    return 2;
                }
                json_out = Some(PathBuf::from(&args[i]));
            }
            "--md" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--md requires a path");
                    return 2;
                }
                md_out = Some(PathBuf::from(&args[i]));
            }
            "--dir" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--dir requires a path");
                    return 2;
                }
                dir = PathBuf::from(&args[i]);
            }
            "--quick" => cfg = BenchConfig::quick(),
            "--rounds" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--rounds requires a number");
                    return 2;
                }
                cfg.rounds = args[i].parse().unwrap_or(cfg.rounds).max(1);
            }
            other => {
                eprintln!("unknown flag `{other}`");
                return 2;
            }
        }
        i += 1;
    }

    let cases = match run_suites(&dir, &suites, cfg) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("lib bench error: {e}");
            return 1;
        }
    };

    let rep = build_report("lib", cases);
    emit_report(&rep, json_out.as_deref(), md_out.as_deref())
}

fn cmd_cli(args: &[String]) -> i32 {
    let mut suites = Vec::new();
    let mut json_out: Option<PathBuf> = None;
    let mut md_out: Option<PathBuf> = None;
    let mut dir = default_fixtures_dir();
    let mut stury_bin = discover_stury_bin();
    let mut rounds = 5usize;
    let mut warmups = 1usize;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--suite" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--suite requires a value");
                    return 2;
                }
                for s in args[i].split(',') {
                    if !s.is_empty() {
                        suites.push(s.to_owned());
                    }
                }
            }
            "--stury" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--stury requires a path");
                    return 2;
                }
                stury_bin = PathBuf::from(&args[i]);
            }
            "--json" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--json requires a path");
                    return 2;
                }
                json_out = Some(PathBuf::from(&args[i]));
            }
            "--md" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--md requires a path");
                    return 2;
                }
                md_out = Some(PathBuf::from(&args[i]));
            }
            "--dir" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--dir requires a path");
                    return 2;
                }
                dir = PathBuf::from(&args[i]);
            }
            "--quick" => {
                rounds = 3;
                warmups = 1;
            }
            "--rounds" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--rounds requires a number");
                    return 2;
                }
                rounds = args[i].parse().unwrap_or(rounds).max(1);
            }
            other => {
                eprintln!("unknown flag `{other}`");
                return 2;
            }
        }
        i += 1;
    }

    let cfg = CliBenchConfig {
        stury_bin,
        warmups,
        rounds,
        suites,
    };
    let cases = match run_cli_suites(&dir, &cfg) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("cli bench error: {e}");
            return 1;
        }
    };

    let rep = build_report("cli", cases);
    emit_report(&rep, json_out.as_deref(), md_out.as_deref())
}

fn cmd_ab(args: &[String]) -> i32 {
    let mut base_path: Option<PathBuf> = None;
    let mut cand_path: Option<PathBuf> = None;
    let mut md_out: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--base" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--base requires a path");
                    return 2;
                }
                base_path = Some(PathBuf::from(&args[i]));
            }
            "--cand" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--cand requires a path");
                    return 2;
                }
                cand_path = Some(PathBuf::from(&args[i]));
            }
            "--md" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--md requires a path");
                    return 2;
                }
                md_out = Some(PathBuf::from(&args[i]));
            }
            other => {
                eprintln!("unknown flag `{other}`");
                return 2;
            }
        }
        i += 1;
    }

    let (Some(bp), Some(cp)) = (base_path, cand_path) else {
        eprintln!("ab requires --base BASE.json and --cand CAND.json");
        return 2;
    };

    let base: RunReport = match fs::read_to_string(&bp)
        .map_err(|e| e.to_string())
        .and_then(|s| serde_json::from_str(&s).map_err(|e| e.to_string()))
    {
        Ok(r) => r,
        Err(e) => {
            eprintln!("failed to read base {}: {e}", bp.display());
            return 2;
        }
    };
    let cand: RunReport = match fs::read_to_string(&cp)
        .map_err(|e| e.to_string())
        .and_then(|s| serde_json::from_str(&s).map_err(|e| e.to_string()))
    {
        Ok(r) => r,
        Err(e) => {
            eprintln!("failed to read cand {}: {e}", cp.display());
            return 2;
        }
    };

    let verdicts = ab::compare_reports(&base, &cand);
    let (md, exit_code) = ab::format_ab_markdown(&verdicts);
    if let Some(p) = md_out
        && let Err(e) = write_file_ensuring_parent(&p, md.as_bytes())
    {
        eprintln!("write {}: {e}", p.display());
        return 1;
    }
    print!("{md}");
    exit_code
}

fn cmd_report(args: &[String]) -> i32 {
    let mut in_path: Option<PathBuf> = None;
    let mut md_out: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--in" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--in requires a path");
                    return 2;
                }
                in_path = Some(PathBuf::from(&args[i]));
            }
            "--md" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--md requires a path");
                    return 2;
                }
                md_out = Some(PathBuf::from(&args[i]));
            }
            other => {
                eprintln!("unknown flag `{other}`");
                return 2;
            }
        }
        i += 1;
    }

    let Some(inp) = in_path else {
        eprintln!("report requires --in RUN.json");
        return 2;
    };
    let rep: RunReport = match fs::read_to_string(&inp)
        .map_err(|e| e.to_string())
        .and_then(|s| serde_json::from_str(&s).map_err(|e| e.to_string()))
    {
        Ok(r) => r,
        Err(e) => {
            eprintln!("failed to read {}: {e}", inp.display());
            return 2;
        }
    };
    let md = report::render_markdown(&rep);
    if let Some(out) = md_out {
        if let Err(e) = write_file_ensuring_parent(&out, md.as_bytes()) {
            eprintln!("write {}: {e}", out.display());
            return 1;
        }
    } else {
        print!("{md}");
    }
    0
}

fn build_report(kind: &str, cases: Vec<model::CaseRecord>) -> RunReport {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| format!("unix:{}", d.as_secs()))
        .unwrap_or_else(|_| "unix:0".to_owned());
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    RunReport {
        schema_version: 1,
        kind: kind.to_owned(),
        timestamp: ts,
        host: HostInfo {
            os: std::env::consts::OS.to_owned(),
            arch: std::env::consts::ARCH.to_owned(),
            isa_tier: stury::kern::detect_tier().as_str().to_owned(),
            logical_cpus: cpus,
            stury_version: stury::VERSION.to_owned(),
            hw_counters_available: read_hw_counters().is_some(),
        },
        cases,
    }
}

fn emit_report(rep: &RunReport, json_out: Option<&Path>, md_out: Option<&Path>) -> i32 {
    if let Some(jp) = json_out {
        let json = match serde_json::to_string_pretty(rep) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("serialize json: {e}");
                return 1;
            }
        };
        if let Err(e) = write_file_ensuring_parent(jp, json.as_bytes()) {
            eprintln!("write {}: {e}", jp.display());
            return 1;
        }
    }

    let md = report::render_markdown(rep);
    if let Some(mp) = md_out
        && let Err(e) = write_file_ensuring_parent(mp, md.as_bytes())
    {
        eprintln!("write {}: {e}", mp.display());
        return 1;
    }
    print!("{md}");

    let any_mismatch = rep.cases.iter().any(|c| c.parity.starts_with("mismatch"));
    if any_mismatch {
        eprintln!("ERROR: output parity mismatch detected in one or more benchmark cases!");
        return 2;
    }
    0
}

fn write_file_ensuring_parent(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    fs::write(path, bytes).map_err(|e| e.to_string())
}

fn discover_stury_bin() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir.parent().unwrap_or(Path::new("."));
    let candidates = [
        repo_root.join("target/release-cli/stury"),
        repo_root.join("target/release/stury"),
        repo_root.join("target/debug/stury"),
    ];
    for c in candidates {
        if c.exists() {
            return c;
        }
    }
    repo_root.join("target/release-cli/stury")
}
