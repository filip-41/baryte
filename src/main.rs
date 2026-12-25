//! `stury` command-line binary entry point with zero-alloc `-h`/`--help`/`-V`/`--version`
//! fast path and Unix `SIGPIPE` handoff.

#![deny(unsafe_code)]

mod cli;

use std::env;
use std::io::{self, Write};
use std::process::ExitCode;

use stury::{VERSION, kern};

fn write_fast(bytes: &[u8]) -> ExitCode {
    let mut out = io::stdout().lock();
    match out.write_all(bytes) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) if e.kind() == io::ErrorKind::BrokenPipe => cli::io::raise_sigpipe_and_exit(),
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "stury: write failed: {e}");
            ExitCode::from(cli::diag::EXIT_RUNTIME)
        }
    }
}

fn main() -> ExitCode {
    // Sub-millisecond zero-alloc fast path for single-argument `--version` / `--help`.
    let mut args = env::args_os();
    let _bin = args.next();
    if let Some(first) = args.next()
        && args.next().is_none()
        && let Some(s) = first.to_str()
    {
        match s {
            "-h" | "--help" | "help" => return write_fast(cli::args::HELP_TEXT.as_bytes()),
            "-V" | "--version" => {
                let mut out = io::stdout().lock();
                return match writeln!(
                    out,
                    "stury {VERSION} (isa={})",
                    kern::detect_tier().as_str()
                ) {
                    Ok(()) => ExitCode::SUCCESS,
                    Err(e) if e.kind() == io::ErrorKind::BrokenPipe => {
                        cli::io::raise_sigpipe_and_exit()
                    }
                    Err(e) => {
                        let _ = writeln!(io::stderr().lock(), "stury: write failed: {e}");
                        ExitCode::from(cli::diag::EXIT_RUNTIME)
                    }
                };
            }
            _ => {}
        }
    }

    match cli::run() {
        cli::RunExit::Code(c) => ExitCode::from(c),
        cli::RunExit::BrokenPipe => cli::io::raise_sigpipe_and_exit(),
    }
}
