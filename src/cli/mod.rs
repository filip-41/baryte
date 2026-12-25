//! Thin `lexopt`-powered CLI shell routing queries, validation, and lossless edits into `stury`.

pub(crate) mod args;
pub(crate) mod diag;
pub(crate) mod dispatch;
pub(crate) mod io;
pub(crate) mod render;
pub(crate) mod subcmd;

use std::io::{self as stdio, Write};

use stury::{VERSION, kern};

use args::Subcommand;
use diag::{EXIT_OK, print_error};

/// Terminal outcome returned by [`run`] so `main` can map `BrokenPipe` cleanly to Unix `SIGPIPE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RunExit {
    Code(u8),
    BrokenPipe,
}

pub(crate) fn write_stdout_str(s: &str) -> RunExit {
    let mut out = stdio::stdout().lock();
    match out.write_all(s.as_bytes()).and_then(|()| out.flush()) {
        Ok(()) => RunExit::Code(EXIT_OK),
        Err(e) if e.kind() == stdio::ErrorKind::BrokenPipe => RunExit::BrokenPipe,
        Err(e) => {
            let _ = writeln!(stdio::stderr().lock(), "stury: write failed: {e}");
            RunExit::Code(diag::EXIT_RUNTIME)
        }
    }
}

pub(crate) fn run() -> RunExit {
    let opts = match args::parse_args() {
        Ok(o) => o,
        Err(e) => {
            print_error(&e);
            return RunExit::Code(e.exit_code);
        }
    };

    if opts.show_version {
        let msg = format!("stury {VERSION} (isa={})\n", kern::detect_tier().as_str());
        return write_stdout_str(&msg);
    }

    let res = match opts.subcommand {
        Subcommand::Help => return write_stdout_str(args::HELP_TEXT),
        Subcommand::Validate => dispatch::run_validate(&opts),
        Subcommand::Edit => dispatch::run_edit(&opts),
        Subcommand::Fmt => subcmd::run_fmt(&opts),
        Subcommand::Diff => subcmd::run_diff(&opts),
        Subcommand::Merge => subcmd::run_merge(&opts),
        Subcommand::Query => dispatch::run_query(&opts),
    };

    match res {
        Ok(exit) => exit,
        Err(e) => {
            print_error(&e);
            RunExit::Code(e.exit_code)
        }
    }
}
