//! Thin `lexopt`-powered CLI shell routing queries, validation, inspection, formatting,
//! diff/merge, and lossless edits into `stury`.

pub(crate) mod args;
pub(crate) mod db;
pub(crate) mod diag;
pub(crate) mod edit;
pub(crate) mod highlight;
pub(crate) mod input;
pub(crate) mod inspect;
pub(crate) mod io;
pub(crate) mod jq;
pub(crate) mod nav_peg;
pub(crate) mod out;
pub(crate) mod render;
pub(crate) mod schema;
pub(crate) mod sq;
pub(crate) mod sql;
pub(crate) mod subcmd;
pub(crate) mod table;

use std::io::{self as stdio, Write};

use stury::{VERSION, kern};

use args::{CliOptions, ColorMode, OutputFormat, QueryLang, Subcommand};
use diag::{CliError, EXIT_OK, print_error};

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

fn run_edit_dispatch(o: &CliOptions) -> input::Res {
    let (script, lbl) = edit::validate_edit_lang(o)?;
    if edit::is_sq_edit_script(o, &script) {
        sq::run_edit_sq(o, &script, &lbl)
    } else {
        edit::run_edit_cst_ops(o, &script)
    }
}

fn run_query(o: &CliOptions) -> input::Res {
    if o.in_place || o.check {
        return run_edit_dispatch(o);
    }
    if let Some(OutputFormat::Format(out_f)) = o.to {
        out::check_binary_stdout_tty(o, out_f)?;
    }
    if o.lang == QueryLang::Jq
        && let Some(dir) = o.files.iter().find(|f| db::is_dbsty_dir(f))
    {
        return Err(CliError::usage(format!(
            "stury: {dir}: --jq does not read .dbsty/ database directories directly"
        ))
        .with_hint(
            "use --sql 'SELECT ... FROM <table>' or pipe 'stury db export <DB_DIR> <TABLE>' into 'stury --jq'",
        ));
    }
    if o.stream {
        if o.lang != QueryLang::Jq {
            return Err(CliError::usage(format!(
                "stury: --stream requires --jq (cannot be used with --{})",
                o.lang.name()
            )));
        }
        return jq::run_json_stream(o);
    }
    match o.lang {
        QueryLang::Sq => sq::run_sq(o),
        QueryLang::Jq => jq::run_jq(o),
        QueryLang::Sql => sql::run_sql(o),
        QueryLang::JsonPath | QueryLang::XPath | QueryLang::Css => nav_peg::run_nav(o),
        QueryLang::Peg => nav_peg::run_peg(o),
    }
}

pub(crate) fn run() -> RunExit {
    let opts = match args::parse_args() {
        Ok(o) => o,
        Err(e) => {
            print_error(&e, ColorMode::Auto);
            return RunExit::Code(e.exit_code);
        }
    };

    if opts.show_version {
        let msg = format!("stury {VERSION} (isa={})\n", kern::detect_tier().as_str());
        return write_stdout_str(&msg);
    }

    let res = match opts.subcommand {
        Subcommand::Help(topic) => return write_stdout_str(args::subcommand_help(topic)),
        Subcommand::Validate => {
            if opts.schema_path.is_some() {
                schema::run_check_schema(&opts)
            } else if (opts.filter_file.is_some() || opts.explicit_lang)
                && opts.lang == QueryLang::Sq
            {
                sq::run_check_sq(&opts)
            } else {
                input::run_validate(&opts)
            }
        }
        Subcommand::Edit => run_edit_dispatch(&opts),
        Subcommand::Patch => edit::run_patch(&opts),
        Subcommand::Fmt => subcmd::run_fmt(&opts),
        Subcommand::Diff => subcmd::run_diff(&opts),
        Subcommand::Merge => subcmd::run_merge(&opts),
        Subcommand::Inspect => inspect::run_inspect(&opts),
        Subcommand::Db(Some(db_sub)) => db::run_db(&opts, db_sub),
        Subcommand::Db(None) => unreachable!("validated in args::validate_option_matrix"),
        Subcommand::Schema(Some(schema_sub)) => schema::run_schema(&opts, schema_sub),
        Subcommand::Schema(None) => unreachable!("validated in args::validate_option_matrix"),
        Subcommand::Query => run_query(&opts),
    };

    match res {
        Ok(exit) => exit,
        Err(e) => {
            print_error(&e, opts.color);
            RunExit::Code(e.exit_code)
        }
    }
}
