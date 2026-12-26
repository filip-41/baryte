//! Thin `lexopt`-powered CLI shell routing queries, validation, inspection, formatting,
//! diff/merge, and lossless edits into `stury`.

pub(crate) mod args;
pub(crate) mod baseline;
pub(crate) mod cancel;
pub(crate) mod completions;
pub(crate) mod config;
pub(crate) mod db;
pub(crate) mod diag;
pub(crate) mod edit;
pub(crate) mod eval;
pub(crate) mod follow;
pub(crate) mod highlight;
pub(crate) mod input;
pub(crate) mod inspect;
pub(crate) mod io;
pub(crate) mod jq;
pub(crate) mod nav_peg;
pub(crate) mod out;
pub(crate) mod quarantine;
pub(crate) mod render;
pub(crate) mod repl;
pub(crate) mod report_ci;
pub(crate) mod schema;
pub(crate) mod serve;
pub(crate) mod sq;
pub(crate) mod sql;
pub(crate) mod subcmd;
pub(crate) mod table;
pub(crate) mod walk;
pub(crate) mod xinclude;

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

fn run_edit_dispatch(o: &CliOptions, cfg: Option<&config::ProjectConfig>) -> input::Res {
    let (script, lbl) = edit::validate_edit_lang(o)?;
    if edit::is_sq_edit_script(o, &script) {
        sq::run_edit_sq(o, &script, &lbl, cfg)
    } else {
        edit::run_edit_cst_ops(o, &script, cfg)
    }
}

fn run_query(o: &CliOptions, cfg: Option<&config::ProjectConfig>) -> input::Res {
    if o.follow {
        return follow::run_follow(o);
    }
    if o.in_place || o.check {
        return run_edit_dispatch(o, cfg);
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
        QueryLang::Sq => sq::run_sq(o, cfg),
        QueryLang::Jq => jq::run_jq(o, cfg),
        QueryLang::Sql => sql::run_sql(o, cfg),
        QueryLang::JsonPath | QueryLang::XPath | QueryLang::Css => nav_peg::run_nav(o, cfg),
        QueryLang::Peg => nav_peg::run_peg(o, cfg),
    }
}

pub(crate) fn run() -> RunExit {
    cancel::install_signal_handler();

    let mut opts = match args::parse_args_raw() {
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
    if let Subcommand::Help(topic) = opts.subcommand {
        return write_stdout_str(args::subcommand_help(topic));
    }

    let cfg = match config::discover_and_load(&opts) {
        Ok(c) => c,
        Err(e) => {
            print_error(&e, opts.color);
            return RunExit::Code(e.exit_code);
        }
    };
    if let Some(ref c) = cfg {
        config::apply_config_to_options(&mut opts, c);
    }
    if let Err(e) = args::validate_option_matrix(&mut opts) {
        print_error(&e, opts.color);
        return RunExit::Code(e.exit_code);
    }
    if opts.explain_config {
        config::explain_config_header(cfg.as_ref());
    }
    if let Err(e) = walk::resolve_input_files(&mut opts, cfg.as_ref()) {
        print_error(&e, opts.color);
        return RunExit::Code(e.exit_code);
    }

    let res = match opts.subcommand {
        Subcommand::Help(_) => unreachable!("handled above"),
        Subcommand::Config(sub) => config::run_config(&opts, sub, cfg.as_ref()),
        Subcommand::Validate => {
            if opts.schema_path.is_some()
                || cfg
                    .as_ref()
                    .is_some_and(config::ProjectConfig::has_any_rule_schema)
                    && !((opts.filter_file.is_some() || opts.explicit_lang)
                        && opts.lang == QueryLang::Sq)
            {
                schema::run_check_schema(&opts, cfg.as_ref())
            } else if (opts.filter_file.is_some() || opts.explicit_lang)
                && opts.lang == QueryLang::Sq
            {
                sq::run_check_sq(&opts, cfg.as_ref())
            } else {
                input::run_validate(&opts, cfg.as_ref())
            }
        }
        Subcommand::Edit => run_edit_dispatch(&opts, cfg.as_ref()),
        Subcommand::Patch => edit::run_patch(&opts, cfg.as_ref()),
        Subcommand::Fmt => subcmd::run_fmt(&opts, cfg.as_ref()),
        Subcommand::Diff => subcmd::run_diff(&opts),
        Subcommand::Merge => subcmd::run_merge(&opts),
        Subcommand::Inspect => inspect::run_inspect(&opts, cfg.as_ref()),
        Subcommand::Db(Some(db_sub)) => db::run_db(&opts, db_sub),
        Subcommand::Db(None) => unreachable!("validated in args::validate_option_matrix"),
        Subcommand::Schema(Some(schema_sub)) => schema::run_schema(&opts, schema_sub),
        Subcommand::Schema(None) => unreachable!("validated in args::validate_option_matrix"),
        Subcommand::Completions(Some(shell)) => completions::run_completions(&opts, shell),
        Subcommand::Completions(None) => unreachable!("validated in args::validate_option_matrix"),
        Subcommand::Repl => repl::run_repl(&opts),
        Subcommand::Serve => serve::run_serve(&opts),
        Subcommand::Mcp => serve::run_mcp(&opts),
        Subcommand::Query => run_query(&opts, cfg.as_ref()),
    };

    match res {
        Ok(exit) => exit,
        Err(e) => {
            print_error(&e, opts.color);
            RunExit::Code(e.exit_code)
        }
    }
}
