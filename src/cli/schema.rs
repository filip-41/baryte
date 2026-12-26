//! CLI integration for `stury check --schema` and `stury schema <infer|impact|migrate|codegen>`.

#![forbid(unsafe_code)]

use std::borrow::Cow;
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{self, IsTerminal, Read, Write};
use std::path::{Component, Path, PathBuf};

use stury::engine::EngineError;
use stury::formats::dispatch::for_each_doc_tape;
use stury::host::{ByteWrite, StdRead};
use stury::model::columnar::{ColumnVector, OwnedBatch, ScalarValue as SV};
use stury::model::format::FormatId as F;
use stury::model::{SourceError, SourceErrorKind};
use stury::ops::schema::codegen::{self, CodegenOptions, CodegenTarget, PythonStyle};
use stury::ops::schema::{
    CompatMode, CompatVerdict, InferOptions, SchemaDialect, SchemaDoc, SchemaError, SchemaInferrer,
    SchemaLoadOptions, SchemaResolver, SubsumptionOptions, SubsumptionVerdict, ValidateOptions,
    ValidateScratch, ValidationReport, analyze_impact, analyze_json_schema_impact,
    load_json_schema, load_xsd_schema, parse_ddl_schema_with_options, validate_batch_named,
    validate_json_bytes, validate_tape, validate_xml_bytes,
};

use super::RunExit;
use super::args::{CliOptions, OutputFormat, SchemaSubcmd};
use super::baseline::CiSession;
use super::cancel;
use super::config::{ProjectConfig, resolve_opt_for_file};
use super::diag::{CliError as E, EXIT_FALSE_OR_DIRTY, EXIT_OK, EXIT_RUNTIME};
use super::input::{
    Res, for_each_line, input_files, into_br, map_write_err, read_opts_from_cli, sf, ss, su,
    table_source_from_input_ex, validate_one_file,
};
use super::io::{InputSource, LazyExecutor, open_input_bounded, read_stream_bounded};
use super::out::{OutWriter, compact_json_scalar};
use super::quarantine::{QuarantineGuard, QuarantineProblem, is_circuit_breaker_error};
use super::report_ci::CiFinding;
use super::xinclude::maybe_expand_xinclude;

const MAX_RESOLVED_BYTES: u64 = 16 * 1024 * 1024;
const FS_BASE_URI: &str = "stury-fs://local/root/";

struct FailRow {
    file: String,
    record: Option<u64>,
    rule: String,
    instance_path: String,
    schema_path: String,
    message: String,
}

struct FsResolver {
    base: Option<PathBuf>,
    cap: u64,
    used: Cell<u64>,
}

impl FsResolver {
    fn new(dir: &Path, max_memory: Option<usize>) -> Self {
        let cap = max_memory.map_or(MAX_RESOLVED_BYTES, |m| MAX_RESOLVED_BYTES.min(m as u64));
        Self {
            base: fs::canonicalize(dir).ok(),
            cap,
            used: Cell::new(0),
        }
    }
}

impl SchemaResolver for FsResolver {
    fn resolve(&self, uri: &str) -> Option<Cow<'_, [u8]>> {
        let base = self.base.as_ref()?;
        let t = uri.trim();
        let rel = if let Some(rest) = t.strip_prefix(FS_BASE_URI) {
            rest
        } else {
            let has_scheme = t.find(':').is_some_and(|i| {
                i > 0
                    && t.as_bytes()[0].is_ascii_alphabetic()
                    && t.as_bytes()[1..i]
                        .iter()
                        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
            });
            if has_scheme {
                return None;
            }
            t
        };
        if rel.is_empty() {
            return None;
        }
        let p = Path::new(rel);
        if p.is_absolute()
            || p.components().any(|c| {
                matches!(
                    c,
                    Component::ParentDir | Component::RootDir | Component::Prefix(_)
                )
            })
        {
            return None;
        }
        let canon = fs::canonicalize(base.join(p)).ok()?;
        if !canon.starts_with(base) {
            return None;
        }
        let used = self.used.get();
        let rem = self.cap.checked_sub(used)?;
        let f = File::open(&canon).ok()?;
        let meta = f.metadata().ok()?;
        if !meta.is_file() || meta.len() > rem {
            return None;
        }
        let mut buf = Vec::new();
        f.take(rem.saturating_add(1)).read_to_end(&mut buf).ok()?;
        if buf.len() as u64 > rem {
            return None;
        }
        self.used.set(used.saturating_add(buf.len() as u64));
        Some(Cow::Owned(buf))
    }
}

fn starts_with_kw(bytes: &[u8], kw: &[u8]) -> bool {
    bytes.len() > kw.len()
        && bytes[..kw.len()].eq_ignore_ascii_case(kw)
        && bytes[kw.len()].is_ascii_whitespace()
}

fn detect_dialect(path: &str, bytes: &[u8]) -> SchemaDialect {
    match Path::new(path).extension().and_then(|e| e.to_str()) {
        Some(e) if e.eq_ignore_ascii_case("xsd") => return SchemaDialect::Xsd10,
        Some(e) if e.eq_ignore_ascii_case("sql") || e.eq_ignore_ascii_case("ddl") => {
            return SchemaDialect::SqlDdl;
        }
        Some(e) if e.eq_ignore_ascii_case("json") || e.eq_ignore_ascii_case("schema") => {
            return SchemaDialect::JsonDraft202012;
        }
        _ => {}
    }
    let t = bytes
        .strip_prefix(b"\xEF\xBB\xBF")
        .unwrap_or(bytes)
        .trim_ascii_start();
    if t.starts_with(b"<") {
        return SchemaDialect::Xsd10;
    }
    if t.starts_with(b"--")
        || t.starts_with(b"/*")
        || [b"CREATE".as_slice(), b"ALTER", b"DROP", b"WITH"]
            .into_iter()
            .any(|kw| starts_with_kw(t, kw))
    {
        SchemaDialect::SqlDdl
    } else {
        SchemaDialect::JsonDraft202012
    }
}

fn read_schema_bytes(path: &str, max_memory: Option<usize>) -> Result<Vec<u8>, E> {
    let cap = max_memory.unwrap_or(usize::MAX);
    let f = File::open(path).map_err(|e| E::usage(format!("stury: {path}: {e}")))?;
    if let Ok(m) = f.metadata()
        && m.is_file()
        && !usize::try_from(m.len()).is_ok_and(|n| n <= cap)
    {
        return Err(E::runtime(format!(
            "stury: {path}: exceeds --max-memory ({cap} bytes)"
        )));
    }
    read_stream_bounded(&mut StdRead::new(f), path, cap)
}

fn schema_dir(path: &str) -> &Path {
    Path::new(path)
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

fn schema_load_opts(o: &CliOptions) -> SchemaLoadOptions {
    let mut opts = SchemaLoadOptions {
        base_uri: Some(String::from(FS_BASE_URI)),
        ..SchemaLoadOptions::default()
    };
    if let Some(d) = o.max_depth {
        opts.max_depth = d;
    }
    if let Some(n) = o.max_nodes {
        opts.max_nodes = n;
    }
    opts
}

fn parse_schema(
    path: &str,
    raw: &[u8],
    opts: &SchemaLoadOptions,
    resolver: &FsResolver,
) -> Result<SchemaDoc, E> {
    let me = |e: SchemaError| E::usage(format!("stury: {path}: {e}"));
    match detect_dialect(path, raw) {
        SchemaDialect::Xsd10 => load_xsd_schema(raw, opts, resolver).map_err(me),
        SchemaDialect::SqlDdl => parse_ddl_schema_with_options(
            core::str::from_utf8(raw)
                .map_err(|_| E::usage(format!("stury: {path}: non-UTF-8 DDL")))?,
            opts,
        )
        .map_err(me),
        _ => load_json_schema(raw, opts, resolver).map_err(me),
    }
}

fn load_schema_doc(path: &str, o: &CliOptions) -> Result<SchemaDoc, E> {
    let raw = read_schema_bytes(path, o.max_memory)?;
    let resolver = FsResolver::new(schema_dir(path), o.max_memory);
    let opts = schema_load_opts(o);
    parse_schema(path, &raw, &opts, &resolver)
}

pub(crate) fn validate_schema_file(path: &str, o: &CliOptions) -> Result<(), E> {
    let _ = load_schema_doc(path, o)?;
    Ok(())
}

struct LoadedRaw {
    doc: SchemaDoc,
    raw: Vec<u8>,
    base_dir: Option<PathBuf>,
    opts: SchemaLoadOptions,
}

fn load_schema_raw(path: &str, o: &CliOptions) -> Result<LoadedRaw, E> {
    let raw = read_schema_bytes(path, o.max_memory)?;
    let resolver = FsResolver::new(schema_dir(path), o.max_memory);
    let opts = schema_load_opts(o);
    let doc = parse_schema(path, &raw, &opts, &resolver)?;
    Ok(LoadedRaw {
        doc,
        raw,
        base_dir: resolver.base,
        opts,
    })
}

fn validate_opts(o: &CliOptions) -> ValidateOptions {
    let mut vo = ValidateOptions::default();
    if let Some(d) = o.max_depth {
        vo.max_depth = d;
    }
    if let Some(s) = o.max_steps {
        vo.max_steps = usize::try_from(s).unwrap_or(usize::MAX);
    }
    vo
}

fn json_mode(o: &CliOptions) -> bool {
    o.schema_json
        .unwrap_or(matches!(o.to, Some(OutputFormat::Format(F::Json))))
}
fn is_col(f: F) -> bool {
    matches!(
        f,
        F::Parquet | F::ArrowIpc | F::Sty | F::Csv | F::Tsv | F::Xlsx | F::Ods
    )
}
fn vstr(v: CompatVerdict) -> &'static str {
    match v {
        CompatVerdict::Compatible => "compatible",
        CompatVerdict::ReviewRequired => "review_required",
        CompatVerdict::Breaking => "breaking",
    }
}
fn write_out(o: &CliOptions, text: &str) -> Res {
    let mut out = OutWriter::for_options(o)?;
    if let Err(e) = out
        .write_all(text.as_bytes())
        .and_then(|()| out.flush_final())
    {
        return map_write_err(stury::model::write::WriteError::Io(e));
    }
    Ok(RunExit::Code(EXIT_OK))
}
fn write_json(o: &CliOptions, val: &SV) -> Res {
    write_out(o, &format!("{}\n", compact_json_scalar(val)))
}
fn str_list(xs: &[String]) -> SV {
    SV::List(xs.iter().cloned().map(SV::Utf8).collect())
}
fn emit_cg(o: &CliOptions, doc: &SchemaDoc, target: CodegenTarget) -> Res {
    let mut cg = CodegenOptions::default();
    if let Some(ref name) = o.schema_name {
        cg.root_name = name.clone();
    }
    cg.sql_table_name = o.schema_table.clone();
    cg.rust_serde = o.schema_serde.unwrap_or(false);
    cg.python_style = o.schema_python_style.unwrap_or(PythonStyle::Dataclass);
    let mut s = codegen::emit(doc, target, &cg).map_err(E::rt)?;
    if !s.ends_with('\n') {
        s.push('\n');
    }
    write_out(o, &s)
}
enum ScanColOutcome {
    Rows(Vec<String>, Vec<OwnedBatch>),
    Syntax(String),
}

fn is_syntax_source_err(e: &SourceError) -> bool {
    matches!(
        e.kind,
        SourceErrorKind::Corrupt | SourceErrorKind::TypeMismatch
    )
}

#[allow(clippy::too_many_arguments)]
fn scan_col_checked(
    src: InputSource,
    f: F,
    nm: &str,
    len: Option<u64>,
    o: &CliOptions,
    pool: &LazyExecutor,
    syntax_as_finding: bool,
    qg: Option<&mut QuarantineGuard>,
    dsv_count_good: bool,
) -> Result<ScanColOutcome, E> {
    let tbl = match table_source_from_input_ex(src, f, o, qg, dsv_count_good) {
        Ok(t) => t,
        Err(e) if is_circuit_breaker_error(&e) => return Err(e),
        Err(e)
            if syntax_as_finding
                && e.exit_code == EXIT_RUNTIME
                && e.message.contains("source error:")
                && !e.message.contains("memory") =>
        {
            let prefix = format!("stury: {nm}: ");
            let msg = e.message.strip_prefix(&prefix).unwrap_or(&e.message);
            return Ok(ScanColOutcome::Syntax(msg.to_owned()));
        }
        Err(e) => return Err(e),
    };
    let names = tbl
        .table_schema()
        .columns
        .into_iter()
        .map(|c| c.name)
        .collect();
    match tbl.scan(None, &[], pool.select(len), cancel::token()) {
        Ok(bs) => Ok(ScanColOutcome::Rows(names, bs)),
        Err(e) if cancel::is_engine_cancelled(&e) => Err(cancel::cancelled_error()),
        Err(EngineError::Source(se)) if syntax_as_finding && is_syntax_source_err(&se) => {
            Ok(ScanColOutcome::Syntax(se.to_string()))
        }
        Err(e) => Err(E::rt_at(nm, e)),
    }
}

fn push_syntax(file: &str, message: String, out: &mut Vec<FailRow>) {
    out.push(FailRow {
        file: file.into(),
        record: None,
        rule: "syntax".into(),
        instance_path: String::new(),
        schema_path: "#".into(),
        message,
    });
}

fn push_fails(file: &str, rec: Option<u64>, rep: &ValidationReport, out: &mut Vec<FailRow>) {
    if rep.valid {
        return;
    }
    if rep.details.is_empty() {
        out.push(FailRow {
            file: file.into(),
            record: rec,
            rule: "validation".into(),
            instance_path: String::new(),
            schema_path: String::new(),
            message: "validation failed".into(),
        });
        return;
    }
    for (i, d) in rep.details.iter().enumerate() {
        let message = rep
            .result
            .findings
            .get(i)
            .map_or_else(|| d.rule_id.into(), |f| f.message.clone());
        out.push(FailRow {
            file: file.into(),
            record: rec,
            rule: d.rule_id.into(),
            instance_path: d.instance_path.clone(),
            schema_path: d.schema_path.clone(),
            message,
        });
    }
}

fn quarantine_validation_report(
    g: &mut QuarantineGuard,
    rec_no: u64,
    at: &str,
    raw: &[u8],
    r: &ValidationReport,
) -> Result<(), E> {
    if r.valid {
        g.record_good();
        return Ok(());
    }
    let mut owned_msgs = Vec::new();
    for (i, d) in r.details.iter().enumerate() {
        let msg = r
            .result
            .findings
            .get(i)
            .map_or_else(|| d.rule_id.to_owned(), |f| f.message.clone());
        owned_msgs.push((d.instance_path.clone(), d.rule_id, msg));
    }
    if owned_msgs.is_empty() {
        owned_msgs.push((String::new(), "validation", "validation failed".into()));
    }
    let probs: Vec<QuarantineProblem<'_>> = owned_msgs
        .iter()
        .map(|(ptr, code, msg)| QuarantineProblem {
            pointer: ptr,
            code,
            message: msg,
        })
        .collect();
    g.record_bad(rec_no, at, raw, "Invalid input", 422, &probs)
}

pub(crate) fn run_check_schema(o: &CliOptions, cfg: Option<&ProjectConfig>) -> Res {
    if o.walked && o.files.is_empty() {
        if let Some(ci) = CiSession::start_if(CiSession::is_requested(o), o, cfg)? {
            return ci.finish(o);
        }
        return Ok(RunExit::Code(EXIT_OK));
    }
    if o.files.is_empty() && io::stdin().is_terminal() {
        return Err(E::usage(
            "stury: check --schema requires input file(s) or piped stdin",
        ));
    }
    let mut schema_cache: BTreeMap<String, SchemaDoc> = BTreeMap::new();
    if let Some(ref sp) = o.schema_path {
        schema_cache.insert(sp.clone(), load_schema_doc(sp, o)?);
    }
    let mut ci = CiSession::start_if(CiSession::is_requested(o), o, cfg)?;
    let mut qg = QuarantineGuard::open_if_enabled(o)?;

    let (pool, mut sc) = (LazyExecutor::new(o.threads), ValidateScratch::new());
    let (mut fails, files) = (Vec::new(), input_files(o));
    let nfiles = files.len() as u64;
    let mut primary_schema_path = o.schema_path.clone();
    let mut primary_dialect = o
        .schema_path
        .as_ref()
        .and_then(|sp| schema_cache.get(sp))
        .map(|d| d.dialect.as_str());

    for fp in files {
        cancel::check_cancelled()?;
        let eff = resolve_opt_for_file(o, cfg, fp);
        let target_label = fp.unwrap_or("<stdin>");
        if let Some(ref mut sess) = ci {
            sess.report.add_target(target_label);
        }

        let Some(ref sp) = eff.schema_path else {
            let ro = read_opts_from_cli(&eff);
            if let Err(e) = validate_one_file(&eff, fp, &pool, &ro, qg.as_mut()) {
                if e.exit_code == super::diag::EXIT_SIGINT || is_circuit_breaker_error(&e) {
                    return Err(e);
                }
                push_syntax(target_label, e.message, &mut fails);
            }
            continue;
        };
        if !schema_cache.contains_key(sp) {
            schema_cache.insert(sp.clone(), load_schema_doc(sp, &eff)?);
        }
        let doc = &schema_cache[sp];
        if primary_schema_path.is_none() {
            primary_schema_path = Some(sp.clone());
            primary_dialect = Some(doc.dialect.as_str());
        }
        let vo = validate_opts(&eff);
        let ro = read_opts_from_cli(&eff);

        let mut src = open_input_bounded(fp, eff.max_memory, eff.from)?;
        let (nm, len, fmt) = (
            src.name().to_owned(),
            src.byte_len(),
            src.detect_format(eff.from, fp),
        );
        match fmt {
            F::Json | F::Xml => {
                let raw =
                    maybe_expand_xinclude(src.read_all_bounded(eff.max_memory)?, fp, fmt, &eff)?;
                let r = if fmt == F::Json {
                    validate_json_bytes(doc, &raw, &vo, &mut sc)
                } else {
                    validate_xml_bytes(doc, &raw, &vo, &mut sc)
                };
                push_fails(&nm, None, &r, &mut fails);
            }
            F::Ndjson => {
                for_each_line(&mut *into_br(src), &nm, true, eff.max_memory, |ln, line| {
                    cancel::check_cancelled()?;
                    let r = validate_json_bytes(doc, line, &vo, &mut sc);
                    if let Some(ref mut g) = qg {
                        let at = format!("{nm}:{ln}:1");
                        quarantine_validation_report(g, ln as u64, &at, line, &r)?;
                    } else {
                        push_fails(&nm, Some(ln as u64), &r, &mut fails);
                    }
                    Ok(None)
                })?;
            }
            f if is_col(f) => {
                let q_on = qg.is_some();
                match scan_col_checked(src, f, &nm, len, &eff, &pool, true, qg.as_mut(), !q_on)? {
                    ScanColOutcome::Rows(names, bs) => {
                        if let Some(ref mut g) = qg {
                            let mut rec_no = 0u64;
                            for b in &bs {
                                for r in 0..b.len() {
                                    cancel::check_cancelled()?;
                                    rec_no += 1;
                                    let p = b.sel.as_ref().map_or(r, |s| s[r] as usize);
                                    let fs: Vec<(Box<str>, SV)> = b
                                        .columns
                                        .iter()
                                        .enumerate()
                                        .map(|(ci, c)| {
                                            let cname = names
                                                .get(ci)
                                                .cloned()
                                                .unwrap_or_else(|| format!("col_{ci}"));
                                            (cname.into_boxed_str(), c.slice_row_typed_scalar(p))
                                        })
                                        .collect();
                                    let row_json = compact_json_scalar(&SV::Struct(fs));
                                    let rep =
                                        validate_json_bytes(doc, row_json.as_bytes(), &vo, &mut sc);
                                    let at = format!("{nm}:{rec_no}:1");
                                    quarantine_validation_report(
                                        g,
                                        rec_no,
                                        &at,
                                        row_json.as_bytes(),
                                        &rep,
                                    )?;
                                }
                            }
                        } else {
                            let refs: Vec<&str> = names.iter().map(String::as_str).collect();
                            for (bi, b) in bs.iter().enumerate() {
                                let r = validate_batch_named(doc, b, &refs, &vo, &mut sc);
                                push_fails(&nm, Some((bi + 1) as u64), &r, &mut fails);
                            }
                        }
                    }
                    ScanColOutcome::Syntax(msg) => push_syntax(&nm, msg, &mut fails),
                }
            }
            other => {
                let raw =
                    maybe_expand_xinclude(src.read_all_bounded(eff.max_memory)?, fp, other, &eff)?;
                let mut idx = 0u64;
                if let Err(e) = for_each_doc_tape::<SourceError>(&raw, other, &ro, |t, _| {
                    idx += 1;
                    let r = validate_tape(doc, t, &vo, &mut sc);
                    push_fails(&nm, (idx > 1).then_some(idx), &r, &mut fails);
                    Ok(())
                }) {
                    if is_syntax_source_err(&e) {
                        push_syntax(&nm, e.to_string(), &mut fails);
                    } else {
                        return Err(E::rt_at(&nm, e));
                    }
                }
            }
        }
    }
    if let Some(ref mut g) = qg {
        g.finish()?;
    }

    if let Some(mut sess) = ci {
        for r in &fails {
            let f = if r.rule == "syntax" {
                let mut sf = CiFinding::syntax_error(&r.file, &r.message, EXIT_RUNTIME);
                sf.schema_path = r.schema_path.clone();
                sf
            } else {
                let mut sf = CiFinding::error(format!("schema.{}", r.rule), &r.file, &r.message);
                sf.pointer = r.instance_path.clone();
                sf.schema_path = r.schema_path.clone();
                sf.record_id = r.record;
                if let Some(rec) = r.record {
                    sf.line = rec as usize;
                }
                sf
            };
            sess.report.push(f);
        }
        return sess.finish(o);
    }

    let valid = fails.is_empty();
    if json_mode(o) {
        let errs = fails
            .iter()
            .map(|r| {
                let mut fs = vec![
                    ss("file", &r.file),
                    ss("rule", &r.rule),
                    ss("instance_path", &r.instance_path),
                    ss("schema_path", &r.schema_path),
                    ss("message", &r.message),
                ];
                if let Some(rec) = r.record {
                    fs.push(su("record", rec));
                }
                SV::Struct(fs)
            })
            .collect();
        let rep = SV::Struct(vec![
            sf("valid", SV::Bool(valid)),
            ss("schema", primary_schema_path.as_deref().unwrap_or("")),
            ss("dialect", primary_dialect.unwrap_or("json-schema")),
            su("files_checked", nfiles),
            su("error_count", fails.len() as u64),
            sf("errors", SV::List(errs)),
        ]);
        if let RunExit::BrokenPipe = write_json(o, &rep)? {
            return Ok(RunExit::BrokenPipe);
        }
    } else if !valid {
        let mut se = io::stderr().lock();
        for r in &fails {
            let loc = if r.instance_path.is_empty() {
                "<root>"
            } else {
                &r.instance_path
            };
            let _ = match r.record {
                Some(rec) => writeln!(se, "{}:{rec}: {loc}: [{}] {}", r.file, r.rule, r.message),
                None => writeln!(se, "{}: {loc}: [{}] {}", r.file, r.rule, r.message),
            };
        }
    }
    let code = if valid { EXIT_OK } else { EXIT_FALSE_OR_DIRTY };
    Ok(RunExit::Code(code))
}

pub(crate) fn run_schema(o: &CliOptions, sub: SchemaSubcmd) -> Res {
    match sub {
        SchemaSubcmd::Infer => run_infer(o),
        SchemaSubcmd::Impact => run_impact(o),
        SchemaSubcmd::Migrate => run_migrate(o),
        SchemaSubcmd::Codegen => run_codegen(o),
    }
}

fn add_fail_paths(r: &ValidationReport, fails: &mut BTreeSet<String>) {
    if !r.valid {
        if r.details.is_empty() {
            fails.insert(String::new());
        } else {
            fails.extend(r.details.iter().map(|x| x.instance_path.clone()));
        }
    }
}

enum InferTapeErr {
    Source(SourceError),
    Schema(SchemaError),
}
impl From<SourceError> for InferTapeErr {
    fn from(e: SourceError) -> Self {
        Self::Source(e)
    }
}

fn charge_two_pass(used: &mut usize, add: usize, cap: Option<usize>, nm: &str) -> Result<(), E> {
    *used = used.saturating_add(add);
    if let Some(lim) = cap
        && *used > lim
    {
        return Err(E::rt_at(
            nm,
            format!("two-pass buffer exceeds --max-memory ({lim} bytes)"),
        ));
    }
    Ok(())
}

fn run_infer(o: &CliOptions) -> Res {
    if o.files.is_empty() && io::stdin().is_terminal() {
        return Err(E::usage(
            "stury: schema infer requires input file(s) or piped stdin",
        ));
    }
    let dl = o.schema_dialect.as_deref().map(str::to_ascii_lowercase);
    let target = match dl.as_deref() {
        None | Some("json-schema" | "json" | "json-schema-2020-12") => {
            CodegenTarget::JsonSchema202012
        }
        Some("sql-ddl" | "sql" | "ddl") => CodegenTarget::SqlDdl,
        Some(x) => return Err(E::usage(format!("stury: --dialect: invalid '{x}'"))),
    };
    let mut iopts = InferOptions::default();
    iopts.two_pass = o.schema_two_pass;
    let (mut inf, pool, ro) = (
        SchemaInferrer::new(iopts),
        LazyExecutor::new(o.threads),
        read_opts_from_cli(o),
    );
    let (mut js, mut bs, mut ts) = (Vec::new(), Vec::new(), Vec::new());
    let mut buf_bytes = 0usize;
    for fp in input_files(o) {
        let mut src = open_input_bounded(fp, o.max_memory, o.from)?;
        let (nm, len, fmt) = (
            src.name().to_owned(),
            src.byte_len(),
            src.detect_format(o.from, fp),
        );
        if fmt == F::Json {
            let raw = src.read_all_bounded(o.max_memory)?;
            inf.observe_json(&raw).map_err(|e| E::rt_at(&nm, e))?;
            if o.schema_two_pass {
                charge_two_pass(&mut buf_bytes, raw.len(), o.max_memory, &nm)?;
                js.push(raw);
            }
        } else if fmt == F::Ndjson {
            for_each_line(&mut *into_br(src), &nm, true, o.max_memory, |_, line| {
                inf.observe_json(line).map_err(|e| E::rt_at(&nm, e))?;
                if o.schema_two_pass {
                    charge_two_pass(&mut buf_bytes, line.len(), o.max_memory, &nm)?;
                    js.push(line.to_vec());
                }
                Ok(None)
            })?;
        } else if is_col(fmt) {
            let ScanColOutcome::Rows(names, batches) =
                scan_col_checked(src, fmt, &nm, len, o, &pool, false, None, true)?
            else {
                unreachable!()
            };
            let refs: Vec<&str> = names.iter().map(String::as_str).collect();
            for b in &batches {
                inf.observe_batch(b, &refs).map_err(|e| E::rt_at(&nm, e))?;
            }
            if o.schema_two_pass {
                let col_bytes = batches
                    .iter()
                    .flat_map(|b| b.columns.iter())
                    .map(ColumnVector::estimated_bytes)
                    .fold(0usize, usize::saturating_add)
                    .saturating_add(names.iter().map(String::len).sum());
                charge_two_pass(&mut buf_bytes, col_bytes, o.max_memory, &nm)?;
                bs.push((names, batches));
            }
        } else {
            let raw = src.read_all_bounded(o.max_memory)?;
            for_each_doc_tape::<InferTapeErr>(&raw, fmt, &ro, |t, _| {
                inf.observe_tape(t).map_err(InferTapeErr::Schema)
            })
            .map_err(|e| match e {
                InferTapeErr::Source(se) => E::rt_at(&nm, se),
                InferTapeErr::Schema(se) => E::rt_at(&nm, se),
            })?;
            if o.schema_two_pass {
                charge_two_pass(&mut buf_bytes, raw.len(), o.max_memory, &nm)?;
                ts.push((fmt, raw));
            }
        }
    }
    let vo = validate_opts(o);
    let doc = if !o.schema_two_pass {
        inf.finish().map_err(E::rt)?
    } else if bs.is_empty() && ts.is_empty() {
        let refs: Vec<&[u8]> = js.iter().map(Vec::as_slice).collect();
        inf.finish_two_pass_json(&refs, &vo).map_err(E::rt)?
    } else {
        let mut sc = ValidateScratch::new();
        inf.finish_two_pass_with(|d| -> Result<Vec<String>, SchemaError> {
            let mut f = BTreeSet::new();
            for r in &js {
                add_fail_paths(&validate_json_bytes(d, r, &vo, &mut sc), &mut f);
            }
            for (n, bs) in &bs {
                let refs: Vec<&str> = n.iter().map(String::as_str).collect();
                for b in bs {
                    add_fail_paths(&validate_batch_named(d, b, &refs, &vo, &mut sc), &mut f);
                }
            }
            for (fmt, raw) in &ts {
                for_each_doc_tape::<SourceError>(raw, *fmt, &ro, |t, _| {
                    add_fail_paths(&validate_tape(d, t, &vo, &mut sc), &mut f);
                    Ok(())
                })
                .map_err(|e| SchemaError::InvalidSchema {
                    path: String::new(),
                    message: e.to_string(),
                })?;
            }
            Ok(f.into_iter().collect())
        })
        .map_err(E::rt)?
    };
    emit_cg(o, &doc, target)
}

fn require_two<'a>(o: &'a CliOptions, sub: &str) -> Result<(&'a str, &'a str), E> {
    if o.files.len() != 2 {
        return Err(E::usage(format!(
            "stury: usage: stury schema {sub} <OLD> <NEW>"
        )));
    }
    Ok((&o.files[0], &o.files[1]))
}

fn run_impact(o: &CliOptions) -> Res {
    let (old_p, new_p) = require_two(o, "impact")?;
    let mraw = o.schema_mode.as_deref().map(str::to_ascii_lowercase);
    let (mode, ms) = match mraw.as_deref() {
        None | Some("backward") => (CompatMode::Backward, "backward"),
        Some("forward") => (CompatMode::Forward, "forward"),
        Some("full") => (CompatMode::Full, "full"),
        Some(x) => return Err(E::usage(format!("stury: --mode: invalid '{x}'"))),
    };
    let (old_s, new_s) = (load_schema_raw(old_p, o)?, load_schema_raw(new_p, o)?);
    let sub = SubsumptionOptions::default();
    let rep = if let (Some(dir), true) = (
        old_s.base_dir.as_deref(),
        old_s.base_dir == new_s.base_dir
            && old_s.doc.dialect.is_json()
            && new_s.doc.dialect.is_json(),
    ) {
        let resolver = FsResolver::new(dir, o.max_memory);
        analyze_json_schema_impact(&old_s.raw, &new_s.raw, mode, &old_s.opts, &resolver, &sub)
            .map_err(|e| E::usage(format!("stury: schema impact: {e}")))?
    } else {
        analyze_impact(&old_s.doc, &new_s.doc, mode, &sub)
    };
    let res = if json_mode(o) {
        let mut fs = Vec::with_capacity(rep.findings.len());
        for f in &rep.findings {
            let mut v = vec![
                ss("pointer", &f.pointer),
                ss("change_kind", &f.change_kind),
                ss("classification", vstr(f.classification)),
                ss("summary", &f.summary),
            ];
            if let SubsumptionVerdict::No(ce) = &f.verdict {
                v.extend([
                    ss("witness", &ce.witness_json),
                    ss("violated_rule", &ce.violated_rule),
                    ss("failing_path", &ce.failing_path),
                ]);
            }
            fs.push(SV::Struct(v));
        }
        let scan = SV::Bool(rep.migration.requires_data_scan);
        let val = SV::Struct(vec![
            ss("mode", ms),
            ss("verdict", vstr(rep.verdict)),
            sf("findings", SV::List(fs)),
            sf("requires_data_scan", scan),
        ]);
        write_json(o, &val)?
    } else {
        let mut buf = format!("mode: {ms}\nverdict: {}\n", vstr(rep.verdict));
        for f in &rep.findings {
            let p = if f.pointer.is_empty() {
                "<root>"
            } else {
                &f.pointer
            };
            let _ = writeln!(
                buf,
                "  [{}] {p} ({}): {}",
                vstr(f.classification),
                f.change_kind,
                f.summary
            );
        }
        write_out(o, &buf)?
    };
    if let RunExit::BrokenPipe = res {
        return Ok(RunExit::BrokenPipe);
    }
    let code = if rep.verdict == CompatVerdict::Compatible {
        EXIT_OK
    } else {
        EXIT_FALSE_OR_DIRTY
    };
    Ok(RunExit::Code(code))
}

fn run_migrate(o: &CliOptions) -> Res {
    let (old_p, new_p) = require_two(o, "migrate")?;
    let (old_doc, mut new_doc) = (load_schema_doc(old_p, o)?, load_schema_doc(new_p, o)?);
    if let Some(ref tbl) = o.schema_table {
        let sym = new_doc.symbols.intern(tbl);
        new_doc.meta.entry(new_doc.root).or_default().name_hint = Some(sym);
    }
    let sub = SubsumptionOptions::default();
    let rep = analyze_impact(&old_doc, &new_doc, CompatMode::Backward, &sub);
    let plan = &rep.migration;
    if json_mode(o) {
        let phases = plan
            .phases
            .iter()
            .map(|p| {
                SV::Struct(vec![
                    su("phase", u64::from(p.phase)),
                    ss("description", &p.description),
                    sf("sql", str_list(&p.sql)),
                ])
            })
            .collect();
        return write_json(
            o,
            &SV::Struct(vec![
                ss("verdict", vstr(rep.verdict)),
                sf("requires_data_scan", SV::Bool(plan.requires_data_scan)),
                sf("safe_ddl", str_list(&plan.safe_ddl)),
                sf("phases", SV::List(phases)),
            ]),
        );
    }
    let mut buf = String::new();
    let mut sec = |hdr: &str, stmts: &[String]| {
        if !buf.is_empty() {
            buf.push('\n');
        }
        let _ = writeln!(buf, "-- {hdr}\n{}", stmts.join("\n"));
    };
    if !plan.safe_ddl.is_empty() {
        sec("Safe online DDL", &plan.safe_ddl);
    }
    for ph in &plan.phases {
        sec(&format!("Phase {}: {}", ph.phase, ph.description), &ph.sql);
    }
    write_out(
        o,
        if buf.is_empty() {
            "-- No migration statements required.\n"
        } else {
            &buf
        },
    )
}

fn run_codegen(o: &CliOptions) -> Res {
    if o.files.len() != 1 {
        return Err(E::usage(
            "stury: usage: stury schema codegen <SCHEMA> --target <TARGET>",
        ));
    }
    let raw = o
        .schema_target
        .as_deref()
        .ok_or_else(|| E::usage("stury: schema codegen requires --target"))?;
    let target = match raw.to_ascii_lowercase().as_str() {
        "rust" | "rs" => CodegenTarget::Rust,
        "ts" | "typescript" => CodegenTarget::TypeScript,
        "python" | "py" => CodegenTarget::Python,
        "sql" | "sql-ddl" | "ddl" => CodegenTarget::SqlDdl,
        "json-schema" | "json" | "jsonschema" => CodegenTarget::JsonSchema202012,
        x => return Err(E::usage(format!("stury: --target: unknown '{x}'"))),
    };
    emit_cg(o, &load_schema_doc(&o.files[0], o)?, target)
}
