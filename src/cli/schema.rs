//! CLI integration for `stury check --schema` and `stury schema <infer|impact|migrate|codegen>`.

#![forbid(unsafe_code)]

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::fs;
use std::io::{self, IsTerminal, Write};
use std::path::{Path, PathBuf};

use stury::formats::dispatch::for_each_doc_tape;
use stury::host::{ByteWrite, NeverCancel};
use stury::model::columnar::{OwnedBatch, ScalarValue as SV};
use stury::model::format::FormatId as F;
use stury::ops::schema::codegen::{self, CodegenOptions, CodegenTarget, PythonStyle};
use stury::ops::schema::{
    CompatMode, CompatVerdict, InferOptions, SchemaDialect, SchemaDoc, SchemaError, SchemaInferrer,
    SchemaLoadOptions, SchemaResolver, SubsumptionOptions, SubsumptionVerdict, ValidateOptions,
    ValidateScratch, ValidationReport, analyze_impact, analyze_json_schema_impact, load_ddl_schema,
    load_json_schema, load_xsd_schema, validate_batch_named, validate_json_bytes, validate_tape,
    validate_xml_bytes,
};

use super::RunExit;
use super::args::{CliOptions, OutputFormat, SchemaSubcmd};
use super::diag::{CliError as E, EXIT_FALSE_OR_DIRTY, EXIT_OK};
use super::input::{
    Res, for_each_line, input_files, into_br, map_write_err, read_opts_from_cli, sf, ss, su,
    table_source_from_input,
};
use super::io::{InputSource, LazyExecutor, open_input_bounded};
use super::out::{OutWriter, compact_json_scalar};

const MAX_RESOLVED_BYTES: u64 = 16 * 1024 * 1024;
type FailRow = (String, Option<u64>, String, String, String, String);

struct FsResolver(PathBuf);
impl SchemaResolver for FsResolver {
    fn resolve(&self, uri: &str) -> Option<Cow<'_, [u8]>> {
        let t = uri.trim();
        let low = t.to_ascii_lowercase();
        if low.starts_with("http://") || low.starts_with("https://") || low.starts_with("ftp://") {
            return None;
        }
        let p = Path::new(t.strip_prefix("file://").unwrap_or(t));
        let full = if p.is_absolute() {
            p.into()
        } else {
            self.0.join(p)
        };
        let m = fs::metadata(&full).ok()?;
        (m.is_file() && m.len() <= MAX_RESOLVED_BYTES)
            .then(|| fs::read(full).ok().map(Cow::Owned))
            .flatten()
    }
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
    let up = core::str::from_utf8(&t[..t.len().min(16)])
        .unwrap_or("")
        .to_ascii_uppercase();
    if ["CREATE ", "ALTER ", "--", "/*"]
        .iter()
        .any(|p| up.starts_with(p))
    {
        SchemaDialect::SqlDdl
    } else {
        SchemaDialect::JsonDraft202012
    }
}

struct Loaded {
    doc: SchemaDoc,
    raw: Vec<u8>,
    resolver: FsResolver,
    opts: SchemaLoadOptions,
}

fn load_schema(path: &str, o: &CliOptions) -> Result<Loaded, E> {
    let raw = fs::read(path).map_err(|e| E::usage(format!("stury: {path}: {e}")))?;
    if o.max_memory.is_some_and(|cap| raw.len() > cap) {
        return Err(E::usage(format!("stury: {path}: exceeds --max-memory")));
    }
    let dir = Path::new(path)
        .parent()
        .filter(|d| !d.as_os_str().is_empty());
    let resolver = FsResolver(dir.map_or_else(|| PathBuf::from("."), Path::to_path_buf));
    let mut opts = SchemaLoadOptions::default();
    if let Some(d) = o.max_depth {
        opts.max_depth = d;
    }
    let me = |e: SchemaError| E::usage(format!("stury: {path}: {e}"));
    let doc = match detect_dialect(path, &raw) {
        SchemaDialect::Xsd10 => load_xsd_schema(&raw, &opts, &resolver).map_err(me)?,
        SchemaDialect::SqlDdl => load_ddl_schema(
            core::str::from_utf8(&raw)
                .map_err(|_| E::usage(format!("stury: {path}: non-UTF-8 DDL")))?,
        )
        .map_err(me)?,
        _ => load_json_schema(&raw, &opts, &resolver).map_err(me)?,
    };
    Ok(Loaded {
        doc,
        raw,
        resolver,
        opts,
    })
}

fn json_mode(o: &CliOptions) -> bool {
    o.schema_json == Some(true) || matches!(o.to, Some(OutputFormat::Format(F::Json)))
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
fn scan_col(
    src: InputSource,
    f: F,
    nm: &str,
    len: Option<u64>,
    o: &CliOptions,
    pool: &LazyExecutor,
) -> Result<(Vec<String>, Vec<OwnedBatch>), E> {
    let tbl = table_source_from_input(src, f, o)?;
    let names = tbl
        .table_schema()
        .columns
        .into_iter()
        .map(|c| c.name)
        .collect();
    let bs = tbl.scan(None, &[], pool.select(len), &NeverCancel);
    Ok((names, bs.map_err(|e| E::rt_at(nm, e))?))
}
fn push_fails(file: &str, rec: Option<u64>, rep: &ValidationReport, out: &mut Vec<FailRow>) {
    if rep.valid {
        return;
    }
    if rep.details.is_empty() {
        let e = String::new();
        out.push((
            file.into(),
            rec,
            "validation".into(),
            e.clone(),
            e,
            "validation failed".into(),
        ));
        return;
    }
    for (i, d) in rep.details.iter().enumerate() {
        let msg = rep
            .result
            .findings
            .get(i)
            .map_or_else(|| d.rule_id.into(), |f| f.message.clone());
        let (ip, sp) = (d.instance_path.clone(), d.schema_path.clone());
        out.push((file.into(), rec, d.rule_id.into(), ip, sp, msg));
    }
}

pub(crate) fn run_check_schema(o: &CliOptions) -> Res {
    let sp = o
        .schema_path
        .as_deref()
        .ok_or_else(|| E::usage("stury: --schema requires a path"))?;
    if !o.null_input && o.files.is_empty() && io::stdin().is_terminal() {
        return Err(E::usage(
            "stury: check --schema requires input file(s) or piped stdin",
        ));
    }
    let loaded = load_schema(sp, o)?;
    let mut vo = ValidateOptions::default();
    if let Some(d) = o.max_depth {
        vo.max_depth = d;
    }
    if let Some(s) = o.max_steps {
        vo.max_steps = usize::try_from(s).unwrap_or(usize::MAX);
    }
    let (pool, ro, mut sc) = (
        LazyExecutor::new(o.threads),
        read_opts_from_cli(o),
        ValidateScratch::new(),
    );
    let (mut fails, files) = (Vec::new(), input_files(o));
    let nfiles = files.len() as u64;
    for fp in files {
        let mut src = open_input_bounded(fp, o.max_memory, o.from)?;
        let (nm, len, fmt) = (
            src.name().to_owned(),
            src.byte_len(),
            src.detect_format(o.from, fp),
        );
        match fmt {
            F::Json | F::Xml => {
                let raw = src.read_all_bounded(o.max_memory)?;
                let r = if fmt == F::Json {
                    validate_json_bytes(&loaded.doc, &raw, &vo, &mut sc)
                } else {
                    validate_xml_bytes(&loaded.doc, &raw, &vo, &mut sc)
                };
                push_fails(&nm, None, &r, &mut fails);
            }
            F::Ndjson => {
                for_each_line(&mut *into_br(src), &nm, true, o.max_memory, |ln, line| {
                    let r = validate_json_bytes(&loaded.doc, line, &vo, &mut sc);
                    push_fails(&nm, Some(ln as u64), &r, &mut fails);
                    Ok(None)
                })?;
            }
            f if is_col(f) => {
                let (names, bs) = scan_col(src, f, &nm, len, o, &pool)?;
                let refs: Vec<&str> = names.iter().map(String::as_str).collect();
                for (bi, b) in bs.iter().enumerate() {
                    let r = validate_batch_named(&loaded.doc, b, &refs, &vo, &mut sc);
                    push_fails(&nm, Some((bi + 1) as u64), &r, &mut fails);
                }
            }
            other => {
                let (raw, mut idx) = (src.read_all_bounded(o.max_memory)?, 0u64);
                for_each_doc_tape::<stury::model::SourceError>(&raw, other, &ro, |t, _| {
                    idx += 1;
                    let r = validate_tape(&loaded.doc, t, &vo, &mut sc);
                    push_fails(&nm, (idx > 1).then_some(idx), &r, &mut fails);
                    Ok(())
                })
                .map_err(|e| E::rt_at(&nm, e))?;
            }
        }
    }
    let valid = fails.is_empty();
    if json_mode(o) {
        let errs = fails
            .iter()
            .map(|(file, rec, rule, ip, spath, msg)| {
                let mut fs = vec![
                    ss("file", file),
                    ss("rule", rule),
                    ss("instance_path", ip),
                    ss("schema_path", spath),
                    ss("message", msg),
                ];
                if let Some(r) = *rec {
                    fs.push(su("record", r));
                }
                SV::Struct(fs)
            })
            .collect();
        let rep = SV::Struct(vec![
            sf("valid", SV::Bool(valid)),
            ss("schema", sp),
            ss("dialect", loaded.doc.dialect.as_str()),
            su("files_checked", nfiles),
            su("error_count", fails.len() as u64),
            sf("errors", SV::List(errs)),
        ]);
        if let RunExit::BrokenPipe = write_json(o, &rep)? {
            return Ok(RunExit::BrokenPipe);
        }
    } else if !valid {
        let mut se = io::stderr().lock();
        for (file, rec, rule, ip, _, msg) in &fails {
            let loc = if ip.is_empty() { "<root>" } else { ip };
            let _ = match rec {
                Some(r) => writeln!(se, "{file}:{r}: {loc}: [{rule}] {msg}"),
                None => writeln!(se, "{file}: {loc}: [{rule}] {msg}"),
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
                js.push(raw);
            }
        } else if fmt == F::Ndjson {
            for_each_line(&mut *into_br(src), &nm, true, o.max_memory, |_, line| {
                inf.observe_json(line).map_err(|e| E::rt_at(&nm, e))?;
                if o.schema_two_pass {
                    js.push(line.to_vec());
                }
                Ok(None)
            })?;
        } else if is_col(fmt) {
            let (names, batches) = scan_col(src, fmt, &nm, len, o, &pool)?;
            let refs: Vec<&str> = names.iter().map(String::as_str).collect();
            for b in &batches {
                inf.observe_batch(b, &refs).map_err(|e| E::rt_at(&nm, e))?;
            }
            if o.schema_two_pass {
                bs.push((names, batches));
            }
        } else {
            let raw = src.read_all_bounded(o.max_memory)?;
            for_each_doc_tape::<stury::model::SourceError>(&raw, fmt, &ro, |t, _| {
                let _ = inf.observe_tape(t);
                Ok(())
            })
            .map_err(|e| E::rt_at(&nm, e))?;
            if o.schema_two_pass {
                ts.push((fmt, raw));
            }
        }
    }
    let doc = if !o.schema_two_pass {
        inf.finish().map_err(E::rt)?
    } else if bs.is_empty() && ts.is_empty() {
        let refs: Vec<&[u8]> = js.iter().map(Vec::as_slice).collect();
        inf.finish_two_pass_json(&refs, &ValidateOptions::default())
            .map_err(E::rt)?
    } else {
        let (vo, mut sc) = (ValidateOptions::default(), ValidateScratch::new());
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
                let _ = for_each_doc_tape::<stury::model::SourceError>(raw, *fmt, &ro, |t, _| {
                    add_fail_paths(&validate_tape(d, t, &vo, &mut sc), &mut f);
                    Ok(())
                });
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
    let (old_s, new_s) = (load_schema(old_p, o)?, load_schema(new_p, o)?);
    let sub = SubsumptionOptions::default();
    let rep = if old_s.doc.dialect.is_json() && new_s.doc.dialect.is_json() {
        analyze_json_schema_impact(
            &old_s.raw,
            &new_s.raw,
            mode,
            &old_s.opts,
            &old_s.resolver,
            &sub,
        )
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
    let (old_s, mut new_s) = (load_schema(old_p, o)?, load_schema(new_p, o)?);
    if let Some(ref tbl) = o.schema_table {
        let sym = new_s.doc.symbols.intern(tbl);
        new_s.doc.meta.entry(new_s.doc.root).or_default().name_hint = Some(sym);
    }
    let sub = SubsumptionOptions::default();
    let rep = analyze_impact(&old_s.doc, &new_s.doc, CompatMode::Backward, &sub);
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
    emit_cg(o, &load_schema(&o.files[0], o)?.doc, target)
}
