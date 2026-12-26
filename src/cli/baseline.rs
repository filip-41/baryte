//! Baseline drift tracking (`--baseline FILE`, `--update-baseline` / `--write-baseline FILE`)
//! and shared [`CiSession`] lifecycle across `check`, `check --schema`, `check --sq`, and `fmt --check`.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use stury::formats::json as fjson;
use stury::host::{ByteWrite, StdRead};
use stury::model::columnar::ScalarValue as SV;

use super::RunExit;
use super::args::{CliOptions, ReportFormat};
use super::config::ProjectConfig;
use super::diag::{CliError as E, EXIT_OK};
use super::input::{Res, map_write_err, sf, ss, su};
use super::io::{AtomicFileWriter, read_stream_bounded, strip_win_verbatim_path};
use super::out::{OutWriter, pretty_json_scalar};
use super::report_ci::CiReport;

const BASELINE_VERSION: i64 = 1;
const DEFAULT_BASELINE_MAX_BYTES: usize = 64 * 1024 * 1024;
const MAX_BASELINE_COUNT: u32 = i32::MAX as u32;

#[derive(Debug, Default, Clone)]
pub(crate) struct Baseline {
    pub(crate) counts: BTreeMap<String, u32>,
}

impl Baseline {
    pub(crate) fn total_occurrences(&self) -> usize {
        self.counts.values().map(|&c| c as usize).sum()
    }
}

/// Shared CI reporter + baseline session helper for `check`, `check --schema`, `check --sq`,
/// and `fmt --check` (including empty directory walks).
pub(crate) struct CiSession {
    pub(crate) report: CiReport,
    baseline: Option<(Baseline, bool)>,
}

impl CiSession {
    pub(crate) fn is_requested(o: &CliOptions) -> bool {
        o.report.is_some() || o.baseline.is_some() || o.update_baseline.is_some()
    }

    pub(crate) fn start_if(
        enabled: bool,
        o: &CliOptions,
        cfg: Option<&ProjectConfig>,
    ) -> Result<Option<Self>, E> {
        if !enabled {
            return Ok(None);
        }
        let bl_path = o.baseline.as_deref().or(o.update_baseline.as_deref());
        let baseline = match bl_path {
            Some(bp) => Some(load_baseline(bp, o.baseline.is_none(), o.max_memory)?),
            None => None,
        };
        let base_dir = resolve_report_base_dir(o, cfg, bl_path)?;
        Ok(Some(Self {
            report: CiReport::new("stury", base_dir),
            baseline,
        }))
    }

    pub(crate) fn finish(mut self, o: &CliOptions) -> Res {
        let bl_ref = self.baseline.as_ref().map(|(b, ex)| (b, *ex));
        finish_ci_report(o, &mut self.report, bl_ref)
    }
}

fn find_field<'a>(fs: &'a [(Box<str>, SV)], key: &str) -> Option<&'a SV> {
    fs.iter().find(|(k, _)| k.as_ref() == key).map(|(_, v)| v)
}

/// Loads a versioned JSON baseline file (bounded read, `i32::MAX`-capped counts).
pub(crate) fn load_baseline(
    path: &str,
    allow_missing: bool,
    max_memory: Option<usize>,
) -> Result<(Baseline, bool), E> {
    let cap = max_memory.map_or(DEFAULT_BASELINE_MAX_BYTES, |m| {
        m.min(DEFAULT_BASELINE_MAX_BYTES)
    });
    let file = match File::open(path) {
        Ok(f) => f,
        Err(e) if allow_missing && e.kind() == io::ErrorKind::NotFound => {
            return Ok((Baseline::default(), false));
        }
        Err(e) => {
            return Err(E::usage(format!(
                "stury: error: Could not open baseline file {path}: {e}"
            )));
        }
    };
    if let Ok(m) = file.metadata()
        && m.is_file()
        && !usize::try_from(m.len()).is_ok_and(|n| n <= cap)
    {
        return Err(E::runtime(format!(
            "stury: error: baseline file {path} exceeds size limit ({cap} bytes)"
        )));
    }
    let invalid =
        |msg: &str| E::usage(format!("stury: error: invalid baseline file {path}: {msg}"));
    let raw = read_stream_bounded(&mut StdRead::new(file), path, cap)?;
    let tape = fjson::build_with_options(&raw, fjson::ParseOptions::default())
        .map_err(|_| invalid("malformed JSON"))?;
    let SV::Struct(fields) = tape.to_scalar(0) else {
        return Err(invalid("root must be a JSON object"));
    };
    let ver = match find_field(&fields, "version") {
        Some(SV::Int64(n)) => *n,
        Some(SV::UInt64(n)) => i64::try_from(*n).map_err(|_| invalid("unsupported version"))?,
        _ => return Err(invalid("missing integer \"version\"")),
    };
    if ver != BASELINE_VERSION {
        return Err(E::usage(format!(
            "stury: error: unsupported baseline version in {path} (expected {BASELINE_VERSION})"
        )));
    }
    let Some(SV::List(entries)) = find_field(&fields, "entries") else {
        return Err(invalid("missing \"entries\" array"));
    };

    let mut bl = Baseline::default();
    for item in entries {
        let SV::Struct(ef) = item else {
            return Err(invalid("every entry must be an object"));
        };
        let Some(SV::Utf8(fp)) = find_field(ef, "fingerprint") else {
            return Err(invalid("entry missing string \"fingerprint\""));
        };
        if fp.len() != 64 || !fp.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
            return Err(invalid(
                "entry \"fingerprint\" must be a 64-character lowercase SHA-256 hex string",
            ));
        }
        let count: u32 = match find_field(ef, "count") {
            None => 1,
            Some(SV::Int64(n)) if *n >= 1 => u32::try_from(*n)
                .unwrap_or(MAX_BASELINE_COUNT)
                .min(MAX_BASELINE_COUNT),
            Some(SV::UInt64(n)) if *n >= 1 => u32::try_from(*n)
                .unwrap_or(MAX_BASELINE_COUNT)
                .min(MAX_BASELINE_COUNT),
            _ => return Err(invalid("entry \"count\" must be a positive integer")),
        };
        let slot = bl.counts.entry(fp.clone()).or_insert(0);
        *slot = slot.saturating_add(count).min(MAX_BASELINE_COUNT);
    }
    Ok((bl, true))
}

fn canon_no_verbatim(p: &Path) -> PathBuf {
    fs::canonicalize(p)
        .map(|c| strip_win_verbatim_path(&c))
        .unwrap_or_else(|_| strip_win_verbatim_path(p))
}

/// Resolves the report root `base_dir` (`--baseline-root` > config root > baseline file parent).
pub(crate) fn resolve_report_base_dir(
    o: &CliOptions,
    cfg: Option<&ProjectConfig>,
    bl_path: Option<&str>,
) -> Result<Option<PathBuf>, E> {
    if let Some(ref root) = o.baseline_root {
        let p = Path::new(root);
        if !p.is_dir() {
            return Err(E::usage(format!(
                "stury: error: --baseline-root {root} is not a directory"
            )));
        }
        return Ok(Some(canon_no_verbatim(p)));
    }
    if let Some(c) = cfg {
        return Ok(Some(c.root_dir.clone()));
    }
    if let Some(bp) = bl_path {
        let dir = Path::new(bp)
            .parent()
            .filter(|d| !d.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        return Ok(Some(canon_no_verbatim(dir)));
    }
    Ok(None)
}

/// Applies count-aware baseline suppression to `report`, returning `(baselined, active, resolved)`.
pub(crate) fn apply_baseline(report: &mut CiReport, bl: &Baseline) -> (usize, usize, usize) {
    let mut rem = bl.counts.clone();
    let (mut baselined, mut active) = (0usize, 0usize);
    for f in &mut report.findings {
        if let Some(cnt) = rem.get_mut(&f.fingerprint)
            && *cnt > 0
        {
            *cnt -= 1;
            f.baselined = true;
            baselined += 1;
        } else {
            f.baselined = false;
            active += 1;
        }
    }
    let resolved: usize = rem.values().map(|&c| c as usize).sum();
    report.baselined_count = baselined;
    report.resolved_count = resolved;
    (baselined, active, resolved)
}

/// Writes deterministic sorted JSON baseline to `path` atomically.
pub(crate) fn write_baseline(
    path: &str,
    report: &CiReport,
    prev: Option<&Baseline>,
) -> Result<(usize, usize, usize), E> {
    let mut idxs: Vec<usize> = (0..report.findings.len()).collect();
    idxs.sort_by(|&a, &b| {
        let (fa, fb) = (&report.findings[a], &report.findings[b]);
        (
            &fa.file,
            &fa.pointer,
            &fa.code,
            &fa.schema_path,
            &fa.fingerprint,
            &fa.message,
        )
            .cmp(&(
                &fb.file,
                &fb.pointer,
                &fb.code,
                &fb.schema_path,
                &fb.fingerprint,
                &fb.message,
            ))
    });

    let total_prev = prev.map_or(0, Baseline::total_occurrences);
    let (mut kept, mut entries, mut i) = (0usize, Vec::new(), 0usize);
    while i < idxs.len() {
        let f = &report.findings[idxs[i]];
        let mut j = i + 1;
        while j < idxs.len() && report.findings[idxs[j]].fingerprint == f.fingerprint {
            j += 1;
        }
        let cnt = j - i;
        if let Some(p) = prev
            && let Some(&pc) = p.counts.get(&f.fingerprint)
        {
            kept += (pc as usize).min(cnt);
        }
        let mut ef = vec![
            ss("fingerprint", &f.fingerprint),
            ss("code", &f.code),
            ss("file", &f.file),
            ss("pointer", &f.pointer),
            ss("schema_path", &f.schema_path),
            ss("message", &f.message),
        ];
        if cnt > 1 {
            ef.push(su("count", cnt.min(MAX_BASELINE_COUNT as usize) as u64));
        }
        entries.push(SV::Struct(ef));
        i = j;
    }
    let unique_written = entries.len();
    let out = pretty_json_scalar(&SV::Struct(vec![
        sf("version", SV::Int64(BASELINE_VERSION)),
        sf("entries", SV::List(entries)),
    ]));
    let mut w = AtomicFileWriter::create(path, false)?;
    w.write_all(out.as_bytes()).map_err(|e| E::rt_at(path, e))?;
    w.commit().map_err(|e| E::rt_at(path, e))?;
    Ok((unique_written, idxs.len(), total_prev.saturating_sub(kept)))
}

/// Finishes a CI-reported or baselined check/fmt invocation.
pub(crate) fn finish_ci_report(
    o: &CliOptions,
    report: &mut CiReport,
    bl: Option<(&Baseline, bool)>,
) -> Res {
    if let Some(ref update_path) = o.update_baseline {
        let prev = bl.filter(|(_, existed)| *existed).map(|(b, _)| b);
        let (written, total, pruned) = write_baseline(update_path, report, prev)?;
        let mut se = io::stderr().lock();
        let unit = if written == 1 { "entry" } else { "entries" };
        let _ = write!(se, "stury: baseline updated ({written} {unit}");
        if total > written {
            let _ = write!(se, ", {total} findings");
        }
        if prev.is_some() {
            let _ = write!(se, ", {pruned} pruned");
        }
        let _ = writeln!(se, ")");
        return Ok(RunExit::Code(EXIT_OK));
    }

    let bl_summary = bl.map(|(b, _)| apply_baseline(report, b));
    report.apply_max_errors(o.max_errors);

    let fmt = o.report.unwrap_or(ReportFormat::Lines);
    if fmt == ReportFormat::Lines {
        let text = report.format_report(ReportFormat::Lines);
        let mut se = io::stderr().lock();
        if !text.is_empty() {
            let _ = write!(se, "{text}");
        }
        if report.truncated
            && let Some(lim) = o.max_errors
        {
            let _ = writeln!(se, "stury: more failures past --max-errors {lim}");
        }
        if let Some((baselined, active, resolved)) = bl_summary {
            if resolved > 0 {
                let _ = writeln!(
                    se,
                    "stury: {baselined} baselined, {active} new, {resolved} resolved"
                );
            } else {
                let _ = writeln!(se, "stury: {baselined} baselined, {active} new");
            }
        }
    } else {
        let rendered = report.format_report(fmt);
        let mut out = OutWriter::for_options(o)?;
        if let Err(e) = out
            .write_all(rendered.as_bytes())
            .and_then(|()| out.flush_final())
        {
            return map_write_err(stury::model::write::WriteError::Io(e));
        }
    }
    Ok(RunExit::Code(report.worst_active_exit_code()))
}
