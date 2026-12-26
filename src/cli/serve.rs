//! Persistent NDJSON / JSON-RPC 2.0 daemon (`stury serve --stdio|--socket`) and
//! Model Context Protocol (`stury mcp` / `stury --mcp`) stdio server.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::io::{self, BufRead, BufReader, Read, Write};
#[cfg(unix)]
use std::path::{Path, PathBuf};
use std::sync::Arc;
#[cfg(unix)]
use std::time::Duration;

use stury::formats::detect::sniff_bytes_with_eof;
use stury::formats::dispatch::{validate_bytes, with_doc_tape};
use stury::formats::json as fjson;
use stury::host::{InlineExecutor, MonotonicClock};
use stury::model::columnar::ScalarValue;
use stury::model::format::{CapFlags as C, FormatId as F};
use stury::model::write::WriteOptions;
use stury::ops::diff::{
    DiffOptions, DiffValue, apply_patch_to_session, diff_to_json_patch, diff_values,
    parse_json_patch,
};
use stury::ops::edit::{EditOptions, EditSession};
use stury::ops::query::{QueryEngine, SqRunOptions};
use stury::ops::schema::codegen::CodegenTarget;
use stury::ops::schema::{
    EmptyResolver, SchemaDoc, SchemaLoadOptions, ValidateOptions, ValidateScratch,
    load_json_schema, load_xsd_schema, parse_ddl_schema_with_options, validate_json_bytes,
    validate_tape,
};
use stury::{VERSION, kern};

use super::RunExit;
use super::args::{CliOptions, QueryLang};
use super::cancel;
use super::diag::{CliError as E, EXIT_OK};
use super::eval::{
    CompiledQuery, EvalError, QueryInput, compile_query, decode_doc_bytes, eval_compiled,
    infer_schema_str, parse_json_tape, parse_query_lang, write_scalars_to_format,
};
use super::input::{
    ReadLineOutcome, Res, StrErr, read_bounded_line, read_opts_from_cli, s_obj, sb, sf, ss, su,
};
use super::out::compact_json_scalar;

const DEFAULT_MAX_CACHE_ENTRIES: usize = 128;
const DEFAULT_MAX_CACHE_BYTES: usize = 16 * 1024 * 1024;
const DEFAULT_MAX_REQUEST_BYTES: usize = 4 * 1024 * 1024;
const MAX_MCP_HEADERS: usize = 64;
const SUPPORTED_MCP_VERSIONS: &[&str] = &["2025-03-26", "2024-11-05"];
const DEFAULT_MCP_VERSION: &str = "2024-11-05";
#[cfg(unix)]
const DEFAULT_SOCKET_TIMEOUT: Duration = Duration::from_secs(30);

const RPC_PARSE_ERROR: i64 = -32700;
const RPC_INVALID_REQUEST: i64 = -32600;
const RPC_METHOD_NOT_FOUND: i64 = -32601;
const RPC_INVALID_PARAMS: i64 = -32602;
const RPC_INTERNAL_ERROR: i64 = -32603;

fn s_get<'a>(v: &'a ScalarValue, key: &str) -> Option<&'a ScalarValue> {
    let ScalarValue::Struct(fs) = v else {
        return None;
    };
    fs.iter()
        .rev()
        .find(|(k, _)| k.as_ref() == key)
        .map(|(_, v)| v)
}
fn s_str<'a>(v: &'a ScalarValue, key: &str) -> Option<&'a str> {
    match s_get(v, key)? {
        ScalarValue::Utf8(s) => Some(s.as_str()),
        _ => None,
    }
}
fn s_bool(v: &ScalarValue, key: &str) -> Option<bool> {
    match s_get(v, key)? {
        ScalarValue::Bool(b) => Some(*b),
        _ => None,
    }
}
fn is_valid_rpc_id(v: &ScalarValue) -> bool {
    matches!(
        v,
        ScalarValue::Utf8(_)
            | ScalarValue::Int64(_)
            | ScalarValue::UInt64(_)
            | ScalarValue::Float64(_)
    )
}
fn serve_err(id: Option<ScalarValue>, code: &str, msg: impl Into<String>) -> String {
    let mut fs = id.map_or_else(Vec::new, |v| vec![sf("id", v)]);
    fs.extend([
        sb("ok", false),
        sf("error", s_obj(vec![ss("code", code), ss("message", msg)])),
    ]);
    compact_json_scalar(&s_obj(fs))
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum CacheKey {
    Query(u8, String),
    Schema(u8, String),
}
enum CacheVal {
    Query(CompiledQuery),
    Schema(Arc<SchemaDoc>),
}

struct ServeCache {
    entries: HashMap<CacheKey, (CacheVal, u64, usize)>,
    max_entries: usize,
    max_bytes: usize,
    cur_bytes: usize,
    tick: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl ServeCache {
    fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            entries: HashMap::new(),
            max_entries,
            max_bytes,
            cur_bytes: 0,
            tick: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }
    fn get(&mut self, key: &CacheKey) -> Option<&CacheVal> {
        if self.max_entries == 0 {
            return None;
        }
        self.tick = self.tick.wrapping_add(1);
        if let Some(e) = self.entries.get_mut(key) {
            e.1 = self.tick;
            self.hits += 1;
            return Some(&e.0);
        }
        self.misses += 1;
        None
    }
    fn insert(&mut self, key: CacheKey, val: CacheVal, est: usize) {
        if self.max_entries == 0 || est > self.max_bytes {
            return;
        }
        if let Some(old) = self.entries.remove(&key) {
            self.cur_bytes = self.cur_bytes.saturating_sub(old.2);
        }
        while !self.entries.is_empty()
            && (self.entries.len() >= self.max_entries
                || self.cur_bytes.saturating_add(est) > self.max_bytes)
        {
            let Some(v) = self
                .entries
                .iter()
                .min_by_key(|(_, e)| e.1)
                .map(|(k, _)| k.clone())
            else {
                break;
            };
            if let Some(rem) = self.entries.remove(&v) {
                self.cur_bytes = self.cur_bytes.saturating_sub(rem.2);
                self.evictions += 1;
            }
        }
        self.tick = self.tick.wrapping_add(1);
        self.cur_bytes = self.cur_bytes.saturating_add(est);
        self.entries.insert(key, (val, self.tick, est));
    }
}

struct OpError {
    code: &'static str,
    rpc_code: i64,
    message: String,
}
impl OpError {
    fn new(code: &'static str, rpc_code: i64, m: impl Into<String>) -> Self {
        Self {
            code,
            rpc_code,
            message: m.into(),
        }
    }
    fn invalid(m: impl Into<String>) -> Self {
        Self::new("INVALID_REQUEST", RPC_INVALID_PARAMS, m)
    }
    fn compile(m: impl Into<String>) -> Self {
        Self::new("COMPILE_ERROR", RPC_INVALID_PARAMS, m)
    }
    fn runtime(m: impl Into<String>) -> Self {
        Self::new("RUNTIME_ERROR", RPC_INTERNAL_ERROR, m)
    }
    fn from_eval(e: EvalError) -> Self {
        match e {
            EvalError::Compile(m, _) => Self::compile(m),
            EvalError::Runtime(m) => Self::runtime(m),
            EvalError::Cancelled => Self::runtime("cancelled"),
        }
    }
}

struct ServerState {
    opts: CliOptions,
    cache: ServeCache,
    max_request_bytes: usize,
    total_requests: u64,
}

impl ServerState {
    fn new(opts: &CliOptions) -> Self {
        let max_req = opts
            .serve_max_request_bytes
            .unwrap_or(DEFAULT_MAX_REQUEST_BYTES);
        Self {
            opts: opts.clone(),
            cache: ServeCache::new(
                opts.serve_max_cache.unwrap_or(DEFAULT_MAX_CACHE_ENTRIES),
                opts.max_memory.map_or(DEFAULT_MAX_CACHE_BYTES, |m| m / 4),
            ),
            max_request_bytes: opts.max_memory.map_or(max_req, |m| max_req.min(m)),
            total_requests: 0,
        }
    }

    fn req_data(params: &ScalarValue) -> Result<&ScalarValue, OpError> {
        s_get(params, "data")
            .or_else(|| s_get(params, "raw"))
            .or_else(|| s_get(params, "input"))
            .ok_or_else(|| OpError::invalid("missing required field 'data'"))
    }

    fn parse_fmt(params: &ScalarValue, key: &str, default: F) -> Result<F, OpError> {
        match s_str(params, key) {
            None => Ok(default),
            Some(n) => F::from_name(n)
                .ok_or_else(|| OpError::invalid(format!("unknown format '{n}' for '{key}'"))),
        }
    }

    fn extract_bytes(
        params: &ScalarValue,
        val: &ScalarValue,
        fmt: F,
        raw_text_op: bool,
    ) -> Vec<u8> {
        if let Some(s) = s_str(params, "raw").or_else(|| s_str(params, "input")) {
            return s.as_bytes().to_vec();
        }
        match val {
            ScalarValue::Utf8(s) if raw_text_op || fmt != F::Json => s.as_bytes().to_vec(),
            other => compact_json_scalar(other).into_bytes(),
        }
    }

    fn dispatch_op(&mut self, op: &str, params: &ScalarValue) -> Result<ScalarValue, OpError> {
        self.total_requests += 1;
        match op {
            "ping" | "version" => Ok(s_obj(vec![
                ss("version", VERSION),
                ss("isa", kern::detect_tier().as_str()),
            ])),
            "stats" => Ok(s_obj(vec![
                su("requests", self.total_requests),
                sf(
                    "cache",
                    s_obj(vec![
                        su("entries", self.cache.entries.len() as u64),
                        su("max", self.cache.max_entries as u64),
                        su("bytes", self.cache.cur_bytes as u64),
                        su("hits", self.cache.hits),
                        su("misses", self.cache.misses),
                        su("evictions", self.cache.evictions),
                    ]),
                ),
            ])),
            "query" => self.op_query(params),
            "validate" | "check" => self.op_validate(params),
            "convert" | "fmt" => self.op_convert(params),
            "diff" => self.op_diff(params),
            "edit" => self.op_edit(params),
            "inspect" => self.op_inspect(params),
            "schema.check" => self.op_schema_check(params),
            "schema.infer" => self.op_schema_infer(params),
            other => Err(OpError::new(
                "UNKNOWN_OP",
                RPC_METHOD_NOT_FOUND,
                format!("unknown operation '{other}'"),
            )),
        }
    }

    fn op_query(&mut self, params: &ScalarValue) -> Result<ScalarValue, OpError> {
        let filter = s_str(params, "filter")
            .ok_or_else(|| OpError::invalid("missing required string field 'filter'"))?;
        let ls = s_str(params, "lang").unwrap_or("sq");
        let lang = parse_query_lang(ls).ok_or_else(|| {
            OpError::invalid(format!(
                "unsupported lang '{ls}' (expected sq, jq, sql, jsonpath, xpath, css)"
            ))
        })?;
        let fmt = Self::parse_fmt(params, "format", F::Json)?;
        let raw = Self::extract_bytes(
            params,
            s_get(params, "data").unwrap_or(&ScalarValue::Null),
            fmt,
            false,
        );

        let tag = match lang {
            QueryLang::Sq => 0,
            QueryLang::Jq => 1,
            QueryLang::JsonPath => 2,
            QueryLang::XPath => 3,
            QueryLang::Css => 4,
            _ => 5,
        };
        let key = CacheKey::Query(tag, filter.to_owned());
        let (compiled, cached) = if lang != QueryLang::Sql
            && let Some(CacheVal::Query(c)) = self.cache.get(&key)
        {
            (c.clone(), true)
        } else {
            let c = compile_query(lang, filter, &self.opts).map_err(OpError::from_eval)?;
            if lang != QueryLang::Sql {
                self.cache
                    .insert(key, CacheVal::Query(c.clone()), filter.len() * 16 + 1024);
            }
            (c, false)
        };

        let values = eval_compiled(
            &compiled,
            QueryInput::raw(&raw, fmt, false),
            &self.opts,
            &QueryEngine::new(),
            &MonotonicClock::new(),
        )
        .map_err(OpError::from_eval)?;
        if let Some(to_name) = s_str(params, "to") {
            let to_fmt = F::from_name(to_name)
                .ok_or_else(|| OpError::invalid(format!("unknown output format '{to_name}'")))?;
            let buf = write_scalars_to_format(&values, to_fmt, WriteOptions::default())
                .map_err(|e| OpError::runtime(e.to_string()))?;
            return Ok(s_obj(vec![
                ss("output", String::from_utf8_lossy(&buf).into_owned()),
                sb("cached", cached),
            ]));
        }
        Ok(s_obj(vec![
            sf("results", ScalarValue::List(values)),
            sb("cached", cached),
        ]))
    }

    fn op_validate(&mut self, params: &ScalarValue) -> Result<ScalarValue, OpError> {
        if s_get(params, "schema").is_some() {
            return self.op_schema_check(params);
        }
        let fmt = Self::parse_fmt(params, "format", F::Json)?;
        let raw = Self::extract_bytes(params, Self::req_data(params)?, fmt, true);
        match validate_bytes(
            &raw,
            fmt,
            &read_opts_from_cli(&self.opts),
            &InlineExecutor,
            cancel::token(),
        ) {
            Ok(()) => Ok(s_obj(vec![sb("valid", true), ss("format", fmt.name())])),
            Err(e) => Ok(s_obj(vec![
                sb("valid", false),
                ss("format", fmt.name()),
                ss("error", e.to_string()),
            ])),
        }
    }

    fn op_convert(&self, params: &ScalarValue) -> Result<ScalarValue, OpError> {
        let (from_f, to_f) = (
            Self::parse_fmt(params, "from", F::Json)?,
            Self::parse_fmt(params, "to", F::Json)?,
        );
        let raw = Self::extract_bytes(params, Self::req_data(params)?, from_f, false);
        let wo = WriteOptions {
            compact: s_bool(params, "compact").unwrap_or(false),
            sort_keys: s_bool(params, "sort_keys").unwrap_or(false),
            ..Default::default()
        };
        let bytes = stury::convert_with_read_options(
            &raw,
            from_f,
            to_f,
            &read_opts_from_cli(&self.opts),
            &wo,
        )
        .map_err(|e| OpError::runtime(e.to_string()))?;
        Ok(s_obj(vec![
            ss("output", String::from_utf8_lossy(&bytes).into_owned()),
            ss("from", from_f.name()),
            ss("to", to_f.name()),
        ]))
    }

    fn op_diff(&self, params: &ScalarValue) -> Result<ScalarValue, OpError> {
        let old_v = s_get(params, "old")
            .or_else(|| s_get(params, "a"))
            .ok_or_else(|| OpError::invalid("missing required field 'old'"))?;
        let new_v = s_get(params, "new")
            .or_else(|| s_get(params, "b"))
            .ok_or_else(|| OpError::invalid("missing required field 'new'"))?;
        let fmt = Self::parse_fmt(
            params,
            if s_get(params, "format").is_some() {
                "format"
            } else {
                "from"
            },
            F::Json,
        )?;
        let dec = |v: &ScalarValue| {
            let b = match v {
                ScalarValue::Utf8(s) if fmt != F::Json => s.as_bytes().to_vec(),
                other => compact_json_scalar(other).into_bytes(),
            };
            decode_doc_bytes(&b, fmt, &self.opts)
                .map(|(s, _)| DiffValue::from_scalar(&s))
                .map_err(OpError::runtime)
        };
        let ops = diff_values(
            &dec(old_v)?,
            &dec(new_v)?,
            &DiffOptions {
                array_key: s_str(params, "key"),
                ..Default::default()
            },
        )
        .map_err(|e| OpError::runtime(e.to_string()))?;
        let patch_json = diff_to_json_patch(&ops).map_err(|e| OpError::runtime(e.to_string()))?;
        let patch_tape =
            fjson::build_with_options(patch_json.as_bytes(), fjson::ParseOptions::default())
                .map_err(|e| OpError::runtime(e.to_string()))?;
        let mut fields = vec![
            sb("equal", ops.is_empty()),
            sf("ops", patch_tape.to_scalar(0)),
        ];
        if s_bool(params, "emit_patch").unwrap_or(false) {
            fields.push(ss("patch", patch_json));
        }
        Ok(s_obj(fields))
    }

    fn op_edit(&self, params: &ScalarValue) -> Result<ScalarValue, OpError> {
        let fmt = Self::parse_fmt(params, "format", F::Json)?;
        if !fmt.caps().flags.contains(C::HAS_CST) {
            return Err(OpError::invalid(format!(
                "format '{}' does not support lossless CST editing",
                fmt.name()
            )));
        }
        let raw = Self::extract_bytes(params, Self::req_data(params)?, fmt, true);
        let eo = EditOptions::default();
        let out_bytes = if let Some(patch_val) = s_get(params, "patch") {
            let ps = match patch_val {
                ScalarValue::Utf8(s) => s.clone(),
                other => compact_json_scalar(other),
            };
            let ops = parse_json_patch(ps.as_bytes())
                .map_err(|e| OpError::compile(format!("invalid JSON Patch: {e}")))?;
            let mut sess = EditSession::parse_encoded(&raw, None, fmt)
                .map_err(|e| OpError::runtime(e.to_string()))?;
            apply_patch_to_session(&mut sess, &ops).map_err(|e| OpError::runtime(e.to_string()))?;
            sess.commit(eo)
                .map_err(|e| OpError::runtime(e.to_string()))?
                .bytes
        } else if let Some(filter) = s_str(params, "filter") {
            let clock = MonotonicClock::new();
            let mut ro = SqRunOptions {
                clock: Some(&clock),
                cancel: Some(cancel::token()),
                ..Default::default()
            };
            ro.compile.wrap_mode = stury::lang::sq::SqWrapMode::Edit;
            ro.compile.shadowing_policy = self.opts.sq_shadowing;
            ro.compile.max_depth = self.opts.max_depth.unwrap_or(ro.compile.max_depth);
            ro.max_steps = self.opts.max_steps.unwrap_or(ro.max_steps);
            ro.max_mem_bytes = self.opts.max_memory.unwrap_or(ro.max_mem_bytes);
            QueryEngine::new()
                .update_doc_sq(filter, &raw, fmt, eo, &ro)
                .map_err(|e| OpError::runtime(e.to_string()))?
                .bytes
        } else {
            return Err(OpError::invalid(
                "edit requires either 'patch' (RFC 6902 JSON Patch) or 'filter' (sq update script)",
            ));
        };
        Ok(s_obj(vec![
            ss("output", String::from_utf8_lossy(&out_bytes).into_owned()),
            sb("changed", out_bytes != raw),
        ]))
    }

    fn op_inspect(&self, params: &ScalarValue) -> Result<ScalarValue, OpError> {
        let data_val = Self::req_data(params)?;
        let explicit = s_str(params, "format");
        let (raw, fmt) = if let Some(n) = explicit {
            let f =
                F::from_name(n).ok_or_else(|| OpError::invalid(format!("unknown format '{n}'")))?;
            (Self::extract_bytes(params, data_val, f, false), f)
        } else if let Some(s) = s_str(params, "raw").or_else(|| s_str(params, "input")) {
            let b = s.as_bytes().to_vec();
            let f = sniff_bytes_with_eof(&b, true).format.unwrap_or(F::Json);
            (b, f)
        } else if let ScalarValue::Utf8(s) = data_val
            && let Some(f) = sniff_bytes_with_eof(s.as_bytes(), true)
                .format
                .filter(|&f| f != F::Json)
        {
            (s.as_bytes().to_vec(), f)
        } else {
            (compact_json_scalar(data_val).into_bytes(), F::Json)
        };
        let (sc, _) = decode_doc_bytes(&raw, fmt, &self.opts).map_err(OpError::runtime)?;
        let (kind, len) = match &sc {
            ScalarValue::Struct(fs) => ("object", Some(fs.len() as u64)),
            ScalarValue::List(xs) => ("array", Some(xs.len() as u64)),
            ScalarValue::Utf8(_) => ("string", None),
            ScalarValue::Int64(_) | ScalarValue::UInt64(_) | ScalarValue::Float64(_) => {
                ("number", None)
            }
            ScalarValue::Bool(_) => ("boolean", None),
            ScalarValue::Null => ("null", None),
            _ => ("other", None),
        };
        let mut fields = vec![
            ss("format", fmt.name()),
            su("bytes", raw.len() as u64),
            ss("root_kind", kind),
        ];
        if let Some(n) = len {
            fields.push(su("len", n));
        }
        if let ScalarValue::Struct(fs) = &sc {
            fields.push(sf(
                "keys",
                ScalarValue::List(
                    fs.iter()
                        .map(|(k, _)| ScalarValue::Utf8(k.as_ref().into()))
                        .collect(),
                ),
            ));
        }
        Ok(s_obj(fields))
    }

    fn op_schema_check(&mut self, params: &ScalarValue) -> Result<ScalarValue, OpError> {
        let schema_val = s_get(params, "schema")
            .ok_or_else(|| OpError::invalid("missing required field 'schema'"))?;
        let data_val = Self::req_data(params)?;
        let fmt = Self::parse_fmt(params, "format", F::Json)?;
        let dtag: u8 = match s_str(params, "dialect")
            .unwrap_or("json-schema")
            .to_ascii_lowercase()
            .as_str()
        {
            "json-schema" | "json" => 0,
            "sql-ddl" | "sql" | "ddl" => 1,
            "xsd" => 2,
            other => {
                return Err(OpError::invalid(format!(
                    "unknown schema dialect '{other}'"
                )));
            }
        };
        let schema_str = match schema_val {
            ScalarValue::Utf8(s) => s.clone(),
            other => compact_json_scalar(other),
        };
        let key = CacheKey::Schema(dtag, schema_str.clone());
        let (schema_doc, cached) = if let Some(CacheVal::Schema(s)) = self.cache.get(&key) {
            (Arc::clone(s), true)
        } else {
            let mut lo = SchemaLoadOptions::default();
            lo.max_depth = self.opts.max_depth.unwrap_or(lo.max_depth);
            lo.max_nodes = self.opts.max_nodes.unwrap_or(lo.max_nodes);
            let loaded = match dtag {
                0 => load_json_schema(schema_str.as_bytes(), &lo, &EmptyResolver),
                1 => parse_ddl_schema_with_options(&schema_str, &lo),
                _ => load_xsd_schema(schema_str.as_bytes(), &lo, &EmptyResolver),
            }
            .map_err(|e| OpError::compile(format!("schema error: {e}")))?;
            let arc = Arc::new(loaded);
            self.cache.insert(
                key,
                CacheVal::Schema(Arc::clone(&arc)),
                schema_str.len() * 8 + 2048,
            );
            (arc, false)
        };

        let raw = Self::extract_bytes(params, data_val, fmt, false);
        let mut vo = ValidateOptions::default();
        vo.max_depth = self.opts.max_depth.unwrap_or(vo.max_depth);
        vo.max_steps = self
            .opts
            .max_steps
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(vo.max_steps);
        vo.max_errors = self.opts.max_errors.unwrap_or(vo.max_errors);
        let mut scratch = ValidateScratch::new();
        let report = if fmt == F::Json
            && self.opts.max_depth.is_none()
            && self.opts.max_nodes.is_none()
        {
            validate_json_bytes(&schema_doc, &raw, &vo, &mut scratch)
        } else {
            let mut rep = None;
            with_doc_tape::<(), StrErr>(&raw, fmt, &read_opts_from_cli(&self.opts), |tape, _| {
                rep = Some(validate_tape(&schema_doc, tape, &vo, &mut scratch));
                Ok(())
            })
            .map_err(|e| OpError::runtime(e.0))?;
            rep.ok_or_else(|| OpError::runtime("empty document"))?
        };
        let errs: Vec<ScalarValue> = report
            .details
            .iter()
            .enumerate()
            .map(|(i, d)| {
                let msg = report
                    .result
                    .findings
                    .get(i)
                    .map_or("validation failed", |f| f.message.as_str());
                s_obj(vec![
                    ss("instance_path", d.instance_path.as_str()),
                    ss("schema_path", d.schema_path.as_str()),
                    ss("rule", d.rule_id),
                    ss("message", msg),
                ])
            })
            .collect();
        Ok(s_obj(vec![
            sb("valid", report.valid),
            su("error_count", errs.len() as u64),
            sf("errors", ScalarValue::List(errs)),
            sb("cached", cached),
        ]))
    }

    fn op_schema_infer(&self, params: &ScalarValue) -> Result<ScalarValue, OpError> {
        let fmt = Self::parse_fmt(params, "format", F::Json)?;
        let target = match s_str(params, "dialect")
            .unwrap_or("json-schema")
            .to_ascii_lowercase()
            .as_str()
        {
            "json-schema" | "json" => CodegenTarget::JsonSchema202012,
            "sql-ddl" | "sql" | "ddl" => CodegenTarget::SqlDdl,
            other => return Err(OpError::invalid(format!("unknown dialect '{other}'"))),
        };
        let raw = Self::extract_bytes(params, Self::req_data(params)?, fmt, false);
        let emitted = infer_schema_str(&raw, fmt, target, &self.opts).map_err(OpError::runtime)?;
        if target == CodegenTarget::JsonSchema202012
            && let Ok(t) =
                fjson::build_with_options(emitted.as_bytes(), fjson::ParseOptions::default())
        {
            return Ok(s_obj(vec![sf("schema", t.to_scalar(0))]));
        }
        Ok(s_obj(vec![ss("schema", emitted)]))
    }
}

/// Validates JSON-RPC 2.0 envelope fields (`jsonrpc == "2.0"`, valid string/number `id`, string `method`, object `params`).
fn parse_rpc_envelope<'a>(
    req: &'a ScalarValue,
    empty: &'a ScalarValue,
) -> Result<(Option<ScalarValue>, &'a str, &'a ScalarValue), String> {
    if s_str(req, "jsonrpc") != Some("2.0") {
        return Err(rpc_error(
            ScalarValue::Null,
            RPC_INVALID_REQUEST,
            "Invalid Request: 'jsonrpc' must be \"2.0\"",
        ));
    }
    let id = s_get(req, "id").cloned();
    if id.as_ref().is_some_and(|v| !is_valid_rpc_id(v)) {
        return Err(rpc_error(
            ScalarValue::Null,
            RPC_INVALID_REQUEST,
            "Invalid Request: 'id' must be a string or number",
        ));
    }
    let Some(method) = s_str(req, "method") else {
        return Err(rpc_error(
            id.unwrap_or(ScalarValue::Null),
            RPC_INVALID_REQUEST,
            "Invalid Request: missing string 'method'",
        ));
    };
    let params = match s_get(req, "params") {
        None | Some(ScalarValue::Null) => empty,
        Some(obj @ ScalarValue::Struct(_)) => obj,
        Some(_) => {
            return Err(rpc_error(
                id.unwrap_or(ScalarValue::Null),
                RPC_INVALID_PARAMS,
                "Invalid params: expected object",
            ));
        }
    };
    Ok((id, method, params))
}

fn handle_serve_line(srv: &mut ServerState, line: &[u8]) -> Option<String> {
    let trimmed = line.trim_ascii();
    if trimmed.is_empty() {
        return None;
    }
    let tape = match parse_json_tape(trimmed, &srv.opts) {
        Ok(t) => t,
        Err(e) => {
            return Some(serve_err(
                None,
                "PARSE_ERROR",
                format!("invalid JSON request: {e}"),
            ));
        }
    };
    let req = tape.to_scalar(0);
    if !matches!(req, ScalarValue::Struct(_)) {
        return Some(serve_err(
            None,
            "INVALID_REQUEST",
            "request must be a JSON object",
        ));
    }
    if s_get(&req, "jsonrpc").is_some() || s_get(&req, "method").is_some() {
        let empty = s_obj(Vec::new());
        let (id, method, params) = match parse_rpc_envelope(&req, &empty) {
            Ok(v) => v,
            Err(e) => return Some(e),
        };
        let resp = match srv.dispatch_op(method, params) {
            Ok(res) => rpc_ok(id.clone().unwrap_or(ScalarValue::Null), res),
            Err(e) => rpc_error(
                id.clone().unwrap_or(ScalarValue::Null),
                e.rpc_code,
                &e.message,
            ),
        };
        return id.map(|_| resp);
    }
    let id = s_get(&req, "id").cloned();
    let Some(op) = s_str(&req, "op") else {
        return Some(serve_err(
            id,
            "INVALID_REQUEST",
            "missing required string field 'op'",
        ));
    };
    match srv.dispatch_op(op, &req) {
        Ok(res) => {
            let mut fs = id.map_or_else(Vec::new, |v| vec![sf("id", v)]);
            fs.push(sb("ok", true));
            match res {
                ScalarValue::Struct(r) => fs.extend(r),
                other => fs.push(sf("result", other)),
            }
            Some(compact_json_scalar(&s_obj(fs)))
        }
        Err(e) => Some(serve_err(id, e.code, e.message)),
    }
}

fn serve_stream<R: Read, W: Write>(srv: &mut ServerState, r: R, mut w: W) -> io::Result<()> {
    let mut br = BufReader::new(r);
    while !cancel::is_cancelled() {
        match read_bounded_line(&mut br, srv.max_request_bytes, true) {
            Ok(ReadLineOutcome::Eof) => break,
            Ok(ReadLineOutcome::TooLarge) => {
                writeln!(
                    w,
                    "{}",
                    serve_err(
                        None,
                        "REQUEST_TOO_LARGE",
                        format!(
                            "request exceeds --max-request-bytes ({})",
                            srv.max_request_bytes
                        )
                    )
                )?;
                w.flush()?;
            }
            Ok(ReadLineOutcome::Line(line)) => {
                if let Some(resp) = handle_serve_line(srv, &line) {
                    writeln!(w, "{resp}")?;
                    w.flush()?;
                }
            }
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::Interrupted
                        | io::ErrorKind::WouldBlock
                        | io::ErrorKind::TimedOut
                ) =>
            {
                break;
            }
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(unix)]
struct SocketCleanupGuard(PathBuf);
#[cfg(unix)]
impl Drop for SocketCleanupGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[cfg(unix)]
fn run_serve_unix_socket(o: &CliOptions, sock_path: &str) -> Res {
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::{FileTypeExt, PermissionsExt};
    use std::os::unix::net::{UnixListener, UnixStream};

    #[cfg(target_os = "linux")]
    const MAX_SUN_PATH: usize = 107;
    #[cfg(not(target_os = "linux"))]
    const MAX_SUN_PATH: usize = 103;

    if sock_path.len() > MAX_SUN_PATH {
        return Err(E::usage(format!(
            "stury: {sock_path}: Unix socket path exceeds platform sun_path limit ({MAX_SUN_PATH} bytes)"
        )));
    }
    let path = Path::new(sock_path);
    if let Ok(meta) = std::fs::symlink_metadata(path) {
        if !meta.file_type().is_socket() {
            return Err(E::usage(format!(
                "stury: {sock_path}: path already exists and is not a Unix socket"
            )));
        }
        if UnixStream::connect(path).is_ok() {
            return Err(E::usage(format!(
                "stury: {sock_path}: Unix socket is already in use by a live server"
            )));
        }
        std::fs::remove_file(path).map_err(|e| {
            E::usage(format!(
                "stury: {sock_path}: failed to remove stale Unix socket: {e}"
            ))
        })?;
    }

    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut bound = None;
    for attempt in 1u64..=8 {
        let t = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64);
        let mut z =
            t ^ (u64::from(std::process::id()) << 32) ^ attempt.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let n = z ^ (z >> 31);
        let mut tmp = parent.join(format!(".s{:08x}", n as u32));
        if tmp.as_os_str().as_bytes().len() > MAX_SUN_PATH {
            tmp = parent.join(format!(".{:04x}", n as u16));
        }
        if tmp.as_os_str().as_bytes().len() > MAX_SUN_PATH {
            return Err(E::usage(format!(
                "stury: {sock_path}: parent path too long for Unix socket temp bind (limit {MAX_SUN_PATH} bytes)"
            )));
        }
        match UnixListener::bind(&tmp) {
            Ok(l) => {
                bound = Some((l, tmp));
                break;
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(E::usage(format!(
                    "stury: failed to bind Unix socket '{sock_path}': {e}"
                )));
            }
        }
    }
    let (listener, tmp_path) = bound.ok_or_else(|| {
        E::usage(format!(
            "stury: failed to allocate temp socket for '{sock_path}'"
        ))
    })?;
    let mut cleanup = SocketCleanupGuard(tmp_path.clone());
    std::fs::set_permissions(&tmp_path, std::fs::Permissions::from_mode(0o600))
        .map_err(|e| E::rt_at(sock_path, e))?;
    std::fs::rename(&tmp_path, path).map_err(|e| {
        E::usage(format!(
            "stury: failed to publish Unix socket '{sock_path}': {e}"
        ))
    })?;
    cleanup.0 = path.to_path_buf();
    listener
        .set_nonblocking(true)
        .map_err(|e| E::rt_at(sock_path, e))?;

    let mut srv = ServerState::new(o);
    while !cancel::is_cancelled() {
        match listener.accept() {
            Ok((stream, _)) => {
                let _ = stream.set_nonblocking(false);
                let _ = stream.set_read_timeout(Some(DEFAULT_SOCKET_TIMEOUT));
                let _ = stream.set_write_timeout(Some(DEFAULT_SOCKET_TIMEOUT));
                if let Ok(writer) = stream.try_clone() {
                    let _ = serve_stream(&mut srv, stream, writer);
                }
            }
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(15))
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => break,
            Err(e) => return Err(E::rt_at(sock_path, e)),
        }
    }
    Ok(RunExit::Code(EXIT_OK))
}

#[cfg(not(unix))]
fn run_serve_unix_socket(_o: &CliOptions, _sock_path: &str) -> Res {
    Err(E::usage(
        "stury: --socket is only supported on Unix (use --stdio on this platform)",
    ))
}

pub(crate) fn run_serve(o: &CliOptions) -> Res {
    if let Some(ref sock) = o.serve_socket {
        return run_serve_unix_socket(o, sock);
    }
    let mut srv = ServerState::new(o);
    let (stdin, stdout) = (io::stdin(), io::stdout());
    match serve_stream(&mut srv, stdin.lock(), stdout.lock()) {
        Ok(()) => Ok(RunExit::Code(EXIT_OK)),
        Err(e) if e.kind() == io::ErrorKind::BrokenPipe => Ok(RunExit::BrokenPipe),
        Err(e) => Err(E::rt_at("serve", e)),
    }
}

// ============================================================================
// Model Context Protocol (MCP) JSON-RPC 2.0 Server (`stury mcp` / `--mcp`)
// ============================================================================

fn rpc_ok(id: ScalarValue, result: ScalarValue) -> String {
    compact_json_scalar(&s_obj(vec![
        ss("jsonrpc", "2.0"),
        sf("id", id),
        sf("result", result),
    ]))
}
fn rpc_error(id: ScalarValue, code: i64, message: &str) -> String {
    compact_json_scalar(&s_obj(vec![
        ss("jsonrpc", "2.0"),
        sf("id", id),
        sf(
            "error",
            s_obj(vec![
                sf("code", ScalarValue::Int64(code)),
                ss("message", message),
            ]),
        ),
    ]))
}
fn mcp_text_result(id: ScalarValue, text: String, is_err: bool) -> String {
    rpc_ok(
        id,
        s_obj(vec![
            sf(
                "content",
                ScalarValue::List(vec![s_obj(vec![ss("type", "text"), ss("text", text)])]),
            ),
            sb("isError", is_err),
        ]),
    )
}

const MCP_TOOLS_JSON: &str = r#"{"tools":[
{"name":"stury_query","description":"Query structured data using sq, jq, sql, jsonpath, xpath, or css.","inputSchema":{"type":"object","properties":{"filter":{"type":"string","description":"Query expression to evaluate"},"lang":{"type":"string","enum":["sq","jq","sql","jsonpath","xpath","css"],"description":"Query language (default: sq)"},"data":{"description":"Input document (JSON value or raw formatted text)"},"raw":{"type":"string","description":"Optional raw formatted document text"},"format":{"type":"string","description":"Input format name (default: json)"},"to":{"type":"string","description":"Optional output format name"}},"required":["filter","data"]}},
{"name":"stury_validate","description":"Validate structured data syntax (JSON, YAML, TOML, XML, CSV, etc.).","inputSchema":{"type":"object","properties":{"data":{"description":"Input document text or JSON value"},"format":{"type":"string","description":"Format name (default: json)"}},"required":["data"]}},
{"name":"stury_convert","description":"Convert structured data between formats (JSON, YAML, TOML, XML, CSV, etc.).","inputSchema":{"type":"object","properties":{"data":{"description":"Input document text or JSON value"},"from":{"type":"string","description":"Source format name (default: json)"},"to":{"type":"string","description":"Target format name (default: json)"},"compact":{"type":"boolean","description":"Compact single-line output"},"sort_keys":{"type":"boolean","description":"Sort object keys alphabetically"}},"required":["data","from","to"]}},
{"name":"stury_diff","description":"Compute semantic structural diff or RFC 6902 JSON Patch between two documents.","inputSchema":{"type":"object","properties":{"old":{"description":"Original document"},"new":{"description":"Updated document"},"format":{"type":"string","description":"Document format (default: json)"},"emit_patch":{"type":"boolean","description":"Include RFC 6902 JSON Patch string"}},"required":["old","new"]}},
{"name":"stury_inspect","description":"Inspect format, byte size, root structure, and keys of a document.","inputSchema":{"type":"object","properties":{"data":{"description":"Input document text or JSON value"},"format":{"type":"string","description":"Optional explicit format name"}},"required":["data"]}},
{"name":"stury_schema_check","description":"Validate a document against a JSON Schema, SQL DDL, or XSD schema.","inputSchema":{"type":"object","properties":{"schema":{"description":"Schema document (JSON Schema object/string, DDL, or XSD)"},"data":{"description":"Instance document to validate"},"format":{"type":"string","description":"Instance format (default: json)"},"dialect":{"type":"string","enum":["json-schema","sql-ddl","xsd"],"description":"Schema dialect (default: json-schema)"}},"required":["schema","data"]}},
{"name":"stury_schema_infer","description":"Infer a JSON Schema or SQL DDL from sample structured data.","inputSchema":{"type":"object","properties":{"data":{"description":"Sample document or NDJSON stream"},"format":{"type":"string","description":"Input format (default: json)"},"dialect":{"type":"string","enum":["json-schema","sql-ddl"],"description":"Output schema dialect (default: json-schema)"}},"required":["data"]}}
]}"#;

fn mcp_tools_list() -> ScalarValue {
    fjson::build_with_options(MCP_TOOLS_JSON.as_bytes(), fjson::ParseOptions::default())
        .map_or_else(
            |_| s_obj(vec![sf("tools", ScalarValue::List(Vec::new()))]),
            |t| t.to_scalar(0),
        )
}

fn handle_mcp_tool_call(srv: &mut ServerState, id: ScalarValue, params: &ScalarValue) -> String {
    let Some(name) = s_str(params, "name") else {
        return rpc_error(id, RPC_INVALID_PARAMS, "tools/call requires string 'name'");
    };
    let empty = s_obj(Vec::new());
    let args = match s_get(params, "arguments") {
        None | Some(ScalarValue::Null) => &empty,
        Some(obj @ ScalarValue::Struct(_)) => obj,
        Some(_) => {
            return rpc_error(
                id,
                RPC_INVALID_PARAMS,
                "tools/call 'arguments' must be an object",
            );
        }
    };
    let op = match name {
        "stury_query" => "query",
        "stury_validate" => "validate",
        "stury_convert" => "convert",
        "stury_diff" => "diff",
        "stury_inspect" => "inspect",
        "stury_schema_check" => "schema.check",
        "stury_schema_infer" => "schema.infer",
        u => return rpc_error(id, RPC_INVALID_PARAMS, &format!("unknown tool '{u}'")),
    };
    match srv.dispatch_op(op, args) {
        Ok(res) => mcp_text_result(id, compact_json_scalar(&res), false),
        Err(e) if e.rpc_code == RPC_INVALID_PARAMS && e.code == "INVALID_REQUEST" => {
            rpc_error(id, RPC_INVALID_PARAMS, &e.message)
        }
        Err(e) => mcp_text_result(id, e.message, true),
    }
}

fn handle_mcp_message(srv: &mut ServerState, payload: &[u8]) -> Option<String> {
    let trimmed = payload.trim_ascii();
    if trimmed.is_empty() {
        return None;
    }
    let tape = match parse_json_tape(trimmed, &srv.opts) {
        Ok(t) => t,
        Err(e) => {
            return Some(rpc_error(
                ScalarValue::Null,
                RPC_PARSE_ERROR,
                &format!("Parse error: {e}"),
            ));
        }
    };
    let req = tape.to_scalar(0);
    if !matches!(req, ScalarValue::Struct(_)) {
        return Some(rpc_error(
            ScalarValue::Null,
            RPC_INVALID_REQUEST,
            "Invalid Request: expected JSON object",
        ));
    }
    let empty = s_obj(Vec::new());
    let (id, method, params) = match parse_rpc_envelope(&req, &empty) {
        Ok(v) => v,
        Err(e) => return Some(e),
    };
    if method.starts_with("notifications/") || id.is_none() {
        return None;
    }
    let id = id.unwrap();
    match method {
        "initialize" => {
            let rv = s_str(params, "protocolVersion").unwrap_or(DEFAULT_MCP_VERSION);
            let proto = SUPPORTED_MCP_VERSIONS
                .iter()
                .copied()
                .find(|&v| v == rv)
                .unwrap_or(DEFAULT_MCP_VERSION);
            Some(rpc_ok(
                id,
                s_obj(vec![
                    ss("protocolVersion", proto),
                    sf("capabilities", s_obj(vec![sf("tools", s_obj(Vec::new()))])),
                    sf(
                        "serverInfo",
                        s_obj(vec![ss("name", "stury"), ss("version", VERSION)]),
                    ),
                ]),
            ))
        }
        "ping" => Some(rpc_ok(id, s_obj(Vec::new()))),
        "tools/list" => Some(rpc_ok(id, mcp_tools_list())),
        "tools/call" => Some(handle_mcp_tool_call(srv, id, params)),
        other => Some(rpc_error(
            id,
            RPC_METHOD_NOT_FOUND,
            &format!("Method not found: '{other}'"),
        )),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum McpFraming {
    Newline,
    ContentLength,
}
enum McpReadOutcome {
    Eof,
    Message(Vec<u8>, McpFraming),
    TooLarge(McpFraming),
    BadHeader(McpFraming),
}

fn parse_cl_header(line: &[u8]) -> Option<Result<usize, ()>> {
    let colon = memchr::memchr(b':', line)?;
    line[..colon]
        .eq_ignore_ascii_case(b"content-length")
        .then(|| {
            std::str::from_utf8(&line[colon + 1..])
                .map_or(Err(()), |s| s.trim().parse().map_err(|_| ()))
        })
}

fn read_mcp_message<R: BufRead>(r: &mut R, max_bytes: usize) -> io::Result<McpReadOutcome> {
    loop {
        let line = match read_bounded_line(r, max_bytes, true)? {
            ReadLineOutcome::Eof => return Ok(McpReadOutcome::Eof),
            ReadLineOutcome::TooLarge => return Ok(McpReadOutcome::TooLarge(McpFraming::Newline)),
            ReadLineOutcome::Line(l) => l,
        };
        let t = line.trim_ascii();
        if t.is_empty() {
            continue;
        }
        let is_hdr = memchr::memchr(b':', t).is_some_and(|c| {
            c > 0
                && t[..c]
                    .iter()
                    .all(|&b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        });
        if !is_hdr {
            return Ok(McpReadOutcome::Message(line, McpFraming::Newline));
        }
        let (mut cl, mut bad, mut hdrs) = (None, false, 1usize);
        if let Some(res) = parse_cl_header(t) {
            match res {
                Ok(n) => cl = Some(n),
                Err(()) => bad = true,
            }
        }
        loop {
            match read_bounded_line(r, 8192, true)? {
                ReadLineOutcome::Eof => return Ok(McpReadOutcome::Eof),
                ReadLineOutcome::TooLarge => bad = true,
                ReadLineOutcome::Line(h) if h.trim_ascii().is_empty() => break,
                ReadLineOutcome::Line(h) => {
                    hdrs += 1;
                    if hdrs > MAX_MCP_HEADERS {
                        return Ok(McpReadOutcome::BadHeader(McpFraming::ContentLength));
                    }
                    if let Some(res) = parse_cl_header(h.trim_ascii()) {
                        match res {
                            Ok(n) if cl.is_none() || cl == Some(n) => cl = Some(n),
                            _ => bad = true,
                        }
                    }
                }
            }
        }
        let Some(content_len) = cl.filter(|_| !bad) else {
            return Ok(McpReadOutcome::BadHeader(McpFraming::ContentLength));
        };
        if content_len > max_bytes {
            let (mut rem, mut sink) = (content_len, [0u8; 4096]);
            while rem > 0 {
                let n = r.read(&mut sink[..rem.min(4096)])?;
                if n == 0 {
                    return Ok(McpReadOutcome::Eof);
                }
                rem -= n;
            }
            return Ok(McpReadOutcome::TooLarge(McpFraming::ContentLength));
        }
        let mut body = Vec::with_capacity(content_len.min(4096));
        r.take(content_len as u64).read_to_end(&mut body)?;
        if body.len() < content_len {
            return Ok(McpReadOutcome::Eof);
        }
        return Ok(McpReadOutcome::Message(body, McpFraming::ContentLength));
    }
}

pub(crate) fn run_mcp(o: &CliOptions) -> Res {
    let mut srv = ServerState::new(o);
    let (stdin, stdout) = (io::stdin(), io::stdout());
    let (mut br, mut bw) = (BufReader::new(stdin.lock()), stdout.lock());
    while !cancel::is_cancelled() {
        let out = match read_mcp_message(&mut br, srv.max_request_bytes) {
            Ok(McpReadOutcome::Eof) => break,
            Ok(McpReadOutcome::BadHeader(fr)) => Some((
                rpc_error(
                    ScalarValue::Null,
                    RPC_INVALID_REQUEST,
                    "Invalid Content-Length header",
                ),
                fr,
            )),
            Ok(McpReadOutcome::TooLarge(fr)) => Some((
                rpc_error(
                    ScalarValue::Null,
                    RPC_INVALID_REQUEST,
                    &format!(
                        "Request exceeds --max-request-bytes ({})",
                        srv.max_request_bytes
                    ),
                ),
                fr,
            )),
            Ok(McpReadOutcome::Message(body, fr)) => {
                handle_mcp_message(&mut srv, &body).map(|r| (r, fr))
            }
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::Interrupted | io::ErrorKind::UnexpectedEof
                ) =>
            {
                break;
            }
            Err(e) => return Err(E::rt_at("mcp", e)),
        };
        if let Some((resp, fr)) = out {
            let wres = match fr {
                McpFraming::Newline => writeln!(bw, "{resp}"),
                McpFraming::ContentLength => {
                    write!(bw, "Content-Length: {}\r\n\r\n{resp}", resp.len())
                }
            }
            .and_then(|()| bw.flush());
            if let Err(e) = wres {
                return if e.kind() == io::ErrorKind::BrokenPipe {
                    Ok(RunExit::BrokenPipe)
                } else {
                    Err(E::rt_at("mcp", e))
                };
            }
        }
    }
    Ok(RunExit::Code(EXIT_OK))
}
