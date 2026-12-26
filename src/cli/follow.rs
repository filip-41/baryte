//! Budget-bound incremental file tailing (`-F` / `--follow`) across single or multiple
//! NDJSON, RFC 7464 JSON-seq, and raw-line files with truncation and Unix rotation detection.

#![forbid(unsafe_code)]

#[cfg(unix)]
use std::fs;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::time::Duration;

use stury::host::{ByteWrite, MonotonicClock};
use stury::model::columnar::ScalarValue;
use stury::model::format::FormatId as F;
use stury::model::write::WriteError;
use stury::ops::query::QueryEngine;

use super::RunExit;
use super::args::{CliOptions, OutputFormat};
use super::cancel;
use super::diag::{CliError as E, EXIT_OK};
use super::eval::{
    CompiledQuery, EvalError, QueryInput, compile_query, eval_compiled, write_scalars_to_format,
};
use super::input::{Res, map_write_err, resolve_filter};
use super::io::detect_format_from_path;
use super::out::{OutWriter, build_write_options, compact_json_scalar};

const DEFAULT_POLL_MS: u64 = 25;
const DEFAULT_MAX_CARRY_BYTES: usize = 64 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FollowMode {
    Ndjson,
    Rfc7464,
    RawLines,
}

#[cfg(unix)]
fn file_id_of(meta: &fs::Metadata) -> (u64, u64) {
    use std::os::unix::fs::MetadataExt;
    (meta.dev(), meta.ino())
}

struct TrackedFile {
    path: String,
    file: File,
    pos: u64,
    #[cfg(unix)]
    id: (u64, u64),
    mode: FollowMode,
    carry: Vec<u8>,
    carry_pos: usize,
}

impl TrackedFile {
    fn open(path: &str, o: &CliOptions) -> Result<Self, E> {
        let mut file = File::open(path).map_err(|e| E::usage(format!("stury: {path}: {e}")))?;
        let meta = file
            .metadata()
            .map_err(|e| E::usage(format!("stury: {path}: {e}")))?;
        if meta.is_dir() {
            return Err(E::usage(format!(
                "stury: {path}: cannot follow a directory"
            )));
        }
        let pos = if o.from_start {
            0
        } else {
            file.seek(SeekFrom::End(0))
                .map_err(|e| E::usage(format!("stury: {path}: {e}")))?
        };
        let mode = if o.raw_input {
            FollowMode::RawLines
        } else if o.seq
            || o.from == Some(F::Rfc7464)
            || (o.from.is_none() && detect_format_from_path(Some(path)) == Some(F::Rfc7464))
        {
            FollowMode::Rfc7464
        } else {
            FollowMode::Ndjson
        };
        Ok(Self {
            path: path.to_owned(),
            file,
            pos,
            #[cfg(unix)]
            id: file_id_of(&meta),
            mode,
            carry: Vec::new(),
            carry_pos: 0,
        })
    }

    fn find_delim(&self, slice: &[u8]) -> Option<usize> {
        if self.mode == FollowMode::Rfc7464 {
            match (memchr::memchr(b'\n', slice), memchr::memchr(0x1E, slice)) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            }
        } else {
            memchr::memchr(b'\n', slice)
        }
    }

    fn read_chunk(&mut self, tmp: &mut [u8], max_carry: usize) -> Result<usize, E> {
        loop {
            match self.file.read(tmp) {
                Ok(0) => return Ok(0),
                Ok(n) => {
                    self.pos = self.pos.saturating_add(n as u64);
                    let slice = &tmp[..n];
                    let (mut seg_start, mut carry_prefix) =
                        (0usize, self.carry.len().saturating_sub(self.carry_pos));
                    while seg_start < slice.len() {
                        let rem = &slice[seg_start..];
                        let d = self.find_delim(rem);
                        let rec_len = carry_prefix.saturating_add(d.unwrap_or(rem.len()));
                        if rec_len > max_carry {
                            return Err(E::runtime(format!(
                                "stury: {}: followed record exceeds --max-memory ({max_carry} bytes)",
                                self.path
                            )));
                        }
                        match d {
                            Some(pos) => {
                                seg_start += pos + 1;
                                carry_prefix = 0;
                            }
                            None => break,
                        }
                    }
                    self.carry.extend_from_slice(slice);
                    return Ok(n);
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted && !cancel::is_cancelled() => {}
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {
                    return Err(cancel::cancelled_error());
                }
                Err(e) => return Err(E::rt_at(&self.path, e)),
            }
        }
    }

    fn next_record_range(&mut self) -> Option<(usize, usize)> {
        if self.mode == FollowMode::Rfc7464 {
            while self.carry.get(self.carry_pos) == Some(&0x1E) {
                self.carry_pos += 1;
            }
        }
        let d = self.find_delim(&self.carry[self.carry_pos..])?;
        let start = self.carry_pos;
        let mut end = start + d;
        if self.mode != FollowMode::Rfc7464 && end > start && self.carry[end - 1] == b'\r' {
            end -= 1;
        }
        self.carry_pos = start + d + 1;
        Some((start, end))
    }

    fn compact_carry(&mut self) {
        if self.carry_pos == 0 {
            return;
        }
        let rem = self.carry.len().saturating_sub(self.carry_pos);
        if rem == 0 {
            self.carry.clear();
        } else {
            self.carry.copy_within(self.carry_pos.., 0);
            self.carry.truncate(rem);
        }
        self.carry_pos = 0;
    }

    fn reset_state(&mut self) {
        self.pos = 0;
        self.carry.clear();
        self.carry_pos = 0;
    }

    fn check_truncate(&mut self) -> bool {
        if let Ok(meta) = self.file.metadata()
            && meta.len() < self.pos
        {
            let _ = self.file.seek(SeekFrom::Start(0));
            self.reset_state();
            let _ = writeln!(io::stderr(), "stury: {}: file truncated", self.path);
            return true;
        }
        false
    }

    #[cfg(unix)]
    fn check_rotate(&mut self) -> bool {
        use std::os::unix::fs::MetadataExt;
        let unlinked = self.file.metadata().is_ok_and(|m| m.nlink() == 0);
        let Ok(path_meta) = fs::metadata(&self.path) else {
            return false;
        };
        let new_id = file_id_of(&path_meta);
        if new_id == self.id && !unlinked {
            return false;
        }
        let Ok(new_file) = File::open(&self.path) else {
            return false;
        };
        self.id = new_file
            .metadata()
            .map(|m| file_id_of(&m))
            .unwrap_or(new_id);
        self.file = new_file;
        self.reset_state();
        let _ = writeln!(io::stderr(), "stury: {}: file replaced", self.path);
        true
    }

    #[cfg(not(unix))]
    fn check_rotate(&mut self) -> bool {
        false
    }
}

fn emit_follow_value(
    v: &ScalarValue,
    o: &CliOptions,
    out_fmt: F,
    wo: &stury::model::write::WriteOptions,
    out: &mut OutWriter,
) -> Result<Option<RunExit>, E> {
    if o.raw_output || matches!(o.to, Some(OutputFormat::Raw)) {
        let w1 = match v {
            ScalarValue::Utf8(s) => out.write_all(s.as_bytes()),
            other => out.write_all(compact_json_scalar(other).as_bytes()),
        };
        let w2 = if o.raw_output0 {
            out.write_all(&[0])
        } else if o.join_output {
            Ok(())
        } else {
            out.write_all(b"\n")
        };
        return match w1.and(w2).and_then(|()| out.flush()) {
            Ok(()) => Ok(None),
            Err(e) => map_write_err(WriteError::Io(e)).map(Some),
        };
    }
    let mut buf = match write_scalars_to_format(std::slice::from_ref(v), out_fmt, wo.clone()) {
        Ok(b) => b,
        Err(e) => return map_write_err(e).map(Some),
    };
    if !buf.is_empty() && !buf.ends_with(b"\n") {
        buf.push(b'\n');
    }
    match out.write_all(&buf).and_then(|()| out.flush()) {
        Ok(()) => Ok(None),
        Err(e) => map_write_err(WriteError::Io(e)).map(Some),
    }
}

pub(crate) fn run_follow(o: &CliOptions) -> Res {
    let (flt, _) = resolve_filter(o)?;
    let filter: CompiledQuery = compile_query(o.lang, &flt, o).map_err(|e| match e {
        EvalError::Compile(m, off) => E::compile(
            format!("stury: {} error: {m}", o.lang.name()),
            Some(&flt),
            off,
        ),
        EvalError::Runtime(m) => E::runtime(format!("stury: {m}")),
        EvalError::Cancelled => cancel::cancelled_error(),
    })?;
    let mut tracked: Vec<TrackedFile> = o
        .files
        .iter()
        .map(|p| TrackedFile::open(p, o))
        .collect::<Result<_, _>>()?;
    let poll_ms = o.follow_poll_ms.unwrap_or(DEFAULT_POLL_MS);
    let max_carry = o.max_memory.unwrap_or(DEFAULT_MAX_CARRY_BYTES);
    let mut tmp = vec![0u8; max_carry.clamp(1, 65_536)];

    let (out_fmt, mut wo) = build_write_options(o);
    if matches!(out_fmt, F::Json) && o.explicit_indent.is_none() && !o.tab {
        wo.compact = true;
    }
    let (mut out, eng, clock, mut events_emitted) = (
        OutWriter::for_options(o)?,
        QueryEngine::new(),
        MonotonicClock::new(),
        0u64,
    );

    loop {
        cancel::check_cancelled()?;
        let mut any_activity = false;
        for tf in &mut tracked {
            cancel::check_cancelled()?;
            let n = tf.read_chunk(&mut tmp, max_carry)?;
            if n > 0 {
                any_activity = true;
            }
            while let Some((start, end)) = tf.next_record_range() {
                cancel::check_cancelled()?;
                let raw_rec = if tf.mode == FollowMode::Rfc7464 {
                    tf.carry[start..end].trim_ascii()
                } else {
                    &tf.carry[start..end]
                };
                if tf.mode != FollowMode::RawLines && raw_rec.iter().all(u8::is_ascii_whitespace) {
                    continue;
                }
                let vals = match eval_compiled(
                    &filter,
                    QueryInput::raw(raw_rec, F::Json, tf.mode == FollowMode::RawLines),
                    o,
                    &eng,
                    &clock,
                ) {
                    Ok(v) => v,
                    Err(EvalError::Cancelled) => return Err(cancel::cancelled_error()),
                    Err(EvalError::Compile(m, _) | EvalError::Runtime(m)) if o.skip_bad => {
                        let _ = writeln!(io::stderr(), "stury: {m}");
                        continue;
                    }
                    Err(EvalError::Compile(m, _) | EvalError::Runtime(m)) => {
                        return Err(E::runtime(format!("stury: {m}")));
                    }
                };
                for v in &vals {
                    if let Some(exit) = emit_follow_value(v, o, out_fmt, &wo, &mut out)? {
                        return Ok(exit);
                    }
                    events_emitted += 1;
                    if o.follow_max_events
                        .is_some_and(|limit| events_emitted >= limit)
                    {
                        let _ = out.flush_final();
                        return Ok(RunExit::Code(EXIT_OK));
                    }
                }
            }
            tf.compact_carry();
            if n == 0 && (tf.check_truncate() || tf.check_rotate()) {
                any_activity = true;
            }
        }
        if !any_activity {
            cancel::check_cancelled()?;
            std::thread::sleep(Duration::from_millis(poll_ms));
        }
    }
}
