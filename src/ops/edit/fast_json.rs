//! Zero-CST surgical byte-span patcher for strict RFC 8259 JSON shared by `EditSession`
//! (`stury edit`) and `sq update`.

use alloc::borrow::Cow;
use alloc::string::ToString;
use alloc::{vec, vec::Vec};

#[cfg(feature = "query-core")]
use crate::model::columnar::ScalarValue;
use crate::model::cst::FormatId;
use crate::model::cst::driver::ValueSpec;
use crate::model::cst::editor::TextEdit;
use crate::model::cst::helpers::format_quoted_string;
use crate::model::cst::layout::{EditError, QuoteStyle};
use crate::model::cst::source::{SourceBuf, SourceEncoding};
use crate::model::facts::FactMask;
use crate::model::{
    DemandSink, NodeKind, NodeRole, SPAN_OFFSET_MASK, SinkAction, TreeTape, node_flags,
};

use super::{BatchEditOp, CommitResult, EditOptions, EditStep, resolve_tape_path};

pub(crate) enum SurgicalJsonTapeEdit<'a> {
    SetScalar { node_idx: u32, raw_json: Vec<u8> },
    RenameKey { node_idx: u32, new_key: &'a str },
}

pub(crate) fn decode_json_utf8<'a>(
    raw: &'a [u8],
) -> Result<(Cow<'a, [u8]>, SourceEncoding), EditError> {
    let enc = SourceBuf::detect_encoding(raw);
    if matches!(enc, SourceEncoding::Utf8 { has_bom: false }) {
        return Ok((Cow::Borrowed(raw), enc));
    }
    let sbuf = SourceBuf::from_encoded(raw, enc)?;
    Ok((Cow::Owned(sbuf.as_bytes().to_vec()), sbuf.encoding()))
}

#[inline]
fn can_surgical_json(opts: EditOptions) -> bool {
    !(opts.reflow && (opts.indent.is_some() || opts.tab))
        && opts.target_format.is_none_or(|tf| tf == FormatId::Json)
}

#[inline]
fn json_scalar_span(
    src: &[u8],
    s: usize,
    len: usize,
    kind: NodeKind,
    flags: u16,
) -> Option<(usize, usize)> {
    let e = ((flags & node_flags::IN_ARENA) == 0).then(|| s.checked_add(len))??;
    match kind {
        NodeKind::Null | NodeKind::False | NodeKind::True | NodeKind::Number => {
            (e <= src.len()).then_some((s, e))
        }
        NodeKind::String => (s > 0 && e < src.len() && src[s - 1] == b'"' && src[e] == b'"')
            .then_some((s - 1, e + 1)),
        _ => None,
    }
}

fn quote_verified_json(s: &str, verify: bool) -> Option<Vec<u8>> {
    let mut buf = Vec::with_capacity(s.len() + 2);
    format_quoted_string(s, QuoteStyle::Double, &mut buf);
    (!verify
        || (buf.first() == Some(&b'"')
            && buf.last() == Some(&b'"')
            && crate::formats::json::validate(&buf).is_ok()))
    .then_some(buf)
}

#[cfg(feature = "query-core")]
pub(crate) fn format_verified_json_scalar(value: &ScalarValue, verify: bool) -> Option<Vec<u8>> {
    let out = match value {
        ScalarValue::Null | ScalarValue::Absent => b"null".to_vec(),
        ScalarValue::Bool(b) => (if *b { &b"true"[..] } else { &b"false"[..] }).to_vec(),
        ScalarValue::Int32(i) => i.to_string().into_bytes(),
        ScalarValue::Int64(i) => i.to_string().into_bytes(),
        ScalarValue::UInt64(u) => u.to_string().into_bytes(),
        ScalarValue::Float64(f) if f.is_finite() => alloc::format!("{f}").into_bytes(),
        ScalarValue::Utf8(s) => return quote_verified_json(s, verify),
        _ => return None,
    };
    (!verify || crate::formats::json::validate(&out).is_ok()).then_some(out)
}

fn format_verified_json_value(value: &ValueSpec, verify: bool) -> Option<Vec<u8>> {
    let out = match value {
        ValueSpec::Null => b"null".to_vec(),
        ValueSpec::Bool(b) => (if *b { &b"true"[..] } else { &b"false"[..] }).to_vec(),
        ValueSpec::Int(i) => i.to_string().into_bytes(),
        ValueSpec::Float(f) if f.is_finite() => alloc::format!("{f}").into_bytes(),
        ValueSpec::String(s) => return quote_verified_json(s, verify),
        _ => return None,
    };
    (!verify || crate::formats::json::validate(&out).is_ok()).then_some(out)
}

fn finalize_surgical_json_edits(
    src_utf8: &[u8],
    mut raw_edits: Vec<(usize, usize, Vec<u8>)>,
    encoding: SourceEncoding,
) -> Option<CommitResult> {
    raw_edits.sort_by_key(|&(start, _, _)| start);
    if raw_edits.windows(2).any(|w| w[0].1 >= w[1].0) {
        return None;
    }
    let cont = |b: Option<&u8>| b.is_some_and(|&x| (x & 0xC0) == 0x80);
    let (mut edits, mut final_len) = (Vec::with_capacity(raw_edits.len()), src_utf8.len());
    for (mut start, mut end, mut repl) in raw_edits {
        if let Some(orig) = src_utf8.get(start..end) {
            let mut pfx = orig.iter().zip(&repl).take_while(|(a, b)| a == b).count();
            while pfx > 0 && (cont(orig.get(pfx)) || cont(repl.get(pfx))) {
                pfx -= 1;
            }
            start += pfx;
            repl.drain(..pfx);
            let orig = &src_utf8[start..end];
            let mut sfx = orig
                .iter()
                .rev()
                .zip(repl.iter().rev())
                .take_while(|(a, b)| a == b)
                .count();
            while sfx > 0 && (cont(orig.get(orig.len() - sfx)) || cont(repl.get(repl.len() - sfx)))
            {
                sfx -= 1;
            }
            end -= sfx;
            repl.truncate(repl.len() - sfx);
        }
        if start != end || !repl.is_empty() {
            final_len = final_len - (end - start) + repl.len();
            edits.push(TextEdit {
                start,
                end,
                replacement: repl,
            });
        }
    }
    let (mut bytes, mut cursor) = (Vec::with_capacity(final_len), 0usize);
    for e in &edits {
        bytes.extend_from_slice(&src_utf8[cursor..e.start]);
        bytes.extend_from_slice(&e.replacement);
        cursor = e.end;
    }
    bytes.extend_from_slice(&src_utf8[cursor..]);
    Some(CommitResult {
        bytes,
        edits,
        dropped: FactMask::NONE,
        unshared: Vec::new(),
        encoding,
    })
}

fn try_apply_static_root_json_sets(
    src_utf8: &[u8],
    sets: &[(&str, &ValueSpec)],
    encoding: SourceEncoding,
    edit_opts: EditOptions,
) -> Result<Option<CommitResult>, EditError> {
    if !can_surgical_json(edit_opts)
        || sets.is_empty()
        || !sets.iter().all(|(k, _)| {
            k.bytes()
                .all(|b| b >= 0x20 && !matches!(b, b'"' | b'\\' | b'/'))
        })
        || (0..sets.len()).any(|i| sets[i + 1..].iter().any(|(k, _)| *k == sets[i].0))
    {
        return Ok(None);
    }
    let Some(repls) = sets
        .iter()
        .map(|(_, v)| format_verified_json_value(v, edit_opts.verify))
        .collect::<Option<Vec<_>>>()
    else {
        return Ok(None);
    };
    crate::formats::json::validate(src_utf8).map_err(|_| EditError::SyntaxError)?;

    struct RootKeySink<'a> {
        src: &'a [u8],
        sets: &'a [(&'a str, &'a ValueSpec)],
        spans: Vec<Option<(usize, usize)>>,
        found: usize,
        fallback: bool,
    }
    impl DemandSink for RootKeySink<'_> {
        type Regs = (u32, u32);
        #[inline]
        fn init_regs(&mut self) -> Self::Regs {
            (0, u32::MAX)
        }
        #[inline]
        fn finish_regs(&mut self, _: Self::Regs) {}
        #[inline]
        fn on_open(
            &mut self,
            (d, act): Self::Regs,
            _: u64,
            k: NodeKind,
            _: NodeRole,
        ) -> (Self::Regs, SinkAction) {
            if (d == 0 && k != NodeKind::Object) || (d == 1 && act != u32::MAX) {
                self.fallback = true;
                return ((d, u32::MAX), SinkAction::Stop);
            }
            ((d + 1, u32::MAX), SinkAction::Continue)
        }
        #[inline]
        fn on_close(
            &mut self,
            (d, _): Self::Regs,
            _: u64,
            _: NodeKind,
        ) -> (Self::Regs, SinkAction) {
            ((d.saturating_sub(1), u32::MAX), SinkAction::Continue)
        }
        #[inline]
        fn on_scalar(
            &mut self,
            (d, act): Self::Regs,
            lo: u64,
            len: u32,
            kind: NodeKind,
            role: NodeRole,
            flags: u16,
        ) -> (Self::Regs, SinkAction) {
            if d == 1 && role == NodeRole::Key {
                if (flags & (node_flags::NEEDS_DECODE | node_flags::IN_ARENA)) != 0 {
                    self.fallback = true;
                    return ((1, u32::MAX), SinkAction::Stop);
                }
                let kb = self.src.get(lo as usize..lo as usize + len as usize);
                return match kb.and_then(|k| self.sets.iter().position(|(s, _)| s.as_bytes() == k))
                {
                    Some(pos) => ((1, pos as u32), SinkAction::Continue),
                    None => ((1, u32::MAX), SinkAction::SkipSubtree),
                };
            }
            if d == 1 && act != u32::MAX {
                let Some(sp) = json_scalar_span(self.src, lo as usize, len as usize, kind, flags)
                else {
                    self.fallback = true;
                    return ((1, u32::MAX), SinkAction::Stop);
                };
                if self.spans[act as usize].replace(sp).is_some() {
                    self.fallback = true;
                    return ((1, u32::MAX), SinkAction::Stop);
                }
                self.found += 1;
                if self.found == self.sets.len() {
                    return ((1, u32::MAX), SinkAction::Stop);
                }
            }
            ((d, u32::MAX), SinkAction::Continue)
        }
    }

    let mut sink = RootKeySink {
        src: src_utf8,
        sets,
        spans: vec![None; sets.len()],
        found: 0,
        fallback: false,
    };
    let _ = crate::formats::json::parse(src_utf8, &mut sink).map_err(|_| EditError::SyntaxError)?;
    if sink.fallback || sink.found != sets.len() {
        return Ok(None);
    }
    let tail = &src_utf8[sink
        .spans
        .iter()
        .flatten()
        .map(|&(_, e)| e)
        .max()
        .unwrap_or(0)..];
    if memchr::memchr(b'\\', tail)
        .is_some_and(|p| memchr::memmem::find(&tail[p..], b"\\u").is_some())
        || sets.iter().any(|(k, _)| {
            memchr::memmem::find(tail, alloc::format!("\"{k}\"").as_bytes()).is_some()
        })
    {
        return Ok(None);
    }
    let raw_edits = sink
        .spans
        .into_iter()
        .zip(repls)
        .map(|(sp, r)| (sp.unwrap().0, sp.unwrap().1, r))
        .collect();
    Ok(finalize_surgical_json_edits(src_utf8, raw_edits, encoding))
}

pub(crate) fn try_apply_surgical_json_tape_edits(
    src_utf8: &[u8],
    tape: &TreeTape<'_>,
    edits: &[SurgicalJsonTapeEdit<'_>],
    encoding: SourceEncoding,
    edit_opts: EditOptions,
) -> Option<CommitResult> {
    if !can_surgical_json(edit_opts) {
        return None;
    }
    let nodes = tape.nodes();
    let raw_edits = edits
        .iter()
        .map(|edit| {
            let (node, repl) = match edit {
                SurgicalJsonTapeEdit::SetScalar { node_idx, raw_json } => {
                    let n = *nodes.get(*node_idx as usize)?;
                    if *node_idx == 0 || n.role() == Some(NodeRole::Key) {
                        return None;
                    }
                    (n, raw_json.clone())
                }
                SurgicalJsonTapeEdit::RenameKey { node_idx, new_key } => {
                    let kn = *nodes.get((*node_idx as usize).checked_sub(1)?)?;
                    if kn.kind() != Some(NodeKind::String) || kn.role() != Some(NodeRole::Key) {
                        return None;
                    }
                    (kn, quote_verified_json(new_key, edit_opts.verify)?)
                }
            };
            let (s, e) = json_scalar_span(
                src_utf8,
                (node.lo() & SPAN_OFFSET_MASK) as usize,
                node.n() as usize,
                node.kind()?,
                node.flags(),
            )?;
            Some((s, e, repl))
        })
        .collect::<Option<Vec<_>>>()?;
    finalize_surgical_json_edits(src_utf8, raw_edits, encoding)
}

pub(crate) fn try_fast_json_commit(
    raw: &[u8],
    ops: &[BatchEditOp<'_>],
    edit_opts: EditOptions,
) -> Result<Option<CommitResult>, EditError> {
    if !can_surgical_json(edit_opts) || ops.is_empty() {
        return Ok(None);
    }
    let (src_utf8, encoding) = decode_json_utf8(raw)?;
    let src = src_utf8.as_ref();
    if let Some(root_sets) = ops
        .iter()
        .map(|op| match op {
            BatchEditOp::Set {
                path: [EditStep::Key(k)],
                value,
            } => Some((*k, value)),
            _ => None,
        })
        .collect::<Option<Vec<_>>>()
        && let Some(c) = try_apply_static_root_json_sets(src, &root_sets, encoding, edit_opts)?
    {
        return Ok(Some(c));
    }
    if !ops
        .iter()
        .all(|op| matches!(op, BatchEditOp::Set { .. } | BatchEditOp::Rename { .. }))
        || (ops.len() > 1
            && ops
                .iter()
                .any(|op| matches!(op, BatchEditOp::Rename { .. })))
    {
        return Ok(None);
    }
    let tape = crate::formats::json::build(src).map_err(|_| EditError::SyntaxError)?;
    let resolve =
        |p: &[EditStep<'_>]| resolve_tape_path(&tape, p, true).and_then(|i| u32::try_from(i).ok());
    let Some(tape_edits) = ops
        .iter()
        .map(|op| match op {
            BatchEditOp::Set { path, value } => Some(SurgicalJsonTapeEdit::SetScalar {
                node_idx: resolve(path)?,
                raw_json: format_verified_json_value(value, edit_opts.verify)?,
            }),
            BatchEditOp::Rename { path, new_key } => {
                let (EditStep::Key(_), parent) = path.split_last()? else {
                    return None;
                };
                if resolve(parent).is_none()
                    || resolve_tape_path(
                        &tape,
                        &[parent, &[EditStep::Key(new_key)]].concat(),
                        false,
                    )
                    .is_some()
                {
                    return None;
                }
                Some(SurgicalJsonTapeEdit::RenameKey {
                    node_idx: resolve(path)?,
                    new_key,
                })
            }
            _ => None,
        })
        .collect::<Option<Vec<_>>>()
    else {
        return Ok(None);
    };
    Ok(try_apply_surgical_json_tape_edits(
        src,
        &tape,
        &tape_edits,
        encoding,
        edit_opts,
    ))
}
