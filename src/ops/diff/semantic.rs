//! Sub-quadratic semantic & cross-format diff engine with Myers / Patience-Histogram LCS,
//! `O(N)` primary-key object-array matching, content-hash move detection, and RFC 6902 JSON Patch
//! serialization (`no_std + alloc`, `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::model::TreeTape;
use crate::model::columnar::hash::mix64;
use crate::ops::diff::{
    DiffError, DiffOp, DiffOptions, DiffValue, IndexTable, KeyedIndex, PatchError, decode_pointer,
    encode_pointer, from_tape_depth, parse_json_value, parse_rfc6901_index, write_diff_value_fmt,
    write_json_str,
};

const SMALL_ARRAY_CUTOFF: usize = 64;
const MAX_MYERS_WORK: usize = 1 << 22;
const MAX_PATIENCE_SPLITS: usize = 32;
const MAX_HIST_SPLITS: usize = 16;
const HIST_BUCKET_CAP: usize = 64;
const DEFAULT_SEED: u64 = 0x9e37_79b9_7f4a_7c15;

/// Computes a sequential structural diff transforming `a` into `b` across any two [`TreeTape`]s.
pub fn diff_tapes(
    a: &TreeTape<'_>,
    b: &TreeTape<'_>,
    opts: &DiffOptions<'_>,
) -> Result<Vec<DiffOp>, DiffError> {
    if a.nodes().is_empty() && b.nodes().is_empty() {
        return Ok(Vec::new());
    }
    let read = |t: &TreeTape<'_>| {
        if t.nodes().is_empty() {
            Ok(DiffValue::Null)
        } else {
            from_tape_depth(t, 0, 0, opts.max_depth).map_err(|()| DiffError::DepthExceeded)
        }
    };
    let (va, vb) = (read(a)?, read(b)?);
    if a.nodes().is_empty() {
        return Ok(if opts.max_ops == Some(0) {
            Vec::new()
        } else {
            vec![DiffOp::Add {
                path: String::new(),
                value: vb,
            }]
        });
    }
    diff_values(&va, &vb, opts)
}

/// Computes a sequential structural diff transforming [`DiffValue`] `a` into `b`.
pub fn diff_values(
    a: &DiffValue,
    b: &DiffValue,
    opts: &DiffOptions<'_>,
) -> Result<Vec<DiffOp>, DiffError> {
    let seed = if opts.seed == 0 {
        DEFAULT_SEED
    } else {
        opts.seed
    };
    let mut ctx = DiffCtx {
        opts,
        seed,
        path: Vec::new(),
        raw_ops: Vec::new(),
        work: MAX_MYERS_WORK,
    };
    ctx.diff_node(a, b, 0)?;
    if opts.detect_moves && ctx.raw_ops.len() >= 2 {
        collapse_cross_moves(&mut ctx.raw_ops);
    }
    let cap = opts.max_ops.unwrap_or(usize::MAX);
    Ok(ctx
        .raw_ops
        .into_iter()
        .filter(|ro| !ro.dead)
        .take(cap)
        .map(RawOp::into_diff_op)
        .collect())
}

/// Computes a sequential structural diff transforming [`ScalarValue`](crate::model::columnar::ScalarValue) `a` into `b`.
#[cfg(feature = "__columnar")]
pub fn diff_scalars(
    a: &crate::model::columnar::ScalarValue,
    b: &crate::model::columnar::ScalarValue,
    opts: &DiffOptions<'_>,
) -> Result<Vec<DiffOp>, DiffError> {
    diff_values(&DiffValue::from_scalar(a), &DiffValue::from_scalar(b), opts)
}

/// Serializes a slice of [`DiffOp`]s into an RFC 6902 JSON Patch document string.
pub fn diff_to_json_patch(ops: &[DiffOp]) -> Result<String, DiffError> {
    let mut out = Vec::with_capacity(ops.len().saturating_mul(48) + 2);
    out.push(b'[');
    for (i, op) in ops.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        let (name, path, from, value): (&[u8], &str, Option<&str>, Option<&DiffValue>) = match op {
            DiffOp::Add { path, value } => (b"add", path, None, Some(value)),
            DiffOp::Remove { path } => (b"remove", path, None, None),
            DiffOp::Replace { path, value, .. } => (b"replace", path, None, Some(value)),
            DiffOp::Move { from, path } => (b"move", path, Some(from), None),
            DiffOp::Copy { from, path } => (b"copy", path, Some(from), None),
            DiffOp::Test { path, value } => (b"test", path, None, Some(value)),
        };
        out.extend_from_slice(b"{\"op\":\"");
        out.extend_from_slice(name);
        out.push(b'"');
        if let Some(f) = from {
            out.extend_from_slice(b",\"from\":");
            write_json_str(f, &mut out);
        }
        out.extend_from_slice(b",\"path\":");
        write_json_str(path, &mut out);
        if let Some(v) = value {
            out.extend_from_slice(b",\"value\":");
            write_diff_value_fmt(v, &mut out, 0, true)?;
        }
        out.push(b'}');
    }
    out.push(b']');
    Ok(String::from_utf8(out).unwrap_or_default())
}

/// Parses an RFC 6902 JSON Patch byte slice into a sequence of [`DiffOp`]s.
pub fn parse_json_patch(json: &[u8]) -> Result<Vec<DiffOp>, PatchError> {
    let bad = |message: String| PatchError::InvalidPatchJson { message };
    let mut root = parse_json_value(json)?;
    let DiffValue::Array(items) = &mut root else {
        return Err(bad(String::from(
            "RFC 6902 patch root must be a JSON array",
        )));
    };
    items
        .drain(..)
        .enumerate()
        .map(|(idx, mut item)| {
            let DiffValue::Object(fields) = &mut item else {
                return Err(bad(format!("patch entry {idx} must be a JSON object")));
            };
            let (mut op_name, mut path, mut from, mut value) = (None, None, None, None);
            for (k, mut v) in fields.drain(..) {
                match (k.as_str(), &mut v) {
                    ("op", DiffValue::String(s)) => op_name = Some(core::mem::take(s)),
                    ("path", DiffValue::String(s)) => path = Some(core::mem::take(s)),
                    ("from", DiffValue::String(s)) => from = Some(core::mem::take(s)),
                    ("op" | "path" | "from", _) => {
                        return Err(bad(format!("patch entry {idx}: {k:?} must be a string")));
                    }
                    ("value", _) => value = Some(v),
                    _ => {}
                }
            }
            let op = op_name.ok_or_else(|| bad(format!("patch entry {idx} missing \"op\"")))?;
            let path = path.ok_or_else(|| bad(format!("patch entry {idx} missing \"path\"")))?;
            let _ = decode_pointer(&path)?;
            let req = |opt: Option<String>, f: &str| -> Result<String, PatchError> {
                let s =
                    opt.ok_or_else(|| bad(format!("patch entry {idx} {op:?} missing {f:?}")))?;
                let _ = decode_pointer(&s)?;
                Ok(s)
            };
            let req_v =
                || value.ok_or_else(|| bad(format!("patch entry {idx} {op:?} missing \"value\"")));
            Ok(match op.as_str() {
                "add" => DiffOp::Add {
                    path,
                    value: req_v()?,
                },
                "remove" => DiffOp::Remove { path },
                "replace" => DiffOp::Replace {
                    path,
                    old_value: None,
                    value: req_v()?,
                },
                "move" => DiffOp::Move {
                    from: req(from, "from")?,
                    path,
                },
                "copy" => DiffOp::Copy {
                    from: req(from, "from")?,
                    path,
                },
                "test" => DiffOp::Test {
                    path,
                    value: req_v()?,
                },
                other => return Err(bad(format!("patch entry {idx}: unknown op {other:?}"))),
            })
        })
        .collect()
}

// Core recursive differ with raw-op staging for cross-container move detection

#[derive(Debug, Clone)]
enum RawData {
    Add(DiffValue),
    Remove(DiffValue),
    Replace(DiffValue, DiffValue),
    Move(Vec<String>),
}

#[derive(Debug, Clone)]
struct RawOp {
    path: Vec<String>,
    data: RawData,
    hash: u64,
    dead: bool,
}

impl RawOp {
    fn into_diff_op(self) -> DiffOp {
        let path = encode_pointer(&self.path);
        match self.data {
            RawData::Add(value) => DiffOp::Add { path, value },
            RawData::Remove(_) => DiffOp::Remove { path },
            RawData::Replace(old, value) => DiffOp::Replace {
                path,
                old_value: Some(old),
                value,
            },
            RawData::Move(from) => DiffOp::Move {
                from: encode_pointer(&from),
                path,
            },
        }
    }
    fn move_from(&self) -> Option<&[String]> {
        match &self.data {
            RawData::Move(f) => Some(f),
            _ => None,
        }
    }
}

struct DiffCtx<'a> {
    opts: &'a DiffOptions<'a>,
    seed: u64,
    path: Vec<String>,
    raw_ops: Vec<RawOp>,
    work: usize,
}

impl DiffCtx<'_> {
    fn at_op_limit(&self) -> bool {
        self.opts.max_ops.is_some_and(|cap| {
            self.raw_ops.len()
                >= if self.opts.detect_moves {
                    cap.saturating_mul(2)
                } else {
                    cap
                }
        })
    }

    fn push_raw(&mut self, extra: Option<String>, data: RawData, hash_val: Option<&DiffValue>) {
        if self.at_op_limit() {
            return;
        }
        let mut path = self.path.clone();
        if let Some(seg) = extra {
            path.push(seg);
        }
        let hash = if self.opts.detect_moves {
            hash_val.map_or(0, |v| v.content_hash(self.seed))
        } else {
            0
        };
        self.raw_ops.push(RawOp {
            path,
            data,
            hash,
            dead: false,
        });
    }

    fn emit_move(&mut self, from_seg: String, to_seg: String) {
        let mut from = self.path.clone();
        from.push(from_seg);
        self.push_raw(Some(to_seg), RawData::Move(from), None);
    }

    fn diff_node(&mut self, a: &DiffValue, b: &DiffValue, depth: usize) -> Result<(), DiffError> {
        if depth > self.opts.max_depth {
            return Err(DiffError::DepthExceeded);
        }
        if self.at_op_limit() || (a.kind_tag() == b.kind_tag() && a.semantically_eq(b)) {
            return Ok(());
        }
        match (a, b) {
            (DiffValue::Object(oa), DiffValue::Object(ob)) => self.diff_objects(oa, ob, depth),
            (DiffValue::Array(xs), DiffValue::Array(ys)) => self.diff_arrays(xs, ys, depth),
            _ => {
                self.push_raw(None, RawData::Replace(a.clone(), b.clone()), None);
                Ok(())
            }
        }
    }

    fn diff_child(
        &mut self,
        seg: String,
        a: &DiffValue,
        b: &DiffValue,
        depth: usize,
    ) -> Result<(), DiffError> {
        self.path.push(seg);
        let res = self.diff_node(a, b, depth + 1);
        self.path.pop();
        res
    }

    fn diff_objects(
        &mut self,
        oa: &[(String, DiffValue)],
        ob: &[(String, DiffValue)],
        depth: usize,
    ) -> Result<(), DiffError> {
        let map_a: BTreeMap<&str, &DiffValue> = oa.iter().map(|(k, v)| (k.as_str(), v)).collect();
        let map_b: BTreeMap<&str, &DiffValue> = ob.iter().map(|(k, v)| (k.as_str(), v)).collect();
        let mut seen = BTreeSet::new();
        for (k, _) in oa {
            if !seen.insert(k.as_str()) {
                continue;
            }
            match map_b.get(k.as_str()) {
                Some(&vb) => self.diff_child(k.clone(), map_a[k.as_str()], vb, depth)?,
                None => self.push_raw(
                    Some(k.clone()),
                    RawData::Remove(map_a[k.as_str()].clone()),
                    Some(map_a[k.as_str()]),
                ),
            }
        }
        for (k, _) in ob {
            if seen.insert(k.as_str()) {
                let vb = map_b[k.as_str()];
                self.push_raw(Some(k.clone()), RawData::Add(vb.clone()), Some(vb));
            }
        }
        Ok(())
    }

    fn diff_arrays(
        &mut self,
        xs: &[DiffValue],
        ys: &[DiffValue],
        depth: usize,
    ) -> Result<(), DiffError> {
        if xs.is_empty() {
            for (j, y) in ys.iter().enumerate() {
                self.push_raw(Some(format!("{j}")), RawData::Add(y.clone()), Some(y));
            }
            return Ok(());
        }
        if ys.is_empty() {
            for x in xs {
                self.push_raw(Some(String::from("0")), RawData::Remove(x.clone()), Some(x));
            }
            return Ok(());
        }
        if let Some(k) = self.opts.array_key
            && let Some(align) = try_keyed_align(xs, ys, k, self.seed, self.opts.detect_moves)
        {
            return self.emit_array_from_align(xs, ys, &align, depth, true);
        }

        let hx: Vec<u64> = xs.iter().map(|v| v.content_hash(self.seed)).collect();
        let hy: Vec<u64> = ys.iter().map(|v| v.content_hash(self.seed)).collect();
        let sv = SeqView {
            xs,
            ys,
            hx: &hx,
            hy: &hy,
        };
        let mut align = SeqAlign::new(xs.len(), ys.len());
        let (x0, x1, y0, y1) = trim_common(
            sv,
            (0, xs.len(), 0, ys.len()),
            &mut self.work,
            Some(&mut align),
        );

        if x0 < x1 && y0 < y1 {
            let (nx, ny) = (x1 - x0, y1 - y0);
            let small = nx <= SMALL_ARRAY_CUTOFF && ny <= SMALL_ARRAY_CUTOFF;
            let cap = self.opts.max_myers_edits.max(1);
            let span = (x0, x1, y0, y1);
            let done = (small || nx.abs_diff(ny) <= cap)
                && myers_align_span(
                    sv,
                    span,
                    if small { nx + ny } else { cap },
                    &mut self.work,
                    &mut align,
                );
            if !done {
                patience_histogram_align(sv, span, &mut self.work, &mut align);
            }
        }
        if self.opts.detect_moves {
            pair_intra_array_moves(sv, &mut align);
        }
        self.emit_array_from_align(xs, ys, &align, depth, false)
    }

    fn emit_array_from_align(
        &mut self,
        xs: &[DiffValue],
        ys: &[DiffValue],
        align: &SeqAlign,
        depth: usize,
        is_keyed: bool,
    ) -> Result<(), DiffError> {
        let mut live = LiveSeq::new(xs.len(), ys.len());
        for (j, y_val) in ys.iter().enumerate() {
            let matched = if let Some(ti) = align.pair_x[j] {
                loop {
                    let cur = live.at(j);
                    if cur == ti as i32 {
                        break;
                    }
                    if cur >= 0 && align.move_src[cur as usize].is_some() {
                        let tp = live.pos_of(ti);
                        self.emit_move(format!("{tp}"), format!("{j}"));
                        live.move_item(tp, j);
                        break;
                    }
                    let rv = &xs[cur as usize];
                    self.push_raw(Some(format!("{j}")), RawData::Remove(rv.clone()), Some(rv));
                    live.remove_at(j);
                }
                Some(ti)
            } else if let Some(si) = align.move_dst[j] {
                let pos = live.pos_of(si);
                if pos != j {
                    self.emit_move(format!("{pos}"), format!("{j}"));
                    live.move_item(pos, j);
                }
                Some(si)
            } else {
                if !is_keyed && j < live.len() {
                    let cur = live.at(j);
                    if cur >= 0
                        && align.pair_y[cur as usize].is_none()
                        && align.move_src[cur as usize].is_none()
                    {
                        live.finalize_at(j);
                        self.diff_child(format!("{j}"), &xs[cur as usize], y_val, depth)?;
                        continue;
                    }
                }
                self.push_raw(
                    Some(format!("{j}")),
                    RawData::Add(y_val.clone()),
                    Some(y_val),
                );
                live.insert_finalized(j);
                None
            };
            if let Some(i) = matched {
                live.finalize_at(j);
                if !align.exact[j] {
                    self.diff_child(format!("{j}"), &xs[i], y_val, depth)?;
                }
            }
        }
        while live.len() > ys.len() {
            let rv = &xs[live.at(ys.len()) as usize];
            self.push_raw(
                Some(format!("{}", ys.len())),
                RawData::Remove(rv.clone()),
                Some(rv),
            );
            live.remove_at(ys.len());
        }
        Ok(())
    }
}

// Sequence Alignment: Primary-Key, Linear-Space Myers, Patience/Histogram, LIS

struct SeqAlign {
    pair_y: Vec<Option<usize>>,
    pair_x: Vec<Option<usize>>,
    exact: Vec<bool>,
    move_src: Vec<Option<usize>>,
    move_dst: Vec<Option<usize>>,
}

impl SeqAlign {
    fn new(nx: usize, ny: usize) -> Self {
        Self {
            pair_y: vec![None; nx],
            pair_x: vec![None; ny],
            exact: vec![false; ny],
            move_src: vec![None; nx],
            move_dst: vec![None; ny],
        }
    }
    #[inline]
    fn anchor(&mut self, i: usize, j: usize, exact: bool) {
        (self.pair_y[i], self.pair_x[j], self.exact[j]) = (Some(j), Some(i), exact);
    }
}

fn try_keyed_align(
    xs: &[DiffValue],
    ys: &[DiffValue],
    key_name: &str,
    seed: u64,
    detect_moves: bool,
) -> Option<SeqAlign> {
    let (ix, iy) = (
        KeyedIndex::build(xs, key_name, seed)?,
        KeyedIndex::build(ys, key_name, seed)?,
    );
    let matched: Vec<(usize, usize)> = iy
        .keys
        .iter()
        .enumerate()
        .filter_map(|(j, &(kv, h))| ix.find(kv, h).map(|i| (i, j)))
        .collect();
    let mut align = SeqAlign::new(xs.len(), ys.len());
    if matched.is_empty() {
        return Some(align);
    }
    let x_seq: Vec<usize> = matched.iter().map(|&(i, _)| i).collect();
    let mut in_lis = vec![false; matched.len()];
    for pos in lis_indices(&x_seq) {
        in_lis[pos] = true;
        let (i, j) = matched[pos];
        align.anchor(i, j, xs[i].semantically_eq(&ys[j]));
    }
    if detect_moves {
        for (idx, &(i, j)) in matched.iter().enumerate() {
            if !in_lis[idx] {
                (align.move_src[i], align.move_dst[j], align.exact[j]) =
                    (Some(j), Some(i), xs[i].semantically_eq(&ys[j]));
            }
        }
    }
    Some(align)
}

fn lis_indices(seq: &[usize]) -> Vec<usize> {
    let (mut tails, mut prev) = (Vec::new(), vec![usize::MAX; seq.len()]);
    for (k, &val) in seq.iter().enumerate() {
        let pos = tails.partition_point(|&ti| seq[ti] < val);
        if pos > 0 {
            prev[k] = tails[pos - 1];
        }
        if pos == tails.len() {
            tails.push(k);
        } else {
            tails[pos] = k;
        }
    }
    let mut out = Vec::with_capacity(tails.len());
    let mut cur = tails.last().copied().unwrap_or(usize::MAX);
    while cur != usize::MAX {
        out.push(cur);
        cur = prev[cur];
    }
    out.reverse();
    out
}

#[derive(Clone, Copy)]
struct SeqView<'a> {
    xs: &'a [DiffValue],
    ys: &'a [DiffValue],
    hx: &'a [u64],
    hy: &'a [u64],
}

impl SeqView<'_> {
    #[inline]
    fn eq(self, i: usize, j: usize, work: &mut usize) -> bool {
        if *work == 0 {
            return false;
        }
        *work -= 1;
        self.hx[i] == self.hy[j] && self.xs[i].semantically_eq(&self.ys[j])
    }
}

fn trim_common(
    sv: SeqView<'_>,
    (mut x0, mut x1, mut y0, mut y1): (usize, usize, usize, usize),
    work: &mut usize,
    mut align: Option<&mut SeqAlign>,
) -> (usize, usize, usize, usize) {
    while x0 < x1 && y0 < y1 && sv.eq(x0, y0, work) {
        if let Some(a) = align.as_deref_mut() {
            a.anchor(x0, y0, true);
        }
        (x0, y0) = (x0 + 1, y0 + 1);
    }
    while x0 < x1 && y0 < y1 && sv.eq(x1 - 1, y1 - 1, work) {
        (x1, y1) = (x1 - 1, y1 - 1);
        if let Some(a) = align.as_deref_mut() {
            a.anchor(x1, y1, true);
        }
    }
    (x0, x1, y0, y1)
}

fn myers_align_span(
    sv: SeqView<'_>,
    (sx0, sx1, sy0, sy1): (usize, usize, usize, usize),
    edit_cap: usize,
    work: &mut usize,
    align: &mut SeqAlign,
) -> bool {
    let (nx, ny) = (sx1 - sx0, sy1 - sy0);
    if *work == 0 || nx.abs_diff(ny) > edit_cap {
        return false;
    }
    if nx == 0 || ny == 0 {
        return true;
    }
    let max_d = edit_cap.min(nx + ny);
    let room = max_d.div_ceil(2) + 2;
    let (mut fwd, mut bwd) = (vec![0usize; 2 * room + 1], vec![0usize; 2 * room + 1]);
    let (mut rem, mut add) = (vec![false; nx], vec![false; ny]);
    let (mut stack, mut edits) = (vec![(0usize, nx, 0usize, ny)], 0usize);
    while let Some((x0, x1, y0, y1)) = stack.pop() {
        let (tx0, tx1, ty0, ty1) =
            trim_common(sv, (sx0 + x0, sx0 + x1, sy0 + y0, sy0 + y1), work, None);
        let (x0, x1, y0, y1) = (tx0 - sx0, tx1 - sx0, ty0 - sy0, ty1 - sy0);
        if *work == 0 {
            return false;
        }
        if x0 == x1 {
            add[y0..y1].fill(true);
            edits += y1 - y0;
            if edits > max_d {
                return false;
            }
        } else if y0 == y1 {
            rem[x0..x1].fill(true);
            edits += x1 - x0;
            if edits > max_d {
                return false;
            }
        } else {
            let budget = (max_d - edits).min((x1 - x0) + (y1 - y0));
            let Some((mx, my)) = myers_middle_snake(
                sv,
                (sx0, sy0),
                (x0, x1, y0, y1),
                budget,
                room,
                (&mut fwd, &mut bwd),
                work,
            ) else {
                return false;
            };
            stack.push((mx, x1, my, y1));
            stack.push((x0, mx, y0, my));
        }
    }
    let (mut i, mut j) = (0usize, 0usize);
    while i < nx && j < ny {
        if !rem[i] && !add[j] {
            align.anchor(sx0 + i, sy0 + j, true);
            (i, j) = (i + 1, j + 1);
        } else if rem[i] {
            i += 1;
        } else {
            j += 1;
        }
    }
    true
}

fn myers_middle_snake(
    sv: SeqView<'_>,
    (sx0, sy0): (usize, usize),
    (x0, x1, y0, y1): (usize, usize, usize, usize),
    budget: usize,
    at: usize,
    (f, b): (&mut [usize], &mut [usize]),
    work: &mut usize,
) -> Option<(usize, usize)> {
    let (n, m) = (x1 - x0, y1 - y0);
    let delta = n as isize - m as isize;
    if delta.unsigned_abs() > budget || budget < 2 {
        return None;
    }
    let odd = (delta & 1) != 0;
    let most = (budget + usize::from(odd)) / 2;
    (f[at + 1], b[at + 1]) = (0, 0);
    for d in 0..=most {
        if *work == 0 {
            return None;
        }
        let d_i = d as isize;
        for dir in 0..2 {
            let (arr, other) = if dir == 0 {
                (&mut *f, &*b)
            } else {
                (&mut *b, &*f)
            };
            let mut k = -d_i;
            while k <= d_i {
                let idx = (at as isize + k) as usize;
                let mut u = if k == -d_i || (k != d_i && arr[idx - 1] < arr[idx + 1]) {
                    arr[idx + 1]
                } else {
                    arr[idx - 1] + 1
                };
                let mut v = (u as isize - k) as usize;
                let (su, sv0) = (u, v);
                while u < n && v < m {
                    let (xi, yi) = if dir == 0 {
                        (sx0 + x0 + u, sy0 + y0 + v)
                    } else {
                        (sx0 + x1 - 1 - u, sy0 + y1 - 1 - v)
                    };
                    if !sv.eq(xi, yi, work) {
                        break;
                    }
                    (u, v) = (u + 1, v + 1);
                }
                if *work == 0 {
                    return None;
                }
                arr[idx] = u;
                let check = if dir == 0 {
                    odd && k >= delta - (d_i - 1) && k <= delta + (d_i - 1)
                } else {
                    !odd && k >= delta - d_i && k <= delta + d_i
                };
                if check && u + other[(at as isize + delta - k) as usize] >= n {
                    return Some(if dir == 0 {
                        (x0 + su, y0 + sv0)
                    } else {
                        (x1 - u, y1 - v)
                    });
                }
                k += 2;
            }
        }
    }
    None
}

fn patience_histogram_align(
    sv: SeqView<'_>,
    init: (usize, usize, usize, usize),
    work: &mut usize,
    align: &mut SeqAlign,
) {
    let mut spans = vec![(init.0, init.1, init.2, init.3, 0usize, 0usize)];
    let (mut next_x, mut next_y) = (vec![-1i32; sv.xs.len()], vec![-1i32; sv.ys.len()]);
    while let Some((sx0, sx1, sy0, sy1, pat_depth, hist_depth)) = spans.pop() {
        let (sx0, sx1, sy0, sy1) = trim_common(sv, (sx0, sx1, sy0, sy1), work, Some(align));
        let (nx, ny) = (sx1 - sx0, sy1 - sy0);
        if *work == 0 || nx == 0 || ny == 0 {
            continue;
        }
        if nx <= SMALL_ARRAY_CUTOFF && ny <= SMALL_ARRAY_CUTOFF {
            let _ = myers_align_span(sv, (sx0, sx1, sy0, sy1), nx + ny, work, align);
            continue;
        }
        *work = work.saturating_sub(nx + ny);
        if *work == 0 {
            return;
        }

        // Group `xs[sx0..sx1]` and `ys[sy0..sy1]` via shared `IndexTable`.
        let mut tbl = IndexTable::new(nx, 0);
        let mut bkt: Vec<(i32, i32, u32, u32)> = Vec::with_capacity(nx);
        for p in (sx0..sx1).rev() {
            if let Some(bi) = tbl.get(sv.hx[p], |bi| {
                sv.xs[bkt[bi].0 as usize].semantically_eq(&sv.xs[p])
            }) {
                (next_x[p], bkt[bi].0, bkt[bi].2) = (bkt[bi].0, p as i32, bkt[bi].2 + 1);
            } else {
                let bi = bkt.len();
                bkt.push((p as i32, -1, 1, 0));
                next_x[p] = -1;
                tbl.insert_unique(bi, sv.hx[p], |_| false);
            }
        }
        let mut y_bkt = vec![usize::MAX; ny];
        for q in (sy0..sy1).rev() {
            if let Some(bi) = tbl.get(sv.hy[q], |bi| {
                sv.xs[bkt[bi].0 as usize].semantically_eq(&sv.ys[q])
            }) {
                (next_y[q], bkt[bi].1, bkt[bi].3, y_bkt[q - sy0]) =
                    (bkt[bi].1, q as i32, bkt[bi].3 + 1, bi);
            }
        }

        let (mut cx, mut cy) = (Vec::new(), Vec::new());
        for q in sy0..sy1 {
            let bi = y_bkt[q - sy0];
            if bi != usize::MAX && bkt[bi].2 == 1 && bkt[bi].3 == 1 {
                cx.push(bkt[bi].0 as usize);
                cy.push(q);
            }
        }
        let is_pat = !cx.is_empty();
        let anchors: Vec<(usize, usize)> = if is_pat {
            lis_indices(&cx)
                .into_iter()
                .map(|k| (cx[k], cy[k]))
                .collect()
        } else if hist_depth < MAX_HIST_SPLITS {
            let Some(&b) = bkt
                .iter()
                .filter(|b| b.3 > 0 && (b.2 as usize) <= HIST_BUCKET_CAP)
                .min_by_key(|b| (b.2 as usize) + (b.3 as usize))
            else {
                continue;
            };
            let (mut px, mut py, mut pts) = (b.0, b.1, Vec::new());
            while px >= 0 && py >= 0 {
                pts.push((px as usize, py as usize));
                (px, py) = (next_x[px as usize], next_y[py as usize]);
            }
            pts
        } else {
            continue;
        };

        let (next_hist, push_ok) = (
            hist_depth + usize::from(!is_pat),
            !is_pat || pat_depth + 1 < MAX_PATIENCE_SPLITS,
        );
        let (mut px, mut py, base_len) = (sx0, sy0, spans.len());
        for (ax, ay) in anchors {
            align.anchor(ax, ay, true);
            if push_ok && px < ax && py < ay {
                spans.push((px, ax, py, ay, pat_depth + 1, next_hist));
            }
            (px, py) = (ax + 1, ay + 1);
        }
        if push_ok && px < sx1 && py < sy1 {
            spans.push((px, sx1, py, sy1, pat_depth + 1, next_hist));
        }
        spans[base_len..].reverse();
    }
}

fn pair_intra_array_moves(sv: SeqView<'_>, align: &mut SeqAlign) {
    let (mut tbl, mut any) = (IndexTable::new(sv.xs.len(), sv.xs.len()), false);
    for i in 0..sv.xs.len() {
        if align.pair_y[i].is_none() {
            any = true;
            tbl.insert_fifo(i, sv.hx[i], |r| sv.xs[r].semantically_eq(&sv.xs[i]));
        }
    }
    if !any {
        return;
    }
    for j in 0..sv.ys.len() {
        if align.pair_x[j].is_none()
            && let Some(i) = tbl.pop_fifo(sv.hy[j], |r| sv.xs[r].semantically_eq(&sv.ys[j]))
        {
            (align.move_src[i], align.move_dst[j], align.exact[j]) = (Some(j), Some(i), true);
        }
    }
}

// Live array index tracker: O(log N) iterative implicit treap (reusable scratch)

const NIL: i32 = -1;

#[derive(Debug, Clone, Copy)]
struct TreapNode {
    ch: [i32; 2],
    parent: i32,
    size: i32,
    id: i32,
    prio: u32,
}

impl TreapNode {
    #[inline]
    const fn new(id: i32, idx: i32) -> Self {
        Self {
            ch: [NIL, NIL],
            parent: NIL,
            size: 1,
            id,
            prio: (mix64((idx as u64).wrapping_add(0x9e37_79b9_7f4a_7c15)) >> 32) as u32,
        }
    }
}

struct LiveSeq {
    nodes: Vec<TreapNode>,
    node_of: Vec<i32>,
    root: i32,
    total: usize,
    l_buf: Vec<(i32, usize)>,
    r_buf: Vec<(i32, usize)>,
}

impl LiveSeq {
    fn new(n: usize, extra_cap: usize) -> Self {
        let (mut nodes, mut node_of, mut root, mut last) =
            (Vec::with_capacity(n + extra_cap), vec![NIL; n], NIL, NIL);
        for (i, slot) in node_of.iter_mut().enumerate() {
            let u = i as i32;
            *slot = u;
            nodes.push(TreapNode::new(u, u));
            let mut prev = NIL;
            while last >= 0 && nodes[last as usize].prio < nodes[u as usize].prio {
                treap_pull(&mut nodes, last);
                (prev, last) = (last, nodes[last as usize].parent);
            }
            nodes[u as usize].ch[0] = prev;
            if prev >= 0 {
                nodes[prev as usize].parent = u;
            }
            nodes[u as usize].parent = last;
            if last >= 0 {
                nodes[last as usize].ch[1] = u;
            } else {
                root = u;
            }
            last = u;
        }
        while last >= 0 {
            treap_pull(&mut nodes, last);
            last = nodes[last as usize].parent;
        }
        Self {
            nodes,
            node_of,
            root,
            total: n,
            l_buf: Vec::with_capacity(64),
            r_buf: Vec::with_capacity(64),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.total
    }
    #[inline]
    fn at(&self, pos: usize) -> i32 {
        self.nodes[self.at_node(pos) as usize].id
    }

    fn at_node(&self, pos: usize) -> i32 {
        let (mut cur, mut rem) = (self.root, pos as i32);
        while cur >= 0 {
            let lsz = treap_sz(&self.nodes, self.nodes[cur as usize].ch[0]);
            if rem == lsz {
                return cur;
            }
            let side = usize::from(rem > lsz);
            rem -= if side == 1 { lsz + 1 } else { 0 };
            cur = self.nodes[cur as usize].ch[side];
        }
        NIL
    }

    fn pos_of(&self, id: usize) -> usize {
        let mut u = self.node_of[id];
        if u < 0 {
            return self.total;
        }
        let mut pos = treap_sz(&self.nodes, self.nodes[u as usize].ch[0]) as usize;
        while self.nodes[u as usize].parent >= 0 {
            let p = self.nodes[u as usize].parent;
            if self.nodes[p as usize].ch[1] == u {
                pos += treap_sz(&self.nodes, self.nodes[p as usize].ch[0]) as usize + 1;
            }
            u = p;
        }
        pos
    }

    fn finalize_at(&mut self, pos: usize) {
        let u = self.at_node(pos) as usize;
        if self.nodes[u].id >= 0 {
            self.node_of[self.nodes[u].id as usize] = NIL;
        }
        self.nodes[u].id = NIL;
    }

    fn remove_at(&mut self, pos: usize) {
        self.total -= 1;
        let mid = self.extract(pos);
        if mid >= 0 && self.nodes[mid as usize].id >= 0 {
            self.node_of[self.nodes[mid as usize].id as usize] = NIL;
        }
    }

    fn insert_node(&mut self, pos: usize, node: i32) {
        let (l, r) = self.split(self.root, pos);
        let ml = self.merge(l, node);
        self.root = self.merge(ml, r);
    }

    fn insert_finalized(&mut self, pos: usize) {
        let u = self.nodes.len() as i32;
        self.nodes.push(TreapNode::new(NIL, u));
        self.insert_node(pos, u);
        self.total += 1;
    }

    fn move_item(&mut self, from_pos: usize, to_pos: usize) {
        let mid = self.extract(from_pos);
        self.insert_node(to_pos, mid);
    }

    fn split(&mut self, root: i32, k: usize) -> (i32, i32) {
        self.l_buf.clear();
        self.r_buf.clear();
        let (mut cur, mut rem) = (root, k as i32);
        while cur >= 0 {
            let lsz = treap_sz(&self.nodes, self.nodes[cur as usize].ch[0]);
            if rem <= lsz {
                self.r_buf.push((cur, 0));
                cur = self.nodes[cur as usize].ch[0];
            } else {
                rem -= lsz + 1;
                self.l_buf.push((cur, 1));
                cur = self.nodes[cur as usize].ch[1];
            }
        }
        (
            relink_chain(&mut self.nodes, &self.l_buf, NIL),
            relink_chain(&mut self.nodes, &self.r_buf, NIL),
        )
    }

    fn merge(&mut self, mut a: i32, mut b: i32) -> i32 {
        self.l_buf.clear();
        while a >= 0 && b >= 0 {
            if self.nodes[a as usize].prio >= self.nodes[b as usize].prio {
                self.l_buf.push((a, 1));
                a = self.nodes[a as usize].ch[1];
            } else {
                self.l_buf.push((b, 0));
                b = self.nodes[b as usize].ch[0];
            }
        }
        relink_chain(&mut self.nodes, &self.l_buf, if a >= 0 { a } else { b })
    }

    fn extract(&mut self, pos: usize) -> i32 {
        let (left, rest) = self.split(self.root, pos);
        let (mid, right) = self.split(rest, 1);
        self.root = self.merge(left, right);
        if mid >= 0 {
            let n = &mut self.nodes[mid as usize];
            (n.parent, n.ch, n.size) = (NIL, [NIL, NIL], 1);
        }
        mid
    }
}

#[inline]
fn treap_sz(nodes: &[TreapNode], u: i32) -> i32 {
    if u >= 0 { nodes[u as usize].size } else { 0 }
}
#[inline]
fn treap_pull(nodes: &mut [TreapNode], u: i32) {
    nodes[u as usize].size =
        1 + treap_sz(nodes, nodes[u as usize].ch[0]) + treap_sz(nodes, nodes[u as usize].ch[1]);
}

fn relink_chain(nodes: &mut [TreapNode], chain: &[(i32, usize)], mut child: i32) -> i32 {
    for &(u, side) in chain.iter().rev() {
        nodes[u as usize].ch[side] = child;
        if child >= 0 {
            nodes[child as usize].parent = u;
        }
        treap_pull(nodes, u);
        child = u;
    }
    if child >= 0 {
        nodes[child as usize].parent = NIL;
    }
    child
}

// Safe cross-container move collapsing

fn path_is_prefix(prefix: &[String], full: &[String]) -> bool {
    full.len() >= prefix.len() && full[..prefix.len()] == *prefix
}

fn op_touches_or_shifts(op: &RawOp, target: &[String]) -> bool {
    if op.dead {
        return false;
    }
    let overlaps = |p: &[String]| path_is_prefix(p, target) || path_is_prefix(target, p);
    if overlaps(&op.path) || op.move_from().is_some_and(overlaps) {
        return true;
    }
    if matches!(op.data, RawData::Replace(_, _)) {
        return false;
    }
    (0..target.len()).any(|d| {
        parse_rfc6901_index(&target[d]).is_some()
            && ((op.path.len() == d + 1 && path_is_prefix(&target[..d], &op.path))
                || op
                    .move_from()
                    .is_some_and(|f| f.len() == d + 1 && path_is_prefix(&target[..d], f)))
    })
}

fn remove_commutes_with(rem: &RawOp, other: &RawOp) -> bool {
    !op_touches_or_shifts(other, &rem.path)
        && !op_touches_or_shifts(rem, &other.path)
        && !other
            .move_from()
            .is_some_and(|f| op_touches_or_shifts(rem, f))
}

fn collapse_cross_moves(raw_ops: &mut [RawOp]) {
    let mut rem_by_hash: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
    for (idx, op) in raw_ops.iter().enumerate() {
        if !op.dead && matches!(op.data, RawData::Remove(_)) && !op.path.is_empty() {
            rem_by_hash.entry(op.hash).or_default().push(idx);
        }
    }
    if rem_by_hash.is_empty() {
        return;
    }
    for a in 0..raw_ops.len() {
        let RawData::Add(ref new_v) = raw_ops[a].data else {
            continue;
        };
        if raw_ops[a].dead || raw_ops[a].path.is_empty() {
            continue;
        }
        let Some(cands) = rem_by_hash.get_mut(&raw_ops[a].hash) else {
            continue;
        };
        let chosen = cands.iter().enumerate().find_map(|(ci, &r)| {
            let RawData::Remove(ref old_v) = raw_ops[r].data else {
                return None;
            };
            if raw_ops[r].dead
                || !old_v.semantically_eq(new_v)
                || path_is_prefix(&raw_ops[r].path, &raw_ops[a].path)
            {
                return None;
            }
            let range = if r < a { (r + 1)..a } else { a..r };
            raw_ops[range]
                .iter()
                .all(|op| remove_commutes_with(&raw_ops[r], op))
                .then_some((ci, r))
        });
        if let Some((ci, r)) = chosen {
            cands.remove(ci);
            let from_path = raw_ops[r].path.clone();
            raw_ops[r].dead = true;
            raw_ops[a].data = RawData::Move(from_path);
        }
    }
}
