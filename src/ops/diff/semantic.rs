//! Sub-quadratic semantic & cross-format diff engine with Myers / Patience-Histogram LCS,
//! primary-key matching, move detection, and RFC 6902 JSON Patch (`no_std`, `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use alloc::{
    collections::{BTreeMap, BTreeSet},
    format,
    string::String,
    vec,
    vec::Vec,
};

use super::{
    DiffError, DiffOp, DiffOptions, DiffValue, IndexTable, PatchError, decode_pointer,
    encode_pointer, from_tape_depth, parse_json_value, parse_rfc6901_index, write_diff_value_fmt,
    write_json_str,
};
use crate::model::{TreeTape, columnar::hash::mix64};

const MAX_MYERS_WORK: usize = 1 << 22;
const SMALL_ARRAY_CUTOFF: usize = 64;
const MAX_PATIENCE_SPLITS: usize = 32;
const MAX_HIST_SPLITS: usize = 16;
const HIST_BUCKET_CAP: usize = 64;

#[inline]
pub(crate) fn diff_seed(opts: &DiffOptions<'_>) -> u64 {
    if opts.seed != 0 {
        opts.seed
    } else {
        0x9e37_79b9_7f4a_7c15
    }
}

/// Computes a sequential structural diff transforming `a` into `b` across any two [`TreeTape`]s.
pub fn diff_tapes(
    a: &TreeTape<'_>,
    b: &TreeTape<'_>,
    opts: &DiffOptions<'_>,
) -> Result<Vec<DiffOp>, DiffError> {
    let rd = |t: &TreeTape<'_>| {
        from_tape_depth(t, 0, 0, opts.max_depth).map_err(|()| DiffError::DepthExceeded)
    };
    match (a.nodes().is_empty(), b.nodes().is_empty()) {
        (true, true) => Ok(Vec::new()),
        (true, false) => {
            let value = rd(b)?;
            let add = DiffOp::Add {
                path: String::new(),
                value,
            };
            Ok((opts.max_ops != Some(0))
                .then_some(add)
                .into_iter()
                .collect())
        }
        (false, true) => diff_values(&rd(a)?, &DiffValue::Null, opts),
        (false, false) => match super::tape::diff_tapes_fast(a, b, opts)? {
            Some(ops) => Ok(ops),
            None => diff_values(&rd(a)?, &rd(b)?, opts),
        },
    }
}

/// Computes a sequential structural diff transforming [`DiffValue`] `a` into `b`.
pub fn diff_values(
    a: &DiffValue,
    b: &DiffValue,
    opts: &DiffOptions<'_>,
) -> Result<Vec<DiffOp>, DiffError> {
    let vb = ValueBackend(diff_seed(opts), core::marker::PhantomData);
    DiffCtx::run(vb, a, b, opts)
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
        return Err(bad("RFC 6902 patch root must be a JSON array".into()));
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
            let need = |v: Option<String>, f: &str| {
                v.ok_or_else(|| bad(format!("patch entry {idx} missing {f:?}")))
            };
            let (op, path) = (need(op_name, "op")?, need(path, "path")?);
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

// Core generic differ with raw-op staging for cross-container move detection

type Span = (usize, usize, usize, usize);
pub(crate) type ArrPair<T> = Option<(Vec<T>, Vec<T>)>;

pub(crate) trait DiffBackend: Sized {
    type Node: Copy;
    fn eq(&self, a: (bool, Self::Node), b: (bool, Self::Node)) -> bool;
    fn hash(&self, right: bool, n: Self::Node) -> u64;
    fn diff_container(
        ctx: &mut DiffCtx<'_, Self>,
        a: Self::Node,
        b: Self::Node,
        depth: usize,
    ) -> Result<ArrPair<Self::Node>, DiffError>;
    fn key_field(&self, right: bool, n: Self::Node, key: &str) -> Option<Self::Node>;
    fn materialize(&self, right: bool, n: Self::Node) -> Result<DiffValue, DiffError>;
}

enum RawData<V> {
    Add(V),
    Remove(V),
    Replace(Option<V>, V),
    Move(Vec<String>),
}

struct RawOp<V> {
    path: Vec<String>,
    data: RawData<V>,
    hash: u64,
    dead: bool,
}

pub(crate) struct DiffCtx<'a, B: DiffBackend> {
    pub(crate) b: B,
    pub(crate) opts: &'a DiffOptions<'a>,
    path: Vec<String>,
    raw_ops: Vec<RawOp<B::Node>>,
    work: usize,
}

impl<'a, B: DiffBackend> DiffCtx<'a, B> {
    pub(crate) fn run(
        b: B,
        ra: B::Node,
        rb: B::Node,
        opts: &'a DiffOptions<'a>,
    ) -> Result<Vec<DiffOp>, DiffError> {
        let mut c = Self {
            b,
            opts,
            path: vec![],
            raw_ops: vec![],
            work: MAX_MYERS_WORK,
        };
        c.diff_node(ra, rb, 0)?;
        if opts.detect_moves && c.raw_ops.len() >= 2 {
            collapse_cross_moves(&mut c.raw_ops, |&o, &n| c.b.eq((false, o), (true, n)));
        }
        let b = &c.b;
        let cap = opts.max_ops.unwrap_or(usize::MAX);
        c.raw_ops
            .into_iter()
            .filter(|ro| !ro.dead)
            .take(cap)
            .map(|ro| {
                let path = encode_pointer(&ro.path);
                Ok(match ro.data {
                    RawData::Add(v) => DiffOp::Add {
                        path,
                        value: b.materialize(true, v)?,
                    },
                    RawData::Remove(_) => DiffOp::Remove { path },
                    RawData::Replace(ov, v) => DiffOp::Replace {
                        path,
                        old_value: ov.map(|o| b.materialize(false, o)).transpose()?,
                        value: b.materialize(true, v)?,
                    },
                    RawData::Move(f) => DiffOp::Move {
                        from: encode_pointer(&f),
                        path,
                    },
                })
            })
            .collect()
    }
    #[inline]
    fn at_op_limit(&self) -> bool {
        let mul = 1 + usize::from(self.opts.detect_moves);
        self.opts
            .max_ops
            .is_some_and(|c| self.raw_ops.len() >= c.saturating_mul(mul))
    }
    fn push_raw(&mut self, extra: Option<String>, data: RawData<B::Node>, hash: u64) {
        if self.at_op_limit() {
            return;
        }
        let mut path = self.path.clone();
        path.extend(extra);
        self.raw_ops.push(RawOp {
            path,
            data,
            hash,
            dead: false,
        });
    }
    pub(crate) fn push_replace(&mut self, a: B::Node, b: B::Node) {
        let ov = self.opts.include_old_values.then_some(a);
        self.push_raw(None, RawData::Replace(ov, b), 0);
    }
    pub(crate) fn push_leaf(&mut self, seg: String, right: bool, n: B::Node) {
        let h = if self.opts.detect_moves {
            self.b.hash(right, n)
        } else {
            0
        };
        let d = if right {
            RawData::Add(n)
        } else {
            RawData::Remove(n)
        };
        self.push_raw(Some(seg), d, h);
    }
    fn emit_move(&mut self, from_seg: String, to_seg: String) {
        let mut from = self.path.clone();
        from.push(from_seg);
        self.push_raw(Some(to_seg), RawData::Move(from), 0);
    }
    pub(crate) fn diff_child(
        &mut self,
        seg: String,
        a: B::Node,
        b: B::Node,
        d: usize,
    ) -> Result<(), DiffError> {
        self.path.push(seg);
        let res = self.diff_node(a, b, d + 1);
        self.path.pop();
        res
    }
    fn diff_node(&mut self, a: B::Node, nb: B::Node, depth: usize) -> Result<(), DiffError> {
        if depth > self.opts.max_depth {
            return Err(DiffError::DepthExceeded);
        }
        if !self.at_op_limit()
            && !self.b.eq((false, a), (true, nb))
            && let Some((xs, ys)) = B::diff_container(self, a, nb, depth)?
        {
            self.diff_arrays(&xs, &ys, depth)?;
        }
        Ok(())
    }
    fn diff_arrays(
        &mut self,
        xs: &[B::Node],
        ys: &[B::Node],
        depth: usize,
    ) -> Result<(), DiffError> {
        if xs.is_empty() || ys.is_empty() {
            for (j, &y) in ys.iter().enumerate() {
                self.push_leaf(format!("{j}"), true, y);
            }
            for &x in xs {
                self.push_leaf(String::from("0"), false, x);
            }
            return Ok(());
        }
        if let Some(k) = self.opts.array_key
            && let Some(align) = try_keyed_align(&self.b, xs, ys, k, self.opts.detect_moves)
        {
            return self.emit_array_from_align(xs, ys, &align, depth, true);
        }
        let hx: Vec<u64> = xs.iter().map(|&n| self.b.hash(false, n)).collect();
        let hy: Vec<u64> = ys.iter().map(|&n| self.b.hash(true, n)).collect();
        let sv = Seq(&self.b, xs, ys, &hx, &hy);
        let mut align = SeqAlign::new(xs.len(), ys.len());
        let (x0, x1, y0, y1) = sv.trim(
            (0, xs.len(), 0, ys.len()),
            &mut self.work,
            Some(&mut align),
            false,
        );
        if x0 < x1 && y0 < y1 {
            let (nx, ny, cap) = (x1 - x0, y1 - y0, self.opts.max_myers_edits.max(1));
            let small = nx <= SMALL_ARRAY_CUTOFF && ny <= SMALL_ARRAY_CUTOFF;
            let lim = if small { nx + ny } else { cap };
            if !((small || nx.abs_diff(ny) <= cap)
                && myers_align_span(sv, (x0, x1, y0, y1), lim, &mut self.work, &mut align))
            {
                patience_histogram_align(sv, (x0, x1, y0, y1), &mut self.work, &mut align);
            }
        }
        if self.opts.detect_moves {
            pair_intra_array_moves(sv, &mut align);
        }
        self.emit_array_from_align(xs, ys, &align, depth, false)
    }

    fn emit_array_from_align(
        &mut self,
        xs: &[B::Node],
        ys: &[B::Node],
        align: &SeqAlign,
        depth: usize,
        is_keyed: bool,
    ) -> Result<(), DiffError> {
        if xs.len() == ys.len()
            && (0..ys.len()).all(|j| {
                (align.move_src[j], align.move_dst[j]) == (None, None)
                    && (align.pair_x[j] == Some(j)
                        || (!is_keyed && (align.pair_x[j], align.pair_y[j]) == (None, None)))
            })
        {
            for j in (0..ys.len()).filter(|&j| !align.exact[j]) {
                self.diff_child(format!("{j}"), xs[j], ys[j], depth)?;
            }
            return Ok(());
        }
        let mut live = LiveSeq::new(xs.len(), ys.len());
        for (j, &y_val) in ys.iter().enumerate() {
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
                    self.push_leaf(format!("{j}"), false, xs[cur as usize]);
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
                let cur = if !is_keyed && j < live.total {
                    live.at(j)
                } else {
                    NIL
                };
                if cur >= 0
                    && (align.pair_y[cur as usize], align.move_src[cur as usize]) == (None, None)
                {
                    live.finalize_at(j);
                    self.diff_child(format!("{j}"), xs[cur as usize], y_val, depth)?;
                    continue;
                }
                self.push_leaf(format!("{j}"), true, y_val);
                let u = live.nodes.len() as i32;
                live.nodes.push(TreapNode::new(NIL, u));
                live.insert_node(j, u);
                live.total += 1;
                None
            };
            if let Some(i) = matched {
                live.finalize_at(j);
                if !align.exact[j] {
                    self.diff_child(format!("{j}"), xs[i], y_val, depth)?;
                }
            }
        }
        while live.total > ys.len() {
            let ylen = ys.len();
            self.push_leaf(format!("{ylen}"), false, xs[live.at(ylen) as usize]);
            live.remove_at(ylen);
        }
        Ok(())
    }
}

struct ValueBackend<'a>(u64, core::marker::PhantomData<&'a DiffValue>);

impl<'a> DiffBackend for ValueBackend<'a> {
    type Node = &'a DiffValue;

    #[inline]
    fn eq(&self, (_, a): (bool, &'a DiffValue), (_, b): (bool, &'a DiffValue)) -> bool {
        a.kind_tag() == b.kind_tag() && a.semantically_eq(b)
    }
    #[inline]
    fn hash(&self, _: bool, n: &'a DiffValue) -> u64 {
        n.content_hash(self.0)
    }
    fn diff_container(
        ctx: &mut DiffCtx<'_, Self>,
        a: &'a DiffValue,
        b: &'a DiffValue,
        depth: usize,
    ) -> Result<ArrPair<&'a DiffValue>, DiffError> {
        match (a, b) {
            (DiffValue::Object(oa), DiffValue::Object(ob)) => {
                let ma: BTreeMap<_, _> = oa.iter().map(|(k, v)| (k.as_str(), v)).collect();
                let mb: BTreeMap<_, _> = ob.iter().map(|(k, v)| (k.as_str(), v)).collect();
                let mut seen = BTreeSet::new();
                for (k, _) in oa.iter().filter(|(k, _)| seen.insert(k.as_str())) {
                    match mb.get(k.as_str()) {
                        Some(&vb) => ctx.diff_child(k.clone(), ma[k.as_str()], vb, depth)?,
                        None => ctx.push_leaf(k.clone(), false, ma[k.as_str()]),
                    }
                }
                for (k, _) in ob.iter().filter(|(k, _)| seen.insert(k.as_str())) {
                    ctx.push_leaf(k.clone(), true, mb[k.as_str()]);
                }
                Ok(None)
            }
            (DiffValue::Array(xs), DiffValue::Array(ys)) => {
                Ok(Some((xs.iter().collect(), ys.iter().collect())))
            }
            _ => {
                ctx.push_replace(a, b);
                Ok(None)
            }
        }
    }
    fn key_field(&self, _: bool, n: &'a DiffValue, key: &str) -> Option<&'a DiffValue> {
        n.get_field(key).filter(|v| v.is_scalar())
    }
    #[inline]
    fn materialize(&self, _: bool, n: &'a DiffValue) -> Result<DiffValue, DiffError> {
        Ok(n.clone())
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

struct Seq<'a, B: DiffBackend>(&'a B, &'a [B::Node], &'a [B::Node], &'a [u64], &'a [u64]);
impl<B: DiffBackend> Clone for Seq<'_, B> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<B: DiffBackend> Copy for Seq<'_, B> {}

impl<B: DiffBackend> Seq<'_, B> {
    #[inline]
    fn eq(self, i: usize, j: usize, work: &mut usize, hash_only: bool) -> bool {
        if *work == 0 {
            return false;
        }
        *work -= 1;
        self.3[i] == self.4[j] && (hash_only || self.0.eq((false, self.1[i]), (true, self.2[j])))
    }
    fn trim(
        self,
        (mut x0, mut x1, mut y0, mut y1): Span,
        work: &mut usize,
        mut align: Option<&mut SeqAlign>,
        hash_only: bool,
    ) -> Span {
        while x0 < x1 && y0 < y1 && self.eq(x0, y0, work, hash_only) {
            if let Some(a) = align.as_deref_mut() {
                a.anchor(x0, y0, true);
            }
            (x0, y0) = (x0 + 1, y0 + 1);
        }
        while x0 < x1 && y0 < y1 && self.eq(x1 - 1, y1 - 1, work, hash_only) {
            (x1, y1) = (x1 - 1, y1 - 1);
            if let Some(a) = align.as_deref_mut() {
                a.anchor(x1, y1, true);
            }
        }
        (x0, x1, y0, y1)
    }
    fn mid_snake(
        self,
        ((sx0, sy0), (x0, x1, y0, y1), (budget, at)): ((usize, usize), Span, (usize, usize)),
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
                        if !self.eq(xi, yi, work, true) {
                            break;
                        }
                        (u, v) = (u + 1, v + 1);
                    }
                    if *work == 0 {
                        return None;
                    }
                    arr[idx] = u;
                    let lim = d_i - isize::from(dir == 0);
                    if odd == (dir == 0)
                        && (delta - lim..=delta + lim).contains(&k)
                        && u + other[(at as isize + delta - k) as usize] >= n
                    {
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
}

fn try_keyed_align<B: DiffBackend>(
    b: &B,
    xs: &[B::Node],
    ys: &[B::Node],
    key: &str,
    detect_moves: bool,
) -> Option<SeqAlign> {
    let index = |right: bool, items: &[B::Node]| {
        let mut keys = Vec::<(B::Node, u64)>::with_capacity(items.len());
        let mut tbl = IndexTable::new(items.len(), 0);
        for (idx, &it) in items.iter().enumerate() {
            let kv = b.key_field(right, it, key)?;
            let h = b.hash(right, kv);
            if !tbl.insert_unique(idx, h, |p| b.eq((right, keys[p].0), (right, kv))) {
                return None;
            }
            keys.push((kv, h));
        }
        Some((keys, tbl))
    };
    let ((kx, tx), (ky, _)) = (index(false, xs)?, index(true, ys)?);
    let matched: Vec<_> = ky
        .iter()
        .enumerate()
        .filter_map(|(j, &(kv, h))| {
            tx.get(h, |p| b.eq((false, kx[p].0), (true, kv)))
                .map(|i| (i, j))
        })
        .collect();
    let mut align = SeqAlign::new(xs.len(), ys.len());
    let x_seq: Vec<_> = matched.iter().map(|&(i, _)| i).collect();
    let mut in_lis = vec![false; matched.len()];
    for pos in lis_indices(&x_seq) {
        in_lis[pos] = true;
    }
    for (idx, &(i, j)) in matched.iter().enumerate() {
        if in_lis[idx] {
            align.anchor(i, j, b.eq((false, xs[i]), (true, ys[j])));
        } else if detect_moves {
            let eq = b.eq((false, xs[i]), (true, ys[j]));
            (align.move_src[i], align.move_dst[j], align.exact[j]) = (Some(j), Some(i), eq);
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

fn myers_align_span<B: DiffBackend>(
    sv: Seq<'_, B>,
    (sx0, sx1, sy0, sy1): Span,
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
            sv.trim((sx0 + x0, sx0 + x1, sy0 + y0, sy0 + y1), work, None, true);
        let (x0, x1, y0, y1) = (tx0 - sx0, tx1 - sx0, ty0 - sy0, ty1 - sy0);
        if *work == 0 {
            return false;
        }
        if x0 == x1 || y0 == y1 {
            edits += if x0 == x1 {
                add[y0..y1].fill(true);
                y1 - y0
            } else {
                rem[x0..x1].fill(true);
                x1 - x0
            };
            if edits > max_d {
                return false;
            }
        } else {
            let budget = (max_d - edits).min((x1 - x0) + (y1 - y0));
            let args = ((sx0, sy0), (x0, x1, y0, y1), (budget, room));
            let Some((mx, my)) = sv.mid_snake(args, (&mut fwd, &mut bwd), work) else {
                return false;
            };
            stack.push((mx, x1, my, y1));
            stack.push((x0, mx, y0, my));
        }
    }
    let (mut i, mut j) = (0usize, 0usize);
    while i < nx && j < ny {
        if !rem[i] && !add[j] {
            if sv.0.eq((false, sv.1[sx0 + i]), (true, sv.2[sy0 + j])) {
                align.anchor(sx0 + i, sy0 + j, true);
            }
            (i, j) = (i + 1, j + 1);
        } else {
            (i, j) = (i + usize::from(rem[i]), j + usize::from(!rem[i]));
        }
    }
    true
}

fn patience_histogram_align<B: DiffBackend>(
    sv: Seq<'_, B>,
    init: Span,
    work: &mut usize,
    align: &mut SeqAlign,
) {
    let mut spans = vec![(init.0, init.1, init.2, init.3, 0usize, 0usize)];
    let (mut next_x, mut next_y) = (vec![-1i32; sv.1.len()], vec![-1i32; sv.2.len()]);
    while let Some((sx0, sx1, sy0, sy1, pat_depth, hist_depth)) = spans.pop() {
        let (sx0, sx1, sy0, sy1) = sv.trim((sx0, sx1, sy0, sy1), work, Some(align), false);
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
            let hp = sv.3[p];
            if let Some(bi) = tbl.get(hp, |bi| {
                sv.0.eq((false, sv.1[bkt[bi].0 as usize]), (false, sv.1[p]))
            }) {
                (next_x[p], bkt[bi].0, bkt[bi].2) = (bkt[bi].0, p as i32, bkt[bi].2 + 1);
            } else {
                let bi = bkt.len();
                bkt.push((p as i32, -1, 1, 0));
                next_x[p] = -1;
                tbl.insert_unique(bi, hp, |_| false);
            }
        }
        let mut y_bkt = vec![usize::MAX; ny];
        for q in (sy0..sy1).rev() {
            if let Some(bi) = tbl.get(sv.4[q], |bi| {
                sv.0.eq((false, sv.1[bkt[bi].0 as usize]), (true, sv.2[q]))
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
                .min_by_key(|b| b.2 + b.3)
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

        let next_hist = hist_depth + usize::from(!is_pat);
        let push_ok = !is_pat || pat_depth + 1 < MAX_PATIENCE_SPLITS;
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

fn pair_intra_array_moves<B: DiffBackend>(sv: Seq<'_, B>, align: &mut SeqAlign) {
    let (nx, ny) = (sv.1.len(), sv.2.len());
    let unmatched = align.pair_y.iter().filter(|p| p.is_none()).count();
    if unmatched == 0 {
        return;
    }
    let mut tbl = IndexTable::new(unmatched, nx);
    for i in 0..nx {
        if align.pair_y[i].is_none() {
            tbl.insert_fifo(i, sv.3[i], |r| sv.0.eq((false, sv.1[r]), (false, sv.1[i])));
        }
    }
    for j in 0..ny {
        if align.pair_x[j].is_none()
            && let Some(i) = tbl.pop_fifo(sv.4[j], |r| sv.0.eq((false, sv.1[r]), (true, sv.2[j])))
        {
            (align.move_src[i], align.move_dst[j], align.exact[j]) = (Some(j), Some(i), true);
        }
    }
}

// Live array index tracker: O(log N) iterative implicit treap (reusable scratch)

const NIL: i32 = -1;

#[derive(Clone, Copy)]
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
        let prio = (mix64((idx as u64).wrapping_add(0x9e37_79b9_7f4a_7c15)) >> 32) as u32;
        Self {
            ch: [NIL, NIL],
            parent: NIL,
            size: 1,
            id,
            prio,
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
        let (l_buf, r_buf) = (Vec::with_capacity(64), Vec::with_capacity(64));
        Self {
            nodes,
            node_of,
            root,
            total: n,
            l_buf,
            r_buf,
        }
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

fn move_from<V>(op: &RawOp<V>) -> Option<&[String]> {
    match &op.data {
        RawData::Move(f) => Some(f),
        _ => None,
    }
}

fn op_touches_or_shifts<V>(op: &RawOp<V>, target: &[String]) -> bool {
    let overlaps = |p: &[String]| path_is_prefix(p, target) || path_is_prefix(target, p);
    if op.dead {
        return false;
    }
    if overlaps(&op.path) || move_from(op).is_some_and(overlaps) {
        return true;
    }
    !matches!(op.data, RawData::Replace(_, _))
        && (0..target.len()).any(|d| {
            let hits = |p: &[String]| p.len() == d + 1 && path_is_prefix(&target[..d], p);
            parse_rfc6901_index(&target[d]).is_some()
                && (hits(&op.path) || move_from(op).is_some_and(hits))
        })
}

fn collapse_cross_moves<V>(raw_ops: &mut [RawOp<V>], mut eq: impl FnMut(&V, &V) -> bool) {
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
        if raw_ops[a].dead || raw_ops[a].path.is_empty() {
            continue;
        }
        let (RawData::Add(new_v), Some(cands)) =
            (&raw_ops[a].data, rem_by_hash.get_mut(&raw_ops[a].hash))
        else {
            continue;
        };
        let chosen = cands.iter().enumerate().find_map(|(ci, &r)| {
            let RawData::Remove(ref old_v) = raw_ops[r].data else {
                return None;
            };
            if raw_ops[r].dead
                || !eq(old_v, new_v)
                || path_is_prefix(&raw_ops[r].path, &raw_ops[a].path)
            {
                return None;
            }
            let range = if r < a { (r + 1)..a } else { a..r };
            raw_ops[range]
                .iter()
                .all(|op| {
                    !op_touches_or_shifts(op, &raw_ops[r].path)
                        && !op_touches_or_shifts(&raw_ops[r], &op.path)
                        && !move_from(op).is_some_and(|f| op_touches_or_shifts(&raw_ops[r], f))
                })
                .then_some((ci, r))
        });
        if let Some((ci, r)) = chosen {
            cands.remove(ci);
            let from = raw_ops[r].path.clone();
            (raw_ops[r].dead, raw_ops[a].data) = (true, RawData::Move(from));
        }
    }
}
