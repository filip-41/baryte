//! Sub-quadratic semantic & cross-format diff engine with Myers / Patience-Histogram LCS,
//! `O(N)` primary-key object-array matching, content-hash move detection, and RFC 6902 JSON Patch
//! serialization (`no_std + alloc`, `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::model::TreeTape;
use crate::model::columnar::hash::mix64;
use crate::ops::diff::{
    DiffError, DiffOp, DiffOptions, DiffValue, PatchError, decode_pointer, encode_pointer,
    parse_json_value, parse_rfc6901_index, write_diff_value_json, write_json_str,
};

const SMALL_ARRAY_CUTOFF: usize = 64;
const MAX_MYERS_WORK: usize = 1 << 22;
const MAX_HIST_SPLITS: usize = 16;
const HIST_BUCKET_CAP: usize = 64;
const DEFAULT_SEED: u64 = 0x9e37_79b9_7f4a_7c15;

/// Computes a sequential structural diff transforming `a` into `b` across any two [`TreeTape`]s
/// (enabling cross-format diffing across JSON, YAML, XML, etc.).
pub fn diff_tapes(
    a: &TreeTape<'_>,
    b: &TreeTape<'_>,
    opts: &DiffOptions<'_>,
) -> Result<Vec<DiffOp>, DiffError> {
    match (a.nodes().is_empty(), b.nodes().is_empty()) {
        (true, true) => Ok(Vec::new()),
        (true, false) => Ok(vec![DiffOp::Add {
            path: String::new(),
            value: DiffValue::from_tape(b, 0),
        }]),
        (false, true) => Ok(vec![DiffOp::Remove {
            path: String::new(),
        }]),
        (false, false) => {
            let va = DiffValue::from_tape(a, 0);
            let vb = DiffValue::from_tape(b, 0);
            diff_values(&va, &vb, opts)
        }
    }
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

    let mut out = Vec::with_capacity(ctx.raw_ops.len());
    for ro in ctx.raw_ops {
        if ro.dead {
            continue;
        }
        if let Some(cap) = opts.max_ops
            && out.len() >= cap
        {
            break;
        }
        out.push(ro.into_diff_op());
    }
    Ok(out)
}

/// Computes a sequential structural diff transforming [`ScalarValue`](crate::model::columnar::ScalarValue)
/// `a` into `b`.
#[cfg(feature = "__columnar")]
pub fn diff_scalars(
    a: &crate::model::columnar::ScalarValue,
    b: &crate::model::columnar::ScalarValue,
    opts: &DiffOptions<'_>,
) -> Result<Vec<DiffOp>, DiffError> {
    let va = DiffValue::from_scalar(a);
    let vb = DiffValue::from_scalar(b);
    diff_values(&va, &vb, opts)
}

/// Serializes a slice of [`DiffOp`]s into an RFC 6902 JSON Patch document string.
pub fn diff_to_json_patch(ops: &[DiffOp]) -> Result<String, DiffError> {
    let mut out = String::with_capacity(ops.len().saturating_mul(48) + 2);
    out.push('[');
    for (i, op) in ops.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"op\":\"");
        match op {
            DiffOp::Add { path, value } => {
                out.push_str("add\",\"path\":");
                write_json_str(path, &mut out);
                out.push_str(",\"value\":");
                write_diff_value_json(value, &mut out, 0)?;
            }
            DiffOp::Remove { path } => {
                out.push_str("remove\",\"path\":");
                write_json_str(path, &mut out);
            }
            DiffOp::Replace { path, value, .. } => {
                out.push_str("replace\",\"path\":");
                write_json_str(path, &mut out);
                out.push_str(",\"value\":");
                write_diff_value_json(value, &mut out, 0)?;
            }
            DiffOp::Move { from, path } => {
                out.push_str("move\",\"from\":");
                write_json_str(from, &mut out);
                out.push_str(",\"path\":");
                write_json_str(path, &mut out);
            }
            DiffOp::Copy { from, path } => {
                out.push_str("copy\",\"from\":");
                write_json_str(from, &mut out);
                out.push_str(",\"path\":");
                write_json_str(path, &mut out);
            }
            DiffOp::Test { path, value } => {
                out.push_str("test\",\"path\":");
                write_json_str(path, &mut out);
                out.push_str(",\"value\":");
                write_diff_value_json(value, &mut out, 0)?;
            }
        }
        out.push('}');
    }
    out.push(']');
    Ok(out)
}

/// Parses an RFC 6902 JSON Patch byte slice into a sequence of [`DiffOp`]s.
pub fn parse_json_patch(json: &[u8]) -> Result<Vec<DiffOp>, PatchError> {
    let root = parse_json_value(json)?;
    let DiffValue::Array(items) = root else {
        return Err(PatchError::InvalidPatchJson {
            message: String::from("RFC 6902 patch root must be a JSON array"),
        });
    };
    let mut ops = Vec::with_capacity(items.len());
    for (idx, item) in items.into_iter().enumerate() {
        let DiffValue::Object(fields) = item else {
            return Err(PatchError::InvalidPatchJson {
                message: format!("patch entry {idx} must be a JSON object"),
            });
        };
        let mut op_name: Option<String> = None;
        let mut path: Option<String> = None;
        let mut from: Option<String> = None;
        let mut value: Option<DiffValue> = None;
        for (k, v) in fields {
            match k.as_str() {
                "op" => match v {
                    DiffValue::String(s) => op_name = Some(s),
                    _ => {
                        return Err(PatchError::InvalidPatchJson {
                            message: format!("patch entry {idx}: \"op\" must be a string"),
                        });
                    }
                },
                "path" => match v {
                    DiffValue::String(s) => path = Some(s),
                    _ => {
                        return Err(PatchError::InvalidPatchJson {
                            message: format!("patch entry {idx}: \"path\" must be a string"),
                        });
                    }
                },
                "from" => match v {
                    DiffValue::String(s) => from = Some(s),
                    _ => {
                        return Err(PatchError::InvalidPatchJson {
                            message: format!("patch entry {idx}: \"from\" must be a string"),
                        });
                    }
                },
                "value" => value = Some(v),
                _ => {}
            }
        }
        let op_str = op_name.ok_or_else(|| PatchError::InvalidPatchJson {
            message: format!("patch entry {idx} missing \"op\""),
        })?;
        let path_str = path.ok_or_else(|| PatchError::InvalidPatchJson {
            message: format!("patch entry {idx} missing \"path\""),
        })?;
        let _ = decode_pointer(&path_str)?;
        let parsed = match op_str.as_str() {
            "add" => DiffOp::Add {
                path: path_str,
                value: value.ok_or_else(|| PatchError::InvalidPatchJson {
                    message: format!("patch entry {idx} \"add\" missing \"value\""),
                })?,
            },
            "remove" => DiffOp::Remove { path: path_str },
            "replace" => DiffOp::Replace {
                path: path_str,
                old_value: None,
                value: value.ok_or_else(|| PatchError::InvalidPatchJson {
                    message: format!("patch entry {idx} \"replace\" missing \"value\""),
                })?,
            },
            "move" => {
                let from_str = from.ok_or_else(|| PatchError::InvalidPatchJson {
                    message: format!("patch entry {idx} \"move\" missing \"from\""),
                })?;
                let _ = decode_pointer(&from_str)?;
                DiffOp::Move {
                    from: from_str,
                    path: path_str,
                }
            }
            "copy" => {
                let from_str = from.ok_or_else(|| PatchError::InvalidPatchJson {
                    message: format!("patch entry {idx} \"copy\" missing \"from\""),
                })?;
                let _ = decode_pointer(&from_str)?;
                DiffOp::Copy {
                    from: from_str,
                    path: path_str,
                }
            }
            "test" => DiffOp::Test {
                path: path_str,
                value: value.ok_or_else(|| PatchError::InvalidPatchJson {
                    message: format!("patch entry {idx} \"test\" missing \"value\""),
                })?,
            },
            other => {
                return Err(PatchError::InvalidPatchJson {
                    message: format!("patch entry {idx}: unknown op {other:?}"),
                });
            }
        };
        ops.push(parsed);
    }
    Ok(ops)
}

// ============================================================================
// Core recursive differ with raw-op staging for cross-container move detection
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RawOpKind {
    Add,
    Remove,
    Replace,
    Move,
}

#[derive(Debug, Clone)]
struct RawOp {
    kind: RawOpKind,
    path: Vec<String>,
    from: Vec<String>,
    old_val: Option<DiffValue>,
    new_val: Option<DiffValue>,
    hash: u64,
    dead: bool,
}

impl RawOp {
    fn into_diff_op(self) -> DiffOp {
        let path = encode_pointer(&self.path);
        match self.kind {
            RawOpKind::Add => DiffOp::Add {
                path,
                value: self.new_val.unwrap_or(DiffValue::Null),
            },
            RawOpKind::Remove => DiffOp::Remove { path },
            RawOpKind::Replace => DiffOp::Replace {
                path,
                old_value: self.old_val,
                value: self.new_val.unwrap_or(DiffValue::Null),
            },
            RawOpKind::Move => DiffOp::Move {
                from: encode_pointer(&self.from),
                path,
            },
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

impl<'a> DiffCtx<'a> {
    fn at_op_limit(&self) -> bool {
        if let Some(cap) = self.opts.max_ops {
            let headroom = if self.opts.detect_moves {
                cap.saturating_mul(2)
            } else {
                cap
            };
            self.raw_ops.len() >= headroom
        } else {
            false
        }
    }

    fn emit_add(&mut self, extra: Option<String>, val: &DiffValue) {
        if self.at_op_limit() {
            return;
        }
        let mut p = self.path.clone();
        if let Some(seg) = extra {
            p.push(seg);
        }
        let hash = if self.opts.detect_moves {
            val.content_hash(self.seed)
        } else {
            0
        };
        self.raw_ops.push(RawOp {
            kind: RawOpKind::Add,
            path: p,
            from: Vec::new(),
            old_val: None,
            new_val: Some(val.clone()),
            hash,
            dead: false,
        });
    }

    fn emit_remove(&mut self, extra: Option<String>, old: &DiffValue) {
        if self.at_op_limit() {
            return;
        }
        let mut p = self.path.clone();
        if let Some(seg) = extra {
            p.push(seg);
        }
        let hash = if self.opts.detect_moves {
            old.content_hash(self.seed)
        } else {
            0
        };
        self.raw_ops.push(RawOp {
            kind: RawOpKind::Remove,
            path: p,
            from: Vec::new(),
            old_val: Some(old.clone()),
            new_val: None,
            hash,
            dead: false,
        });
    }

    fn emit_replace(&mut self, old: &DiffValue, new: &DiffValue) {
        if self.at_op_limit() {
            return;
        }
        self.raw_ops.push(RawOp {
            kind: RawOpKind::Replace,
            path: self.path.clone(),
            from: Vec::new(),
            old_val: Some(old.clone()),
            new_val: Some(new.clone()),
            hash: 0,
            dead: false,
        });
    }

    fn emit_move(&mut self, from_seg: String, to_seg: String) {
        if self.at_op_limit() {
            return;
        }
        let mut from = self.path.clone();
        from.push(from_seg);
        let mut path = self.path.clone();
        path.push(to_seg);
        self.raw_ops.push(RawOp {
            kind: RawOpKind::Move,
            path,
            from,
            old_val: None,
            new_val: None,
            hash: 0,
            dead: false,
        });
    }

    fn diff_node(&mut self, a: &DiffValue, b: &DiffValue, depth: usize) -> Result<(), DiffError> {
        if depth > self.opts.max_depth {
            return Err(DiffError::DepthExceeded);
        }
        if self.at_op_limit() {
            return Ok(());
        }
        if a.kind_tag() != b.kind_tag() {
            self.emit_replace(a, b);
            return Ok(());
        }
        match (a, b) {
            (DiffValue::Object(oa), DiffValue::Object(ob)) => {
                if a.semantically_eq(b) {
                    return Ok(());
                }
                self.diff_objects(oa, ob, depth)
            }
            (DiffValue::Array(xs), DiffValue::Array(ys)) => {
                if a.semantically_eq(b) {
                    return Ok(());
                }
                self.diff_arrays(xs, ys, depth)
            }
            _ => {
                if !a.semantically_eq(b) {
                    self.emit_replace(a, b);
                }
                Ok(())
            }
        }
    }

    fn diff_objects(
        &mut self,
        oa: &[(String, DiffValue)],
        ob: &[(String, DiffValue)],
        depth: usize,
    ) -> Result<(), DiffError> {
        // Preserve deterministic key ordering: last-wins map for lookup, iterate `oa` then `ob`.
        let mut map_a: BTreeMap<&str, &DiffValue> = BTreeMap::new();
        for (k, v) in oa {
            map_a.insert(k.as_str(), v);
        }
        let mut map_b: BTreeMap<&str, &DiffValue> = BTreeMap::new();
        for (k, v) in ob {
            map_b.insert(k.as_str(), v);
        }

        let mut seen = alloc::collections::BTreeSet::new();
        for (k, _) in oa {
            if !seen.insert(k.as_str()) {
                continue;
            }
            let va = map_a[k.as_str()];
            match map_b.get(k.as_str()) {
                Some(vb) => {
                    self.path.push(k.clone());
                    self.diff_node(va, vb, depth + 1)?;
                    self.path.pop();
                }
                None => {
                    self.emit_remove(Some(k.clone()), va);
                }
            }
        }
        for (k, _) in ob {
            if !seen.insert(k.as_str()) {
                continue;
            }
            let vb = map_b[k.as_str()];
            self.emit_add(Some(k.clone()), vb);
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
                self.emit_add(Some(format!("{j}")), y);
            }
            return Ok(());
        }
        if ys.is_empty() {
            for x in xs {
                self.emit_remove(Some(String::from("0")), x);
            }
            return Ok(());
        }

        // 1. Try O(N) primary-key object-array matching if configured and applicable.
        if let Some(key_name) = self.opts.array_key
            && let Some(align) =
                try_keyed_align(xs, ys, key_name, self.seed, self.opts.detect_moves)
        {
            return self.emit_array_from_align(xs, ys, &align, depth, true);
        }

        // 2. General sub-quadratic sequence alignment (Myers + Patience/Histogram + moves).
        let hx: Vec<u64> = xs.iter().map(|v| v.content_hash(self.seed)).collect();
        let hy: Vec<u64> = ys.iter().map(|v| v.content_hash(self.seed)).collect();
        let mut align = SeqAlign::new(xs.len(), ys.len());

        // Trim identical prefix & suffix in O(N).
        let (mut x0, mut x1) = (0usize, xs.len());
        let (mut y0, mut y1) = (0usize, ys.len());
        while x0 < x1 && y0 < y1 && hx[x0] == hy[y0] && xs[x0].semantically_eq(&ys[y0]) {
            align.anchor(x0, y0, true);
            x0 += 1;
            y0 += 1;
        }
        while x0 < x1
            && y0 < y1
            && hx[x1 - 1] == hy[y1 - 1]
            && xs[x1 - 1].semantically_eq(&ys[y1 - 1])
        {
            x1 -= 1;
            y1 -= 1;
            align.anchor(x1, y1, true);
        }

        if x0 < x1 && y0 < y1 {
            let nx = x1 - x0;
            let ny = y1 - y0;
            let myers_cap = self.opts.max_myers_edits.max(1);
            let try_myers = (nx <= SMALL_ARRAY_CUTOFF && ny <= SMALL_ARRAY_CUTOFF)
                || nx.abs_diff(ny) <= myers_cap;
            let mut myers_done = false;
            if try_myers {
                let eff_cap = if nx <= SMALL_ARRAY_CUTOFF && ny <= SMALL_ARRAY_CUTOFF {
                    nx + ny
                } else {
                    myers_cap
                };
                if myers_align_span(
                    xs,
                    ys,
                    &hx,
                    &hy,
                    x0,
                    x1,
                    y0,
                    y1,
                    eff_cap,
                    &mut self.work,
                    &mut align,
                ) {
                    myers_done = true;
                }
            }
            if !myers_done {
                patience_histogram_align(
                    xs,
                    ys,
                    &hx,
                    &hy,
                    x0,
                    x1,
                    y0,
                    y1,
                    &mut self.work,
                    &mut align,
                );
            }
        }

        if self.opts.detect_moves {
            pair_intra_array_moves(xs, ys, &hx, &hy, &mut align);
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
            if let Some(target_i) = align.pair_x[j] {
                loop {
                    let cur_id = live.at(j);
                    if cur_id == target_i as i32 {
                        break;
                    }
                    if cur_id >= 0 && align.move_src[cur_id as usize].is_some() {
                        let target_pos = live.pos_of(target_i);
                        self.emit_move(format!("{target_pos}"), format!("{j}"));
                        live.move_item(target_pos, j);
                        break;
                    }
                    let rem_val = &xs[cur_id as usize];
                    self.emit_remove(Some(format!("{j}")), rem_val);
                    live.remove_at(j);
                }
                live.finalize_at(j);
                if !align.exact[j] {
                    self.path.push(format!("{j}"));
                    self.diff_node(&xs[target_i], y_val, depth + 1)?;
                    self.path.pop();
                }
            } else if let Some(src_i) = align.move_dst[j] {
                let pos = live.pos_of(src_i);
                if pos != j {
                    self.emit_move(format!("{pos}"), format!("{j}"));
                    live.move_item(pos, j);
                }
                live.finalize_at(j);
                if !align.exact[j] {
                    self.path.push(format!("{j}"));
                    self.diff_node(&xs[src_i], y_val, depth + 1)?;
                    self.path.pop();
                }
            } else {
                if !is_keyed && j < live.len() {
                    let cur_id = live.at(j);
                    if cur_id >= 0 {
                        let ci = cur_id as usize;
                        if align.pair_y[ci].is_none() && align.move_src[ci].is_none() {
                            live.finalize_at(j);
                            self.path.push(format!("{j}"));
                            self.diff_node(&xs[ci], y_val, depth + 1)?;
                            self.path.pop();
                            continue;
                        }
                    }
                }
                self.emit_add(Some(format!("{j}")), y_val);
                live.insert_finalized(j);
            }
        }

        while live.len() > ys.len() {
            let cur_id = live.at(ys.len());
            let rem_val = &xs[cur_id as usize];
            self.emit_remove(Some(format!("{}", ys.len())), rem_val);
            live.remove_at(ys.len());
        }

        Ok(())
    }
}

// ============================================================================
// Sequence Alignment: Primary-Key, Linear-Space Myers, Patience/Histogram, LIS
// ============================================================================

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
        self.pair_y[i] = Some(j);
        self.pair_x[j] = Some(i);
        self.exact[j] = exact;
    }
}

/// `O(N)` primary-key object-array alignment using open-addressing hash map + `O(M log M)` LIS.
/// Returns `None` if either array contains non-objects, missing/non-scalar keys, or duplicate keys.
fn try_keyed_align(
    xs: &[DiffValue],
    ys: &[DiffValue],
    key_name: &str,
    seed: u64,
    detect_moves: bool,
) -> Option<SeqAlign> {
    let mut keys_x: Vec<(&DiffValue, u64)> = Vec::with_capacity(xs.len());
    for x in xs {
        let kv = x.get_field(key_name)?;
        if !kv.is_scalar() {
            return None;
        }
        keys_x.push((kv, kv.content_hash(seed)));
    }
    let mut keys_y: Vec<(&DiffValue, u64)> = Vec::with_capacity(ys.len());
    for y in ys {
        let kv = y.get_field(key_name)?;
        if !kv.is_scalar() {
            return None;
        }
        keys_y.push((kv, kv.content_hash(seed)));
    }

    // Build O(N) open-addressing hash table over `keys_x`, checking uniqueness.
    let cap = (xs.len().saturating_mul(2).max(16)).next_power_of_two();
    let mask = cap - 1;
    let mut slots = vec![u32::MAX; cap];
    for (i, &(kv, h)) in keys_x.iter().enumerate() {
        let mut s = (h as usize) & mask;
        loop {
            let cur = slots[s];
            if cur == u32::MAX {
                slots[s] = i as u32;
                break;
            }
            if keys_x[cur as usize].1 == h && keys_x[cur as usize].0.semantically_eq(kv) {
                return None; // duplicate key in `xs`
            }
            s = (s + 1) & mask;
        }
    }

    // Verify uniqueness of `keys_y` and match each `y` against `xs`.
    let cap_y = (ys.len().saturating_mul(2).max(16)).next_power_of_two();
    let mask_y = cap_y - 1;
    let mut slots_y = vec![u32::MAX; cap_y];
    let mut matched_pairs: Vec<(usize, usize)> = Vec::new(); // (x_idx, y_idx) in ascending y_idx
    for (j, &(kv, h)) in keys_y.iter().enumerate() {
        let mut sy = (h as usize) & mask_y;
        loop {
            let cur = slots_y[sy];
            if cur == u32::MAX {
                slots_y[sy] = j as u32;
                break;
            }
            if keys_y[cur as usize].1 == h && keys_y[cur as usize].0.semantically_eq(kv) {
                return None; // duplicate key in `ys`
            }
            sy = (sy + 1) & mask_y;
        }
        let mut sx = (h as usize) & mask;
        loop {
            let cur = slots[sx];
            if cur == u32::MAX {
                break;
            }
            let i = cur as usize;
            if keys_x[i].1 == h && keys_x[i].0.semantically_eq(kv) {
                matched_pairs.push((i, j));
                break;
            }
            sx = (sx + 1) & mask;
        }
    }

    let mut align = SeqAlign::new(xs.len(), ys.len());
    if matched_pairs.is_empty() {
        return Some(align);
    }

    // Compute LIS over matched `x_idx` values to keep maximal in-order subsequence stationary.
    let x_seq: Vec<usize> = matched_pairs.iter().map(|&(i, _)| i).collect();
    let lis_pos = lis_indices(&x_seq);
    let mut in_lis = vec![false; matched_pairs.len()];
    for pos in lis_pos {
        in_lis[pos] = true;
        let (i, j) = matched_pairs[pos];
        let is_exact = xs[i].semantically_eq(&ys[j]);
        align.anchor(i, j, is_exact);
    }

    if detect_moves {
        for (idx, &(i, j)) in matched_pairs.iter().enumerate() {
            if !in_lis[idx] {
                align.move_src[i] = Some(j);
                align.move_dst[j] = Some(i);
                align.exact[j] = xs[i].semantically_eq(&ys[j]);
            }
        }
    }

    Some(align)
}

/// Computes indices into `seq` forming a longest strictly increasing subsequence in `O(M log M)`.
fn lis_indices(seq: &[usize]) -> Vec<usize> {
    if seq.is_empty() {
        return Vec::new();
    }
    let mut tails: Vec<usize> = Vec::new();
    let mut prev = vec![usize::MAX; seq.len()];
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
    let mut cur = *tails.last().unwrap();
    while cur != usize::MAX {
        out.push(cur);
        cur = prev[cur];
    }
    out.reverse();
    out
}

/// Linear-space Myers divide-and-conquer LCS over `(sx0..sx1, sy0..sy1)` bounded by `edit_cap`.
#[allow(clippy::too_many_arguments)]
fn myers_align_span(
    xs: &[DiffValue],
    ys: &[DiffValue],
    hx: &[u64],
    hy: &[u64],
    sx0: usize,
    sx1: usize,
    sy0: usize,
    sy1: usize,
    edit_cap: usize,
    work: &mut usize,
    align: &mut SeqAlign,
) -> bool {
    let nx = sx1 - sx0;
    let ny = sy1 - sy0;
    if *work == 0 || nx.abs_diff(ny) > edit_cap {
        return false;
    }
    if nx == 0 || ny == 0 {
        return true;
    }

    let max_d = edit_cap.min(nx + ny);
    let room = max_d.div_ceil(2) + 2;
    let stride = 2 * room + 1;
    let mut forward = vec![0usize; stride];
    let mut backward = vec![0usize; stride];
    let mut rem = vec![false; nx];
    let mut add = vec![false; ny];

    let mut stack = vec![(0usize, nx, 0usize, ny)];
    let mut found_edits = 0usize;

    while let Some((mut x0, mut x1, mut y0, mut y1)) = stack.pop() {
        while x0 < x1 && y0 < y1 && eq_elem(xs, ys, hx, hy, sx0 + x0, sy0 + y0, work) {
            x0 += 1;
            y0 += 1;
        }
        while x0 < x1 && y0 < y1 && eq_elem(xs, ys, hx, hy, sx0 + x1 - 1, sy0 + y1 - 1, work) {
            x1 -= 1;
            y1 -= 1;
        }
        if *work == 0 {
            return false;
        }
        if x0 == x1 {
            for flag in &mut add[y0..y1] {
                *flag = true;
            }
            found_edits += y1 - y0;
            if found_edits > max_d {
                return false;
            }
        } else if y0 == y1 {
            for flag in &mut rem[x0..x1] {
                *flag = true;
            }
            found_edits += x1 - x0;
            if found_edits > max_d {
                return false;
            }
        } else {
            let budget = (max_d - found_edits).min((x1 - x0) + (y1 - y0));
            if budget < 2 {
                return false;
            }
            let Some((mx, my)) = myers_middle_snake(
                xs,
                ys,
                hx,
                hy,
                sx0,
                sy0,
                x0,
                x1,
                y0,
                y1,
                budget,
                room,
                &mut forward,
                &mut backward,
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
            i += 1;
            j += 1;
        } else if rem[i] {
            i += 1;
        } else {
            j += 1;
        }
    }
    true
}

#[inline]
fn eq_elem(
    xs: &[DiffValue],
    ys: &[DiffValue],
    hx: &[u64],
    hy: &[u64],
    i: usize,
    j: usize,
    work: &mut usize,
) -> bool {
    if *work == 0 {
        return false;
    }
    *work -= 1;
    hx[i] == hy[j] && xs[i].semantically_eq(&ys[j])
}

#[allow(clippy::too_many_arguments)]
fn myers_middle_snake(
    xs: &[DiffValue],
    ys: &[DiffValue],
    hx: &[u64],
    hy: &[u64],
    sx0: usize,
    sy0: usize,
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
    budget: usize,
    at: usize,
    f: &mut [usize],
    b: &mut [usize],
    work: &mut usize,
) -> Option<(usize, usize)> {
    let n = x1 - x0;
    let m = y1 - y0;
    let delta = n as isize - m as isize;
    if delta.unsigned_abs() > budget || budget < 2 {
        return None;
    }
    let odd = (delta & 1) != 0;
    let most = (budget + usize::from(odd)) / 2;
    f[at + 1] = 0;
    b[at + 1] = 0;

    for d in 0..=most {
        if *work == 0 {
            return None;
        }
        let d_i = d as isize;
        let mut k = -d_i;
        while k <= d_i {
            let idx = (at as isize + k) as usize;
            let mut u = if k == -d_i || (k != d_i && f[idx - 1] < f[idx + 1]) {
                f[idx + 1]
            } else {
                f[idx - 1] + 1
            };
            let mut v = (u as isize - k) as usize;
            let (start_u, start_v) = (u, v);
            while u < n && v < m && eq_elem(xs, ys, hx, hy, sx0 + x0 + u, sy0 + y0 + v, work) {
                u += 1;
                v += 1;
            }
            if *work == 0 {
                return None;
            }
            f[idx] = u;
            if odd && k >= delta - (d_i - 1) && k <= delta + (d_i - 1) {
                let b_idx = (at as isize + delta - k) as usize;
                if u + b[b_idx] >= n {
                    return Some((x0 + start_u, y0 + start_v));
                }
            }
            k += 2;
        }

        let mut k = -d_i;
        while k <= d_i {
            let idx = (at as isize + k) as usize;
            let mut u = if k == -d_i || (k != d_i && b[idx - 1] < b[idx + 1]) {
                b[idx + 1]
            } else {
                b[idx - 1] + 1
            };
            let mut v = (u as isize - k) as usize;
            while u < n
                && v < m
                && eq_elem(xs, ys, hx, hy, sx0 + x1 - 1 - u, sy0 + y1 - 1 - v, work)
            {
                u += 1;
                v += 1;
            }
            if *work == 0 {
                return None;
            }
            b[idx] = u;
            if !odd && k >= delta - d_i && k <= delta + d_i {
                let f_idx = (at as isize + delta - k) as usize;
                if u + f[f_idx] >= n {
                    return Some((x1 - u, y1 - v));
                }
            }
            k += 2;
        }
    }
    None
}

#[derive(Debug, Clone, Copy)]
struct HistBucket {
    hash: u64,
    first_x: i32,
    first_y: i32,
    count_x: u32,
    count_y: u32,
}

impl Default for HistBucket {
    fn default() -> Self {
        Self {
            hash: 0,
            first_x: -1,
            first_y: -1,
            count_x: 0,
            count_y: 0,
        }
    }
}

/// `O(N log N)` Patience / Histogram LCS alignment for large/dense arrays.
#[allow(clippy::too_many_arguments)]
fn patience_histogram_align(
    xs: &[DiffValue],
    ys: &[DiffValue],
    hx: &[u64],
    hy: &[u64],
    init_x0: usize,
    init_x1: usize,
    init_y0: usize,
    init_y1: usize,
    work: &mut usize,
    align: &mut SeqAlign,
) {
    let mut spans = vec![(init_x0, init_x1, init_y0, init_y1, 0usize)];
    let mut next_x = vec![-1i32; xs.len()];
    let mut next_y = vec![-1i32; ys.len()];

    while let Some((mut sx0, mut sx1, mut sy0, mut sy1, hist_depth)) = spans.pop() {
        while sx0 < sx1 && sy0 < sy1 && eq_elem(xs, ys, hx, hy, sx0, sy0, work) {
            align.anchor(sx0, sy0, true);
            sx0 += 1;
            sy0 += 1;
        }
        while sx0 < sx1 && sy0 < sy1 && eq_elem(xs, ys, hx, hy, sx1 - 1, sy1 - 1, work) {
            sx1 -= 1;
            sy1 -= 1;
            align.anchor(sx1, sy1, true);
        }
        if *work == 0 {
            return;
        }
        let nx = sx1 - sx0;
        let ny = sy1 - sy0;
        if nx == 0 || ny == 0 {
            continue;
        }
        if nx <= SMALL_ARRAY_CUTOFF && ny <= SMALL_ARRAY_CUTOFF {
            let _ = myers_align_span(xs, ys, hx, hy, sx0, sx1, sy0, sy1, nx + ny, work, align);
            continue;
        }

        let cap = (nx.saturating_mul(2).max(16)).next_power_of_two();
        let mask = cap - 1;
        let mut buckets = vec![HistBucket::default(); cap];
        let mut used_slots = Vec::with_capacity(nx);

        // Insert `xs[sx0..sx1]` in reverse so `first_x` chains run in ascending index order.
        for p in (sx0..sx1).rev() {
            let h = hx[p];
            let mut sl = (h as usize) & mask;
            loop {
                let b = &mut buckets[sl];
                if b.count_x == 0 {
                    b.hash = h;
                    b.first_x = p as i32;
                    b.count_x = 1;
                    next_x[p] = -1;
                    used_slots.push(sl);
                    break;
                }
                if b.hash == h && xs[b.first_x as usize].semantically_eq(&xs[p]) {
                    next_x[p] = b.first_x;
                    b.first_x = p as i32;
                    b.count_x += 1;
                    break;
                }
                sl = (sl + 1) & mask;
            }
        }

        // Probe `ys[sy0..sy1]` in reverse so `first_y` chains run in ascending index order.
        let mut y_slot = vec![usize::MAX; ny];
        for q in (sy0..sy1).rev() {
            let h = hy[q];
            let mut sl = (h as usize) & mask;
            loop {
                let b = &mut buckets[sl];
                if b.count_x == 0 {
                    break;
                }
                if b.hash == h && xs[b.first_x as usize].semantically_eq(&ys[q]) {
                    next_y[q] = b.first_y;
                    b.first_y = q as i32;
                    b.count_y += 1;
                    y_slot[q - sy0] = sl;
                    break;
                }
                sl = (sl + 1) & mask;
            }
        }

        // 1. Patience step: unique-in-both elements + O(M log M) LIS.
        let mut cand_x = Vec::new();
        let mut cand_y = Vec::new();
        for q in sy0..sy1 {
            let sl = y_slot[q - sy0];
            if sl == usize::MAX {
                continue;
            }
            let b = &buckets[sl];
            if b.count_x == 1 && b.count_y == 1 {
                cand_x.push(b.first_x as usize);
                cand_y.push(q);
            }
        }

        if !cand_x.is_empty() {
            let lis = lis_indices(&cand_x);
            let mut prev_x = sx0;
            let mut prev_y = sy0;
            let base_len = spans.len();
            for k in lis {
                let (ax, ay) = (cand_x[k], cand_y[k]);
                align.anchor(ax, ay, true);
                if prev_x < ax && prev_y < ay {
                    spans.push((prev_x, ax, prev_y, ay, hist_depth));
                }
                prev_x = ax + 1;
                prev_y = ay + 1;
            }
            if prev_x < sx1 && prev_y < sy1 {
                spans.push((prev_x, sx1, prev_y, sy1, hist_depth));
            }
            spans[base_len..].reverse();
            continue;
        }

        // 2. Histogram fallback: split on the lowest-frequency common element.
        if hist_depth >= MAX_HIST_SPLITS {
            continue;
        }
        let mut best_slot = usize::MAX;
        let mut best_score = usize::MAX;
        for &sl in &used_slots {
            let b = &buckets[sl];
            if b.count_y == 0 || b.count_x as usize > HIST_BUCKET_CAP {
                continue;
            }
            let score = (b.count_x as usize) + (b.count_y as usize);
            if score < best_score {
                best_score = score;
                best_slot = sl;
            }
        }
        if best_slot == usize::MAX {
            continue;
        }
        let b = buckets[best_slot];
        let mut px = b.first_x;
        let mut py = b.first_y;
        let mut prev_x = sx0;
        let mut prev_y = sy0;
        let base_len = spans.len();
        while px >= 0 && py >= 0 {
            let (ax, ay) = (px as usize, py as usize);
            align.anchor(ax, ay, true);
            if prev_x < ax && prev_y < ay {
                spans.push((prev_x, ax, prev_y, ay, hist_depth + 1));
            }
            prev_x = ax + 1;
            prev_y = ay + 1;
            px = next_x[ax];
            py = next_y[ay];
        }
        if prev_x < sx1 && prev_y < sy1 {
            spans.push((prev_x, sx1, prev_y, sy1, hist_depth + 1));
        }
        spans[base_len..].reverse();
    }
}

/// Pairs unmatched equal elements across `xs` and `ys` as exact intra-array moves in `O(N)`.
fn pair_intra_array_moves(
    xs: &[DiffValue],
    ys: &[DiffValue],
    hx: &[u64],
    hy: &[u64],
    align: &mut SeqAlign,
) {
    let unmatched_x: Vec<usize> = (0..xs.len())
        .filter(|&i| align.pair_y[i].is_none())
        .collect();
    if unmatched_x.is_empty() {
        return;
    }

    let cap = (unmatched_x.len().saturating_mul(2).max(16)).next_power_of_two();
    let mask = cap - 1;
    let mut head = vec![-1i32; cap];
    let mut slot_hash = vec![0u64; cap];
    let mut next = vec![-1i32; xs.len()];

    for &i in unmatched_x.iter().rev() {
        let h = hx[i];
        let mut sl = (h as usize) & mask;
        loop {
            if head[sl] == -1 {
                slot_hash[sl] = h;
                head[sl] = i as i32;
                break;
            }
            if slot_hash[sl] == h && xs[head[sl] as usize].semantically_eq(&xs[i]) {
                next[i] = head[sl];
                head[sl] = i as i32;
                break;
            }
            sl = (sl + 1) & mask;
        }
    }

    for j in 0..ys.len() {
        if align.pair_x[j].is_some() {
            continue;
        }
        let h = hy[j];
        let mut sl = (h as usize) & mask;
        loop {
            let cur = head[sl];
            if cur == -1 {
                break;
            }
            let i = cur as usize;
            if slot_hash[sl] == h && xs[i].semantically_eq(&ys[j]) {
                head[sl] = next[i];
                align.move_src[i] = Some(j);
                align.move_dst[j] = Some(i);
                align.exact[j] = true;
                break;
            }
            sl = (sl + 1) & mask;
        }
    }
}

// ============================================================================
// Live array index tracker: O(log N) iterative implicit treap
// ============================================================================

const TREAP_NIL: i32 = -1;
const LIVE_FINALIZED: i32 = -1;

#[derive(Debug, Clone, Copy)]
struct TreapNode {
    left: i32,
    right: i32,
    parent: i32,
    size: i32,
    id: i32,
    prio: u32,
}

struct LiveSeq {
    nodes: Vec<TreapNode>,
    node_of: Vec<i32>,
    root: i32,
    total: usize,
}

impl LiveSeq {
    fn new(n: usize, extra_cap: usize) -> Self {
        let mut nodes = Vec::with_capacity(n + extra_cap);
        let mut node_of = vec![TREAP_NIL; n];
        let mut root = TREAP_NIL;
        let mut last = TREAP_NIL;
        for (i, slot) in node_of.iter_mut().enumerate() {
            let u = i as i32;
            *slot = u;
            nodes.push(TreapNode {
                left: TREAP_NIL,
                right: TREAP_NIL,
                parent: TREAP_NIL,
                size: 1,
                id: u,
                prio: treap_prio(u),
            });
            let mut prev = TREAP_NIL;
            while last >= 0 && nodes[last as usize].prio < nodes[u as usize].prio {
                treap_pull(&mut nodes, last);
                prev = last;
                last = nodes[last as usize].parent;
            }
            nodes[u as usize].left = prev;
            if prev >= 0 {
                nodes[prev as usize].parent = u;
            }
            nodes[u as usize].parent = last;
            if last >= 0 {
                nodes[last as usize].right = u;
            } else {
                root = u;
            }
            last = u;
        }
        let mut p = last;
        while p >= 0 {
            treap_pull(&mut nodes, p);
            p = nodes[p as usize].parent;
        }
        Self {
            nodes,
            node_of,
            root,
            total: n,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.total
    }

    fn at(&self, pos: usize) -> i32 {
        let u = treap_at(&self.nodes, self.root, pos);
        self.nodes[u as usize].id
    }

    fn pos_of(&self, id: usize) -> usize {
        let mut u = self.node_of[id];
        if u < 0 {
            return self.total;
        }
        let mut pos = treap_sz(&self.nodes, self.nodes[u as usize].left) as usize;
        while self.nodes[u as usize].parent >= 0 {
            let p = self.nodes[u as usize].parent;
            if self.nodes[p as usize].right == u {
                pos += treap_sz(&self.nodes, self.nodes[p as usize].left) as usize + 1;
            }
            u = p;
        }
        pos
    }

    fn finalize_at(&mut self, pos: usize) {
        let u = treap_at(&self.nodes, self.root, pos);
        let old = self.nodes[u as usize].id;
        if old >= 0 {
            self.node_of[old as usize] = TREAP_NIL;
        }
        self.nodes[u as usize].id = LIVE_FINALIZED;
    }

    fn remove_at(&mut self, pos: usize) {
        self.total -= 1;
        let mid = treap_extract(&mut self.nodes, &mut self.root, pos);
        if mid >= 0 {
            let old = self.nodes[mid as usize].id;
            if old >= 0 {
                self.node_of[old as usize] = TREAP_NIL;
            }
        }
    }

    fn insert_finalized(&mut self, pos: usize) {
        let u = self.nodes.len() as i32;
        self.nodes.push(TreapNode {
            left: TREAP_NIL,
            right: TREAP_NIL,
            parent: TREAP_NIL,
            size: 1,
            id: LIVE_FINALIZED,
            prio: treap_prio(u),
        });
        let (left, right) = treap_split(&mut self.nodes, self.root, pos);
        let merged_left = treap_merge(&mut self.nodes, left, u);
        self.root = treap_merge(&mut self.nodes, merged_left, right);
        self.total += 1;
    }

    fn move_item(&mut self, from_pos: usize, to_pos: usize) {
        let mid = treap_extract(&mut self.nodes, &mut self.root, from_pos);
        let (l2, r2) = treap_split(&mut self.nodes, self.root, to_pos);
        let ml = treap_merge(&mut self.nodes, l2, mid);
        self.root = treap_merge(&mut self.nodes, ml, r2);
    }
}

#[inline]
const fn treap_prio(u: i32) -> u32 {
    (mix64((u as u64).wrapping_add(0x9e37_79b9_7f4a_7c15)) >> 32) as u32
}

#[inline]
fn treap_sz(nodes: &[TreapNode], u: i32) -> i32 {
    if u >= 0 { nodes[u as usize].size } else { 0 }
}

#[inline]
fn treap_pull(nodes: &mut [TreapNode], u: i32) {
    let l = nodes[u as usize].left;
    let r = nodes[u as usize].right;
    nodes[u as usize].size = 1 + treap_sz(nodes, l) + treap_sz(nodes, r);
}

fn treap_at(nodes: &[TreapNode], mut cur: i32, pos: usize) -> i32 {
    let mut rem = pos as i32;
    while cur >= 0 {
        let lsz = treap_sz(nodes, nodes[cur as usize].left);
        if rem < lsz {
            cur = nodes[cur as usize].left;
        } else if rem == lsz {
            return cur;
        } else {
            rem -= lsz + 1;
            cur = nodes[cur as usize].right;
        }
    }
    TREAP_NIL
}

fn treap_split(nodes: &mut [TreapNode], root: i32, k: usize) -> (i32, i32) {
    let mut l_chain = Vec::new();
    let mut r_chain = Vec::new();
    let mut cur = root;
    let mut rem = k as i32;
    while cur >= 0 {
        let lsz = treap_sz(nodes, nodes[cur as usize].left);
        if rem <= lsz {
            r_chain.push(cur);
            cur = nodes[cur as usize].left;
        } else {
            rem -= lsz + 1;
            l_chain.push(cur);
            cur = nodes[cur as usize].right;
        }
    }
    let l_root = link_split_chain(nodes, &l_chain, true);
    let r_root = link_split_chain(nodes, &r_chain, false);
    (l_root, r_root)
}

fn link_split_chain(nodes: &mut [TreapNode], chain: &[i32], go_right: bool) -> i32 {
    if chain.is_empty() {
        return TREAP_NIL;
    }
    let mut child = TREAP_NIL;
    for &u in chain.iter().rev() {
        if go_right {
            nodes[u as usize].right = child;
        } else {
            nodes[u as usize].left = child;
        }
        if child >= 0 {
            nodes[child as usize].parent = u;
        }
        treap_pull(nodes, u);
        child = u;
    }
    nodes[child as usize].parent = TREAP_NIL;
    child
}

fn treap_merge(nodes: &mut [TreapNode], mut a: i32, mut b: i32) -> i32 {
    let mut chain: Vec<(i32, bool)> = Vec::new();
    while a >= 0 && b >= 0 {
        if nodes[a as usize].prio >= nodes[b as usize].prio {
            chain.push((a, true));
            a = nodes[a as usize].right;
        } else {
            chain.push((b, false));
            b = nodes[b as usize].left;
        }
    }
    let mut child = if a >= 0 { a } else { b };
    for &(u, went_right) in chain.iter().rev() {
        if went_right {
            nodes[u as usize].right = child;
        } else {
            nodes[u as usize].left = child;
        }
        if child >= 0 {
            nodes[child as usize].parent = u;
        }
        treap_pull(nodes, u);
        child = u;
    }
    if child >= 0 {
        nodes[child as usize].parent = TREAP_NIL;
    }
    child
}

fn treap_extract(nodes: &mut [TreapNode], root: &mut i32, pos: usize) -> i32 {
    let (left, rest) = treap_split(nodes, *root, pos);
    let (mid, right) = treap_split(nodes, rest, 1);
    *root = treap_merge(nodes, left, right);
    if mid >= 0 {
        nodes[mid as usize].parent = TREAP_NIL;
        nodes[mid as usize].left = TREAP_NIL;
        nodes[mid as usize].right = TREAP_NIL;
        nodes[mid as usize].size = 1;
    }
    mid
}

// ============================================================================
// Safe cross-container move collapsing
// ============================================================================

fn path_is_prefix(prefix: &[String], full: &[String]) -> bool {
    full.len() >= prefix.len() && full[..prefix.len()] == *prefix
}

fn paths_overlap(a: &[String], b: &[String]) -> bool {
    path_is_prefix(a, b) || path_is_prefix(b, a)
}

fn op_touches_or_shifts(op: &RawOp, target: &[String]) -> bool {
    if op.dead {
        return false;
    }
    if paths_overlap(&op.path, target) {
        return true;
    }
    if op.kind == RawOpKind::Move && paths_overlap(&op.from, target) {
        return true;
    }
    // Check if an array length mutation shifts any indexed ancestor of `target`.
    let mutates_len = matches!(
        op.kind,
        RawOpKind::Add | RawOpKind::Remove | RawOpKind::Move
    );
    if !mutates_len {
        return false;
    }
    for depth in 0..target.len() {
        if parse_rfc6901_index(&target[depth]).is_some() {
            let arr_prefix = &target[..depth];
            if op.path.len() == depth + 1 && path_is_prefix(arr_prefix, &op.path) {
                return true;
            }
            if op.kind == RawOpKind::Move
                && op.from.len() == depth + 1
                && path_is_prefix(arr_prefix, &op.from)
            {
                return true;
            }
        }
    }
    false
}

fn collapse_cross_moves(raw_ops: &mut [RawOp]) {
    // Group non-dead Remove ops by hash.
    let mut rem_by_hash: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
    for (idx, op) in raw_ops.iter().enumerate() {
        if !op.dead && op.kind == RawOpKind::Remove && !op.path.is_empty() {
            rem_by_hash.entry(op.hash).or_default().push(idx);
        }
    }
    if rem_by_hash.is_empty() {
        return;
    }

    for a in 0..raw_ops.len() {
        if raw_ops[a].dead || raw_ops[a].kind != RawOpKind::Add || raw_ops[a].path.is_empty() {
            continue;
        }
        let h = raw_ops[a].hash;
        let Some(candidates) = rem_by_hash.get_mut(&h) else {
            continue;
        };
        let mut chosen_pos = None;
        for (ci, &r) in candidates.iter().enumerate() {
            if raw_ops[r].dead {
                continue;
            }
            let Some(ref old_v) = raw_ops[r].old_val else {
                continue;
            };
            let Some(ref new_v) = raw_ops[a].new_val else {
                continue;
            };
            if !old_v.semantically_eq(new_v) {
                continue;
            }
            // RFC 6902 forbids moving a value into a proper child of itself.
            if path_is_prefix(&raw_ops[r].path, &raw_ops[a].path) {
                continue;
            }
            // Only collapse cross-container moves when `rem_path`'s parent is an object key
            // (so deferring or advancing removal never shifts intervening array indices).
            let rem_is_arr_elem = raw_ops[r]
                .path
                .last()
                .is_some_and(|s| parse_rfc6901_index(s).is_some());
            let (lo, hi) = if r < a { (r + 1, a) } else { (a + 1, r) };
            let mut safe = true;
            if rem_is_arr_elem && lo < hi {
                let rem_parent = &raw_ops[r].path[..raw_ops[r].path.len() - 1];
                for op in &raw_ops[lo..hi] {
                    if !op.dead
                        && (path_is_prefix(rem_parent, &op.path)
                            || (op.kind == RawOpKind::Move && path_is_prefix(rem_parent, &op.from)))
                    {
                        safe = false;
                        break;
                    }
                }
            }
            if safe {
                for op in &raw_ops[lo..hi] {
                    if op_touches_or_shifts(op, &raw_ops[r].path) {
                        safe = false;
                        break;
                    }
                }
            }
            if safe {
                chosen_pos = Some((ci, r));
                break;
            }
        }
        if let Some((ci, r)) = chosen_pos {
            candidates.remove(ci);
            let from_path = raw_ops[r].path.clone();
            raw_ops[r].dead = true;
            raw_ops[a].kind = RawOpKind::Move;
            raw_ops[a].from = from_path;
            raw_ops[a].new_val = None;
        }
    }
}
