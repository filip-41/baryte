//! Streaming Minimum Description Length (MDL) schema inferrer (`#![no_std] + alloc`).
//! Accumulates an associative, commutative `PathStats` monoid over JSON/NDJSON (`DemandSink`),
//! `TreeTape`, and `VectorBatch` under a 4,096-path / 19.84 MiB memory ceiling.
#![forbid(unsafe_code)]
use super::ir::{
    ArraySpec, Decimal128, NodeKind, NumSpec, ObjectSpec, PropEntry, SchemaDoc, SchemaLiteral,
    SchemaNodeId, SchemaType as ST, StrSpec, StringFormat, WhiteSpaceMode,
};
use super::validate::{ValidateOptions, ValidateScratch, validate_json_bytes};
use super::{SchemaDialect, SchemaError};
use crate::formats::json;
use crate::host::SplitMix64;
use crate::model::columnar::hash::{hash_bytes, mix64};
#[cfg(feature = "__columnar")]
use crate::model::columnar::{ColumnData, ColumnVector, VectorBatch};
use crate::model::sketches::{DdSketch, FlatKll, KLL_DEFAULT_K, UltraLogLog, f64_kll_key};
#[cfg(feature = "__columnar")]
use crate::model::value_view::ValueView;
use crate::model::{
    DemandSink, NodeKind as TapeKind, NodeRole, SinkAction, TreeTape, node_flags as tape_flags,
    unescape_json_string,
};
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
/// Default maximum active paths tracked before collapsing tail keys into dynamic maps.
pub const DEFAULT_MAX_ACTIVE_PATHS: usize = 4_096;
/// Default memory budget in bytes (`19.84 MiB`).
pub const DEFAULT_MAX_BYTES: usize = 19_840_000;
/// Default deterministic PRNG seed (`"WURY"`).
pub const DEFAULT_INFER_SEED: u64 = 0x57_55_52_59;
const W_ENUM: u16 = 1 << 0;
const W_FMT: u16 = 1 << 1;
const W_BND: u16 = 1 << 2;
const W_TUP: u16 = 1 << 3;
const W_UNI: u16 = 1 << 4;
const W_MAP: u16 = 1 << 5;
const W_REQ: u16 = 1 << 6;
const W_TYP: u16 = 1 << 7;
const F_TOPK_OVF: u16 = 1 << 8;
const F_PROP_OVF: u16 = 1 << 9;
const F_SHAPE_OVF: u16 = 1 << 10;
const MAX_DEPTH: usize = 64;
const KT: [ST; 7] = [
    ST::NULL,
    ST::BOOL,
    ST::SEMANTIC_INT,
    ST::JSON_NUM,
    ST::STRING,
    ST::ARRAY,
    ST::OBJECT,
];
use StringFormat as F;
const FMTS: [F; 7] = [
    F::Uuid,
    F::DateTime,
    F::Date,
    F::Ipv4,
    F::Ipv6,
    F::Email,
    F::Uri,
];
type Res = Result<SchemaNodeId, SchemaError>;
type PathKey = Vec<PathSeg>;
/// Configuration options controlling streaming MDL schema inference.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct InferOptions {
    /// Maximum active paths tracked before collapsing excess object keys into dynamic maps.
    pub max_active_paths: usize,
    /// Soft memory ceiling in bytes across all tracked path statistics.
    pub max_bytes: usize,
    /// Maximum Good-Turing unseen mass (`f1 / N`) permitted to emit a closed `enum`.
    pub enum_good_turing_max: f64,
    /// Maximum distinct string values tracked by `SpaceSaving` for closed `enum` synthesis.
    pub max_enum_values: usize,
    /// Maximum distinct object key-set shape clusters retained per object path.
    pub max_shape_clusters: usize,
    /// Deterministic PRNG seed for reservoir sampling and KLL sketch compaction.
    pub seed: u64,
    /// Whether two-pass validation-driven widening is requested.
    pub two_pass: bool,
    /// Whether to infer RFC string formats (`date-time`, `date`, `uuid`, `email`, `uri`, `ipv4`, `ipv6`).
    pub detect_formats: bool,
    /// Whether to collapse high-churn key objects into dynamic maps (`additionalProperties`).
    pub detect_maps: bool,
}
impl Default for InferOptions {
    #[inline]
    fn default() -> Self {
        Self {
            max_active_paths: DEFAULT_MAX_ACTIVE_PATHS,
            max_bytes: DEFAULT_MAX_BYTES,
            enum_good_turing_max: 0.10,
            max_enum_values: 64,
            max_shape_clusters: 32,
            seed: DEFAULT_INFER_SEED,
            two_pass: false,
            detect_formats: true,
            detect_maps: true,
        }
    }
}
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum PathSeg {
    Prop(String),
    Elem,
    TupleIdx(usize),
    MapVal,
}
fn child_path(base: &[PathSeg], seg: PathSeg) -> PathKey {
    let mut v = Vec::new();
    let _ = v.try_reserve(base.len().saturating_add(1));
    v.extend_from_slice(base);
    v.push(seg);
    v
}
#[derive(Debug, Clone, PartialEq, Eq)]
struct ShapeCluster {
    key_counts: BTreeMap<String, u64>,
    count: u64,
    const_strs: BTreeMap<String, Option<String>>,
}
fn sort_shapes(v: &mut [ShapeCluster]) {
    v.sort_by(|a, b| {
        b.count
            .cmp(&a.count)
            .then_with(|| a.key_counts.keys().cmp(b.key_counts.keys()))
    });
}
impl ShapeCluster {
    fn from_obs(props: BTreeMap<String, Option<String>>) -> Self {
        let (mut key_counts, mut const_strs) = (BTreeMap::new(), BTreeMap::new());
        for (k, v) in props {
            if v.is_some() && const_strs.len() < 16 {
                const_strs.insert(k.clone(), v);
            }
            key_counts.insert(k, 1);
        }
        Self {
            key_counts,
            count: 1,
            const_strs,
        }
    }
    fn merge_with(&mut self, o: &Self) {
        self.count = self.count.saturating_add(o.count);
        for (k, &c) in &o.key_counts {
            *self.key_counts.entry(k.clone()).or_insert(0) += c;
        }
        for (k, s) in &mut self.const_strs {
            if o.const_strs.get(k).and_then(Option::as_deref) != s.as_deref() {
                *s = None;
            }
        }
        for k in o.const_strs.keys() {
            if self.const_strs.len() < 16 {
                self.const_strs.entry(k.clone()).or_insert(None);
            }
        }
    }
}
#[derive(Copy, Clone)]
enum ObsScalar<'a> {
    Null,
    Bool,
    Int(i128),
    Float(f64),
    Str(&'a str),
}
fn fold_pair<T: Copy>(
    dst: &mut Option<(T, T)>,
    src: Option<(T, T)>,
    mn: fn(T, T) -> T,
    mx: fn(T, T) -> T,
) {
    if let Some((a, b)) = src {
        *dst = Some(dst.map_or((a, b), |(x, y)| (mn(x, a), mx(y, b))));
    }
}
/// Associative & commutative streaming MDL summary monoid for a single structural path.
#[derive(Debug, Clone)]
pub struct PathStats {
    /// Total value observations recorded at this path.
    pub total_count: u64,
    /// Per-JSON-kind observation counts: `[null, bool, int, float, string, array, object]`.
    pub type_counts: [u64; 7],
    /// Exact `(min, max)` integer bounds observed (when `type_counts[2] > 0`).
    pub int_bounds: Option<(i128, i128)>,
    /// Numeric `(min, max)` bounds observed across ints and floats.
    pub num_bounds: Option<(f64, f64)>,
    num_kll: Option<FlatKll<f64>>,
    num_dd: Option<DdSketch>,
    lens: [(u32, u32); 3],
    total_str_chars: u64,
    str_ull: UltraLogLog,
    str_top_k: BTreeMap<String, u64>,
    enum_cap: usize,
    format_mask: u16,
    str_reservoir: Vec<String>,
    arr_pos_types: Vec<ST>,
    prop_presence: BTreeMap<String, u64>,
    shapes: Vec<ShapeCluster>,
    shape_cap: usize,
    flags: u16,
}
impl PathStats {
    /// Creates an empty [`PathStats`] monoid identity element configured by `opts`.
    #[must_use]
    pub fn new(opts: &InferOptions) -> Self {
        Self {
            total_count: 0,
            type_counts: [0; 7],
            int_bounds: None,
            num_bounds: None,
            num_kll: None,
            num_dd: None,
            lens: [(u32::MAX, 0); 3],
            total_str_chars: 0,
            str_ull: UltraLogLog::with_precision(8),
            str_top_k: BTreeMap::new(),
            enum_cap: opts.max_enum_values.max(1),
            format_mask: 0x7F,
            str_reservoir: Vec::new(),
            arr_pos_types: Vec::new(),
            prop_presence: BTreeMap::new(),
            shapes: Vec::new(),
            shape_cap: opts.max_shape_clusters.max(1),
            flags: 0,
        }
    }
    /// Returns the estimated distinct string cardinality from the embedded [`UltraLogLog`] sketch.
    #[must_use]
    pub fn estimated_distinct_strings(&self) -> f64 {
        if self.type_counts[4] == 0 {
            0.0
        } else if (self.flags & F_TOPK_OVF) == 0 {
            self.str_top_k.len() as f64
        } else {
            self.str_ull.estimate()
        }
    }
    /// Returns the approximate numeric quantile `q in [0.0, 1.0]` from the embedded sketches.
    #[must_use]
    pub fn numeric_quantile(&self, q: f64) -> Option<f64> {
        self.num_dd
            .as_ref()
            .filter(|d| d.count() > 0)
            .and_then(|d| d.quantile(q))
            .or_else(|| self.num_kll.as_ref().map(|k| k.quantile(q, f64_kll_key)))
    }
    /// Returns an estimate of heap bytes occupied by this [`PathStats`] node.
    #[must_use]
    pub fn estimated_bytes(&self) -> usize {
        core::mem::size_of::<Self>()
            + self.str_ull.estimated_bytes()
            + self.num_kll.as_ref().map_or(0, FlatKll::estimated_bytes)
            + self.num_dd.as_ref().map_or(0, DdSketch::estimated_bytes)
            + self.str_top_k.len() * 64
            + self.str_reservoir.len() * 48
            + self.prop_presence.len() * 56
            + self.shapes.len() * 160
    }
    fn record_num(&mut self, v: f64, rng: &mut SplitMix64) {
        if !v.is_finite() {
            return;
        }
        fold_pair(&mut self.num_bounds, Some((v, v)), f64::min, f64::max);
        let mut r = rng.next_word();
        match &mut self.num_kll {
            None => self.num_kll = Some(FlatKll::from_first(v)),
            Some(k) => k.update(v, 64.min(KLL_DEFAULT_K), &mut r, f64_kll_key),
        }
        self.num_dd
            .get_or_insert_with(|| DdSketch::new(0.01))
            .update(v);
    }
    fn evict_top_k_min(&mut self) -> Option<u64> {
        let (k, v) = self
            .str_top_k
            .iter()
            .min_by(|(ka, ca), (kb, cb)| ca.cmp(cb).then_with(|| kb.cmp(ka)))
            .map(|(k, &v)| (k.clone(), v))?;
        self.str_top_k.remove(&k);
        Some(v)
    }
    fn observe_scalar(&mut self, val: ObsScalar<'_>, det_fmt: bool, rng: &mut SplitMix64) {
        self.total_count = self.total_count.saturating_add(1);
        match val {
            ObsScalar::Null => self.type_counts[0] += 1,
            ObsScalar::Bool => self.type_counts[1] += 1,
            ObsScalar::Int(v) => {
                self.type_counts[2] += 1;
                fold_pair(&mut self.int_bounds, Some((v, v)), i128::min, i128::max);
                self.record_num(v as f64, rng);
            }
            ObsScalar::Float(v) => {
                self.type_counts[3] += 1;
                self.record_num(v, rng);
            }
            ObsScalar::Str(s) => {
                let n = self.type_counts[4].saturating_add(1);
                self.type_counts[4] = n;
                let cl = u32::try_from(s.chars().count()).unwrap_or(u32::MAX);
                self.lens[0] = (self.lens[0].0.min(cl), self.lens[0].1.max(cl));
                self.total_str_chars = self.total_str_chars.saturating_add(u64::from(cl));
                let h = hash_bytes(s.as_bytes(), 0x517c_c1b7_2722_0a95);
                self.str_ull.insert_hash(h);
                if s.len() > 256 {
                    self.flags |= F_TOPK_OVF;
                } else if let Some(c) = self.str_top_k.get_mut(s) {
                    *c = c.saturating_add(1);
                } else if self.str_top_k.len() < self.enum_cap {
                    self.str_top_k.insert(s.into(), 1);
                } else {
                    self.flags |= F_TOPK_OVF;
                    if let Some(vc) = self.evict_top_k_min() {
                        self.str_top_k.insert(s.into(), vc.saturating_add(1));
                    }
                }
                if det_fmt && self.format_mask != 0 {
                    self.format_mask &= detect_formats(s);
                }
                if s.len() <= 128 {
                    let slot = (rng.next_word() % n) as usize;
                    if self.str_reservoir.len() < 16 {
                        self.str_reservoir.push(s.into());
                    } else if slot < 16 {
                        self.str_reservoir[slot] = s.into();
                    }
                }
            }
        }
    }
    fn merge_pos(&mut self, src: &[ST]) {
        let need = src.len().saturating_sub(self.arr_pos_types.len());
        if need > 0 && self.arr_pos_types.try_reserve(need).is_ok() {
            self.arr_pos_types.resize(src.len(), ST::EMPTY);
        }
        for (d, &t) in self.arr_pos_types.iter_mut().zip(src) {
            *d = d.union(t);
        }
    }
    fn add_prop(&mut self, k: &str, c: u64) {
        if let Some(sc) = self.prop_presence.get_mut(k) {
            *sc = sc.saturating_add(c);
        } else if self.prop_presence.len() < 256 {
            self.prop_presence.insert(k.into(), c);
        } else {
            self.flags |= F_PROP_OVF;
        }
    }
    fn add_shape(&mut self, cl: ShapeCluster) {
        if let Some(s) = self.shapes.iter_mut().find(|c| {
            c.key_counts.len() == cl.key_counts.len()
                && c.key_counts.keys().eq(cl.key_counts.keys())
        }) {
            s.merge_with(&cl);
        } else {
            self.shapes.push(cl);
        }
        sort_shapes(&mut self.shapes);
        if self.shapes.len() > self.shape_cap {
            self.flags |= F_SHAPE_OVF;
            self.shapes.truncate(self.shape_cap);
        }
    }
    /// Associatively and commutatively merges `other` into `self`.
    pub fn merge(&mut self, other: &Self, seed: u64) {
        self.flags |= other.flags;
        if other.total_count == 0 {
            return;
        }
        self.total_count = self.total_count.saturating_add(other.total_count);
        for i in 0..7 {
            self.type_counts[i] = self.type_counts[i].saturating_add(other.type_counts[i]);
        }
        fold_pair(&mut self.int_bounds, other.int_bounds, i128::min, i128::max);
        fold_pair(&mut self.num_bounds, other.num_bounds, f64::min, f64::max);
        let mut r = mix64(seed ^ self.total_count);
        match (&mut self.num_kll, &other.num_kll) {
            (None, Some(b)) => self.num_kll = Some(b.clone()),
            (Some(a), Some(b)) => a.merge(b, 64.min(KLL_DEFAULT_K), &mut r, f64_kll_key),
            _ => {}
        }
        match (&mut self.num_dd, &other.num_dd) {
            (None, Some(b)) => self.num_dd = Some(b.clone()),
            (Some(a), Some(b)) => a.merge(b),
            _ => {}
        }
        for i in 0..3 {
            self.lens[i] = (
                self.lens[i].0.min(other.lens[i].0),
                self.lens[i].1.max(other.lens[i].1),
            );
        }
        self.total_str_chars = self.total_str_chars.saturating_add(other.total_str_chars);
        self.str_ull.merge(&other.str_ull);
        self.enum_cap = self.enum_cap.max(other.enum_cap);
        self.shape_cap = self.shape_cap.max(other.shape_cap);
        self.format_mask &= other.format_mask;
        for (k, &c) in &other.str_top_k {
            *self.str_top_k.entry(k.clone()).or_insert(0) += c;
        }
        while self.str_top_k.len() > self.enum_cap {
            self.flags |= F_TOPK_OVF;
            self.evict_top_k_min();
        }
        self.str_reservoir
            .extend(other.str_reservoir.iter().cloned());
        self.str_reservoir.sort();
        self.str_reservoir.dedup();
        self.str_reservoir.truncate(16);
        self.merge_pos(&other.arr_pos_types);
        for (k, &c) in &other.prop_presence {
            self.add_prop(k, c);
        }
        for cl in &other.shapes {
            self.add_shape(cl.clone());
        }
    }
}
/// Streaming MDL schema inferrer accumulating mergeable [`PathStats`] across documents and chunks.
#[derive(Debug, Clone)]
pub struct SchemaInferrer {
    opts: InferOptions,
    paths: BTreeMap<PathKey, PathStats>,
    rng: SplitMix64,
    estimated_bytes: usize,
    collapsed_paths: u64,
}
impl Default for SchemaInferrer {
    fn default() -> Self {
        Self::new(InferOptions::default())
    }
}
impl SchemaInferrer {
    /// Creates a new [`SchemaInferrer`] configured with `opts`.
    #[must_use]
    pub fn new(opts: InferOptions) -> Self {
        let st = PathStats::new(&opts);
        let (estimated_bytes, rng) = (st.estimated_bytes(), SplitMix64::new(opts.seed));
        let paths = BTreeMap::from([(PathKey::new(), st)]);
        Self {
            opts,
            paths,
            rng,
            estimated_bytes,
            collapsed_paths: 0,
        }
    }
    /// Returns the number of currently tracked distinct structural paths.
    #[must_use]
    pub fn active_path_count(&self) -> usize {
        self.paths.len()
    }
    /// Returns the approximate heap memory usage in bytes across all tracked paths.
    #[must_use]
    pub fn estimated_bytes(&self) -> usize {
        self.estimated_bytes
    }
    /// Returns the number of paths collapsed into wildcard map entries due to budget ceilings.
    #[must_use]
    pub const fn collapsed_path_count(&self) -> u64 {
        self.collapsed_paths
    }
    /// Looks up [`PathStats`] by canonical pointer path (e.g. `""`, `"/a/b"`, `"/items/*"`).
    #[must_use]
    pub fn path_stats(&self, path: &str) -> Option<&PathStats> {
        let key: PathKey = parse_ptr_segs(path)
            .into_iter()
            .map(|r| match r.as_str() {
                "*" => PathSeg::Elem,
                "{*}" => PathSeg::MapVal,
                s if s.starts_with('[') && s.ends_with(']') => s[1..s.len() - 1]
                    .parse()
                    .map_or(PathSeg::Prop(r), PathSeg::TupleIdx),
                _ => PathSeg::Prop(r),
            })
            .collect();
        self.paths.get(&key)
    }
    fn ensure_path(&mut self, key: PathKey) -> PathKey {
        if !self.paths.contains_key(&key) {
            let st = PathStats::new(&self.opts);
            self.estimated_bytes = self
                .estimated_bytes
                .saturating_add(key.len() * 32 + st.estimated_bytes());
            self.paths.insert(key.clone(), st);
        }
        key
    }
    fn mark_parent_map(&mut self, parent: &[PathSeg]) -> PathKey {
        if let Some(ps) = self.paths.get_mut(parent) {
            ps.flags |= F_PROP_OVF;
        }
        child_path(parent, PathSeg::MapVal)
    }
    fn resolve_or_collapse(&mut self, key: &[PathSeg]) -> Option<PathKey> {
        let owned = key.to_vec();
        if self.paths.contains_key(&owned) {
            return Some(owned);
        }
        let ok = self.paths.len() < self.opts.max_active_paths
            && self.estimated_bytes < self.opts.max_bytes;
        if ok {
            return Some(self.ensure_path(owned));
        }
        self.collapsed_paths += 1;
        for d in (1..=key.len()).rev() {
            if matches!(key[d - 1], PathSeg::Prop(_)) {
                let wc = self.mark_parent_map(&key[..d - 1]);
                if self.paths.contains_key(&wc) || self.paths.len() <= self.opts.max_active_paths {
                    return Some(self.ensure_path(wc));
                }
            }
        }
        None
    }
    fn refresh_bytes(&mut self) {
        self.estimated_bytes = self.paths.iter().fold(0, |a, (k, v)| {
            a.saturating_add(k.len() * 32 + v.estimated_bytes())
        });
    }
    /// Streams a single JSON document via [`DemandSink`] without materializing a [`TreeTape`].
    pub fn observe_json(&mut self, src: &[u8]) -> Result<(), SchemaError> {
        let mut sink = InferJsonSink {
            obs: StreamObs::new(self),
            src,
            scratch: Vec::with_capacity(128),
        };
        json::parse(src, &mut sink).map_err(|e| SchemaError::Syntax {
            dialect: SchemaDialect::JsonDraft202012,
            offset: usize::try_from(e.offset).unwrap_or(usize::MAX),
            message: format!("{e}"),
        })?;
        self.refresh_bytes();
        Ok(())
    }
    /// Streams newline-delimited JSON (NDJSON) records, returning the number of observed records.
    pub fn observe_ndjson(&mut self, src: &[u8]) -> Result<usize, SchemaError> {
        let mut n = 0;
        for line in src.split(|&b| b == b'\n') {
            let t = line.trim_ascii();
            if !t.is_empty() {
                self.observe_json(t)?;
                n += 1;
            }
        }
        Ok(n)
    }
    /// Observes a parsed [`TreeTape`] document.
    pub fn observe_tape(&mut self, tape: &TreeTape<'_>) -> Result<(), SchemaError> {
        feed_tape(&mut StreamObs::new(self), tape, 0, &mut Vec::new());
        self.refresh_bytes();
        Ok(())
    }
    /// Observes a columnar [`VectorBatch`] where each active row represents a root object with
    /// column names from `col_names` (falling back to `"col_{i}"` when omitted).
    #[cfg(feature = "__columnar")]
    pub fn observe_batch(
        &mut self,
        batch: &VectorBatch<'_>,
        col_names: &[&str],
    ) -> Result<(), SchemaError> {
        let mut obs = StreamObs::new(self);
        for pos in 0..batch.len() {
            let row = batch.sel.as_ref().map_or(pos, |s| s[pos] as usize);
            obs.open(true);
            for (ci, col) in batch.columns.iter().enumerate() {
                if !col.is_absent(row) {
                    let nm = col_names
                        .get(ci)
                        .copied()
                        .map_or_else(|| format!("col_{ci}"), String::from);
                    obs.key = Some(nm);
                    feed_col(&mut obs, col, row);
                }
            }
            obs.close();
        }
        self.refresh_bytes();
        Ok(())
    }
    /// Associatively and commutatively merges `other` into `self` (parallel worker reduction).
    pub fn merge(&mut self, other: &Self) {
        let seed = self.opts.seed;
        self.collapsed_paths = self.collapsed_paths.saturating_add(other.collapsed_paths);
        for (path, st) in &other.paths {
            let dst = if self.paths.contains_key(path) {
                Some(path.clone())
            } else {
                self.resolve_or_collapse(path)
            };
            if let Some(cur) = dst.and_then(|k| self.paths.get_mut(&k)) {
                cur.merge(st, seed);
            }
        }
        while self.paths.len() > self.opts.max_active_paths {
            let vic = self
                .paths
                .iter()
                .filter(|(k, _)| matches!(k.last(), Some(PathSeg::Prop(_))))
                .min_by(|(ka, va), (kb, vb)| {
                    va.total_count.cmp(&vb.total_count).then_with(|| kb.cmp(ka))
                })
                .map(|(k, _)| k.clone());
            let Some(vk) = vic else { break };
            if let Some(vs) = self.paths.remove(&vk) {
                self.collapsed_paths += 1;
                let wc = self.mark_parent_map(&vk[..vk.len() - 1]);
                let wc = self.ensure_path(wc);
                if let Some(dst) = self.paths.get_mut(&wc) {
                    dst.merge(&vs, seed);
                }
            }
        }
        self.refresh_bytes();
    }
    /// Applies graduated widening to every path matching `failing_paths` (RFC 6901 instance
    /// pointers such as `""`, `"/a/b"`, `"/items/0/status"`), returning how many paths widened.
    pub fn widen_for_failures(&mut self, failing_paths: &[&str]) -> usize {
        let keys: Vec<PathKey> = self.paths.keys().cloned().collect();
        let (s1, mut n) = (W_ENUM | W_FMT | W_BND, 0);
        let s2 = s1 | W_TUP | W_UNI | W_MAP | W_REQ;
        for &ptr in failing_paths {
            let mut segs = parse_ptr_segs(ptr);
            loop {
                let mut matched = false;
                for k in &keys {
                    let hit = k.len() == segs.len()
                        && k.iter().zip(&segs).all(|(s, t)| match s {
                            PathSeg::Prop(p) => p == t,
                            PathSeg::MapVal => true,
                            PathSeg::Elem => t == "*" || t.parse::<usize>().is_ok(),
                            PathSeg::TupleIdx(i) => t.parse::<usize>().ok() == Some(*i),
                        });
                    if hit && let Some(st) = self.paths.get_mut(k) {
                        matched = true;
                        let prev = st.flags;
                        let add = if (prev & s1) != s1 {
                            s1
                        } else if (prev & s2) != s2 {
                            s2
                        } else {
                            W_TYP
                        };
                        st.flags |= add;
                        n += usize::from(st.flags != prev);
                    }
                }
                if matched || segs.is_empty() {
                    break;
                }
                segs.pop();
            }
        }
        n
    }
    /// Runs two-pass validation-driven widening against raw JSON slices via
    /// [`validate_json_bytes`], guaranteeing every valid observed record validates.
    pub fn finish_two_pass_json(
        &self,
        inputs: &[&[u8]],
        opts: &ValidateOptions,
    ) -> Result<SchemaDoc, SchemaError> {
        let (mut copy, mut sc) = (self.clone(), ValidateScratch::new());
        copy.finish_two_pass_with(|doc| -> Result<Vec<String>, SchemaError> {
            let mut fails = BTreeSet::new();
            for &rec in inputs {
                let r = validate_json_bytes(doc, rec, opts, &mut sc);
                if r.valid || r.details.iter().any(|d| d.rule_id == "syntax") {
                    continue;
                }
                if r.details.is_empty() {
                    fails.insert(String::new());
                } else {
                    fails.extend(r.details.iter().map(|d| d.instance_path.clone()));
                }
            }
            Ok(fails.into_iter().collect())
        })
    }
    /// Runs the 2-pass guarantee loop using a caller-supplied validator closure returning failing
    /// RFC 6901 instance paths. Widens offending paths until validation reports zero failures.
    pub fn finish_two_pass_with<F, E>(
        &mut self,
        mut validate_fn: F,
    ) -> Result<SchemaDoc, SchemaError>
    where
        F: FnMut(&SchemaDoc) -> Result<Vec<String>, E>,
    {
        let mut doc = self.finish()?;
        for _ in 0..4 {
            let fails = validate_fn(&doc).map_err(|_| SchemaError::InvalidSchema {
                path: "#".into(),
                message: "two-pass validation callback failed".into(),
            })?;
            if fails.is_empty() {
                return Ok(doc);
            }
            let refs: Vec<&str> = fails.iter().map(String::as_str).collect();
            if self.widen_for_failures(&refs) == 0
                && let Some(st) = self.paths.get_mut(&Vec::new())
            {
                st.flags |= W_TYP;
            }
            doc = self.finish()?;
        }
        Ok(doc)
    }
    /// Synthesizes and compiles a [`SchemaDoc`] from the accumulated streaming MDL statistics.
    pub fn finish(&self) -> Result<SchemaDoc, SchemaError> {
        let mut doc = SchemaDoc::new(SchemaDialect::JsonDraft202012);
        doc.root = Builder {
            inf: self,
            doc: &mut doc,
            d: 0,
        }
        .build_path(&[])?;
        doc.compile()?;
        Ok(doc)
    }
}
enum FrameKind {
    Obj(BTreeMap<String, Option<String>>),
    Arr(usize, Vec<ST>),
}
struct StreamObs<'a> {
    inf: &'a mut SchemaInferrer,
    stack: Vec<(PathKey, FrameKind)>,
    key: Option<String>,
}
impl<'a> StreamObs<'a> {
    fn new(inf: &'a mut SchemaInferrer) -> Self {
        Self {
            inf,
            stack: Vec::with_capacity(16),
            key: None,
        }
    }
    fn cur_path(&self) -> (PathKey, Option<PathKey>) {
        match self.stack.last() {
            None => (PathKey::new(), None),
            Some((p, FrameKind::Obj(_))) => {
                let k = self.key.clone().unwrap_or_default();
                (child_path(p, PathSeg::Prop(k)), None)
            }
            Some((p, FrameKind::Arr(i, _))) => {
                let tp = (*i < 16).then(|| child_path(p, PathSeg::TupleIdx(*i)));
                (child_path(p, PathSeg::Elem), tp)
            }
        }
    }
    fn note_parent(&mut self, ty: ST, cstr: Option<&str>) {
        match self.stack.last_mut() {
            Some((_, FrameKind::Obj(props))) => {
                if let Some(k) = self.key.take() {
                    let v = cstr.filter(|s| s.len() <= 48).map(String::from);
                    props.insert(k, v);
                }
            }
            Some((_, FrameKind::Arr(i, pos))) => {
                if *i < 16 {
                    pos.push(ty);
                }
                *i += 1;
            }
            None => {}
        }
    }
    fn scalar(&mut self, val: ObsScalar<'_>) {
        if self.stack.len() <= MAX_DEPTH {
            let ((p0, tp), det) = (self.cur_path(), self.inf.opts.detect_formats);
            for p in [Some(p0), tp].into_iter().flatten() {
                if let Some(r) = self.inf.resolve_or_collapse(&p) {
                    let inf = &mut *self.inf;
                    if let Some(st) = inf.paths.get_mut(&r) {
                        st.observe_scalar(val, det, &mut inf.rng);
                    }
                }
            }
        }
        let (ty, cs) = match val {
            ObsScalar::Null => (ST::NULL, None),
            ObsScalar::Bool => (ST::BOOL, None),
            ObsScalar::Int(_) => (ST::SEMANTIC_INT, None),
            ObsScalar::Float(_) => (ST::JSON_NUM, None),
            ObsScalar::Str(s) => (ST::STRING, Some(s)),
        };
        self.note_parent(ty, cs);
    }
    fn raw_num(&mut self, raw: &[u8]) {
        if let Ok(s) = core::str::from_utf8(raw) {
            let flt = s.bytes().any(|b| matches!(b, b'.' | b'e' | b'E'));
            if !flt && let Ok(v) = s.parse::<i128>() {
                return self.scalar(ObsScalar::Int(v));
            }
            if let Ok(v) = s.parse::<f64>() {
                return self.scalar(ObsScalar::Float(v));
            }
        }
        self.note_parent(ST::JSON_NUM, None);
    }
    fn open(&mut self, is_obj: bool) {
        let (path, _) = self.cur_path();
        self.note_parent(if is_obj { ST::OBJECT } else { ST::ARRAY }, None);
        if self.stack.len() <= MAX_DEPTH {
            let _ = self.inf.resolve_or_collapse(&path);
        }
        let fk = if is_obj {
            FrameKind::Obj(BTreeMap::new())
        } else {
            FrameKind::Arr(0, Vec::new())
        };
        self.stack.push((path, fk));
    }
    fn close(&mut self) {
        let Some((path, fk)) = self.stack.pop() else {
            return;
        };
        let r = (self.stack.len() <= MAX_DEPTH)
            .then(|| self.inf.resolve_or_collapse(&path))
            .flatten();
        let Some(st) = r.and_then(|k| self.inf.paths.get_mut(&k)) else {
            return;
        };
        st.total_count = st.total_count.saturating_add(1);
        match fk {
            FrameKind::Obj(props) => {
                st.type_counts[6] += 1;
                let nk = u32::try_from(props.len()).unwrap_or(u32::MAX);
                st.lens[2] = (st.lens[2].0.min(nk), st.lens[2].1.max(nk));
                for k in props.keys() {
                    st.add_prop(k, 1);
                }
                if props.len() > 128 {
                    st.flags |= F_SHAPE_OVF;
                } else {
                    st.add_shape(ShapeCluster::from_obs(props));
                }
            }
            FrameKind::Arr(idx, pos) => {
                st.type_counts[5] += 1;
                let n = u32::try_from(idx).unwrap_or(u32::MAX);
                st.lens[1] = (st.lens[1].0.min(n), st.lens[1].1.max(n));
                st.merge_pos(&pos);
            }
        }
    }
}
struct InferJsonSink<'a> {
    obs: StreamObs<'a>,
    src: &'a [u8],
    scratch: Vec<u8>,
}
impl DemandSink for InferJsonSink<'_> {
    const CAN_SKIP: bool = false;
    type Regs = ();
    fn init_regs(&mut self) {}
    fn finish_regs(&mut self, _: ()) {}
    fn on_scalar(
        &mut self,
        _: (),
        lo: u64,
        len: u32,
        kind: TapeKind,
        role: NodeRole,
        flags: u16,
    ) -> ((), SinkAction) {
        let s = usize::try_from(lo).unwrap_or(self.src.len());
        let raw = &self.src[s..s.saturating_add(len as usize).min(self.src.len())];
        match kind {
            _ if role == NodeRole::Key || kind == TapeKind::String => {
                let dec = (flags & tape_flags::NEEDS_DECODE) != 0
                    && unescape_json_string(raw, &mut self.scratch).is_ok();
                let txt =
                    String::from_utf8_lossy(if dec { &self.scratch } else { raw }).into_owned();
                if role == NodeRole::Key {
                    self.obs.key = Some(txt);
                } else {
                    self.obs.scalar(ObsScalar::Str(&txt));
                }
            }
            TapeKind::Number => self.obs.raw_num(raw),
            TapeKind::Null => self.obs.scalar(ObsScalar::Null),
            TapeKind::False | TapeKind::True => self.obs.scalar(ObsScalar::Bool),
            _ => {}
        }
        ((), SinkAction::Continue)
    }
    fn on_open(&mut self, _: (), _: u64, kind: TapeKind, _: NodeRole) -> ((), SinkAction) {
        self.obs.open(kind == TapeKind::Object);
        ((), SinkAction::Continue)
    }
    fn on_close(&mut self, _: (), _: u64, _: TapeKind) -> ((), SinkAction) {
        self.obs.close();
        ((), SinkAction::Continue)
    }
}
fn feed_tape(obs: &mut StreamObs<'_>, tape: &TreeTape<'_>, idx: usize, sc: &mut Vec<u8>) {
    let Some(&node) = tape.nodes().get(idx) else {
        return;
    };
    let end = idx
        .saturating_add(node.n() as usize)
        .min(tape.nodes().len());
    match node.kind() {
        Some(TapeKind::Null) => obs.scalar(ObsScalar::Null),
        Some(TapeKind::False | TapeKind::True) => obs.scalar(ObsScalar::Bool),
        Some(TapeKind::Int) => obs.scalar(ObsScalar::Int(i128::from(node.lo() as i64))),
        Some(TapeKind::Uint) => obs.scalar(ObsScalar::Int(i128::from(node.lo()))),
        Some(TapeKind::Float) => obs.scalar(ObsScalar::Float(f64::from_bits(node.lo()))),
        Some(TapeKind::Number) => obs.raw_num(tape.raw_bytes(node).unwrap_or(&[])),
        Some(TapeKind::String | TapeKind::Text | TapeKind::Attr) => {
            obs.scalar(ObsScalar::Str(&tape.decode_string_lossy(node, sc)))
        }
        Some(k @ (TapeKind::Array | TapeKind::Object)) => {
            obs.open(k == TapeKind::Object);
            let mut c = idx + 1;
            while c < end {
                let mut vi = c;
                if k == TapeKind::Object {
                    vi = tape.next_sibling(c);
                    if vi >= end {
                        break;
                    }
                    obs.key = Some(tape.decode_string_lossy(tape.nodes()[c], sc));
                }
                feed_tape(obs, tape, vi, sc);
                c = tape.next_sibling(vi);
            }
            obs.close();
        }
        Some(TapeKind::Document) => {
            if let Some(c) =
                (idx + 1..end).find(|&i| tape.nodes()[i].kind() == Some(TapeKind::Element))
            {
                feed_tape(obs, tape, c, sc);
            }
        }
        _ => {}
    }
}
#[cfg(feature = "__columnar")]
fn feed_col(obs: &mut StreamObs<'_>, col: &ColumnVector<'_>, row: usize) {
    if let Some(vv) = col.row_view(row) {
        if let ValueView::Utf8(b) = vv {
            return obs.scalar(ObsScalar::Str(&String::from_utf8_lossy(b)));
        }
        return obs.scalar(match vv {
            ValueView::Bool(_) => ObsScalar::Bool,
            ValueView::Int32(n) => ObsScalar::Int(i128::from(n)),
            ValueView::Int64(n) => ObsScalar::Int(i128::from(n)),
            ValueView::UInt64(n) => ObsScalar::Int(i128::from(n)),
            ValueView::Int128(n) => ObsScalar::Int(n.get()),
            ValueView::Float64(f) => ObsScalar::Float(f),
            ValueView::Decimal128 { value, scale, .. } if scale <= 0 => ObsScalar::Int(value.get()),
            ValueView::Decimal128 { value, scale, .. } => {
                ObsScalar::Float(value.get() as f64 / libm::pow(10.0, f64::from(scale)))
            }
            _ => ObsScalar::Null,
        });
    }
    match &col.data {
        ColumnData::Struct { fields, .. } => {
            obs.open(true);
            for (name, child) in fields {
                if !child.is_absent(row) {
                    obs.key = Some(name.as_ref().into());
                    feed_col(obs, child, row);
                }
            }
            obs.close();
        }
        ColumnData::List { offsets, values } => {
            obs.open(false);
            for er in (offsets[row] as usize)..(offsets[row + 1] as usize) {
                feed_col(obs, values, er);
            }
            obs.close();
        }
        _ => obs.scalar(ObsScalar::Null),
    }
}
struct Builder<'a> {
    inf: &'a SchemaInferrer,
    doc: &'a mut SchemaDoc,
    d: usize,
}
impl Builder<'_> {
    fn child(&mut self, base: &[PathSeg], seg: PathSeg) -> Res {
        self.d += 1;
        let r = self.build_path(&child_path(base, seg));
        self.d -= 1;
        r
    }
    fn build_path(&mut self, path: &[PathSeg]) -> Res {
        match (self.d <= MAX_DEPTH)
            .then(|| self.inf.paths.get(path))
            .flatten()
        {
            Some(st) => self.build_stats(path, st),
            None => self.doc.push_true(),
        }
    }
    fn build_stats(&mut self, path: &[PathSeg], st: &PathStats) -> Res {
        if st.total_count == 0 || (st.flags & W_TYP) != 0 {
            return self.doc.push_true();
        }
        let (tc, mut br, mut mask) = (&st.type_counts, Vec::new(), ST::EMPTY);
        for (i, t) in KT.into_iter().enumerate() {
            if tc[i] > 0 {
                mask = mask.union(t);
            }
        }
        if tc[1] > 0 {
            br.push(self.doc.push_type(ST::BOOL)?);
        }
        if tc[2] + tc[3] > 0 {
            br.push(self.build_num(st)?);
        }
        if tc[4] > 0 {
            br.push(self.build_str(st)?);
        }
        if tc[5] > 0 {
            br.push(self.build_arr(path, st)?);
        }
        if tc[6] > 0 {
            br.push(self.build_obj(path, st)?);
        }
        if br.is_empty() {
            return self.doc.push_type(ST::NULL);
        }
        let null = tc[0] > 0;
        if br.len() == 1 {
            if !null {
                return Ok(br[0]);
            }
            if let Some(n) = self.doc.nodes.get_mut(br[0].0 as usize)
                && matches!(
                    n.kind,
                    NodeKind::TypeGuard | NodeKind::Numeric | NodeKind::String
                )
            {
                n.types = n.types.union(ST::NULL);
                return Ok(br[0]);
            }
        }
        if null {
            br.insert(0, self.doc.push_type(ST::NULL)?);
        }
        self.doc.push_list_node(NodeKind::AnyOf, mask, &br)
    }
    fn build_num(&mut self, st: &PathStats) -> Res {
        let is_int = st.type_counts[3] == 0;
        let mask = if is_int {
            ST::SEMANTIC_INT
        } else {
            ST::JSON_NUM
        };
        if (st.flags & W_BND) != 0 || st.type_counts[2] + st.type_counts[3] < 2 {
            return self.doc.push_type(mask);
        }
        let mut sp = NumSpec::default();
        if is_int && let Some((a, b)) = st.int_bounds {
            (sp.min, sp.max) = (
                Some(Decimal128::from_i128(a)),
                Some(Decimal128::from_i128(b)),
            );
        } else if !is_int && let Some((a, b)) = st.num_bounds {
            sp.min = a
                .is_finite()
                .then(|| Decimal128::from_str_exact(&format!("{a}")))
                .flatten();
            sp.max = b
                .is_finite()
                .then(|| Decimal128::from_str_exact(&format!("{b}")))
                .flatten();
        }
        if sp.min.is_none() && sp.max.is_none() {
            self.doc.push_type(mask)
        } else {
            self.doc.push_num(mask, sp)
        }
    }
    fn build_str(&mut self, st: &PathStats) -> Res {
        let n = st.type_counts[4];
        if (st.flags & W_ENUM) == 0 && should_emit_enum(st, &self.inf.opts) {
            let ls: Vec<_> = st
                .str_top_k
                .keys()
                .map(|s| SchemaLiteral::String(s.clone()))
                .collect();
            return if ls.len() == 1 {
                self.doc.push_const(ST::STRING, ls[0].clone())
            } else {
                self.doc.push_enum(ST::STRING, ls)
            };
        }
        let fmt = (self.inf.opts.detect_formats && (st.flags & W_FMT) == 0 && n > 0)
            .then(|| best_format(st.format_mask))
            .flatten();
        let (min_len_chars, max_len_chars) = bounds_u32(st.flags, n, st.lens[0]);
        if fmt.is_none() && min_len_chars == 0 && max_len_chars.is_none() {
            return self.doc.push_type(ST::STRING);
        }
        self.doc.push_str(
            ST::STRING,
            StrSpec {
                min_len_chars,
                max_len_chars,
                regex_id: None,
                format: fmt.map(|f| f as u16),
                assert_format: fmt.is_some(),
                whitespace: WhiteSpaceMode::Preserve,
            },
        )
    }
    fn build_arr(&mut self, path: &[PathSeg], st: &PathStats) -> Res {
        let (n, mut spec, (lo, hi)) = (st.type_counts[5], ArraySpec::default(), st.lens[1]);
        let tup =
            (st.flags & W_TUP) == 0 && n >= 2 && lo == hi && (2..=16).contains(&(lo as usize));
        if tup && should_emit_tuple(st) {
            let mut pref = Vec::with_capacity(lo as usize);
            for i in 0..(lo as usize) {
                pref.push(self.child(path, PathSeg::TupleIdx(i))?);
            }
            (spec.prefix_items_start, spec.prefix_items_len) = self.doc.push_node_list(&pref)?;
            spec.items = Some(self.doc.push_false()?);
            (spec.min_items, spec.max_items) = (lo, Some(hi));
            return self.doc.push_arr(ST::ARRAY, spec, 0);
        }
        if self
            .inf
            .paths
            .contains_key(&child_path(path, PathSeg::Elem))
        {
            spec.items = Some(self.child(path, PathSeg::Elem)?);
        }
        (spec.min_items, spec.max_items) = bounds_u32(st.flags, n, (lo, hi));
        self.doc.push_arr(ST::ARRAY, spec, 0)
    }
    fn make_obj(
        &mut self,
        path: &[PathSeg],
        cs: &BTreeMap<String, u64>,
        req: u64,
        w: u16,
        disc: Option<(&str, &str)>,
    ) -> Result<ObjectSpec, SchemaError> {
        let mut spec = ObjectSpec::default();
        for (k, &cnt) in cs {
            let sym = self.doc.intern(k);
            let schema = if let Some((dk, dv)) = disc
                && k == dk
            {
                self.doc
                    .push_const(ST::STRING, SchemaLiteral::String(dv.into()))?
            } else {
                self.child(path, PathSeg::Prop(k.clone()))?
            };
            spec.props.push(PropEntry {
                name: sym,
                schema,
                bit_slot: 0,
            });
            if (w & W_REQ) == 0 && cnt == req && req > 0 {
                spec.required.push(sym);
            }
        }
        Ok(spec)
    }
    fn build_obj(&mut self, path: &[PathSeg], st: &PathStats) -> Res {
        let n = st.type_counts[6];
        let (min_props, max_props) = bounds_u32(st.flags, n, st.lens[2]);
        let wc = child_path(path, PathSeg::MapVal);
        if self.inf.opts.detect_maps && (st.flags & W_MAP) == 0 && should_emit_dynamic_map(st) {
            let mut m = self
                .inf
                .paths
                .get(&wc)
                .cloned()
                .unwrap_or_else(|| PathStats::new(&self.inf.opts));
            for k in st.prop_presence.keys() {
                if let Some(cs) = self
                    .inf
                    .paths
                    .get(&child_path(path, PathSeg::Prop(k.clone())))
                {
                    m.merge(cs, self.inf.opts.seed);
                }
            }
            self.d += 1;
            let ap = self.build_stats(&wc, &m)?;
            self.d -= 1;
            let mut sp = ObjectSpec::default();
            (sp.additional_props, sp.min_props, sp.max_props) = (Some(ap), min_props, max_props);
            return self.doc.push_obj(ST::OBJECT, sp);
        }
        if (st.flags & (W_UNI | F_SHAPE_OVF)) == 0
            && st.shapes.len() >= 2
            && n >= 4
            && let Some(un) = self.try_shape_union(path, st)?
        {
            return Ok(un);
        }
        let mut spec = self.make_obj(path, &st.prop_presence, n, st.flags, None)?;
        (spec.min_props, spec.max_props) = (min_props, max_props);
        spec.additional_props = match self.inf.paths.get(&wc) {
            Some(s) => {
                self.d += 1;
                let r = self.build_stats(&wc, s)?;
                self.d -= 1;
                Some(r)
            }
            None if (st.flags & W_MAP) != 0 => Some(self.doc.push_true()?),
            None => None,
        };
        self.doc.push_obj(ST::OBJECT, spec)
    }
    fn try_shape_union(
        &mut self,
        path: &[PathSeg],
        st: &PathStats,
    ) -> Result<Option<SchemaNodeId>, SchemaError> {
        let m = agglomerative_cluster(&st.shapes, 0.65);
        if !(2..=8).contains(&m.len()) {
            return Ok(None);
        }
        let disc = find_discriminator(&m);
        let cs: Vec<u64> = m.iter().map(|c| c.count).collect();
        let l_u = elias_delta_bits(m.len() as u64)
            + kt_multinomial_bits(&cs)
            + m.iter()
                .map(|c| keys_mdl(c.count, &c.key_counts, false))
                .sum::<f64>();
        if l_u >= fixed_obj_mdl_bits(st) && disc.is_none() {
            return Ok(None);
        }
        let uniq = |a: &ShapeCluster, b: &ShapeCluster| {
            a.key_counts
                .iter()
                .any(|(k, &c)| c == a.count && !b.key_counts.contains_key(k))
        };
        let disj = disc.is_some()
            || (0..m.len())
                .all(|i| ((i + 1)..m.len()).all(|j| uniq(&m[i], &m[j]) || uniq(&m[j], &m[i])));
        let mut br = Vec::with_capacity(m.len());
        for (i, cl) in m.iter().enumerate() {
            let dv = disc.as_ref().map(|(dk, vs)| (dk.as_str(), vs[i].as_str()));
            let mut spec = self.make_obj(path, &cl.key_counts, cl.count, st.flags, dv)?;
            if disj && (st.flags & W_MAP) == 0 {
                spec.additional_props = Some(self.doc.push_false()?);
            }
            br.push(self.doc.push_obj(ST::OBJECT, spec)?);
        }
        let nk = if disj {
            NodeKind::OneOf
        } else {
            NodeKind::AnyOf
        };
        Ok(Some(self.doc.push_list_node(nk, ST::OBJECT, &br)?))
    }
}
/// Convenience helper inferring a compiled [`SchemaDoc`] directly from JSON bytes.
pub fn infer_json(src: &[u8], opts: InferOptions) -> Result<SchemaDoc, SchemaError> {
    let mut inf = SchemaInferrer::new(opts);
    inf.observe_json(src)?;
    inf.finish()
}
/// Infers a [`SchemaDoc`] from JSON bytes with two-pass validation widening.
pub fn infer_json_two_pass(
    src: &[u8],
    opts: InferOptions,
    val_opts: &ValidateOptions,
) -> Result<SchemaDoc, SchemaError> {
    let mut inf = SchemaInferrer::new(opts);
    inf.observe_json(src)?;
    inf.finish_two_pass_json(&[src], val_opts)
}
/// Infers a [`SchemaDoc`] from NDJSON records with two-pass validation widening.
pub fn infer_ndjson_two_pass(
    src: &[u8],
    opts: InferOptions,
    val_opts: &ValidateOptions,
) -> Result<SchemaDoc, SchemaError> {
    let (mut inf, mut recs) = (SchemaInferrer::new(opts), Vec::new());
    for line in src
        .split(|&b| b == b'\n')
        .map(slice_trim_ascii)
        .filter(|t| !t.is_empty())
    {
        inf.observe_json(line)?;
        recs.push(line);
    }
    inf.finish_two_pass_json(&recs, val_opts)
}
fn slice_trim_ascii(b: &[u8]) -> &[u8] {
    b.trim_ascii()
}
/// Convenience helper inferring a compiled [`SchemaDoc`] from a [`TreeTape`].
pub fn infer_tape(tape: &TreeTape<'_>, opts: InferOptions) -> Result<SchemaDoc, SchemaError> {
    let mut inf = SchemaInferrer::new(opts);
    inf.observe_tape(tape)?;
    inf.finish()
}
/// Convenience helper inferring a compiled [`SchemaDoc`] from columnar [`VectorBatch`]es.
#[cfg(feature = "__columnar")]
pub fn infer_batches(
    batches: &[VectorBatch<'_>],
    col_names: &[&str],
    opts: InferOptions,
) -> Result<SchemaDoc, SchemaError> {
    let mut inf = SchemaInferrer::new(opts);
    for b in batches {
        inf.observe_batch(b, col_names)?;
    }
    inf.finish()
}
// MDL math, clustering, pointer parsing, and format detectors.
fn parse_ptr_segs(ptr: &str) -> Vec<String> {
    if ptr.is_empty() || ptr == "#" {
        return Vec::new();
    }
    let s = ptr.strip_prefix('#').unwrap_or(ptr);
    s.strip_prefix('/')
        .unwrap_or(s)
        .split('/')
        .map(|t| t.replace("~1", "/").replace("~0", "~"))
        .collect()
}
fn bounds_u32(w: u16, n: u64, (lo, hi): (u32, u32)) -> (u32, Option<u32>) {
    if (w & W_BND) != 0 || n < 2 {
        (0, None)
    } else {
        (if lo == u32::MAX { 0 } else { lo }, Some(hi))
    }
}
fn elias_delta_bits(n: u64) -> f64 {
    if n <= 1 {
        return 1.0;
    }
    let l = libm::floor(libm::log2(n as f64));
    l + 2.0 * libm::floor(libm::log2(l + 1.0)) + 1.0
}
fn kt_multinomial_bits(counts: &[u64]) -> f64 {
    let (k, n): (usize, u64) = (counts.len(), counts.iter().copied().sum());
    if k <= 1 || n == 0 {
        return 0.0;
    }
    let (kf, hp) = (k as f64, libm::lgamma(0.5));
    let mut s = libm::lgamma((n as f64) + 0.5 * kf) - libm::lgamma(0.5 * kf);
    for &c in counts {
        s -= libm::lgamma((c as f64) + 0.5) - hp;
    }
    (s / core::f64::consts::LN_2).max(0.0)
}
fn keys_mdl(n: u64, counts: &BTreeMap<String, u64>, name_bytes: bool) -> f64 {
    let nf = n.max(1) as f64;
    let mut b = 0.0;
    for (k, &c) in counts {
        let p = c as f64 / nf;
        let h = if p <= 0.0 || p >= 1.0 {
            0.0
        } else {
            -(p * libm::log2(p) + (1.0 - p) * libm::log2(1.0 - p))
        };
        let nb = if name_bytes {
            k.len() as f64 * 8.0
        } else {
            0.0
        };
        b += elias_delta_bits(k.len() as u64 + 1) + nb + 16.0 + nf * h;
    }
    b
}
fn fixed_obj_mdl_bits(st: &PathStats) -> f64 {
    elias_delta_bits((st.prop_presence.len() as u64).max(1))
        + keys_mdl(st.type_counts[6], &st.prop_presence, true)
}
fn should_emit_enum(st: &PathStats, opts: &InferOptions) -> bool {
    let (n, k) = (st.type_counts[4], st.str_top_k.len());
    let f1 = st.str_top_k.values().filter(|&&c| c == 1).count() as f64;
    let ok = n >= 2 && (st.flags & F_TOPK_OVF) == 0 && k > 0 && k <= opts.max_enum_values;
    if !ok || f1 / n as f64 > opts.enum_good_turing_max {
        return false;
    }
    let cs: Vec<u64> = st.str_top_k.values().copied().collect();
    let dict: f64 = st
        .str_top_k
        .keys()
        .map(|s| elias_delta_bits(s.len() as u64 + 1) + s.len() as f64 * 8.0)
        .sum();
    let mean = st.total_str_chars as f64 / n as f64;
    let bpc = if best_format(st.format_mask).is_some() {
        4.5
    } else {
        6.0
    };
    let (lo, hi) = st.lens[0];
    let l0 = elias_delta_bits(if lo == u32::MAX { 1 } else { u64::from(lo) + 1 })
        + elias_delta_bits(u64::from(hi) + 1);
    let l_open = l0 + n as f64 * (mean * bpc + elias_delta_bits(mean as u64 + 1));
    elias_delta_bits(k as u64) + dict + kt_multinomial_bits(&cs) < l_open
}
fn should_emit_tuple(st: &PathStats) -> bool {
    let len = st.lens[1].0 as usize;
    let Some(sl) = st.arr_pos_types.get(..len) else {
        return false;
    };
    if sl.iter().all(|&t| t == sl[0]) {
        return false;
    }
    let u = sl.iter().fold(ST::EMPTY, |a, &b| a.union(b));
    let mut k = 0u32;
    for (i, m) in KT.into_iter().enumerate() {
        k += u32::from(i != 2 && u.intersects(m));
    }
    let ks = f64::from(k.max(2));
    elias_delta_bits(len as u64) + len as f64 * 2.5
        < ks * 2.5 + st.type_counts[5] as f64 * len as f64 * libm::log2(ks)
}
fn should_emit_dynamic_map(st: &PathStats) -> bool {
    if (st.flags & F_PROP_OVF) != 0 {
        return true;
    }
    let (n, k) = (st.type_counts[6], st.prop_presence.len());
    if k < 6 {
        return false;
    }
    let pres: u64 = st.prop_presence.values().copied().sum();
    let ratio = pres as f64 / (k as f64 * n.max(1) as f64);
    let avg = st.prop_presence.keys().map(String::len).sum::<usize>() as f64 / k as f64;
    let l_map = 32.0
        + pres as f64 * (avg * 5.0 + elias_delta_bits(avg as u64 + 1))
        + elias_delta_bits(n.max(1));
    (n >= 3 && ratio <= 0.30 && l_map < fixed_obj_mdl_bits(st)) || (n == 1 && k >= 16)
}
fn agglomerative_cluster(raw: &[ShapeCluster], jmin: f64) -> Vec<ShapeCluster> {
    let mut cls = raw.to_vec();
    while cls.len() > 1 {
        let mut best: Option<(usize, usize, f64)> = None;
        for i in 0..cls.len() {
            for j in (i + 1)..cls.len() {
                let (ka, kb) = (&cls[i].key_counts, &cls[j].key_counts);
                let inter = ka.keys().filter(|k| kb.contains_key(*k)).count();
                let uni = ka.len() + kb.len() - inter;
                let sim = if uni == 0 {
                    1.0
                } else {
                    inter as f64 / uni as f64
                };
                if sim >= jmin && best.is_none_or(|b| sim > b.2) {
                    best = Some((i, j, sim));
                }
            }
        }
        let Some((i, j, _)) = best else { break };
        let b = cls.remove(j);
        cls[i].merge_with(&b);
    }
    sort_shapes(&mut cls);
    cls
}
fn find_discriminator(cls: &[ShapeCluster]) -> Option<(String, Vec<String>)> {
    for (k, v0) in &cls.first()?.const_strs {
        if v0.is_none() {
            continue;
        }
        let (mut vals, mut seen) = (Vec::with_capacity(cls.len()), BTreeSet::new());
        if cls.iter().all(|cl| match cl.const_strs.get(k) {
            Some(Some(v)) if cl.key_counts.get(k) == Some(&cl.count) && seen.insert(v.clone()) => {
                vals.push(v.clone());
                true
            }
            _ => false,
        }) {
            return Some((k.clone(), vals));
        }
    }
    None
}
fn best_format(mask: u16) -> Option<StringFormat> {
    FMTS.get(mask.trailing_zeros() as usize).copied()
}
fn d2(b: &[u8], i: usize, hi: u8) -> bool {
    let (a, c) = (b[i], b[i + 1]);
    a.is_ascii_digit() && c.is_ascii_digit() && (a - b'0') * 10 + (c - b'0') <= hi
}
fn is_date_b(b: &[u8]) -> bool {
    let y = b.len() == 10 && b[4] == b'-' && b[7] == b'-' && b[..4].iter().all(u8::is_ascii_digit);
    y && d2(b, 5, 12) && &b[5..7] != b"00" && d2(b, 8, 31) && &b[8..10] != b"00"
}
fn detect_formats(s: &str) -> u16 {
    let b = s.as_bytes();
    if b.len() < 2 || b.iter().any(u8::is_ascii_whitespace) {
        return 0;
    }
    let mut m = 0u16;
    let uuid = b.len() == 36
        && b.iter().enumerate().all(|(i, &c)| {
            let dash = matches!(i, 8 | 13 | 18 | 23);
            (dash && c == b'-') || (!dash && c.is_ascii_hexdigit())
        });
    m |= u16::from(uuid);
    let dt = b.len() >= 20
        && is_date_b(&b[..10])
        && matches!(b[10], b'T' | b't')
        && b[13] == b':'
        && b[16] == b':';
    if dt && d2(b, 11, 23) && d2(b, 14, 59) && d2(b, 17, 60) {
        let mut r = &b[19..];
        if let Some(x) = r.strip_prefix(b".") {
            let k = x.iter().take_while(|c| c.is_ascii_digit()).count();
            r = if k > 0 { &x[k..] } else { b"!" };
        }
        let tz = r.len() == 6
            && matches!(r[0], b'+' | b'-')
            && r[3] == b':'
            && d2(r, 1, 23)
            && d2(r, 4, 59);
        m |= u16::from(matches!(r, [b'Z' | b'z']) || tz) << 1;
    }
    m |= u16::from(is_date_b(b)) << 2;
    let v4 = s.split('.').count() == 4
        && s.split('.')
            .all(|p| !(p.len() > 1 && p.starts_with('0')) && p.parse::<u8>().is_ok());
    m |= u16::from(v4) << 3;
    if s.contains(':') && b.len() <= 45 {
        let hs: Vec<&str> = s.split("::").collect();
        let (mut g, mut ok) = (0u8, hs.len() <= 2);
        for x in hs
            .iter()
            .filter(|h| !h.is_empty())
            .flat_map(|h| h.split(':'))
        {
            g = g.saturating_add(1);
            ok &= !x.is_empty() && x.len() <= 4 && x.bytes().all(|c| c.is_ascii_hexdigit());
        }
        m |= u16::from(ok && if hs.len() == 2 { g < 8 } else { g == 8 }) << 4;
    }
    let email = s.split_once('@').is_some_and(|(l, d)| {
        (5..=254).contains(&b.len())
            && !l.is_empty()
            && d.contains('.')
            && d.split('.')
                .all(|x| !x.is_empty() && x.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'-'))
    });
    m |= u16::from(email) << 5;
    let uri = s.split_once("://").is_some_and(|(sc, r)| {
        !r.is_empty()
            && sc.as_bytes().first().is_some_and(u8::is_ascii_alphabetic)
            && sc
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'+' | b'-' | b'.'))
    });
    m | (u16::from(uri) << 6)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::schema::Constraint;
    use alloc::vec;

    #[test]
    fn path_stats_merge_associative_and_commutative_parity() {
        let records: &[&[u8]] = &[
            br#"{"id":1,"status":"open","score":1.5,"tags":["a","b"]}"#,
            br#"{"id":2,"status":"closed","score":2.5,"tags":["c"]}"#,
            br#"{"id":3,"status":"open","score":3.0,"tags":["a"]}"#,
            br#"{"id":4,"status":"pending","score":4.25,"tags":["d","e"]}"#,
            br#"{"id":5,"status":"open","score":5.0,"tags":[]}"#,
            br#"{"id":6,"status":"closed","score":6.5,"tags":["b"]}"#,
        ];
        let opts = InferOptions::default();
        let mut single = SchemaInferrer::new(opts.clone());
        for r in records {
            single.observe_json(r).unwrap();
        }
        let (mut a, mut b, mut c) = (
            SchemaInferrer::new(opts.clone()),
            SchemaInferrer::new(opts.clone()),
            SchemaInferrer::new(opts),
        );
        for r in &records[0..2] {
            a.observe_json(r).unwrap();
        }
        for r in &records[2..4] {
            b.observe_json(r).unwrap();
        }
        for r in &records[4..6] {
            c.observe_json(r).unwrap();
        }
        let mut ab_c = a.clone();
        ab_c.merge(&b);
        ab_c.merge(&c);
        let mut bc = b.clone();
        bc.merge(&c);
        let mut a_bc = a.clone();
        a_bc.merge(&bc);
        let mut rev = c.clone();
        rev.merge(&b);
        rev.merge(&a);
        for key in ["", "/id", "/status", "/score", "/tags", "/tags/*"] {
            let s0 = single.path_stats(key).unwrap();
            for other in [&ab_c, &a_bc, &rev] {
                let s1 = other.path_stats(key).unwrap();
                assert_eq!(s0.total_count, s1.total_count, "path={key}");
                assert_eq!(s0.type_counts, s1.type_counts, "path={key}");
                assert_eq!(s0.int_bounds, s1.int_bounds, "path={key}");
                assert_eq!(s0.num_bounds, s1.num_bounds, "path={key}");
                assert_eq!(s0.lens, s1.lens, "path={key}");
                assert_eq!(s0.str_top_k, s1.str_top_k, "path={key}");
            }
        }
        assert!(
            single
                .path_stats("/score")
                .unwrap()
                .numeric_quantile(0.5)
                .is_some()
        );
        assert!(
            single
                .path_stats("/status")
                .unwrap()
                .estimated_distinct_strings()
                >= 3.0
        );
    }

    #[test]
    fn mdl_enum_good_turing_cutoff_and_format_detection() {
        let mut inf = SchemaInferrer::new(InferOptions::default());
        for i in 0..30 {
            let status = ["pending", "running", "completed"][i % 3];
            let line = format!(
                r#"{{"status":"{status}","uid":"550e8400-e29b-41d4-a716-4466554400{:02}","unique":"val_{i:04}","ts":"2026-05-01T12:00:{:02}Z","ip":"10.0.0.{i}","ip6":"2001:db8::{i:x}","mail":"u{i}@example.com","url":"https://example.com/{i}","day":"2026-05-{:02}"}}"#,
                i % 100,
                i % 60,
                (i % 28) + 1
            );
            inf.observe_json(line.as_bytes()).unwrap();
        }
        let doc = inf.finish().unwrap();
        assert!(doc.compiled);
        let Constraint::Object(obj) = doc.constraint(doc.root) else {
            panic!("expected root object");
        };
        let prop = |name: &str| {
            obj.find_prop(doc.symbols.lookup(name).unwrap())
                .unwrap()
                .schema
        };
        match doc.constraint(prop("status")) {
            Constraint::Enum(lits) => assert_eq!(lits.len(), 3),
            other => panic!("expected Enum for status, got {other:?}"),
        }
        assert!(matches!(
            doc.constraint(prop("unique")),
            Constraint::String(_)
        ));
        for (field, expected) in [
            ("uid", StringFormat::Uuid),
            ("ts", StringFormat::DateTime),
            ("day", StringFormat::Date),
            ("ip", StringFormat::Ipv4),
            ("ip6", StringFormat::Ipv6),
            ("mail", StringFormat::Email),
            ("url", StringFormat::Uri),
        ] {
            match doc.constraint(prop(field)) {
                Constraint::String(spec) => {
                    assert_eq!(spec.format, Some(expected as u16), "{field}")
                }
                other => panic!("expected formatted String for {field}, got {other:?}"),
            }
        }
    }

    #[test]
    fn polymorphic_one_of_shape_clustering_with_discriminator() {
        let mut inf = SchemaInferrer::new(InferOptions::default());
        for i in 0..8 {
            inf.observe_json(format!(r#"{{"kind":"circle","radius":{}}}"#, i + 1).as_bytes())
                .unwrap();
            inf.observe_json(
                format!(r#"{{"kind":"rect","width":{},"height":{}}}"#, i + 2, i + 3).as_bytes(),
            )
            .unwrap();
        }
        let doc = inf.finish().unwrap();
        match doc.constraint(doc.root) {
            Constraint::OneOf(branches) => assert_eq!(branches.len(), 2),
            other => panic!("expected OneOf, got {other:?}"),
        }
    }

    #[test]
    fn dynamic_map_vs_fixed_object() {
        let mut inf = SchemaInferrer::new(InferOptions::default());
        for i in 0..10 {
            let line = format!(
                r#"{{"user_{}": {i}, "user_{}": {}}}"#,
                i * 2,
                i * 2 + 1,
                i + 10
            );
            inf.observe_json(line.as_bytes()).unwrap();
        }
        let doc = inf.finish().unwrap();
        let Constraint::Object(obj) = doc.constraint(doc.root) else {
            panic!("expected root object");
        };
        assert!(obj.props.is_empty());
        let val_id = obj.additional_props.expect("expected additionalProperties");
        assert!(doc.node(val_id).unwrap().types.contains(ST::SEMANTIC_INT));
    }

    #[test]
    fn heterogeneous_prefix_items_tuple() {
        let mut inf = SchemaInferrer::new(InferOptions::default());
        for i in 0..6 {
            inf.observe_json(format!(r#"["item_{i}", {i}, true]"#).as_bytes())
                .unwrap();
        }
        let doc = inf.finish().unwrap();
        let Constraint::Array(arr) = doc.constraint(doc.root) else {
            panic!("expected array");
        };
        let prefix = doc.prefix_items(arr);
        assert_eq!(prefix.len(), 3);
        assert!(doc.node(prefix[0]).unwrap().types.contains(ST::STRING));
        assert!(
            doc.node(prefix[1])
                .unwrap()
                .types
                .contains(ST::SEMANTIC_INT)
        );
        assert!(doc.node(prefix[2]).unwrap().types.contains(ST::BOOL));
    }

    #[test]
    fn active_path_cap_collapses_tail_cleanly() {
        let opts = InferOptions {
            max_active_paths: 32,
            ..InferOptions::default()
        };
        let mut inf = SchemaInferrer::new(opts);
        let mut obj = String::from("{");
        for i in 0..120 {
            if i > 0 {
                obj.push(',');
            }
            obj.push_str(&format!(r#""k{i}":{i}"#));
        }
        obj.push('}');
        inf.observe_json(obj.as_bytes()).unwrap();
        assert!(inf.active_path_count() <= 33);
        assert!(inf.collapsed_path_count() > 0);
        let doc = inf.finish().unwrap();
        let Constraint::Object(spec) = doc.constraint(doc.root) else {
            panic!("expected root object");
        };
        assert!(spec.additional_props.is_some());
    }

    #[test]
    fn infer_tape_ndjson_and_two_pass_widening() {
        let tape = json::build(br#"{"code":"A","n":5}"#).unwrap();
        let mut inf = SchemaInferrer::new(InferOptions::default());
        for _ in 0..10 {
            inf.observe_tape(&tape).unwrap();
        }
        let doc1 = inf.finish().unwrap();
        let Constraint::Object(obj1) = doc1.constraint(doc1.root) else {
            panic!("expected object");
        };
        let cs1 = doc1.symbols.lookup("code").unwrap();
        assert!(matches!(
            doc1.constraint(obj1.find_prop(cs1).unwrap().schema),
            Constraint::Const(_)
        ));
        let mut pass = 0usize;
        let doc2 = inf
            .finish_two_pass_with(|d| -> Result<Vec<String>, ()> {
                pass += 1;
                let Constraint::Object(o) = d.constraint(d.root) else {
                    return Ok(Vec::new());
                };
                let cs = d.symbols.lookup("code").unwrap();
                if matches!(
                    d.constraint(o.find_prop(cs).unwrap().schema),
                    Constraint::Const(_)
                ) {
                    Ok(vec![String::from("/code")])
                } else {
                    Ok(Vec::new())
                }
            })
            .unwrap();
        assert_eq!(pass, 2);
        let Constraint::Object(obj2) = doc2.constraint(doc2.root) else {
            panic!("expected object");
        };
        let cs2 = doc2.symbols.lookup("code").unwrap();
        assert!(matches!(
            doc2.constraint(obj2.find_prop(cs2).unwrap().schema),
            Constraint::TypeOnly(ST::STRING)
        ));

        let mut nd = SchemaInferrer::new(InferOptions::default());
        assert_eq!(nd.observe_ndjson(b"{\"a\":1}\n{\"a\":2.5}\n").unwrap(), 2);
        let nd_doc = nd.finish().unwrap();
        let Constraint::Object(no) = nd_doc.constraint(nd_doc.root) else {
            panic!("expected object");
        };
        let a_id = no
            .find_prop(nd_doc.symbols.lookup("a").unwrap())
            .unwrap()
            .schema;
        assert!(nd_doc.node(a_id).unwrap().types.contains(ST::JSON_NUM));
        assert!(
            infer_json(br#"{"x":1}"#, InferOptions::default())
                .unwrap()
                .compiled
        );
        assert!(infer_tape(&tape, InferOptions::default()).unwrap().compiled);
    }

    #[cfg(feature = "__columnar")]
    #[test]
    fn infer_columnar_vector_batch() {
        use crate::model::columnar::{BufferBackingList, LogicalType, StringView};
        let mut batch = VectorBatch::new_with_schema(&[LogicalType::Int64, LogicalType::Utf8], 4);
        batch.columns[0] = ColumnVector::new(
            LogicalType::Int64,
            ColumnData::FlatI64(vec![10, 20, 30, 40]),
        );
        let views = vec![
            StringView::new_inline(b"red"),
            StringView::new_inline(b"blue"),
            StringView::new_inline(b"red"),
            StringView::new_inline(b"blue"),
        ];
        batch.columns[1] = ColumnVector::new(
            LogicalType::Utf8,
            ColumnData::StringView {
                views,
                buffers: BufferBackingList::Empty,
            },
        );
        batch.raw_len = 4;
        let doc = infer_batches(&[batch], &["count", "color"], InferOptions::default()).unwrap();
        let Constraint::Object(obj) = doc.constraint(doc.root) else {
            panic!("expected object");
        };
        assert_eq!(obj.props.len(), 2);
        assert_eq!(obj.required.len(), 2);
    }
}
