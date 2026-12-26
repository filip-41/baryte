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
use crate::model::columnar::{
    ColumnData, ColumnVector, VariantRef, VectorBatch, decode_variant_framed,
};
use crate::model::sketches::{DdSketch, FlatKll, KLL_DEFAULT_K, UltraLogLog, f64_kll_key};
#[cfg(feature = "__columnar")]
use crate::model::value_view::ValueView;
#[cfg(feature = "__columnar")]
use crate::model::write::write_timestamp64_bytes;
use crate::model::write::{write_date32_bytes, write_timestamp64_raw_bytes};
use crate::model::{
    DemandSink, NodeKind as TapeKind, NodeRole, SinkAction, TreeTape, node_flags as tape_flags,
    unescape_json_string,
};
use alloc::borrow::Cow;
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
const F_NUM_LOSSY: u16 = 1 << 11;
const MAX_DEPTH: usize = 64;
const MAX_OBJ_FRAME_KEYS: usize = 128;
const MAX_KEY_BYTES: usize = 256;
const MAX_PROP_PRESENCE: usize = 256;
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
fn path_key_bytes(key: &[PathSeg]) -> usize {
    core::mem::size_of_val(key)
        + key
            .iter()
            .map(|s| match s {
                PathSeg::Prop(k) => k.capacity(),
                _ => 0,
            })
            .sum::<usize>()
}
fn path_entry_bytes(key: &[PathSeg], st: &PathStats) -> usize {
    48usize
        .saturating_add(path_key_bytes(key))
        .saturating_add(st.estimated_bytes())
}
#[derive(Debug, Clone, PartialEq, Eq)]
struct ShapeCluster {
    key_counts: BTreeMap<String, u64>,
    count: u64,
    const_strs: BTreeMap<String, String>,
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
            if let Some(s) = v
                && const_strs.len() < 16
            {
                const_strs.insert(k.clone(), s);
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
            let e = self.key_counts.entry(k.clone()).or_insert(0);
            *e = e.saturating_add(c);
        }
        self.const_strs
            .retain(|k, v| o.const_strs.get(k) == Some(v));
    }
    fn estimated_bytes(&self) -> usize {
        core::mem::size_of::<Self>()
            + self
                .key_counts
                .keys()
                .map(|k| 48 + k.capacity())
                .sum::<usize>()
            + self
                .const_strs
                .iter()
                .map(|(k, v)| 48 + k.capacity() + v.capacity())
                .sum::<usize>()
    }
}
#[derive(Copy, Clone)]
enum ObsScalar<'a> {
    Null,
    Bool,
    Int(i128),
    Float(f64, Option<Decimal128>),
    Str(&'a str),
    Binary,
}
fn float_obs(v: f64) -> ObsScalar<'static> {
    let dec = v
        .is_finite()
        .then(|| Decimal128::from_str_exact(&format!("{v}")))
        .flatten()
        .filter(|d| d.to_f64_lossy() == v);
    ObsScalar::Float(v, dec)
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
    dec_bounds: Option<(Decimal128, Decimal128)>,
    bin_count: u64,
    num_kll: Option<FlatKll<f64>>,
    num_dd: Option<DdSketch>,
    lens: [(u32, u32); 3],
    total_str_chars: u64,
    str_ull: UltraLogLog,
    str_top_k: BTreeMap<String, u64>,
    enum_cap: usize,
    format_mask: u16,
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
            dec_bounds: None,
            bin_count: 0,
            num_kll: None,
            num_dd: None,
            lens: [(u32::MAX, 0); 3],
            total_str_chars: 0,
            str_ull: UltraLogLog::with_precision(8),
            str_top_k: BTreeMap::new(),
            enum_cap: opts.max_enum_values.max(1),
            format_mask: 0x7F,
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
            + self.arr_pos_types.capacity() * core::mem::size_of::<ST>()
            + self
                .str_top_k
                .keys()
                .map(|k| 48 + k.capacity())
                .sum::<usize>()
            + self
                .prop_presence
                .keys()
                .map(|k| 48 + k.capacity())
                .sum::<usize>()
            + self.shapes.capacity() * core::mem::size_of::<ShapeCluster>()
            + self
                .shapes
                .iter()
                .map(ShapeCluster::estimated_bytes)
                .sum::<usize>()
    }
    fn sketch_bytes(&self) -> usize {
        self.num_kll.as_ref().map_or(0, FlatKll::estimated_bytes)
            + self.num_dd.as_ref().map_or(0, DdSketch::estimated_bytes)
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
    fn evict_top_k_min(&mut self) -> Option<(u64, usize)> {
        let (k, v, cap) = self
            .str_top_k
            .iter()
            .min_by(|(ka, ca), (kb, cb)| ca.cmp(cb).then_with(|| kb.cmp(ka)))
            .map(|(k, &v)| (k.clone(), v, k.capacity()))?;
        self.str_top_k.remove(&k);
        Some((v, 48 + cap))
    }
    /// Observes a scalar and returns `(removed_bytes, added_bytes)` for incremental budget updates.
    fn observe_scalar(
        &mut self,
        val: ObsScalar<'_>,
        det_fmt: bool,
        rng: &mut SplitMix64,
    ) -> (usize, usize) {
        self.total_count = self.total_count.saturating_add(1);
        match val {
            ObsScalar::Null => {
                self.type_counts[0] = self.type_counts[0].saturating_add(1);
                (0, 0)
            }
            ObsScalar::Bool => {
                self.type_counts[1] = self.type_counts[1].saturating_add(1);
                (0, 0)
            }
            ObsScalar::Binary => {
                self.bin_count = self.bin_count.saturating_add(1);
                (0, 0)
            }
            ObsScalar::Int(v) => {
                let before = self.sketch_bytes();
                self.type_counts[2] = self.type_counts[2].saturating_add(1);
                fold_pair(&mut self.int_bounds, Some((v, v)), i128::min, i128::max);
                let d = Decimal128::from_i128(v);
                fold_pair(
                    &mut self.dec_bounds,
                    Some((d, d)),
                    core::cmp::min,
                    core::cmp::max,
                );
                self.record_num(v as f64, rng);
                (before, self.sketch_bytes())
            }
            ObsScalar::Float(v, exact_dec) => {
                let before = self.sketch_bytes();
                self.type_counts[3] = self.type_counts[3].saturating_add(1);
                match exact_dec {
                    Some(d) => {
                        fold_pair(
                            &mut self.dec_bounds,
                            Some((d, d)),
                            core::cmp::min,
                            core::cmp::max,
                        );
                    }
                    None => self.flags |= F_NUM_LOSSY,
                }
                self.record_num(v, rng);
                (before, self.sketch_bytes())
            }
            ObsScalar::Str(s) => {
                let n = self.type_counts[4].saturating_add(1);
                self.type_counts[4] = n;
                let cl = u32::try_from(s.chars().count()).unwrap_or(u32::MAX);
                self.lens[0] = (self.lens[0].0.min(cl), self.lens[0].1.max(cl));
                self.total_str_chars = self.total_str_chars.saturating_add(u64::from(cl));
                let h = hash_bytes(s.as_bytes(), 0x517c_c1b7_2722_0a95);
                self.str_ull.insert_hash(h);
                let (mut sub, mut add) = (0usize, 0usize);
                if s.len() > MAX_KEY_BYTES {
                    self.flags |= F_TOPK_OVF;
                } else if let Some(c) = self.str_top_k.get_mut(s) {
                    *c = c.saturating_add(1);
                } else if self.str_top_k.len() < self.enum_cap {
                    let owned = String::from(s);
                    add = 48 + owned.capacity();
                    self.str_top_k.insert(owned, 1);
                } else {
                    self.flags |= F_TOPK_OVF;
                    if let Some((vc, evicted)) = self.evict_top_k_min() {
                        sub = evicted;
                        let owned = String::from(s);
                        add = 48 + owned.capacity();
                        self.str_top_k.insert(owned, vc.saturating_add(1));
                    }
                }
                if det_fmt && self.format_mask != 0 {
                    let mut keep = 0u16;
                    for (i, &fmt) in FMTS.iter().enumerate() {
                        let bit = 1u16 << i;
                        if (self.format_mask & bit) != 0
                            && super::validate::validate_format(fmt, s, false)
                        {
                            keep |= bit;
                        }
                    }
                    self.format_mask = keep;
                }
                (sub, add)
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
    fn evict_prop_min(&mut self) {
        if let Some(k) = self
            .prop_presence
            .iter()
            .min_by(|(ka, ca), (kb, cb)| ca.cmp(cb).then_with(|| kb.cmp(ka)))
            .map(|(k, _)| k.clone())
        {
            self.prop_presence.remove(&k);
        }
    }
    fn add_prop(&mut self, k: &str, c: u64) {
        if k.len() > MAX_KEY_BYTES {
            self.flags |= F_PROP_OVF;
            return;
        }
        if let Some(sc) = self.prop_presence.get_mut(k) {
            *sc = sc.saturating_add(c);
        } else {
            self.prop_presence.insert(k.into(), c);
            if self.prop_presence.len() > MAX_PROP_PRESENCE {
                self.flags |= F_PROP_OVF;
                self.evict_prop_min();
            }
        }
    }
    fn insert_shape_no_trunc(&mut self, cl: ShapeCluster) {
        if let Some(s) = self.shapes.iter_mut().find(|c| {
            c.key_counts.len() == cl.key_counts.len()
                && c.key_counts.keys().eq(cl.key_counts.keys())
        }) {
            s.merge_with(&cl);
        } else {
            self.shapes.push(cl);
        }
    }
    fn finish_shapes(&mut self) {
        sort_shapes(&mut self.shapes);
        if self.shapes.len() > self.shape_cap {
            self.flags |= F_SHAPE_OVF;
            self.shapes.truncate(self.shape_cap);
        }
    }
    fn add_shape(&mut self, cl: ShapeCluster) {
        self.insert_shape_no_trunc(cl);
        self.finish_shapes();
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
        self.bin_count = self.bin_count.saturating_add(other.bin_count);
        fold_pair(&mut self.int_bounds, other.int_bounds, i128::min, i128::max);
        fold_pair(&mut self.num_bounds, other.num_bounds, f64::min, f64::max);
        fold_pair(
            &mut self.dec_bounds,
            other.dec_bounds,
            core::cmp::min,
            core::cmp::max,
        );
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
            let e = self.str_top_k.entry(k.clone()).or_insert(0);
            *e = e.saturating_add(c);
        }
        while self.str_top_k.len() > self.enum_cap {
            self.flags |= F_TOPK_OVF;
            self.evict_top_k_min();
        }
        self.merge_pos(&other.arr_pos_types);
        for (k, &c) in &other.prop_presence {
            let e = self.prop_presence.entry(k.clone()).or_insert(0);
            *e = e.saturating_add(c);
        }
        while self.prop_presence.len() > MAX_PROP_PRESENCE {
            self.flags |= F_PROP_OVF;
            self.evict_prop_min();
        }
        for cl in &other.shapes {
            self.insert_shape_no_trunc(cl.clone());
        }
        self.finish_shapes();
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
        let root = PathKey::new();
        let (estimated_bytes, rng) = (path_entry_bytes(&root, &st), SplitMix64::new(opts.seed));
        let paths = BTreeMap::from([(root, st)]);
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
                .saturating_add(path_entry_bytes(&key, &st));
            self.paths.insert(key.clone(), st);
        }
        key
    }
    fn mark_parent_ovf(&mut self, parent: &[PathSeg]) {
        if let Some(ps) = self.paths.get_mut(parent) {
            ps.flags |= F_PROP_OVF;
        }
    }
    /// Collapses `prefix` (which must end in `PathSeg::Prop(_)`) and relocates all descendants
    /// `[prefix..., rest...]` into `[prefix[..len-1]..., MapVal, rest...]` without orphaning them.
    fn collapse_prop_prefix(&mut self, prefix: &[PathSeg]) {
        if prefix.is_empty() {
            return;
        }
        let seed = self.opts.seed;
        let parent = &prefix[..prefix.len() - 1];
        self.mark_parent_ovf(parent);
        let to_move: Vec<PathKey> = self
            .paths
            .keys()
            .filter(|k| k.starts_with(prefix))
            .cloned()
            .collect();
        if to_move.is_empty() {
            return;
        }
        self.collapsed_paths = self.collapsed_paths.saturating_add(1);
        for old_key in to_move {
            let Some(st) = self.paths.remove(&old_key) else {
                continue;
            };
            self.estimated_bytes = self
                .estimated_bytes
                .saturating_sub(path_entry_bytes(&old_key, &st));
            let mut dst = Vec::with_capacity(old_key.len());
            dst.extend_from_slice(parent);
            dst.push(PathSeg::MapVal);
            dst.extend_from_slice(&old_key[prefix.len()..]);
            if let Some(cur) = self.paths.get_mut(&dst) {
                let before = cur.estimated_bytes();
                cur.merge(&st, seed);
                let after = cur.estimated_bytes();
                self.estimated_bytes = self
                    .estimated_bytes
                    .saturating_sub(before)
                    .saturating_add(after);
            } else {
                self.estimated_bytes = self
                    .estimated_bytes
                    .saturating_add(path_entry_bytes(&dst, &st));
                self.paths.insert(dst, st);
            }
        }
    }
    fn pick_prop_victim(&self, active_parent: Option<&[PathSeg]>) -> Option<PathKey> {
        let pick = |exact_last: bool| -> Option<PathKey> {
            let mut best: Option<(PathKey, u64)> = None;
            for (k, st) in &self.paths {
                let pref = if exact_last {
                    if !matches!(k.last(), Some(PathSeg::Prop(_))) {
                        continue;
                    }
                    k.as_slice()
                } else {
                    let Some(pidx) = k.iter().rposition(|s| matches!(s, PathSeg::Prop(_))) else {
                        continue;
                    };
                    &k[..=pidx]
                };
                if let Some(ap) = active_parent
                    && (st.total_count == 0 || ap.starts_with(pref))
                {
                    continue;
                }
                let take = match &best {
                    None => true,
                    Some((bk, bc)) => {
                        st.total_count < *bc
                            || (st.total_count == *bc
                                && (pref.len() < bk.len()
                                    || (pref.len() == bk.len() && pref > bk.as_slice())))
                    }
                };
                if take {
                    best = Some((pref.to_vec(), st.total_count));
                }
            }
            best.map(|(k, _)| k)
        };
        pick(true).or_else(|| pick(false))
    }
    fn make_room_for_map(&mut self, parent: &[PathSeg], wc: &[PathSeg]) -> bool {
        // Prefer collapsing a closed Prop sibling directly under `parent`, which creates `wc`
        // in-place without growing path count or memory.
        let sib = self
            .paths
            .iter()
            .filter(|(k, st)| {
                k.len() == parent.len() + 1
                    && k.starts_with(parent)
                    && matches!(k.last(), Some(PathSeg::Prop(_)))
                    && st.total_count > 0
            })
            .min_by(|(ka, va), (kb, vb)| {
                va.total_count.cmp(&vb.total_count).then_with(|| kb.cmp(ka))
            })
            .map(|(k, _)| k.clone());
        if let Some(vk) = sib {
            self.collapse_prop_prefix(&vk);
            if self.paths.contains_key(wc) {
                return true;
            }
        }
        if self.paths.len() < self.opts.max_active_paths
            && self.estimated_bytes < self.opts.max_bytes
        {
            self.ensure_path(wc.to_vec());
            return true;
        }
        // Try collapsing one closed global Prop victim to make room for `wc`.
        if let Some(vk) = self.pick_prop_victim(Some(parent)) {
            self.collapse_prop_prefix(&vk);
            if self.paths.contains_key(wc) {
                return true;
            }
            if self.paths.len() < self.opts.max_active_paths
                && self.estimated_bytes < self.opts.max_bytes
            {
                self.ensure_path(wc.to_vec());
                return true;
            }
        }
        false
    }
    fn enforce_budget(&mut self) {
        while self.paths.len() > self.opts.max_active_paths
            || self.estimated_bytes > self.opts.max_bytes
        {
            let Some(vk) = self.pick_prop_victim(None) else {
                break;
            };
            self.collapse_prop_prefix(&vk);
        }
    }
    fn resolve_or_collapse(&mut self, key: &[PathSeg]) -> Option<PathKey> {
        if self.paths.contains_key(key) {
            return Some(key.to_vec());
        }
        if self.paths.len() < self.opts.max_active_paths
            && self.estimated_bytes < self.opts.max_bytes
        {
            return Some(self.ensure_path(key.to_vec()));
        }
        self.collapsed_paths = self.collapsed_paths.saturating_add(1);
        for d in (1..=key.len()).rev() {
            if !matches!(key[d - 1], PathSeg::Prop(_)) {
                continue;
            }
            self.mark_parent_ovf(&key[..d - 1]);
            let mut wc = Vec::with_capacity(key.len());
            wc.extend_from_slice(&key[..d - 1]);
            wc.push(PathSeg::MapVal);
            wc.extend_from_slice(&key[d..]);
            if self.paths.contains_key(&wc) {
                return Some(wc);
            }
            if d == key.len() && self.make_room_for_map(&key[..d - 1], &wc) {
                return Some(wc);
            }
        }
        None
    }
    fn refresh_bytes(&mut self) {
        self.estimated_bytes = self
            .paths
            .iter()
            .fold(0, |a, (k, v)| a.saturating_add(path_entry_bytes(k, v)));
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
        feed_tape(&mut StreamObs::new(self), tape, 0, 0, &mut Vec::new());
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
        {
            let mut obs = StreamObs::new(self);
            for pos in 0..batch.len() {
                let row = batch.sel.as_ref().map_or(pos, |s| s[pos] as usize);
                if batch.is_outlier(row) {
                    continue;
                }
                obs.open(true);
                for (ci, col) in batch.columns.iter().enumerate() {
                    if !col.is_absent(row) {
                        match col_names.get(ci) {
                            Some(&nm) => obs.set_key_str(nm),
                            None => obs.set_key_str(&format!("col_{ci}")),
                        }
                        feed_col(&mut obs, col, row, 0);
                    }
                }
                obs.close();
            }
        }
        if batch.has_outliers() {
            for pos in 0..batch.len() {
                let row = batch.sel.as_ref().map_or(pos, |s| s[pos] as usize);
                if batch.is_outlier(row)
                    && let Some(raw) = batch.outlier_raw_bytes(row as u32)
                {
                    self.observe_json(raw)?;
                }
            }
        }
        self.refresh_bytes();
        Ok(())
    }
    /// Associatively and commutatively merges `other` into `self` (parallel worker reduction).
    pub fn merge(&mut self, other: &Self) {
        let seed = self.opts.seed;
        self.collapsed_paths = self.collapsed_paths.saturating_add(other.collapsed_paths);
        for (path, st) in &other.paths {
            match self.paths.get_mut(path) {
                Some(cur) => cur.merge(st, seed),
                None => {
                    self.paths.insert(path.clone(), st.clone());
                }
            }
        }
        self.refresh_bytes();
        self.enforce_budget();
        self.refresh_bytes();
    }
    /// Applies graduated widening to every path matching `failing_paths` (RFC 6901 instance
    /// pointers such as `""`, `"/a/b"`, `"/items/0/status"`), returning how many paths widened.
    pub fn widen_for_failures(&mut self, failing_paths: &[&str]) -> usize {
        let keys: Vec<PathKey> = self.paths.keys().cloned().collect();
        let unique_ptrs: BTreeSet<&str> = failing_paths.iter().copied().collect();
        let (s1, mut n) = (W_ENUM | W_FMT | W_BND, 0);
        let s2 = s1 | W_TUP | W_UNI | W_MAP | W_REQ;
        let mut widened: BTreeSet<PathKey> = BTreeSet::new();
        for ptr in unique_ptrs {
            let mut segs = parse_ptr_segs(ptr);
            let mut popped = false;
            loop {
                let mut matched = false;
                let mut progressed = false;
                let mut escalate_parent = false;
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
                        if !widened.insert(k.clone()) {
                            progressed = true;
                            continue;
                        }
                        let prev = st.flags;
                        let is_container = st.type_counts[5] > 0 || st.type_counts[6] > 0;
                        if !popped
                            && !segs.is_empty()
                            && ((!is_container && (prev & s1) == s1) || (prev & s2) == s2)
                        {
                            escalate_parent = true;
                        }
                        let add = if popped {
                            if (prev & s2) != s2 { s2 } else { W_TYP }
                        } else if (prev & s1) != s1 {
                            s1
                        } else if (prev & s2) != s2 {
                            s2
                        } else {
                            W_TYP
                        };
                        st.flags |= add;
                        if st.flags != prev {
                            n += 1;
                            progressed = true;
                        }
                    }
                }
                if (!matched || !progressed || escalate_parent) && !segs.is_empty() {
                    segs.pop();
                    popped = true;
                    continue;
                }
                break;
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
        for _ in 0..6 {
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
            overlay: BTreeMap::new(),
            doc: &mut doc,
            d: 0,
        }
        .build_path(&[])?;
        doc.compile()?;
        Ok(doc)
    }
}
enum KeyState {
    Named(String),
    Oversized,
}
enum FrameKind {
    Obj {
        props: BTreeMap<String, Option<String>>,
        total_keys: u32,
        prop_ovf: bool,
        shape_ovf: bool,
    },
    Arr(usize, Vec<ST>),
}
struct Frame {
    path: Option<PathKey>,
    tuple_path: Option<PathKey>,
    kind: FrameKind,
}
struct StreamObs<'a> {
    inf: &'a mut SchemaInferrer,
    stack: Vec<Frame>,
    ignored_depth: usize,
    key: Option<KeyState>,
}
impl<'a> StreamObs<'a> {
    fn new(inf: &'a mut SchemaInferrer) -> Self {
        Self {
            inf,
            stack: Vec::with_capacity(16),
            ignored_depth: 0,
            key: None,
        }
    }
    fn is_ignored(&self) -> bool {
        self.ignored_depth > 0
    }
    fn set_key_str(&mut self, s: &str) {
        if self.ignored_depth > 0 {
            self.key = None;
            return;
        }
        let capped = matches!(
            self.stack.last(),
            Some(Frame {
                kind: FrameKind::Obj {
                    props,
                    prop_ovf,
                    ..
                },
                ..
            }) if *prop_ovf || (props.len() >= MAX_OBJ_FRAME_KEYS && !props.contains_key(s))
        );
        self.key = Some(if s.len() > MAX_KEY_BYTES || capped {
            KeyState::Oversized
        } else {
            KeyState::Named(String::from(s))
        });
    }
    fn cur_paths(&self) -> (Option<PathKey>, Option<PathKey>) {
        match self.stack.last() {
            None => (Some(PathKey::new()), None),
            Some(Frame {
                path,
                tuple_path,
                kind: FrameKind::Obj { .. },
            }) => {
                let seg = match &self.key {
                    Some(KeyState::Named(k)) => PathSeg::Prop(k.clone()),
                    Some(KeyState::Oversized) => PathSeg::MapVal,
                    None => PathSeg::Prop(String::new()),
                };
                (
                    path.as_deref().map(|p| child_path(p, seg.clone())),
                    tuple_path.as_deref().map(|t| child_path(t, seg)),
                )
            }
            Some(Frame {
                path,
                tuple_path,
                kind: FrameKind::Arr(i, _),
            }) => {
                let p0 = path.as_deref().map(|p| child_path(p, PathSeg::Elem));
                let p1 = match tuple_path.as_deref() {
                    Some(t) => Some(child_path(t, PathSeg::Elem)),
                    None if *i < 16 => path
                        .as_deref()
                        .map(|p| child_path(p, PathSeg::TupleIdx(*i))),
                    None => None,
                };
                (p0, p1)
            }
        }
    }
    fn note_parent(&mut self, ty: ST, cstr: Option<&str>) {
        match self.stack.last_mut() {
            Some(Frame {
                kind:
                    FrameKind::Obj {
                        props,
                        total_keys,
                        prop_ovf,
                        shape_ovf,
                    },
                ..
            }) => match self.key.take() {
                Some(KeyState::Named(k)) => {
                    if let Some(slot) = props.get_mut(&k) {
                        *slot = cstr.filter(|s| s.len() <= 48).map(String::from);
                    } else if props.len() < MAX_OBJ_FRAME_KEYS {
                        let v = cstr.filter(|s| s.len() <= 48).map(String::from);
                        props.insert(k, v);
                        *total_keys = total_keys.saturating_add(1);
                    } else {
                        *prop_ovf = true;
                        *shape_ovf = true;
                        *total_keys = total_keys.saturating_add(1);
                    }
                }
                Some(KeyState::Oversized) => {
                    *prop_ovf = true;
                    *shape_ovf = true;
                    *total_keys = total_keys.saturating_add(1);
                }
                None => {}
            },
            Some(Frame {
                kind: FrameKind::Arr(i, pos),
                ..
            }) => {
                if *i < 16 {
                    pos.push(ty);
                }
                *i += 1;
            }
            None => {
                self.key = None;
            }
        }
    }
    fn resolve_secondary(&mut self, p: &[PathSeg]) -> Option<PathKey> {
        let r = self.inf.resolve_or_collapse(p);
        if matches!(p.last(), Some(PathSeg::TupleIdx(_))) && r.as_deref() != Some(p) {
            if let Some(ps) = self.inf.paths.get_mut(&p[..p.len() - 1]) {
                ps.flags |= W_TUP;
            }
            return None;
        }
        r
    }
    fn scalar(&mut self, val: ObsScalar<'_>) {
        if self.ignored_depth > 0 {
            self.key = None;
            return;
        }
        if self.stack.len() <= MAX_DEPTH {
            let ((p0, p1), det) = (self.cur_paths(), self.inf.opts.detect_formats);
            let r0 = p0.as_deref().and_then(|p| self.inf.resolve_or_collapse(p));
            let r1 = p1.as_deref().and_then(|p| self.resolve_secondary(p));
            for r in [r0, r1].into_iter().flatten() {
                let inf = &mut *self.inf;
                if let Some(st) = inf.paths.get_mut(&r) {
                    let (sub, add) = st.observe_scalar(val, det, &mut inf.rng);
                    inf.estimated_bytes =
                        inf.estimated_bytes.saturating_sub(sub).saturating_add(add);
                }
            }
        }
        let (ty, cs) = match val {
            ObsScalar::Null => (ST::NULL, None),
            ObsScalar::Bool => (ST::BOOL, None),
            ObsScalar::Int(_) => (ST::SEMANTIC_INT, None),
            ObsScalar::Float(_, _) => (ST::JSON_NUM, None),
            ObsScalar::Str(s) => (ST::STRING, Some(s)),
            ObsScalar::Binary => (ST::BINARY, None),
        };
        self.note_parent(ty, cs);
    }
    fn raw_num(&mut self, raw: &[u8]) {
        if self.ignored_depth > 0 {
            self.key = None;
            return;
        }
        if let Ok(s) = core::str::from_utf8(raw) {
            let flt = s.bytes().any(|b| matches!(b, b'.' | b'e' | b'E'));
            if !flt && let Ok(v) = s.parse::<i128>() {
                return self.scalar(ObsScalar::Int(v));
            }
            if let Ok(v) = s.parse::<f64>() {
                return self.scalar(ObsScalar::Float(v, Decimal128::from_str_exact(s)));
            }
        }
        self.note_parent(ST::JSON_NUM, None);
    }
    fn open(&mut self, is_obj: bool) {
        if self.ignored_depth > 0 {
            self.ignored_depth += 1;
            self.key = None;
            return;
        }
        let ty = if is_obj { ST::OBJECT } else { ST::ARRAY };
        if self.stack.len() >= MAX_DEPTH {
            if let Some(Frame {
                path: Some(p),
                tuple_path: None,
                kind: FrameKind::Arr(i, _),
            }) = self.stack.last()
                && *i < 16
                && let Some(ps) = self.inf.paths.get_mut(p)
            {
                ps.flags |= W_TUP;
            }
            self.note_parent(ty, None);
            self.ignored_depth = 1;
            return;
        }
        let (p0, p1) = self.cur_paths();
        self.note_parent(ty, None);
        let r0 = p0.as_deref().and_then(|p| self.inf.resolve_or_collapse(p));
        let r1 = p1.as_deref().and_then(|p| self.resolve_secondary(p));
        if r0.is_none() && r1.is_none() {
            self.ignored_depth = 1;
            return;
        }
        let kind = if is_obj {
            FrameKind::Obj {
                props: BTreeMap::new(),
                total_keys: 0,
                prop_ovf: false,
                shape_ovf: false,
            }
        } else {
            FrameKind::Arr(0, Vec::new())
        };
        self.stack.push(Frame {
            path: r0,
            tuple_path: r1,
            kind,
        });
    }
    fn apply_close_stats(&mut self, target: &[PathSeg], fk: FrameKind, is_tuple_slot: bool) {
        let Some(st) = self.inf.paths.get_mut(target) else {
            return;
        };
        let before = st.estimated_bytes();
        st.total_count = st.total_count.saturating_add(1);
        match fk {
            FrameKind::Obj {
                props,
                total_keys,
                prop_ovf,
                shape_ovf,
            } => {
                st.type_counts[6] = st.type_counts[6].saturating_add(1);
                st.lens[2] = (st.lens[2].0.min(total_keys), st.lens[2].1.max(total_keys));
                for k in props.keys() {
                    st.add_prop(k, 1);
                }
                if prop_ovf {
                    st.flags |= F_PROP_OVF;
                }
                if shape_ovf {
                    st.flags |= F_SHAPE_OVF;
                } else {
                    st.add_shape(ShapeCluster::from_obs(props));
                }
            }
            FrameKind::Arr(idx, pos) => {
                st.type_counts[5] = st.type_counts[5].saturating_add(1);
                let n = u32::try_from(idx).unwrap_or(u32::MAX);
                st.lens[1] = (st.lens[1].0.min(n), st.lens[1].1.max(n));
                if is_tuple_slot {
                    st.flags |= W_TUP;
                } else {
                    st.merge_pos(&pos);
                }
            }
        }
        let after = st.estimated_bytes();
        self.inf.estimated_bytes = self
            .inf
            .estimated_bytes
            .saturating_sub(before)
            .saturating_add(after);
    }
    fn close(&mut self) {
        if self.ignored_depth > 0 {
            self.ignored_depth -= 1;
            return;
        }
        let Some(Frame {
            path,
            tuple_path,
            kind,
        }) = self.stack.pop()
        else {
            return;
        };
        let dup_tuple = tuple_path.filter(|tp| path.as_ref() != Some(tp));
        match (path, dup_tuple) {
            (Some(p), Some(tp)) => {
                let kind2 = match &kind {
                    FrameKind::Obj {
                        props,
                        total_keys,
                        prop_ovf,
                        shape_ovf,
                    } => FrameKind::Obj {
                        props: props.clone(),
                        total_keys: *total_keys,
                        prop_ovf: *prop_ovf,
                        shape_ovf: *shape_ovf,
                    },
                    FrameKind::Arr(idx, pos) => FrameKind::Arr(*idx, pos.clone()),
                };
                self.apply_close_stats(&p, kind, false);
                self.apply_close_stats(&tp, kind2, true);
            }
            (Some(p), None) => self.apply_close_stats(&p, kind, false),
            (None, Some(tp)) => self.apply_close_stats(&tp, kind, true),
            (None, None) => {}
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
        if self.obs.is_ignored() {
            return ((), SinkAction::Continue);
        }
        let s = usize::try_from(lo).unwrap_or(self.src.len());
        let raw = &self.src[s..s.saturating_add(len as usize).min(self.src.len())];
        match kind {
            _ if role == NodeRole::Key || kind == TapeKind::String => {
                if role == NodeRole::Key && raw.len() > MAX_KEY_BYTES * 6 {
                    self.obs.key = Some(KeyState::Oversized);
                    return ((), SinkAction::Continue);
                }
                let bytes = if (flags & tape_flags::NEEDS_DECODE) != 0
                    && unescape_json_string(raw, &mut self.scratch).is_ok()
                {
                    self.scratch.as_slice()
                } else {
                    raw
                };
                let txt = match core::str::from_utf8(bytes) {
                    Ok(s) => Cow::Borrowed(s),
                    Err(_) => String::from_utf8_lossy(bytes),
                };
                if role == NodeRole::Key {
                    self.obs.set_key_str(&txt);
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
fn feed_date32(obs: &mut StreamObs<'_>, days: i32) {
    let mut s = String::with_capacity(16);
    write_date32_bytes(days, &mut s);
    obs.scalar(ObsScalar::Str(&s));
}
fn observe_decimal128(obs: &mut StreamObs<'_>, value: i128, scale: i8) {
    if scale == 0 {
        return obs.scalar(ObsScalar::Int(value));
    }
    if scale < 0 {
        let exp = u32::from(scale.unsigned_abs());
        if let Some(scaled) = 10i128.checked_pow(exp).and_then(|p| value.checked_mul(p)) {
            return obs.scalar(ObsScalar::Int(scaled));
        }
        let approx = (value as f64) * libm::pow(10.0, f64::from(exp));
        return obs.scalar(ObsScalar::Float(approx, None));
    }
    let sc = scale as u8;
    let approx = (value as f64) / libm::pow(10.0, f64::from(sc));
    obs.scalar(ObsScalar::Float(approx, Decimal128::new(value, sc)));
}
fn feed_tape_element(
    obs: &mut StreamObs<'_>,
    tape: &TreeTape<'_>,
    idx: usize,
    depth: usize,
    sc: &mut Vec<u8>,
) {
    let nodes = tape.nodes();
    let end = idx.saturating_add(nodes[idx].n() as usize).min(nodes.len());
    let mut attrs: Vec<(String, String)> = Vec::new();
    let mut children: Vec<(String, Vec<usize>)> = Vec::new();
    let mut all_text = String::new();
    let mut non_ws_text = String::new();
    let mut cur = idx + 2;
    while cur < end {
        let cn = nodes[cur];
        match cn.kind() {
            Some(TapeKind::String) if cn.role() == Some(NodeRole::Key) => {
                if cur + 1 < end && nodes[cur + 1].kind() == Some(TapeKind::Attr) {
                    let mut k = String::from("@");
                    k.push_str(&tape.decode_string_lossy(cn, sc));
                    let v = tape
                        .raw_bytes(nodes[cur + 1])
                        .map(|b| String::from_utf8_lossy(b).into_owned())
                        .unwrap_or_default();
                    attrs.push((k, v));
                }
                cur += 2;
            }
            Some(TapeKind::Element) => {
                let tag = nodes
                    .get(cur + 1)
                    .and_then(|tn| tape.raw_bytes(*tn))
                    .map(|b| String::from_utf8_lossy(b).into_owned())
                    .unwrap_or_default();
                if let Some((_, list)) = children.iter_mut().find(|(t, _)| *t == tag) {
                    list.push(cur);
                } else {
                    children.push((tag, alloc::vec![cur]));
                }
                cur = tape.next_sibling(cur);
            }
            Some(TapeKind::Text) => {
                if let Some(b) = tape.raw_bytes(cn) {
                    let s = String::from_utf8_lossy(b);
                    all_text.push_str(&s);
                    if !cn.is_ws_only() {
                        non_ws_text.push_str(&s);
                    }
                }
                cur += 1;
            }
            _ => cur = tape.next_sibling(cur),
        }
    }
    if attrs.is_empty() && children.is_empty() {
        return obs.scalar(ObsScalar::Str(&all_text));
    }
    obs.open(true);
    if depth < MAX_DEPTH {
        for (k, v) in attrs {
            obs.set_key_str(&k);
            obs.scalar(ObsScalar::Str(&v));
        }
        if !non_ws_text.is_empty() {
            obs.set_key_str("#text");
            obs.scalar(ObsScalar::Str(&non_ws_text));
        }
        for (tag, indices) in children {
            obs.set_key_str(&tag);
            if indices.len() == 1 {
                feed_tape(obs, tape, indices[0], depth + 1, sc);
            } else {
                obs.open(false);
                if depth + 1 < MAX_DEPTH {
                    for ci in indices {
                        feed_tape(obs, tape, ci, depth + 2, sc);
                    }
                }
                obs.close();
            }
        }
    }
    obs.close();
}
fn feed_tape(
    obs: &mut StreamObs<'_>,
    tape: &TreeTape<'_>,
    idx: usize,
    depth: usize,
    sc: &mut Vec<u8>,
) {
    if depth > MAX_DEPTH {
        return;
    }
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
        Some(TapeKind::Float) => obs.scalar(float_obs(f64::from_bits(node.lo()))),
        Some(TapeKind::Decimal64) => observe_decimal128(
            obs,
            i128::from(node.lo() as i64),
            ((node.n() >> 8) & 0xFF) as i8,
        ),
        Some(TapeKind::Number) => obs.raw_num(tape.raw_bytes(node).unwrap_or(&[])),
        Some(TapeKind::Date32) => feed_date32(obs, node.lo() as i32),
        Some(TapeKind::Timestamp64) => {
            let mut s = String::with_capacity(32);
            write_timestamp64_raw_bytes(
                node.lo() as i64,
                ((node.n() >> 16) & 3) as u8,
                (node.n() & 0xFFFF) as u16,
                &mut s,
            );
            obs.scalar(ObsScalar::Str(&s));
        }
        Some(TapeKind::Bytes) => obs.scalar(ObsScalar::Binary),
        Some(TapeKind::String | TapeKind::Text | TapeKind::Attr) => {
            obs.scalar(ObsScalar::Str(&tape.decode_string_lossy(node, sc)))
        }
        Some(k @ (TapeKind::Array | TapeKind::Object)) => {
            obs.open(k == TapeKind::Object);
            if depth < MAX_DEPTH {
                let mut c = idx + 1;
                while c < end {
                    let mut vi = c;
                    if k == TapeKind::Object {
                        vi = tape.next_sibling(c);
                        if vi >= end {
                            break;
                        }
                        let ktxt = tape.decode_string_lossy(tape.nodes()[c], sc);
                        obs.set_key_str(&ktxt);
                    }
                    feed_tape(obs, tape, vi, depth + 1, sc);
                    c = tape.next_sibling(vi);
                }
            }
            obs.close();
        }
        Some(TapeKind::Element) => feed_tape_element(obs, tape, idx, depth, sc),
        Some(TapeKind::Document) => {
            if let Some(c) =
                (idx + 1..end).find(|&i| tape.nodes()[i].kind() == Some(TapeKind::Element))
            {
                feed_tape(obs, tape, c, depth, sc);
            }
        }
        _ => {}
    }
}
#[cfg(feature = "__columnar")]
fn feed_ts64(obs: &mut StreamObs<'_>, ticks: i64, unit: crate::model::columnar::TimeUnit, tz: u16) {
    let mut s = String::with_capacity(32);
    write_timestamp64_bytes(ticks, unit, tz, &mut s);
    obs.scalar(ObsScalar::Str(&s));
}
#[cfg(feature = "__columnar")]
fn feed_str_bytes(obs: &mut StreamObs<'_>, b: &[u8]) {
    match core::str::from_utf8(b) {
        Ok(s) => obs.scalar(ObsScalar::Str(s)),
        Err(_) => obs.scalar(ObsScalar::Str(&String::from_utf8_lossy(b))),
    }
}
#[cfg(feature = "__columnar")]
fn feed_variant_ref(obs: &mut StreamObs<'_>, vref: VariantRef<'_>, depth: usize) {
    if depth > MAX_DEPTH {
        return;
    }
    match vref {
        VariantRef::Null => obs.scalar(ObsScalar::Null),
        VariantRef::Bool(_) => obs.scalar(ObsScalar::Bool),
        VariantRef::Int8(n) => obs.scalar(ObsScalar::Int(i128::from(n))),
        VariantRef::Int16(n) => obs.scalar(ObsScalar::Int(i128::from(n))),
        VariantRef::Int32(n) => obs.scalar(ObsScalar::Int(i128::from(n))),
        VariantRef::Int64(n) => obs.scalar(ObsScalar::Int(i128::from(n))),
        VariantRef::Float64(f) => obs.scalar(float_obs(f)),
        VariantRef::Decimal4 { value, scale } => observe_decimal128(obs, i128::from(value), scale),
        VariantRef::Decimal8 { value, scale } => observe_decimal128(obs, i128::from(value), scale),
        VariantRef::Decimal16 { value, scale } => observe_decimal128(obs, value, scale),
        VariantRef::Date32(d) => feed_date32(obs, d),
        VariantRef::Timestamp64 { ticks, unit, tz_id } => feed_ts64(obs, ticks, unit, tz_id),
        VariantRef::Str(b) => feed_str_bytes(obs, b),
        VariantRef::Binary(_) => obs.scalar(ObsScalar::Binary),
        VariantRef::Array(arr) => {
            obs.open(false);
            if depth < MAX_DEPTH {
                for i in 0..arr.len() {
                    if let Some(el) = arr.get(i) {
                        feed_variant_ref(obs, el, depth + 1);
                    }
                }
            }
            obs.close();
        }
        VariantRef::Object(obj) => {
            obs.open(true);
            if depth < MAX_DEPTH {
                for i in 0..obj.len() {
                    if let Some((kb, val)) = obj.get_at(i) {
                        match core::str::from_utf8(kb) {
                            Ok(s) => obs.set_key_str(s),
                            Err(_) => obs.set_key_str(&String::from_utf8_lossy(kb)),
                        }
                        feed_variant_ref(obs, val, depth + 1);
                    }
                }
            }
            obs.close();
        }
    }
}
#[cfg(feature = "__columnar")]
fn feed_value_view(obs: &mut StreamObs<'_>, vv: ValueView<'_>, depth: usize) {
    if depth > MAX_DEPTH {
        return;
    }
    match vv {
        ValueView::Absent => {}
        ValueView::Null => obs.scalar(ObsScalar::Null),
        ValueView::Bool(_) => obs.scalar(ObsScalar::Bool),
        ValueView::Int32(n) => obs.scalar(ObsScalar::Int(i128::from(n))),
        ValueView::Int64(n) => obs.scalar(ObsScalar::Int(i128::from(n))),
        ValueView::UInt64(n) => obs.scalar(ObsScalar::Int(i128::from(n))),
        ValueView::Int128(n) => obs.scalar(ObsScalar::Int(n.get())),
        ValueView::Float64(f) => obs.scalar(float_obs(f)),
        ValueView::Decimal128 { value, scale, .. } => observe_decimal128(obs, value.get(), scale),
        ValueView::BigInt { neg, limbs } => match limbs {
            [] => obs.scalar(ObsScalar::Int(0)),
            &[lo] if !neg => obs.scalar(ObsScalar::Int(i128::from(lo))),
            &[lo] => obs.scalar(ObsScalar::Int(-i128::from(lo))),
            &[lo, hi] => {
                let mag = u128::from(lo) | (u128::from(hi) << 64);
                if neg && mag == (i128::MAX as u128) + 1 {
                    obs.scalar(ObsScalar::Int(i128::MIN));
                } else if let Ok(v) = i128::try_from(mag) {
                    obs.scalar(ObsScalar::Int(if neg { -v } else { v }));
                } else {
                    let f = mag as f64;
                    obs.scalar(ObsScalar::Float(if neg { -f } else { f }, None));
                }
            }
            _ => {
                let f = limbs.iter().rev().fold(0.0f64, |acc, &w| {
                    acc * 18_446_744_073_709_551_616.0 + (w as f64)
                });
                obs.scalar(ObsScalar::Float(if neg { -f } else { f }, None));
            }
        },
        ValueView::Date32(d) => feed_date32(obs, d),
        ValueView::Timestamp64 { ticks, unit, tz_id } => feed_ts64(obs, ticks, unit, tz_id),
        ValueView::Utf8(b) => feed_str_bytes(obs, b),
        ValueView::Binary(_) => obs.scalar(ObsScalar::Binary),
        ValueView::Variant(raw) => {
            if let Some((meta, val)) = decode_variant_framed(raw)
                && let Some(vref) = VariantRef::decode(meta, val)
            {
                feed_variant_ref(obs, vref, depth);
            } else {
                obs.scalar(ObsScalar::Null);
            }
        }
        ValueView::List(items) => {
            obs.open(false);
            if depth < MAX_DEPTH {
                for item in items {
                    feed_value_view(obs, item.as_view(), depth + 1);
                }
            }
            obs.close();
        }
        ValueView::Struct(fields) => {
            obs.open(true);
            if depth < MAX_DEPTH {
                for (name, val) in fields {
                    if !val.is_absent() {
                        obs.set_key_str(name);
                        feed_value_view(obs, val.as_view(), depth + 1);
                    }
                }
            }
            obs.close();
        }
    }
}
#[cfg(feature = "__columnar")]
fn feed_col(obs: &mut StreamObs<'_>, col: &ColumnVector<'_>, mut row: usize, depth: usize) {
    if depth > MAX_DEPTH {
        return;
    }
    if col.is_absent(row) {
        return;
    }
    if !col.is_valid(row) {
        return obs.scalar(ObsScalar::Null);
    }
    let mut cur = col;
    while let ColumnData::Dictionary { keys, values } = &cur.data {
        row = keys.get(row);
        cur = values.as_ref();
        if cur.is_absent(row) {
            return;
        }
        if !cur.is_valid(row) {
            return obs.scalar(ObsScalar::Null);
        }
    }
    if let Some(vv) = cur.row_view(row) {
        return feed_value_view(obs, vv, depth);
    }
    if let Some(vref) = cur.variant_ref_at(row) {
        return feed_variant_ref(obs, vref, depth);
    }
    match &cur.data {
        ColumnData::Struct { fields, .. } => {
            obs.open(true);
            if depth < MAX_DEPTH {
                for (name, child) in fields {
                    if !child.is_absent(row) {
                        obs.set_key_str(name);
                        feed_col(obs, child, row, depth + 1);
                    }
                }
            }
            obs.close();
        }
        ColumnData::List { offsets, values } => {
            obs.open(false);
            if depth < MAX_DEPTH {
                for er in (offsets[row] as usize)..(offsets[row + 1] as usize) {
                    feed_col(obs, values, er, depth + 1);
                }
            }
            obs.close();
        }
        _ => obs.scalar(ObsScalar::Null),
    }
}
struct Builder<'a> {
    inf: &'a SchemaInferrer,
    overlay: BTreeMap<PathKey, PathStats>,
    doc: &'a mut SchemaDoc,
    d: usize,
}
impl Builder<'_> {
    fn get_stats(&self, path: &[PathSeg]) -> Option<&PathStats> {
        self.overlay.get(path).or_else(|| self.inf.paths.get(path))
    }
    fn has_path(&self, path: &[PathSeg]) -> bool {
        self.overlay.contains_key(path) || self.inf.paths.contains_key(path)
    }
    fn child(&mut self, base: &[PathSeg], seg: PathSeg) -> Res {
        self.d += 1;
        let r = self.build_path(&child_path(base, seg));
        self.d -= 1;
        r
    }
    fn build_path(&mut self, path: &[PathSeg]) -> Res {
        match (self.d <= MAX_DEPTH)
            .then(|| self.get_stats(path).cloned())
            .flatten()
        {
            Some(st) => self.build_stats(path, &st),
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
        if st.bin_count > 0 {
            mask = mask.union(ST::BINARY);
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
        if st.bin_count > 0 {
            br.push(self.doc.push_type(ST::BINARY)?);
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
        if (st.flags & (W_BND | F_NUM_LOSSY)) != 0 || st.type_counts[2] + st.type_counts[3] < 2 {
            return self.doc.push_type(mask);
        }
        let Some((lo, hi)) = st.dec_bounds else {
            return self.doc.push_type(mask);
        };
        self.doc.push_num(
            mask,
            NumSpec {
                min: Some(lo),
                max: Some(hi),
                ..NumSpec::default()
            },
        )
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
        if self.has_path(&child_path(path, PathSeg::Elem)) {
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
    fn fold_dynamic_map_subtree(&self, path: &[PathSeg]) -> BTreeMap<PathKey, PathStats> {
        let seed = self.inf.opts.seed;
        let plen = path.len();
        let mut merged: BTreeMap<PathKey, PathStats> = BTreeMap::new();
        let mut fold_one = |k: &[PathSeg], st: &PathStats| {
            if k.len() <= plen
                || !k.starts_with(path)
                || !matches!(k[plen], PathSeg::Prop(_) | PathSeg::MapVal)
            {
                return;
            }
            let mut dst = Vec::with_capacity(k.len());
            dst.extend_from_slice(path);
            dst.push(PathSeg::MapVal);
            dst.extend_from_slice(&k[plen + 1..]);
            match merged.get_mut(&dst) {
                Some(cur) => cur.merge(st, seed),
                None => {
                    merged.insert(dst, st.clone());
                }
            }
        };
        for (k, st) in &self.overlay {
            fold_one(k, st);
        }
        for (k, st) in &self.inf.paths {
            if !self.overlay.contains_key(k) {
                fold_one(k, st);
            }
        }
        merged
    }
    fn build_obj(&mut self, path: &[PathSeg], st: &PathStats) -> Res {
        let n = st.type_counts[6];
        let (min_props, max_props) = bounds_u32(st.flags, n, st.lens[2]);
        let wc = child_path(path, PathSeg::MapVal);
        if self.inf.opts.detect_maps && (st.flags & W_MAP) == 0 && should_emit_dynamic_map(st) {
            let folded = self.fold_dynamic_map_subtree(path);
            let mut prev_saved: Vec<(PathKey, Option<PathStats>)> =
                Vec::with_capacity(folded.len());
            for (k, v) in folded {
                let old = self.overlay.insert(k.clone(), v);
                prev_saved.push((k, old));
            }
            self.d += 1;
            let ap = self.build_path(&wc);
            self.d -= 1;
            for (k, old) in prev_saved {
                match old {
                    Some(v) => {
                        self.overlay.insert(k, v);
                    }
                    None => {
                        self.overlay.remove(&k);
                    }
                }
            }
            let mut sp = ObjectSpec::default();
            (sp.additional_props, sp.min_props, sp.max_props) = (Some(ap?), min_props, max_props);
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
        spec.additional_props = match self.get_stats(&wc).cloned() {
            Some(s) => {
                self.d += 1;
                let r = self.build_stats(&wc, &s)?;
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
        .map(<[u8]>::trim_ascii)
        .filter(|t| !t.is_empty())
    {
        inf.observe_json(line)?;
        recs.push(line);
    }
    inf.finish_two_pass_json(&recs, val_opts)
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
    k += u32::from(u.intersects(ST::BINARY));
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
    n >= 3 && ratio <= 0.30 && l_map < fixed_obj_mdl_bits(st)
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
    for k in cls.first()?.const_strs.keys() {
        let (mut vals, mut seen) = (Vec::with_capacity(cls.len()), BTreeSet::new());
        if cls.iter().all(|cl| match cl.const_strs.get(k) {
            Some(v) if cl.key_counts.get(k) == Some(&cl.count) && seen.insert(v.clone()) => {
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

    #[test]
    fn p0_1_depth_key_and_byte_budget_caps() {
        // Deep nesting (> MAX_DEPTH) stays bounded without quadratic PathKey allocation.
        let mut deep = String::new();
        for _ in 0..200 {
            deep.push('[');
        }
        deep.push('1');
        for _ in 0..200 {
            deep.push(']');
        }
        let mut inf_deep = SchemaInferrer::new(InferOptions::default());
        inf_deep.observe_json(deep.as_bytes()).unwrap();
        assert!(inf_deep.active_path_count() <= 2 * MAX_DEPTH + 2);

        // Single object with >128 keys + >256B key caps FrameKind::Obj and sets overflow flags.
        let long_key = "k".repeat(300);
        let mut wide = format!(r#"{{"{long_key}":0"#);
        for i in 0..160 {
            wide.push_str(&format!(r#","f{i}":{i}"#));
        }
        wide.push('}');
        let mut inf_wide = SchemaInferrer::new(InferOptions::default());
        inf_wide.observe_json(wide.as_bytes()).unwrap();
        let root_st = inf_wide.path_stats("").unwrap();
        assert_ne!(root_st.flags & F_PROP_OVF, 0);
        assert_ne!(root_st.flags & F_SHAPE_OVF, 0);
        assert_eq!(root_st.lens[2], (161, 161));
        let doc_wide = inf_wide.finish().unwrap();
        assert!(
            validate_json_bytes(
                &doc_wide,
                wide.as_bytes(),
                &ValidateOptions::default(),
                &mut ValidateScratch::new()
            )
            .valid
        );

        // Strict active_path_count <= max_active_paths (never +1) and real string-capacity bytes.
        let mut short_s = SchemaInferrer::new(InferOptions::default());
        let mut long_s = SchemaInferrer::new(InferOptions::default());
        short_s.observe_json(br#"{"s":"a"}"#).unwrap();
        let big = format!(r#"{{"s":"{}"}}"#, "x".repeat(200));
        long_s.observe_json(big.as_bytes()).unwrap();
        assert!(
            long_s.path_stats("/s").unwrap().estimated_bytes()
                > short_s.path_stats("/s").unwrap().estimated_bytes() + 100
        );

        let opts = InferOptions {
            max_active_paths: 16,
            ..InferOptions::default()
        };
        let mut capped = SchemaInferrer::new(opts);
        let mut obj = String::from("{");
        for i in 0..40 {
            if i > 0 {
                obj.push(',');
            }
            obj.push_str(&format!(r#""k{i}":{i}"#));
        }
        obj.push('}');
        capped.observe_json(obj.as_bytes()).unwrap();
        assert!(capped.active_path_count() <= 16);

        // Byte budget enforced mid-document and in merge.
        let bopts = InferOptions {
            max_active_paths: 4096,
            max_bytes: 8_000,
            ..InferOptions::default()
        };
        let mut a = SchemaInferrer::new(bopts.clone());
        let mut b = SchemaInferrer::new(bopts);
        let val = "v".repeat(200);
        for i in 0..25 {
            a.observe_json(format!(r#"{{"a{i}":"{val}"}}"#).as_bytes())
                .unwrap();
            b.observe_json(format!(r#"{{"b{i}":"{val}"}}"#).as_bytes())
                .unwrap();
        }
        assert!(a.collapsed_path_count() > 0);
        let mut merged = a.clone();
        merged.merge(&b);
        assert!(merged.estimated_bytes() <= 8_000 || merged.active_path_count() <= 3);
    }

    #[test]
    fn p0_2_collapsed_containers_keep_descendants_separate() {
        let opts = InferOptions {
            max_active_paths: 6,
            ..InferOptions::default()
        };
        let mut inf = SchemaInferrer::new(opts);
        let mut obj = String::from("{");
        for i in 0..12 {
            if i > 0 {
                obj.push(',');
            }
            obj.push_str(&format!(r#""k{i}":{{"x":{i}}}"#));
        }
        obj.push('}');
        inf.observe_json(obj.as_bytes()).unwrap();
        assert!(inf.active_path_count() <= 6);
        let mv = inf.path_stats("/{*}").expect("expected collapsed MapVal");
        assert!(mv.type_counts[6] > 0, "MapVal should record objects");
        assert_eq!(
            mv.type_counts[2], 0,
            "grandchild Int must NOT mix into parent MapVal"
        );
        let doc = inf.finish().unwrap();
        assert!(
            validate_json_bytes(
                &doc,
                obj.as_bytes(),
                &ValidateOptions::default(),
                &mut ValidateScratch::new()
            )
            .valid
        );
    }

    #[test]
    fn p0_3_tuple_with_nested_containers_validates_observed_inputs() {
        let mut sc = ValidateScratch::new();
        let vopts = ValidateOptions::default();

        // Mixed object + null in slot 1 triggers tuple mode and must not drop object observation.
        let recs1: &[&[u8]] = &[br#"["a",{"x":1}]"#, br#"["b",null]"#, br#"["c",null]"#];
        let mut inf1 = SchemaInferrer::new(InferOptions::default());
        for r in recs1 {
            inf1.observe_json(r).unwrap();
        }
        let doc1 = inf1.finish().unwrap();
        let Constraint::Array(arr1) = doc1.constraint(doc1.root) else {
            panic!("expected tuple array for recs1");
        };
        assert_eq!(doc1.prefix_items(arr1).len(), 2);
        for r in recs1 {
            assert!(
                validate_json_bytes(&doc1, r, &vopts, &mut sc).valid,
                "failed for {}",
                String::from_utf8_lossy(r)
            );
        }

        // Consistent object in slot 1 preserves object schema (not degraded to True).
        let recs2: &[&[u8]] = &[
            br#"["a",{"x":1}]"#,
            br#"["b",{"x":2}]"#,
            br#"["c",{"x":3}]"#,
        ];
        let mut inf2 = SchemaInferrer::new(InferOptions::default());
        for r in recs2 {
            inf2.observe_json(r).unwrap();
        }
        let doc2 = inf2.finish().unwrap();
        let Constraint::Array(arr) = doc2.constraint(doc2.root) else {
            panic!("expected tuple array");
        };
        let pref = doc2.prefix_items(arr);
        assert_eq!(pref.len(), 2);
        assert!(matches!(doc2.constraint(pref[1]), Constraint::Object(_)));
        for r in recs2 {
            assert!(validate_json_bytes(&doc2, r, &vopts, &mut sc).valid);
        }

        // Nested array in slot 1 validates cleanly.
        let recs3: &[&[u8]] = &[br#"["a",[1,2]]"#, br#"["b",[3,4]]"#, br#"["c",[5,6]]"#];
        let mut inf3 = SchemaInferrer::new(InferOptions::default());
        for r in recs3 {
            inf3.observe_json(r).unwrap();
        }
        let doc3 = inf3.finish().unwrap();
        for r in recs3 {
            assert!(validate_json_bytes(&doc3, r, &vopts, &mut sc).valid);
        }
    }

    #[test]
    fn p0_4_format_detection_strict_validator_parity() {
        let long_local = format!("{}@example.com", "a".repeat(65));
        let bogus: &[(&str, String)] = &[
            ("d1", "2026-02-31".into()),
            ("d2", "2025-02-29".into()),
            ("dt", "2026-05-01T12:00:60Z".into()),
            ("e1", ".a@b.c".into()),
            ("e2", "a..b@c.d".into()),
            ("e3", "a@b@c.d".into()),
            ("e4", "a@-b.c".into()),
            ("e5", long_local),
            ("u1", "http://a<b>c".into()),
            ("u2", "http://foo%ZZ".into()),
            ("u3", "http://café".into()),
        ];
        let mut inf = SchemaInferrer::new(InferOptions::default());
        let mut rec = String::from("{");
        for (i, (k, v)) in bogus.iter().enumerate() {
            if i > 0 {
                rec.push(',');
            }
            rec.push_str(&format!(r#""{k}":"{v}""#));
        }
        rec.push('}');
        inf.observe_json(rec.as_bytes()).unwrap();
        let doc = inf.finish().unwrap();
        let vopts = ValidateOptions {
            assert_format: Some(true),
            ..ValidateOptions::default()
        };
        let rep = validate_json_bytes(&doc, rec.as_bytes(), &vopts, &mut ValidateScratch::new());
        assert!(
            rep.valid,
            "bogus formats must not be asserted: {:?}",
            rep.details
        );
    }

    #[test]
    fn p0_5_exact_decimal128_bounds_for_large_int_and_float() {
        let mut sc = ValidateScratch::new();
        let vopts = ValidateOptions::default();

        // 2^53 + 1 mixed with float must preserve exact maximum 9007199254740993.
        let recs: &[&[u8]] = &[br#"{"v":9007199254740993}"#, br#"{"v":1.5}"#];
        let mut inf = SchemaInferrer::new(InferOptions::default());
        for r in recs {
            inf.observe_json(r).unwrap();
        }
        let doc = inf.finish().unwrap();
        for r in recs {
            assert!(
                validate_json_bytes(&doc, r, &vopts, &mut sc).valid,
                "failed for {}",
                String::from_utf8_lossy(r)
            );
        }
        let Constraint::Object(obj) = doc.constraint(doc.root) else {
            panic!("expected object");
        };
        let vid = obj
            .find_prop(doc.symbols.lookup("v").unwrap())
            .unwrap()
            .schema;
        let Constraint::Numeric(ns) = doc.constraint(vid) else {
            panic!("expected numeric bounds");
        };
        assert_eq!(ns.max, Some(Decimal128::from_i128(9_007_199_254_740_993)));

        // Out-of-range float (1e100) omits bounds safely rather than rejecting observed records.
        let recs2: &[&[u8]] = &[br#"{"v":1e100}"#, br#"{"v":1.5}"#];
        let mut inf2 = SchemaInferrer::new(InferOptions::default());
        for r in recs2 {
            inf2.observe_json(r).unwrap();
        }
        let doc2 = inf2.finish().unwrap();
        for r in recs2 {
            assert!(validate_json_bytes(&doc2, r, &vopts, &mut sc).valid);
        }
    }

    #[test]
    fn p0_6_dynamic_map_folds_nested_objects_and_arrays() {
        let mut sc = ValidateScratch::new();
        let vopts = ValidateOptions::default();

        // Map of objects across 8 records with disjoint keys.
        let mut inf = SchemaInferrer::new(InferOptions::default());
        let mut recs = Vec::new();
        for i in 0..8 {
            let s = format!(
                r#"{{"u{}":{{"age":{}}},"u{}":{{"age":{}}}}}"#,
                i * 2,
                10 + i,
                i * 2 + 1,
                20 + i
            );
            inf.observe_json(s.as_bytes()).unwrap();
            recs.push(s);
        }
        let doc = inf.finish().unwrap();
        let Constraint::Object(root) = doc.constraint(doc.root) else {
            panic!("expected dynamic map object");
        };
        assert!(root.props.is_empty());
        let ap = root
            .additional_props
            .expect("expected additionalProperties");
        let Constraint::Object(val_obj) = doc.constraint(ap) else {
            panic!("expected nested object schema in additionalProperties");
        };
        let age_sym = doc.symbols.lookup("age").expect("expected age prop");
        assert!(val_obj.find_prop(age_sym).is_some());
        for r in &recs {
            assert!(validate_json_bytes(&doc, r.as_bytes(), &vopts, &mut sc).valid);
        }
        assert!(
            !validate_json_bytes(&doc, br#"{"u99":{"age":"nope"}}"#, &vopts, &mut sc).valid,
            "nested object schema must reject wrong field type"
        );

        // Partial collapse on map of objects must merge both collapsed and uncollapsed descendants.
        let mut inf_p = SchemaInferrer::new(InferOptions {
            max_active_paths: 10,
            ..InferOptions::default()
        });
        for r in &recs {
            inf_p.observe_json(r.as_bytes()).unwrap();
        }
        let doc_p = inf_p.finish().unwrap();
        for r in &recs {
            assert!(validate_json_bytes(&doc_p, r.as_bytes(), &vopts, &mut sc).valid);
        }

        // Map of arrays preserves element schema.
        let mut inf_a = SchemaInferrer::new(InferOptions::default());
        let mut arecs = Vec::new();
        for i in 0..6 {
            let s = format!(
                r#"{{"k{}":[{},{}],"k{}":[{}]}}"#,
                i * 2,
                i,
                i + 1,
                i * 2 + 1,
                i + 2
            );
            inf_a.observe_json(s.as_bytes()).unwrap();
            arecs.push(s);
        }
        let doc_a = inf_a.finish().unwrap();
        let Constraint::Object(ra) = doc_a.constraint(doc_a.root) else {
            panic!("expected object");
        };
        let apa = ra.additional_props.expect("expected additionalProperties");
        assert!(matches!(doc_a.constraint(apa), Constraint::Array(_)));
        for r in &arecs {
            assert!(validate_json_bytes(&doc_a, r.as_bytes(), &vopts, &mut sc).valid);
        }
        assert!(!validate_json_bytes(&doc_a, br#"{"k99":["bad"]}"#, &vopts, &mut sc).valid);
    }

    #[test]
    fn p0_7_monoid_commutativity_shapes_overflow_and_relocation() {
        // Shape cluster merge must not evict shared cluster before summing counts.
        let opts = InferOptions {
            max_shape_clusters: 2,
            ..InferOptions::default()
        };
        let mut a = SchemaInferrer::new(opts.clone());
        let mut b = SchemaInferrer::new(opts);
        for _ in 0..2 {
            a.observe_json(br#"{"a":1}"#).unwrap();
        }
        a.observe_json(br#"{"shared":1}"#).unwrap();
        for _ in 0..2 {
            b.observe_json(br#"{"b":1}"#).unwrap();
            b.observe_json(br#"{"shared":1}"#).unwrap();
        }
        let (mut ab, mut ba) = (a.clone(), b.clone());
        ab.merge(&b);
        ba.merge(&a);
        assert_eq!(
            ab.path_stats("").unwrap().shapes,
            ba.path_stats("").unwrap().shapes
        );
        assert_eq!(ab.path_stats("").unwrap().shapes[0].count, 3);

        // Saturating counts on u64::MAX must not overflow/panic.
        let mut s1 = PathStats::new(&InferOptions::default());
        let mut s2 = PathStats::new(&InferOptions::default());
        s1.total_count = 1;
        s2.total_count = 1;
        s1.str_top_k.insert("x".into(), u64::MAX);
        s2.str_top_k.insert("x".into(), 5);
        let mut c1 = ShapeCluster {
            key_counts: BTreeMap::from([("k".into(), u64::MAX)]),
            count: u64::MAX,
            const_strs: BTreeMap::new(),
        };
        let c2 = ShapeCluster {
            key_counts: BTreeMap::from([("k".into(), 5)]),
            count: 5,
            const_strs: BTreeMap::new(),
        };
        c1.merge_with(&c2);
        assert_eq!(c1.key_counts["k"], u64::MAX);
        s1.merge(&s2, DEFAULT_INFER_SEED);
        assert_eq!(s1.str_top_k["x"], u64::MAX);

        // Symmetric merge under tight path cap relocates descendants (no orphans).
        let mopts = InferOptions {
            max_active_paths: 6,
            ..InferOptions::default()
        };
        let mut ma = SchemaInferrer::new(mopts.clone());
        let mut mb = SchemaInferrer::new(mopts);
        ma.observe_json(br#"{"a":{"x":1},"b":{"x":2}}"#).unwrap();
        mb.observe_json(br#"{"c":{"x":3},"d":{"x":4}}"#).unwrap();
        let (mut mab, mut mba) = (ma.clone(), mb.clone());
        mab.merge(&mb);
        mba.merge(&ma);
        assert_eq!(
            mab.paths.keys().collect::<Vec<_>>(),
            mba.paths.keys().collect::<Vec<_>>()
        );
        assert!(mab.active_path_count() <= 6);
        assert!(mab.path_stats("/{*}/x").is_some());
        for k in mab.paths.keys() {
            if k.len() > 1 {
                assert!(
                    mab.paths.contains_key(&k[..k.len() - 1]),
                    "orphaned path: {k:?}"
                );
            }
        }
    }

    #[test]
    fn p0_8_feed_tape_depth_cap_bytes_and_xml() {
        // Deep TreeTape does not overflow the call stack.
        let mut deep = String::new();
        for _ in 0..200 {
            deep.push('[');
        }
        deep.push('1');
        for _ in 0..200 {
            deep.push(']');
        }
        let tape = json::build(deep.as_bytes()).unwrap();
        let mut inf = SchemaInferrer::new(InferOptions::default());
        inf.observe_tape(&tape).unwrap();
        assert!(inf.finish().unwrap().compiled);

        // TapeKind::Bytes infers ST::BINARY and validates cleanly.
        let raw = b"\x01\x02\x03\x04";
        let bytes_tape = TreeTape::from_parallel_parts(
            raw,
            vec![crate::model::Node::new_raw(
                0,
                raw.len() as u32,
                TapeKind::Bytes,
                NodeRole::Value,
                0,
            )],
            Vec::new(),
            Vec::new(),
            raw.len() as u64,
        );
        let bdoc = infer_tape(&bytes_tape, InferOptions::default()).unwrap();
        assert!(bdoc.node(bdoc.root).unwrap().types.contains(ST::BINARY));
        assert!(
            super::super::validate::validate_tape(
                &bdoc,
                &bytes_tape,
                &ValidateOptions::default(),
                &mut ValidateScratch::new()
            )
            .valid
        );

        #[cfg(feature = "fmt-xml")]
        {
            let xml = br#"<order id="42"><item>apple</item><item>banana</item></order>"#;
            let (xtape, _) = crate::formats::xml::parse_xml_to_tape(xml).unwrap();
            let xdoc = infer_tape(&xtape, InferOptions::default()).unwrap();
            let Constraint::Object(obj) = xdoc.constraint(xdoc.root) else {
                panic!(
                    "expected XML root object, got {:?}",
                    xdoc.constraint(xdoc.root)
                );
            };
            assert!(
                xdoc.symbols
                    .lookup("@id")
                    .and_then(|s| obj.find_prop(s))
                    .is_some()
            );
            let item_id = obj
                .find_prop(xdoc.symbols.lookup("item").unwrap())
                .unwrap()
                .schema;
            assert!(matches!(xdoc.constraint(item_id), Constraint::Array(_)));
        }
    }

    #[cfg(feature = "__columnar")]
    #[test]
    fn p0_9_columnar_neg_scale_temporal_binary_dict_variant_outliers() {
        use crate::model::columnar::{
            BufferBacking, BufferBackingList, DictKeys, LogicalType, StringView, TimeUnit,
            VariantColumn, encode_variant_metadata, variant_enc,
        };
        use alloc::boxed::Box;
        use alloc::sync::Arc;

        let mut batch = VectorBatch::new_with_schema(
            &[
                LogicalType::Decimal {
                    precision: 10,
                    scale: -2,
                },
                LogicalType::Date32,
                LogicalType::Timestamp64 {
                    unit: TimeUnit::Millisecond,
                    tz_id: 1,
                },
                LogicalType::Binary,
            ],
            3,
        );
        batch.columns[0] = ColumnVector::new(
            LogicalType::Decimal {
                precision: 10,
                scale: -2,
            },
            ColumnData::FlatI128(vec![5, 7, 9]),
        );
        batch.columns[1] = ColumnVector::new(
            LogicalType::Date32,
            ColumnData::FlatI32(vec![19_723, 19_724, 19_725]),
        );
        batch.columns[2] = ColumnVector::new(
            LogicalType::Timestamp64 {
                unit: TimeUnit::Millisecond,
                tz_id: 1,
            },
            ColumnData::FlatI64(vec![
                1_704_067_200_000,
                1_704_153_600_000,
                1_704_240_000_000,
            ]),
        );
        batch.columns[3] = ColumnVector::new(
            LogicalType::Binary,
            ColumnData::StringView {
                views: vec![
                    StringView::new_inline(b"\xde\xad"),
                    StringView::new_inline(b"\xbe\xef"),
                    StringView::new_inline(b"\xca\xfe"),
                ],
                buffers: BufferBackingList::Empty,
            },
        );

        // Dictionary-encoded Struct column.
        let dict_struct_vals = ColumnVector::new(
            LogicalType::Struct(Arc::from([(Box::from("n"), LogicalType::Int64)])),
            ColumnData::Struct {
                fields: vec![(
                    Box::from("n"),
                    ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![10, 20])),
                )],
                len: 2,
            },
        );
        batch.columns.push(ColumnVector::new(
            LogicalType::Dict {
                key_bits: 16,
                value_type: Box::new(dict_struct_vals.logical_type.clone()),
            },
            ColumnData::Dictionary {
                keys: DictKeys::U16(vec![0, 1, 0]),
                values: Arc::new(dict_struct_vals),
            },
        ));

        // Dictionary-encoded List column.
        let dict_list_vals = ColumnVector::new(
            LogicalType::List(Box::new(LogicalType::Int64)),
            ColumnData::List {
                offsets: vec![0, 2, 3],
                values: Box::new(ColumnVector::new(
                    LogicalType::Int64,
                    ColumnData::FlatI64(vec![1, 2, 3]),
                )),
            },
        );
        batch.columns.push(ColumnVector::new(
            LogicalType::Dict {
                key_bits: 16,
                value_type: Box::new(dict_list_vals.logical_type.clone()),
            },
            ColumnData::Dictionary {
                keys: DictKeys::U16(vec![0, 1, 0]),
                values: Arc::new(dict_list_vals),
            },
        ));

        // Container Variant column holding `{"k": 1}`.
        let meta = encode_variant_metadata(&[b"k"]);
        let mut vviews = Vec::new();
        let mut vbufs = BufferBackingList::Empty;
        for v in [1i64, 2, 3] {
            let mut fv = Vec::new();
            variant_enc::encode_i64(&mut fv, v);
            let mut obj_bytes = Vec::new();
            variant_enc::encode_object(&mut obj_bytes, &[(0, fv.as_slice())]);
            let sv = StringView::try_new_inline(&obj_bytes).unwrap_or_else(|| {
                let len = obj_bytes.len();
                let bi = vbufs.push(BufferBacking::from_vec(obj_bytes));
                StringView::new_outline(&vbufs.as_slice()[bi as usize].as_slice()[..len], bi, 0)
            });
            vviews.push(sv);
        }
        let vcol = VariantColumn::from_parts(meta, vviews, vbufs);
        batch.columns.push(ColumnVector::new(
            LogicalType::Variant,
            ColumnData::Variant(Box::new(vcol)),
        ));
        batch.raw_len = 3;

        // Mark row 2 as an outlier with raw JSON introducing an extra field.
        let outlier_raw: &[u8] =
            br#"{"dec":900,"day":"2024-01-03","ts":"2024-01-03T00:00:00Z","extra":"ok"}"#;
        batch.mark_outlier(2);
        batch.record_outlier_bytes(2, outlier_raw, BufferBacking::Borrowed(outlier_raw));

        let mut inf = SchemaInferrer::new(InferOptions::default());
        inf.observe_batch(&batch, &["dec", "day", "ts", "bin", "ds", "dl", "var"])
            .unwrap();
        assert_eq!(inf.path_stats("/dec").unwrap().int_bounds, Some((500, 900)));
        assert!(inf.path_stats("/extra").is_some());

        let doc = inf.finish().unwrap();
        let Constraint::Object(obj) = doc.constraint(doc.root) else {
            panic!("expected root object");
        };
        let prop = |name: &str| {
            obj.find_prop(doc.symbols.lookup(name).unwrap())
                .unwrap()
                .schema
        };
        match doc.constraint(prop("day")) {
            Constraint::String(sp) => assert_eq!(sp.format, Some(StringFormat::Date as u16)),
            other => panic!("expected Date string, got {other:?}"),
        }
        match doc.constraint(prop("ts")) {
            Constraint::String(sp) => assert_eq!(sp.format, Some(StringFormat::DateTime as u16)),
            other => panic!("expected DateTime string, got {other:?}"),
        }
        assert!(doc.node(prop("bin")).unwrap().types.contains(ST::BINARY));
        assert!(matches!(doc.constraint(prop("ds")), Constraint::Object(_)));
        assert!(matches!(doc.constraint(prop("dl")), Constraint::Array(_)));
        assert!(matches!(doc.constraint(prop("var")), Constraint::Object(_)));
    }

    #[test]
    fn p1_1_single_16_field_object_stays_fixed_struct() {
        let mut s = String::from("{");
        for i in 0..20 {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&format!(r#""field_{i}":{i}"#));
        }
        s.push('}');
        let doc = infer_json(s.as_bytes(), InferOptions::default()).unwrap();
        let Constraint::Object(obj) = doc.constraint(doc.root) else {
            panic!("expected fixed root object");
        };
        assert_eq!(obj.props.len(), 20);
        assert!(obj.additional_props.is_none());
    }

    #[test]
    fn p1_2_widen_dedup_and_ancestor_container_constraints() {
        // Duplicate pointers only advance one widening stage per call.
        let mut inf = SchemaInferrer::new(InferOptions::default());
        inf.observe_json(br#"{"a":"x"}"#).unwrap();
        inf.observe_json(br#"{"a":"x"}"#).unwrap();
        assert_eq!(inf.widen_for_failures(&["/a", "/a", "/a"]), 1);
        assert_eq!(inf.path_stats("/a").unwrap().flags & W_TYP, 0);

        // Parent constraints (/obj/extra and /arr/2) widen parent container, not root to True.
        let mut inf2 = SchemaInferrer::new(InferOptions::default());
        for i in 0..4 {
            inf2.observe_json(
                format!(r#"{{"obj":{{"kind":"a","v":{i}}},"arr":["s{i}",{i}]}}"#).as_bytes(),
            )
            .unwrap();
            inf2.observe_json(
                format!(r#"{{"obj":{{"kind":"b","w":"x"}},"arr":["t{i}",{i}]}}"#).as_bytes(),
            )
            .unwrap();
        }
        let extra = br#"{"obj":{"kind":"a","v":9,"extra":true},"arr":["u",1,2]}"#;
        let doc = inf2
            .finish_two_pass_json(&[extra], &ValidateOptions::default())
            .unwrap();
        assert!(
            matches!(doc.constraint(doc.root), Constraint::Object(_)),
            "root must remain Object, got {:?}, root flags={:#x}",
            doc.constraint(doc.root),
            inf2.path_stats("").unwrap().flags
        );
        assert!(
            validate_json_bytes(
                &doc,
                extra,
                &ValidateOptions::default(),
                &mut ValidateScratch::new()
            )
            .valid
        );
    }
}
