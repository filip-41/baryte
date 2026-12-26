//! Resumable fork-stack `JqVm` (`no_std + alloc`, zero `unsafe`, Miri-verified) with unified
//! `BufferBacking` / `StringView` zero-copy boundary, `Arc<ColumnVector>` dictionary pass-through,
//! and lossless Parquet VARIANT v1 output materialization.

#![forbid(unsafe_code)]

mod exec;
mod jq;
mod jq_exec;
mod jq_math;
mod jq_time;
mod sq;
mod store;
mod value;

use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use crate::engine::EngineError;
use crate::engine::budget::MemoryReservation;
use crate::host::CancelToken;
use crate::ir::JqProgram;
use crate::model::columnar::{
    BATCH_SIZE, BudgetAccount, BufferBacking, BufferBackingList, ColumnData, ColumnVector,
    LogicalType, MAX_VARIANT_DEPTH, OutlierRows, ScalarValue, StringView, TimeUnit,
    VARIANT_EMPTY_METADATA, ValidityBitmap, VariantColumn, VariantMetadata, VariantMetadataBuilder,
    VectorBatch, decode_variant_framed, pack_variant_view, variant_enc,
};
use crate::model::value_view::ValueView;

pub use exec::ForkFrame;
#[allow(unused_imports)]
pub(crate) use exec::{DEFAULT_MAX_STEPS, STACK_EMPTY};
#[allow(unused_imports)]
pub(crate) use jq::{
    canonical_fact_name, handle_to_scalar_checked, is_truthy, write_handle_json_bytes_checked,
};
pub use jq::{
    handle_to_json, handle_to_scalar, jq_equal, type_name_of, write_handle_json_checked,
    write_handle_json_into,
};
pub use jq_exec::{
    JqEmbedHook, JqEvalError, JqEvalErrorKind, JqRunConfig, JqRunOutcome, JqRuntimeHooks,
    JqSession, ModuleMetaHook, YieldStop, eval_jq_program,
};
pub use sq::SqHostHook;
#[allow(unused_imports)]
pub(crate) use store::WarmLineSink;
pub use store::{JsonParseHook, VmConstWatermark, VmStore};
#[allow(unused_imports)]
pub(crate) use value::{ARENA_FLAG_OLD, ARENA_FLAG_SHARED};
pub use value::{
    ArenaObject, ArenaSlot, ArenaSlotKind, BigIntVal, FactOverlay, ValueArena, ValueHandle,
    ValueTag,
};

/// Zero-allocation [`ValueHandle`] -> [`ValueView`] borrow for scalar VM values (returns `None`
/// for containers, closures, patterns, and unpromoted `TreeNode`/`VariantRef` handles).
#[inline]
pub(super) fn handle_as_view<'a>(
    h: &'a ValueHandle,
    store: &'a VmStore<'_>,
) -> Option<ValueView<'a>> {
    Some(match h.tag() {
        ValueTag::Null => ValueView::Null,
        ValueTag::Absent => ValueView::Absent,
        ValueTag::Bool => ValueView::Bool(h.as_bool().unwrap_or(false)),
        ValueTag::Int => ValueView::Int64(h.as_i64().unwrap_or(0)),
        ValueTag::UInt => ValueView::UInt64(h.as_u64().unwrap_or(0)),
        ValueTag::Float => ValueView::Float64(h.as_f64().unwrap_or(0.0)),
        ValueTag::Date32 => ValueView::Date32(h.as_date32().unwrap_or(0)),
        ValueTag::Timestamp64 => {
            let (ticks, tz_id, unit) = h.as_timestamp64().unwrap_or((0, 0, TimeUnit::Microsecond));
            ValueView::Timestamp64 { ticks, unit, tz_id }
        }
        ValueTag::Decimal64 => {
            let (v, precision, scale) = h.as_decimal64().unwrap_or((0, 18, 0));
            ValueView::decimal128(i128::from(v), precision, scale)
        }
        ValueTag::StrInline | ValueTag::StrSpan => ValueView::Utf8(store.str_bytes(h)),
        ValueTag::BytesInline | ValueTag::BytesSpan => ValueView::Binary(store.str_bytes(h)),
        ValueTag::ArenaDecimal128 => match h
            .arena_slot()
            .and_then(|s| store.arena.slot(s))
            .map(|s| &s.kind)
        {
            Some(&ArenaSlotKind::Decimal128 {
                value,
                precision,
                scale,
            }) => ValueView::decimal128(value, precision, scale),
            _ => ValueView::Null,
        },
        ValueTag::ArenaBigInt => match h
            .arena_slot()
            .and_then(|s| store.arena.slot(s))
            .map(|s| &s.kind)
        {
            Some(ArenaSlotKind::BigInt(bi)) => ValueView::BigInt {
                neg: bi.neg,
                limbs: bi.limbs.as_slice(),
            },
            _ => ValueView::Null,
        },
        _ => return None,
    })
}

/// Direct zero-roundtrip `ValueHandle -> ValueView` dispatch for scalar stdlib builtins called
/// from `jq` and `sq`, avoiding heap `ScalarValue` + 1-row `ColumnVector` allocation on all
/// scalar handles and falling back to [`crate::engine::stdlib::dispatch_builtin`] only for
/// unboxed complex/unlisted handles.
pub(super) fn eval_vm_stdlib_builtin(
    builtin: crate::ir::BuiltinId,
    args: &[ValueHandle],
    dialect: crate::ir::EvalDialect,
    store: &mut VmStore<'_>,
) -> Result<ValueHandle, alloc::string::String> {
    if let Some(res) = try_eval_vm_stdlib_direct(builtin, args, store) {
        return res;
    }
    let cols: Vec<ColumnVector<'static>> = args
        .iter()
        .map(|&h| crate::engine::filter::const_col_for_scalar(handle_to_scalar(h, store), 1))
        .collect();
    let ctx = crate::engine::stdlib::EvalContext {
        dialect,
        row_count: 1,
        arg_errors: &[],
        intervals: &[],
    };
    let mut policy = crate::engine::filter::ErrorPolicy::FailFast;
    let out = crate::engine::stdlib::dispatch_builtin(builtin, &cols, &ctx, &mut policy)
        .map_err(|e| alloc::format!("{e}"))?;
    if out.is_absent(0) {
        Ok(ValueHandle::ABSENT)
    } else if !out.is_valid(0) {
        Ok(ValueHandle::NULL)
    } else {
        Ok(store.from_scalar(&out.slice_row_typed_scalar(0)))
    }
}

#[inline(never)]
fn try_eval_vm_stdlib_direct(
    builtin: crate::ir::BuiltinId,
    args: &[ValueHandle],
    store: &mut VmStore<'_>,
) -> Option<Result<ValueHandle, alloc::string::String>> {
    use crate::engine::eval_ops::decimal_to_f64;
    use crate::engine::stdlib::{
        bytes_to_hex, fnv1a64_bytes, html_escape_str, md5_bytes, sha256_bytes, url_decode_bytes,
        url_encode_bytes,
    };
    use crate::ir::BuiltinId as B;
    use alloc::string::String;
    use base64::Engine as _;
    use base64::engine::general_purpose::{STANDARD, URL_SAFE, URL_SAFE_NO_PAD};

    if args.is_empty() || args.len() > 2 {
        return None;
    }
    let mut views = [ValueView::Null; 2];
    for (i, h) in args.iter().enumerate() {
        let v = handle_as_view(h, store)?;
        if v.is_null_or_absent() {
            return None;
        }
        views[i] = v;
    }
    let (v0, v1) = (views[0], views[1]);
    fn bad_ty() -> String {
        String::from("type mismatch: incompatible operand types")
    }
    fn bad_cast() -> String {
        String::from("type mismatch: invalid cast")
    }
    fn req_str<'a>(v: ValueView<'a>) -> Result<&'a str, String> {
        v.as_str().ok_or_else(bad_ty)
    }
    fn req_bytes<'a>(v: ValueView<'a>) -> Result<&'a [u8], String> {
        v.as_bytes().ok_or_else(bad_ty)
    }
    fn req_f64(v: ValueView<'_>) -> Result<f64, String> {
        match v {
            ValueView::Float64(f) => Some(f),
            ValueView::Decimal128 { value, scale, .. } => Some(decimal_to_f64(value.get(), scale)),
            _ => v.as_i128().map(|n| n as f64),
        }
        .ok_or_else(bad_ty)
    }
    enum Out {
        H(ValueHandle),
        S(Vec<u8>),
        B(Vec<u8>),
    }
    let res: Result<Out, String> = match (builtin, args.len()) {
        (B::Lower, 1) => req_str(v0).map(|s| Out::S(s.to_lowercase().into_bytes())),
        (B::Upper, 1) => req_str(v0).map(|s| Out::S(s.to_uppercase().into_bytes())),
        (B::StrLen, 1) => match v0 {
            ValueView::Utf8(b) => Ok(Out::H(ValueHandle::from_i64(
                core::str::from_utf8(b).map_or(b.len(), |s| s.chars().count()) as i64,
            ))),
            ValueView::Binary(b) => Ok(Out::H(ValueHandle::from_i64(b.len() as i64))),
            _ => Err(bad_ty()),
        },
        (B::OctetLen, 1) => req_bytes(v0).map(|b| Out::H(ValueHandle::from_i64(b.len() as i64))),
        (B::StartsWith | B::EndsWith | B::Contains, 2) => match (req_str(v0), req_str(v1)) {
            (Ok(s), Ok(t)) => Ok(Out::H(ValueHandle::from_bool(match builtin {
                B::StartsWith => s.starts_with(t),
                B::EndsWith => s.ends_with(t),
                _ => s.contains(t),
            }))),
            (Err(e), _) | (_, Err(e)) => Err(e),
        },
        (
            B::Sqrt | B::Sin | B::Cos | B::Tan | B::Exp | B::Ln | B::Log2 | B::Log10 | B::Round,
            1,
        ) => req_f64(v0).map(|x| {
            Out::H(ValueHandle::from_f64(match builtin {
                B::Sqrt => libm::sqrt(x),
                B::Sin => libm::sin(x),
                B::Cos => libm::cos(x),
                B::Tan => libm::tan(x),
                B::Exp => libm::exp(x),
                B::Ln => libm::log(x),
                B::Log2 => libm::log2(x),
                B::Log10 => libm::log10(x),
                _ => libm::round(x),
            }))
        }),
        (B::Pow, 2) => match (req_f64(v0), req_f64(v1)) {
            (Ok(a), Ok(b)) => Ok(Out::H(ValueHandle::from_f64(libm::pow(a, b)))),
            (Err(e), _) | (_, Err(e)) => Err(e),
        },
        (B::ToHex, 1) => match v0 {
            ValueView::Utf8(b) | ValueView::Binary(b) => Ok(Out::S(bytes_to_hex(b).into_bytes())),
            ValueView::Int64(n) => Ok(Out::S(alloc::format!("{n:x}").into_bytes())),
            ValueView::Int32(n) => Ok(Out::S(alloc::format!("{n:x}").into_bytes())),
            _ => Err(bad_ty()),
        },
        (B::Base64Encode, 1) => req_bytes(v0).map(|b| Out::S(STANDARD.encode(b).into_bytes())),
        (B::Base64UrlEncode, 1) => {
            req_bytes(v0).map(|b| Out::S(URL_SAFE_NO_PAD.encode(b).into_bytes()))
        }
        (B::Base64UrlDecode, 1) => req_str(v0).and_then(|s| {
            URL_SAFE_NO_PAD
                .decode(s)
                .or_else(|_| URL_SAFE.decode(s))
                .map(Out::B)
                .map_err(|_| bad_cast())
        }),
        (B::UrlEncode, 1) => req_bytes(v0).map(|b| Out::S(url_encode_bytes(b))),
        (B::UrlDecode, 1) => req_str(v0).and_then(|s| {
            url_decode_bytes(s.as_bytes())
                .map(Out::S)
                .ok_or_else(bad_cast)
        }),
        (B::HtmlEscape, 1) => {
            req_str(v0).map(|s| Out::S(html_escape_str(s, "&#x27;").into_bytes()))
        }
        (B::Sha256, 1) => {
            req_bytes(v0).map(|b| Out::S(bytes_to_hex(&sha256_bytes(b)).into_bytes()))
        }
        (B::Md5, 1) => req_bytes(v0).map(|b| Out::S(bytes_to_hex(&md5_bytes(b)).into_bytes())),
        (B::Fnv1a64, 1) => req_bytes(v0).map(|b| Out::H(ValueHandle::from_u64(fnv1a64_bytes(b)))),
        _ => return None,
    };
    Some(res.map(|o| match o {
        Out::H(h) => h,
        Out::S(b) => store.alloc_owned_str(&b),
        Out::B(b) => store.alloc_owned_bytes(&b),
    }))
}

#[derive(Default)]
struct CurBatch<'src> {
    col_arcs: Vec<Arc<ColumnVector<'src>>>,
    sel: Option<Vec<u32>>,
    source_seq: u64,
    next_sub_seq: u32,
    outlier_mask: Option<ValidityBitmap>,
    outlier_rows: Option<OutlierRows<'src>>,
}

/// Resumable `VectorBatch <-> JqVm` operator driven by the unified [`JqSession`] with mid-row
/// [`BATCH_SIZE`] suspension, zero-clone `Arc<ColumnVector>` `Dictionary` pass-through, pinned
/// output typing, and `MemoryReservation` / [`BudgetAccount`] hooks.
pub struct VectorVmOperator<'src> {
    session: JqSession<'static>,
    output_type: Option<LogicalType>,
    emitted_output_type: Option<LogicalType>,
    passthrough_cols: Vec<usize>,
    output_budget: Option<Arc<dyn BudgetAccount>>,
    /// Persistent VM store.
    pub store: VmStore<'src>,
    /// Per-step bytecode execution limit (defaults to `DEFAULT_MAX_STEPS`).
    pub max_steps: u64,
    cur: CurBatch<'src>,
    cur_inputs: Vec<ValueHandle>,
    cur_row: usize,
    suspended_mid_row: bool,
    /// Cumulative emitted rows.
    pub total_emitted: u64,
    /// Cumulative mid-row suspensions performed at `Op::Ret`.
    pub mid_row_suspensions: u64,
}

impl<'src> VectorVmOperator<'src> {
    /// Constructs a [`VectorVmOperator`] from a compiled [`JqProgram`] and [`VmStore`].
    #[must_use]
    pub fn from_program(program: &JqProgram, mut store: VmStore<'src>) -> Self {
        let mut session = JqSession::from_owned(Arc::new(program.clone()));
        session.init_consts(&mut store);
        Self {
            session,
            output_type: program.output_type.clone(),
            emitted_output_type: None,
            passthrough_cols: program.passthrough_cols.clone(),
            output_budget: None,
            store,
            max_steps: DEFAULT_MAX_STEPS,
            cur: CurBatch::default(),
            cur_inputs: Vec::new(),
            cur_row: 0,
            suspended_mid_row: false,
            total_emitted: 0,
            mid_row_suspensions: 0,
        }
    }

    /// Attaches a [`BudgetAccount`] for tracking materialized output allocations.
    #[inline]
    #[must_use]
    pub fn with_output_budget(mut self, budget: Arc<dyn BudgetAccount>) -> Self {
        self.output_budget = Some(budget);
        self
    }

    /// Feeds one input [`VectorBatch`] together with its per-row [`ValueHandle`] inputs.
    pub fn push_input(&mut self, batch: VectorBatch<'src>, row_inputs: Vec<ValueHandle>) {
        let raw_len = batch.raw_len();
        let (sel, active_inputs) = match batch.sel {
            Some(sel) => {
                assert!(sel.iter().all(|&r| (r as usize) < raw_len));
                let inputs = if row_inputs.len() == sel.len() {
                    row_inputs
                } else {
                    assert_eq!(row_inputs.len(), raw_len);
                    sel.iter().map(|&r| row_inputs[r as usize]).collect()
                };
                (Some(sel), inputs)
            }
            None => {
                assert_eq!(raw_len, row_inputs.len());
                (None, row_inputs)
            }
        };
        let source_seq = batch.batch_seq;
        self.cur = CurBatch {
            col_arcs: batch.columns.into_iter().map(Arc::new).collect(),
            sel,
            source_seq,
            next_sub_seq: 0,
            outlier_mask: batch.outlier_mask,
            outlier_rows: batch.outlier_rows,
        };
        self.cur_inputs = active_inputs;
        (self.cur_row, self.suspended_mid_row) = (0, false);
        self.session.clear_row_state();
    }

    /// Emits the next output [`VectorBatch`] capped at [`BATCH_SIZE`] rows using `reservation` and
    /// cooperative `cancel` polling inside the unified VM loop.
    pub fn get_output_with_cancel(
        &mut self,
        mut budget: Option<&mut MemoryReservation>,
        cancel: Option<&dyn CancelToken>,
    ) -> Result<Option<VectorBatch<'src>>, EngineError> {
        let n_in = self.cur_inputs.len();
        if self.cur.col_arcs.is_empty() && self.cur_inputs.is_empty() {
            return Ok(None);
        }
        if self.cur_row >= n_in {
            self.cur = CurBatch::default();
            return Ok(None);
        }
        let (mut yielded, mut parent_rows) = (
            Vec::with_capacity(BATCH_SIZE),
            Vec::with_capacity(BATCH_SIZE),
        );
        let cfg = JqRunConfig {
            max_steps: self.max_steps,
            max_mem_bytes: 0,
            ..JqRunConfig::default()
        };
        let mut hooks = JqRuntimeHooks {
            cancel,
            ..JqRuntimeHooks::default()
        };
        while self.cur_row < n_in && yielded.len() < BATCH_SIZE {
            let mut row_in = self.cur_inputs[self.cur_row];
            let phys = self
                .cur
                .sel
                .as_ref()
                .map_or(self.cur_row as u32, |s| s[self.cur_row]);
            if !self.suspended_mid_row {
                self.session.reset_for_row(&mut self.store, &hooks);
            }
            let before = yielded.len();
            let stop = match self.session.step_row(
                &mut row_in,
                &mut yielded,
                BATCH_SIZE,
                &mut self.store,
                cfg,
                &mut hooks,
                budget.as_deref_mut(),
                &mut self.cur_inputs[self.cur_row + 1..],
            ) {
                Ok(s) => s,
                Err(err) if matches!(err.kind, JqEvalErrorKind::Halt(0)) => {
                    self.cur_inputs[self.cur_row] = row_in;
                    parent_rows.resize(yielded.len(), phys);
                    self.cur_row = n_in;
                    self.suspended_mid_row = false;
                    break;
                }
                Err(err) => return Err(err.to_engine_error()),
            };
            self.cur_inputs[self.cur_row] = row_in;
            if yielded.len() > before {
                parent_rows.resize(yielded.len(), phys);
            }
            match stop {
                YieldStop::BatchFull => {
                    if self.session.has_live_forks() {
                        self.suspended_mid_row = true;
                        self.mid_row_suspensions += 1;
                    } else {
                        (self.cur_row, self.suspended_mid_row) = (self.cur_row + 1, false);
                    }
                    break;
                }
                YieldStop::RowDone => {
                    (self.cur_row, self.suspended_mid_row) = (self.cur_row + 1, false);
                }
            }
        }
        if let Some(b) = budget
            && self.store.sync_reservation(b).is_err()
        {
            self.store.compact_if_needed_with_visitor(true, |visit| {
                self.session.visit_all_roots(&mut *visit);
                yielded.iter_mut().for_each(&mut *visit);
                self.cur_inputs[self.cur_row..]
                    .iter_mut()
                    .for_each(&mut *visit);
            });
            self.store.sync_reservation(b)?;
        }
        if yielded.is_empty() {
            if self.cur_row >= n_in {
                self.cur = CurBatch::default();
            }
            return Ok(None);
        }
        let out_len = yielded.len();
        self.total_emitted += out_len as u64;
        let expected_ty = self
            .output_type
            .as_ref()
            .or(self.emitted_output_type.as_ref());
        let out_col = materialize_vm_output(
            &mut yielded,
            &mut self.store,
            self.output_budget.as_ref(),
            expected_ty,
        )?;
        if expected_ty.is_none() && !matches!(out_col.logical_type, LogicalType::Null) {
            self.emitted_output_type = Some(out_col.logical_type.clone());
        }
        let mut columns: Vec<ColumnVector<'src>> = if self.passthrough_cols.is_empty() {
            (0..self.cur.col_arcs.len()).collect::<Vec<_>>()
        } else {
            self.passthrough_cols.clone()
        }
        .into_iter()
        .map(|idx| {
            let c = self
                .cur
                .col_arcs
                .get(idx)
                .ok_or(EngineError::ColumnOutOfBounds {
                    index: idx,
                    num_columns: self.cur.col_arcs.len(),
                })?;
            Ok(ColumnVector::wrap_dictionary_arc(
                parent_rows.clone(),
                Arc::clone(c),
            ))
        })
        .collect::<Result<Vec<_>, EngineError>>()?;
        columns.push(out_col);
        let outlier_mask = self.cur.outlier_mask.as_ref().and_then(|bm| {
            let c = bm.compact_by_sel(&parent_rows);
            (c.count_valid() > 0).then_some(c)
        });
        let outlier_rows = self
            .cur
            .outlier_rows
            .as_ref()
            .and_then(|rows| rows.compact_by_sel(&parent_rows));
        let sub_seq = self.cur.next_sub_seq;
        self.cur.next_sub_seq = self.cur.next_sub_seq.saturating_add(1);
        Ok(Some(VectorBatch {
            columns,
            sel: None,
            raw_len: out_len,
            batch_seq: self.cur.source_seq,
            batch_sub_seq: sub_seq,
            outlier_mask,
            outlier_rows,
        }))
    }

    /// Emits the next output [`VectorBatch`] capped at [`BATCH_SIZE`] rows using `reservation`.
    pub fn get_output_with_reservation(
        &mut self,
        budget: Option<&mut MemoryReservation>,
    ) -> Result<Option<VectorBatch<'src>>, EngineError> {
        self.get_output_with_cancel(budget, None)
    }

    /// Emits the next output [`VectorBatch`] without a [`MemoryReservation`].
    pub fn get_output(&mut self) -> Result<Option<VectorBatch<'src>>, EngineError> {
        self.get_output_with_cancel(None, None)
    }

    /// Compacts the internal [`VmStore`] between completed input batches, retaining only constants.
    pub fn compact_idle_store(&mut self) {
        if self.cur_row < self.cur_inputs.len() {
            return;
        }
        self.cur = CurBatch::default();
        self.cur_inputs.clear();
        (self.cur_row, self.suspended_mid_row) = (0, false);
        self.session.clear_row_state();
        if self.store.scratch_bytes() > 0
            || !self.store.arena.is_empty()
            || self.store.buffers.len() > 1
        {
            self.store.compact_if_needed_with_visitor(true, |visit| {
                self.session.visit_cached_roots(&mut *visit);
            });
        }
    }

    /// Detaches chunk-borrowed strings and attached tapes across all live roots and rebinds to
    /// `next_chunk`.
    #[must_use]
    pub fn detach_and_rebind<'next>(mut self, next_chunk: &'next [u8]) -> VectorVmOperator<'next> {
        let has_pending = self.cur_row < self.cur_inputs.len();
        let store = self
            .store
            .detach_and_rebind_with_visitor(next_chunk, |visit| {
                self.session.visit_all_roots(&mut *visit);
                if has_pending {
                    self.cur_inputs[self.cur_row..]
                        .iter_mut()
                        .for_each(&mut *visit);
                }
            });
        if !has_pending {
            self.cur_inputs.clear();
        }
        let cur = if has_pending {
            CurBatch {
                col_arcs: self
                    .cur
                    .col_arcs
                    .into_iter()
                    .map(|c| Arc::new(Arc::unwrap_or_clone(c).into_owned()))
                    .collect(),
                sel: self.cur.sel,
                source_seq: self.cur.source_seq,
                next_sub_seq: self.cur.next_sub_seq,
                outlier_mask: self.cur.outlier_mask,
                outlier_rows: self.cur.outlier_rows.map(|r| {
                    r.into_owned_with_budget(None)
                        .expect("untracked outlier detach")
                }),
            }
        } else {
            (self.cur_row, self.suspended_mid_row) = (0, false);
            CurBatch::default()
        };
        VectorVmOperator {
            session: self.session,
            output_type: self.output_type,
            emitted_output_type: self.emitted_output_type,
            passthrough_cols: self.passthrough_cols,
            output_budget: self.output_budget,
            store,
            max_steps: self.max_steps,
            cur,
            cur_inputs: self.cur_inputs,
            cur_row: self.cur_row,
            suspended_mid_row: self.suspended_mid_row,
            total_emitted: self.total_emitted,
            mid_row_suspensions: self.mid_row_suspensions,
        }
    }
}

fn collect_node_keys(
    node: jq::NodeRef<'_>,
    store: &VmStore<'_>,
    mb: &mut VariantMetadataBuilder,
    depth: usize,
) -> Result<(), EngineError> {
    if depth >= MAX_VARIANT_DEPTH {
        return Err(EngineError::InvalidPlan(
            "variant nesting depth limit exceeded",
        ));
    }
    if let jq::NodeRef::Handle(h) = node {
        if let Some((tid, _)) = h.as_tree_node()
            && store.tape_view(tid).is_none()
        {
            return Err(EngineError::InvalidPlan(
                "unwired TreeNode handle cannot be encoded as Variant",
            ));
        }
        if h.tag() == ValueTag::VariantRef {
            if let Some((m, _)) = decode_variant_framed(store.str_bytes(&h))
                && m != VARIANT_EMPTY_METADATA
                && let Some(pm) = VariantMetadata::parse(m)
            {
                (0..pm.len() as u32)
                    .filter_map(|i| pm.get_key(i))
                    .for_each(|k| {
                        let _ = mb.intern(k);
                    });
            }
            return Ok(());
        }
    }
    let mut tmp = Vec::new();
    match jq::unpack_node(node, store) {
        jq::UnpackedNode::Array(kids) => {
            for k in kids {
                collect_node_keys(k, store, mb, depth + 1)?;
            }
        }
        jq::UnpackedNode::Object(pairs) => {
            for (k, v) in pairs {
                let _ = mb.intern(k.as_bytes(store, &mut tmp));
                collect_node_keys(v, store, mb, depth + 1)?;
            }
        }
        _ => {}
    }
    Ok(())
}

pub(super) fn collect_object_keys(
    h: ValueHandle,
    store: &VmStore<'_>,
    mb: &mut VariantMetadataBuilder,
    depth: usize,
) -> Result<(), EngineError> {
    collect_node_keys(jq::NodeRef::Handle(h), store, mb, depth)
}

fn encode_node_variant(
    node: jq::NodeRef<'_>,
    store: &VmStore<'_>,
    meta: Option<&VariantMetadata<'_>>,
    out: &mut Vec<u8>,
    depth: usize,
) -> Result<(), EngineError> {
    if depth >= MAX_VARIANT_DEPTH {
        return Err(EngineError::InvalidPlan(
            "variant nesting depth limit exceeded",
        ));
    }
    if let jq::NodeRef::Handle(h) = node {
        if let Some((tid, _)) = h.as_tree_node()
            && store.tape_view(tid).is_none()
        {
            return Err(EngineError::InvalidPlan(
                "unwired TreeNode handle cannot be encoded as Variant",
            ));
        }
        if h.tag() == ValueTag::VariantRef
            && let Some((sm, raw)) = decode_variant_framed(store.str_bytes(&h))
            && !raw.is_empty()
            && (sm == VARIANT_EMPTY_METADATA || meta.is_none())
        {
            out.extend_from_slice(raw);
            return Ok(());
        }
    }
    let mut tmp = Vec::new();
    match jq::unpack_node(node, store) {
        jq::UnpackedNode::Scalar(h) => {
            if h.tag() == ValueTag::ArenaBigInt {
                if let Some(ArenaSlotKind::BigInt(bi)) = h
                    .arena_slot()
                    .and_then(|s| store.arena.slot(s))
                    .map(|s| &s.kind)
                {
                    variant_enc::encode_decimal16(
                        out,
                        bi.to_i128().ok_or(EngineError::Overflow)?,
                        0,
                    );
                } else {
                    variant_enc::encode_null(out);
                }
            } else if let Some(view) = handle_as_view(&h, store) {
                if !variant_enc::encode_value_view(out, view) {
                    return Err(EngineError::Overflow);
                }
            } else {
                variant_enc::encode_null(out);
            }
        }
        jq::UnpackedNode::Decimal16(v, s) => variant_enc::encode_decimal16(out, v, s),
        jq::UnpackedNode::TreeNum(s, has_fe) => {
            if !has_fe && let Ok(iv) = s.parse::<i64>() {
                variant_enc::encode_i64(out, iv);
            } else if !has_fe && let Ok(iv) = s.parse::<i128>() {
                variant_enc::encode_decimal16(out, iv, 0);
            } else {
                variant_enc::encode_f64(out, s.parse::<f64>().unwrap_or(0.0));
            }
        }
        jq::UnpackedNode::Str(k) => variant_enc::encode_str(out, k.as_bytes(store, &mut tmp)),
        jq::UnpackedNode::Bytes(b) => variant_enc::encode_binary(out, b),
        jq::UnpackedNode::Array(kids) => {
            let mut enc = Vec::with_capacity(kids.len());
            for c in kids {
                let mut buf = Vec::new();
                encode_node_variant(c, store, meta, &mut buf, depth + 1)?;
                enc.push(buf);
            }
            let refs: Vec<&[u8]> = enc.iter().map(Vec::as_slice).collect();
            variant_enc::encode_array(out, &refs);
        }
        jq::UnpackedNode::Object(pairs) => {
            let mut fields = Vec::with_capacity(pairs.len());
            for (k, v) in pairs {
                let fid = meta
                    .and_then(|m| m.find_key(k.as_bytes(store, &mut tmp)))
                    .unwrap_or(0);
                let mut vbuf = Vec::new();
                encode_node_variant(v, store, meta, &mut vbuf, depth + 1)?;
                fields.push((fid, vbuf));
            }
            fields.sort_unstable_by_key(|&(id, _)| id);
            let refs: Vec<(u32, &[u8])> =
                fields.iter().map(|(id, v)| (*id, v.as_slice())).collect();
            variant_enc::encode_object(out, &refs);
        }
    }
    Ok(())
}

pub(super) fn encode_handle_variant(
    h: ValueHandle,
    store: &VmStore<'_>,
    meta: Option<&VariantMetadata<'_>>,
    out: &mut Vec<u8>,
    depth: usize,
) -> Result<(), EngineError> {
    encode_node_variant(jq::NodeRef::Handle(h), store, meta, out, depth)
}

fn materialize_zero_copy_views<'src>(
    vals: &[ValueHandle],
    store: &mut VmStore<'src>,
    budget: Option<&Arc<dyn BudgetAccount>>,
    bin: bool,
) -> Result<(Vec<StringView>, BufferBackingList<'src>), EngineError> {
    store.flush_active_scratch_with_budget(budget)?;
    let (wi, ws) = if bin {
        (ValueTag::BytesInline, ValueTag::BytesSpan)
    } else {
        (ValueTag::StrInline, ValueTag::StrSpan)
    };
    let mut map = vec![None; store.buffers.len()];
    let mut out_bufs = BufferBackingList::Empty;
    let views = vals
        .iter()
        .map(|&h| {
            if h.tag() == wi {
                StringView::new_inline(h.inline_bytes().unwrap_or(&[]))
            } else if h.tag() == ws
                && let Some((sb, off, len)) = h.as_span()
            {
                let sl = store.get_span(sb, off, len).unwrap_or(&[]);
                StringView::try_new_inline(sl).unwrap_or_else(|| {
                    let db = *map[sb as usize]
                        .get_or_insert_with(|| out_bufs.push(store.buffers[sb as usize].clone()));
                    StringView::new_outline(sl, db, off)
                })
            } else {
                StringView::EMPTY
            }
        })
        .collect();
    Ok((views, out_bufs))
}

fn track_uniform<T: Copy + Eq>(slot: &mut Option<T>, uni: &mut bool, v: T) {
    if *slot.get_or_insert(v) != v {
        *uni = false;
    }
}

fn materialize_vm_output<'src>(
    vals: &mut [ValueHandle],
    store: &mut VmStore<'src>,
    budget: Option<&Arc<dyn BudgetAccount>>,
    expected_type: Option<&LogicalType>,
) -> Result<ColumnVector<'src>, EngineError> {
    for h in vals.iter_mut() {
        if let Some((tid, _)) = h.as_tree_node() {
            if store.tape_view(tid).is_none() {
                return Err(EngineError::InvalidPlan(
                    "unwired TreeNode handle cannot be encoded as Variant",
                ));
            }
            *h = store.unbox_tree_scalar(*h);
        }
    }
    let n = vals.len();
    let (mut val_bm, mut abs_bm) = (None, None);
    let (mut mask, mut ts_meta, mut ts_uni, mut dec_meta, mut dec_uni) =
        (0u16, None, true, None, true);
    for (i, &h) in vals.iter().enumerate() {
        match h.tag() {
            ValueTag::Null => val_bm
                .get_or_insert_with(|| ValidityBitmap::all_valid(n))
                .set_null(i),
            ValueTag::Absent => {
                val_bm
                    .get_or_insert_with(|| ValidityBitmap::all_valid(n))
                    .set_null(i);
                abs_bm
                    .get_or_insert_with(|| Box::new(ValidityBitmap::all_null(n)))
                    .set_valid(i);
            }
            ValueTag::Int => mask |= 1 << 0,
            ValueTag::Float => mask |= 1 << 1,
            ValueTag::Bool => mask |= 1 << 2,
            ValueTag::StrInline | ValueTag::StrSpan => mask |= 1 << 3,
            ValueTag::BytesInline | ValueTag::BytesSpan => mask |= 1 << 4,
            ValueTag::Date32 => mask |= 1 << 5,
            ValueTag::Timestamp64 => {
                mask |= 1 << 6;
                if let Some((_, tz, u)) = h.as_timestamp64() {
                    track_uniform(&mut ts_meta, &mut ts_uni, (tz, u));
                }
            }
            ValueTag::Decimal64 => {
                mask |= 1 << 7;
                if let Some((_, p, s)) = h.as_decimal64() {
                    track_uniform(&mut dec_meta, &mut dec_uni, (p, s));
                }
            }
            ValueTag::ArenaDecimal128 => {
                mask |= 1 << 8;
                if let Some(&ArenaSlotKind::Decimal128 {
                    precision, scale, ..
                }) = h
                    .arena_slot()
                    .and_then(|s| store.arena.slot(s))
                    .map(|s| &s.kind)
                {
                    track_uniform(&mut dec_meta, &mut dec_uni, (precision, scale));
                }
            }
            ValueTag::UInt => mask |= 1 << 9,
            _ => mask |= 1 << 10,
        }
    }

    macro_rules! flat {
        ($var:ident, $f:expr) => {
            ColumnData::$var(vals.iter().map($f).collect())
        };
    }

    let force_variant = matches!(expected_type, Some(LogicalType::Variant));
    if !force_variant && let Some(pinned) = expected_type {
        if mask == 0 {
            let data = match pinned {
                LogicalType::Int64 | LogicalType::Timestamp64 { .. } => {
                    ColumnData::FlatI64(vec![0; n])
                }
                LogicalType::Int32 | LogicalType::Date32 => ColumnData::FlatI32(vec![0; n]),
                LogicalType::UInt64 => ColumnData::FlatU64(vec![0; n]),
                LogicalType::Float64 => ColumnData::FlatF64(vec![0.0; n]),
                LogicalType::Bool => ColumnData::FlatBool(vec![0; n]),
                LogicalType::Utf8 | LogicalType::Binary => ColumnData::StringView {
                    views: vec![StringView::EMPTY; n],
                    buffers: BufferBackingList::Empty,
                },
                LogicalType::Decimal { precision, .. } if *precision <= 9 => {
                    ColumnData::FlatI32(vec![0; n])
                }
                LogicalType::Decimal { precision, .. } if *precision <= 18 => {
                    ColumnData::FlatI64(vec![0; n])
                }
                LogicalType::Decimal { .. } => ColumnData::FlatI128(vec![0; n]),
                _ => {
                    return Err(EngineError::TypeMismatch(
                        "VM output schema mismatch; pin JqProgram::output_type to LogicalType::Variant",
                    ));
                }
            };
            return Ok(ColumnVector::with_validity_and_absent(
                pinned.clone(),
                data,
                val_bm,
                abs_bm,
            ));
        }
        if *pinned == LogicalType::Float64 && (mask & !(1 | 2 | 512)) == 0 {
            let data = flat!(FlatF64, |h| {
                h.as_f64()
                    .or_else(|| h.as_i64().map(|v| v as f64))
                    .or_else(|| h.as_u64().map(|v| v as f64))
                    .unwrap_or(0.0)
            });
            return Ok(ColumnVector::with_validity_and_absent(
                LogicalType::Float64,
                data,
                val_bm,
                abs_bm,
            ));
        }
    }

    let (ty, data) = match if force_variant { u16::MAX } else { mask } {
        0 => (
            LogicalType::Null,
            ColumnData::Constant {
                value: ScalarValue::Null,
                len: n,
            },
        ),
        1 => (
            LogicalType::Int64,
            flat!(FlatI64, |h| h.as_i64().unwrap_or(0)),
        ),
        2 => (
            LogicalType::Float64,
            flat!(FlatF64, |h| h.as_f64().unwrap_or(0.0)),
        ),
        4 => (
            LogicalType::Bool,
            flat!(FlatBool, |h| u8::from(h.as_bool().unwrap_or(false))),
        ),
        8 | 16 => {
            let (views, buffers) = materialize_zero_copy_views(vals, store, budget, mask == 16)?;
            (
                if mask == 16 {
                    LogicalType::Binary
                } else {
                    LogicalType::Utf8
                },
                ColumnData::StringView { views, buffers },
            )
        }
        32 => (
            LogicalType::Date32,
            flat!(FlatI32, |h| h.as_date32().unwrap_or(0)),
        ),
        64 if ts_uni => {
            let (tz_id, unit) = ts_meta.unwrap_or((0, TimeUnit::Microsecond));
            (
                LogicalType::Timestamp64 { unit, tz_id },
                flat!(FlatI64, |h| h.as_timestamp64().map_or(0, |(t, _, _)| t)),
            )
        }
        128 if dec_uni => {
            let (precision, scale) = dec_meta.unwrap_or((18, 0));
            if precision <= 9
                && let Some(i32s) = vals
                    .iter()
                    .map(|h| {
                        h.as_decimal64()
                            .map_or(Some(0), |(v, _, _)| i32::try_from(v).ok())
                    })
                    .collect::<Option<Vec<i32>>>()
            {
                (
                    LogicalType::Decimal { precision, scale },
                    ColumnData::FlatI32(i32s),
                )
            } else {
                (
                    LogicalType::Decimal {
                        precision: if precision <= 9 { 18 } else { precision },
                        scale,
                    },
                    flat!(FlatI64, |h| h.as_decimal64().map_or(0, |(v, _, _)| v)),
                )
            }
        }
        256 if dec_uni => {
            let (precision, scale) = dec_meta.unwrap_or((38, 0));
            (
                LogicalType::Decimal { precision, scale },
                flat!(FlatI128, |h| match h
                    .arena_slot()
                    .and_then(|s| store.arena.slot(s))
                    .map(|s| &s.kind)
                {
                    Some(&ArenaSlotKind::Decimal128 { value, .. }) => value,
                    _ => 0,
                }),
            )
        }
        512 => (
            LogicalType::UInt64,
            flat!(FlatU64, |h| h.as_u64().unwrap_or(0)),
        ),
        _ => {
            let mut mb = VariantMetadataBuilder::new();
            for &h in vals.iter() {
                collect_object_keys(h, store, &mut mb, 0)?;
            }
            let (metadata, _) = mb.finish();
            let pm = VariantMetadata::parse(&metadata);
            let (mut vc, mut pack, mut enc) = (
                VariantColumn::with_capacity(n),
                Vec::new(),
                Vec::with_capacity(32),
            );
            for (i, &h) in vals.iter().enumerate() {
                if matches!(h.tag(), ValueTag::Null | ValueTag::Absent) {
                    vc.metadata.push_row_meta(i, &VARIANT_EMPTY_METADATA);
                    vc.values.push(VariantColumn::null_view());
                    continue;
                }
                if h.tag() == ValueTag::VariantRef
                    && let Some((sm, raw)) = decode_variant_framed(store.str_bytes(&h))
                    && !raw.is_empty()
                {
                    vc.metadata.push_row_meta(i, sm);
                    vc.values.push(
                        pack_variant_view(raw, &mut pack, &mut vc.buffers, budget)
                            .ok_or(EngineError::OutOfMemory)?,
                    );
                    continue;
                }
                enc.clear();
                encode_handle_variant(h, store, pm.as_ref(), &mut enc, 0)?;
                vc.metadata.push_row_meta(i, &metadata);
                vc.values.push(
                    pack_variant_view(&enc, &mut pack, &mut vc.buffers, budget)
                        .ok_or(EngineError::OutOfMemory)?,
                );
            }
            if !pack.is_empty() {
                let _ = vc.buffers.push(
                    BufferBacking::from_vec_with_budget(pack, budget)
                        .ok_or(EngineError::OutOfMemory)?,
                );
            }
            (LogicalType::Variant, ColumnData::Variant(Box::new(vc)))
        }
    };
    if let Some(pinned) = expected_type
        && ty != *pinned
    {
        return Err(EngineError::TypeMismatch(
            "VM output schema mismatch; pin JqProgram::output_type to LogicalType::Variant",
        ));
    }
    Ok(ColumnVector::with_validity_and_absent(
        ty, data, val_bm, abs_bm,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{EvalDialect, Instr, Op};

    #[test]
    fn miri_vm_mid_row_suspension_and_dict_passthrough() {
        let n: usize = if cfg!(miri) { 2_200 } else { 5_000 };
        let prog = JqProgram::new(
            vec![
                Instr::new(Op::LoadInput, 0),
                Instr::new(Op::Iter, 0),
                Instr::new(Op::Ret, 0),
            ],
            vec![],
            vec![],
            EvalDialect::Jq2vl,
        );
        let mut store = VmStore::new(b"");
        let arr = store.alloc_array((0..n as i64).map(ValueHandle::from_i64).collect());
        let mut vm = VectorVmOperator::from_program(&prog, store);
        let batch = VectorBatch {
            columns: vec![ColumnVector::new(
                LogicalType::Int64,
                ColumnData::FlatI64(vec![99]),
            )],
            sel: None,
            raw_len: 1,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };
        vm.push_input(batch, vec![arr]);
        let mut total = 0;
        while let Some(out) = vm.get_output().unwrap() {
            assert!(
                out.raw_len <= BATCH_SIZE
                    && matches!(out.columns[0].data, ColumnData::Dictionary { .. })
            );
            total += out.raw_len;
        }
        assert!(total == n && vm.mid_row_suspensions >= 1);
    }

    #[test]
    fn vm_variant_unboxing_container_cmp_bigint_overflow_setfield_and_outliers() {
        let mut store = VmStore::new(b"");

        let mut raw_null = Vec::new();
        variant_enc::encode_null(&mut raw_null);
        let mut framed_null = (VARIANT_EMPTY_METADATA.len() as u32).to_le_bytes().to_vec();
        framed_null.extend_from_slice(&VARIANT_EMPTY_METADATA);
        framed_null.extend_from_slice(&raw_null);
        assert_eq!(
            store.from_scalar(&ScalarValue::Variant(framed_null)),
            ValueHandle::NULL
        );

        let mut raw_false = Vec::new();
        variant_enc::encode_bool(&mut raw_false, false);
        let mut framed_false = (VARIANT_EMPTY_METADATA.len() as u32).to_le_bytes().to_vec();
        framed_false.extend_from_slice(&VARIANT_EMPTY_METADATA);
        framed_false.extend_from_slice(&raw_false);
        assert_eq!(
            store.from_scalar(&ScalarValue::Variant(framed_false)),
            ValueHandle::from_bool(false)
        );

        let add_prog = JqProgram::new(
            vec![
                Instr::new(Op::LoadInput, 0),
                Instr::new(Op::PushConst, 0),
                Instr::new(Op::Add, 0),
                Instr::new(Op::Ret, 0),
            ],
            vec![ScalarValue::Int64(1)],
            vec![],
            EvalDialect::Jq2vl,
        );
        let mut vm_add = VectorVmOperator::from_program(&add_prog, VmStore::new(b""));
        let b_add = VectorBatch {
            columns: vec![ColumnVector::new(
                LogicalType::Int64,
                ColumnData::FlatI64(vec![i64::MAX]),
            )],
            sel: None,
            raw_len: 1,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };
        vm_add.push_input(b_add, vec![ValueHandle::from_i64(i64::MAX)]);
        let out_add = vm_add.get_output().unwrap().unwrap();
        let ColumnData::Variant(vc) = &out_add.columns[1].data else {
            panic!("expected Variant Decimal16 for i64::MAX + 1")
        };
        assert!(matches!(
            vc.value_ref(0),
            Some(crate::model::columnar::VariantRef::Decimal16 { value, scale: 0 }) if value == i128::from(i64::MAX) + 1
        ));

        let set_prog = JqProgram::new(
            vec![
                Instr::new(Op::LoadInput, 0),
                Instr::new(Op::PushConst, 0),
                Instr::new(Op::SetField, 0),
                Instr::new(Op::Ret, 0),
            ],
            vec![ScalarValue::Int64(7)],
            vec!["a".into()],
            EvalDialect::Jq2vl,
        );
        let mut st_set = VmStore::new(b"");
        let mut mb = VariantMetadataBuilder::with_seed(3);
        let kb = mb.intern(b"b");
        let (meta_b, rm_b) = mb.finish();
        let mut v_b = Vec::new();
        variant_enc::encode_i64(&mut v_b, 99);
        let mut obj_b = Vec::new();
        variant_enc::encode_object(&mut obj_b, &[(rm_b[kb as usize], &v_b)]);
        let mut framed_obj = (meta_b.len() as u32).to_le_bytes().to_vec();
        framed_obj.extend_from_slice(&meta_b);
        framed_obj.extend_from_slice(&obj_b);
        let h_obj = st_set.from_scalar(&ScalarValue::Variant(framed_obj));

        let mut vm_set = VectorVmOperator::from_program(&set_prog, st_set);
        let mut b_set = VectorBatch {
            columns: vec![ColumnVector::new(
                LogicalType::Int64,
                ColumnData::FlatI64(vec![10, 20]),
            )],
            sel: None,
            raw_len: 2,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };
        b_set.mark_outlier(1);
        b_set.outlier_rows = Some(OutlierRows {
            entries: vec![(1, StringView::new_outline(b"raw_outlier_row", 0, 0))],
            buffers: BufferBackingList::One(BufferBacking::from_vec(b"raw_outlier_row".to_vec())),
        });
        vm_set.push_input(b_set, vec![ValueHandle::NULL, h_obj]);
        let out_set = vm_set.get_output().unwrap().unwrap();
        assert!(out_set.is_outlier(1));
        assert_eq!(out_set.outlier_rows.as_ref().unwrap().len(), 1);
        let ColumnData::Variant(vc_set) = &out_set.columns[1].data else {
            panic!("expected Variant objects")
        };
        let Some(crate::model::columnar::VariantRef::Object(o0)) = vc_set.value_ref(0) else {
            panic!("null | .a = 7 must produce object")
        };
        assert!(matches!(
            o0.get(b"a"),
            Some(
                crate::model::columnar::VariantRef::Int8(7)
                    | crate::model::columnar::VariantRef::Int64(7)
            )
        ));
        let Some(crate::model::columnar::VariantRef::Object(o1)) = vc_set.value_ref(1) else {
            panic!("variant object | .a = 7 must produce object")
        };
        assert!(matches!(
            o1.get(b"a"),
            Some(
                crate::model::columnar::VariantRef::Int8(7)
                    | crate::model::columnar::VariantRef::Int64(7)
            )
        ));
        assert!(matches!(
            o1.get(b"b"),
            Some(
                crate::model::columnar::VariantRef::Int8(99)
                    | crate::model::columnar::VariantRef::Int64(99)
            )
        ));

        let mut st_gt = VmStore::new(b"");
        let a1 = st_gt.alloc_array(vec![ValueHandle::from_i64(1), ValueHandle::from_i64(2)]);
        let a2 = st_gt.alloc_array(vec![ValueHandle::from_i64(1), ValueHandle::from_i64(3)]);
        assert_eq!(
            jq::eval_binop_dialect(
                crate::ir::JqBinOp::Gt,
                a2,
                a1,
                EvalDialect::Jq2vl.config(),
                &mut st_gt,
                jq::EvalLimits::UNBOUNDED,
            )
            .unwrap(),
            ValueHandle::from_bool(true)
        );

        let b_tree = VectorBatch {
            columns: vec![ColumnVector::new(
                LogicalType::Int64,
                ColumnData::FlatI64(vec![1]),
            )],
            sel: None,
            raw_len: 1,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };
        let tree_code = JqProgram::new(
            vec![Instr::new(Op::LoadInput, 0), Instr::new(Op::Ret, 0)],
            vec![],
            vec![],
            EvalDialect::Jq2vl,
        );
        let mut vm_tree = VectorVmOperator::from_program(&tree_code, VmStore::new(b""));
        vm_tree.push_input(b_tree, vec![ValueHandle::from_tree_node(0, 0)]);
        assert!(matches!(
            vm_tree.get_output(),
            Err(EngineError::InvalidPlan(_))
        ));

        // Decimal(12, 2) output preserves pinned precision 12 rather than widening to 18.
        let dec12 = LogicalType::Decimal {
            precision: 12,
            scale: 2,
        };
        let b_dec = VectorBatch {
            columns: vec![ColumnVector::new(
                dec12.clone(),
                ColumnData::FlatI64(vec![12345]),
            )],
            sel: None,
            raw_len: 1,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };
        let id_prog = JqProgram::new(
            vec![Instr::new(Op::LoadInput, 0), Instr::new(Op::Ret, 0)],
            vec![],
            vec![],
            EvalDialect::Sql3vl,
        );
        let mut vm_dec = VectorVmOperator::from_program(&id_prog, VmStore::new(b""));
        let h_in = vm_dec.store.from_column_row(&b_dec.columns[0], 0);
        vm_dec.push_input(b_dec, vec![h_in]);
        let out_dec = vm_dec.get_output().unwrap().unwrap();
        assert_eq!(out_dec.columns[1].logical_type, dec12);
        assert_eq!(
            out_dec.columns[1].slice_row_scalar(0),
            ScalarValue::Int64(12345)
        );
    }
}
