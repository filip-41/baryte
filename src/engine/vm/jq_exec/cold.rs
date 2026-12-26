//! Cold and slow-path opcode handlers outlined with `#[cold]` / `#[inline(never)]` so the hot
//! [`JqVm::step_yield`] dispatch loop stays compact (`< 10 KiB` in release builds).

use alloc::boxed::Box;
use alloc::string::String;
use alloc::{vec, vec::Vec};

use crate::host::CancelToken;
use crate::ir::{
    DialectConfig, EMBED_HAS_ARG2, ErrorMode, FACT_ATTR, HALT_WITH_VALUE, Instr, JqBinOp,
    JqExitCode, JqFormatKind, LogicMode, Op, THROW_STATIC,
};

use super::super::exec::{
    iter_handle_elem, lookup_field_bytes, promote_tree_object_shallow, unbox_primitive,
};
use super::super::jq::{
    BuiltinEnv, BuiltinOutcome, EvalLimits, MAX_BUILTIN_WORK, apply_with_facts, cmp_jq_checked,
    eval_binop_dialect, eval_fact_step, eval_jq_binop, eval_jq_format, eval_jq_index,
    eval_native_builtin_id, eval_neg_dialect, is_truthy, type_name_of, write_handle_json_checked,
};
use super::super::jq_math::handle_as_f64;
use super::super::sq::{SqBuiltinOut, eval_sq_builtin_id, tree_index_preserve, tree_markup_field};
use super::super::store::{LINE_TAPE_ID, VmStore};
use super::super::value::{ArenaSlotKind as ASK, BigIntVal, ValueHandle as VH, ValueTag as VT};
use super::lens::step_prov;
use super::session::{ForkKind, ForkSnap};
use super::{JqEvalError, JqEvalErrorKind, JqRunConfig, JqVm, MAX_ACC_HEAP, in_range_i64};

#[cold]
#[inline(never)]
pub(super) fn eval_err(kind: JqEvalErrorKind, msg: &str) -> JqEvalError {
    JqEvalError {
        kind,
        message: String::from(msg),
        exit_code: JqExitCode::Runtime.code(),
    }
}

#[inline]
pub(super) fn classify_limit_error(
    msg: &str,
    cancel: Option<&dyn CancelToken>,
) -> Option<JqEvalError> {
    if cancel.is_some_and(CancelToken::is_cancelled) || msg == "cancelled" {
        return Some(eval_err(JqEvalErrorKind::Cancelled, "cancelled"));
    }
    if msg.contains("exceeds memory limit") || msg.contains("memory limit exceeded") {
        return Some(eval_err(JqEvalErrorKind::Memory, msg));
    }
    if msg.contains("work budget exceeded") || msg.contains("step budget exceeded") {
        return Some(eval_err(JqEvalErrorKind::Budget, msg));
    }
    None
}

#[inline]
pub(super) fn make_limits<'a>(
    cfg: JqRunConfig,
    steps: u64,
    cancel: Option<&'a dyn CancelToken>,
    work_used: Option<&'a core::cell::Cell<usize>>,
) -> EvalLimits<'a> {
    EvalLimits {
        max_mem_bytes: cfg.max_mem_bytes,
        max_work: cfg
            .max_steps
            .saturating_sub(steps)
            .min(MAX_BUILTIN_WORK as u64) as usize,
        cancel,
        work_used,
    }
}

#[cold]
#[inline(never)]
fn eval_bool_dialect(
    val: VH,
    logic: LogicMode,
    store: &mut VmStore<'_>,
    invert: bool,
) -> Result<VH, String> {
    if logic == LogicMode::Jq2vl {
        return Ok(VH::from_bool(is_truthy(val, store) ^ invert));
    }
    let u = unbox_primitive(val, store);
    match u.tag() {
        VT::Bool => Ok(VH::from_bool(u.as_bool().unwrap_or(false) ^ invert)),
        VT::Null | VT::Absent => Ok(if !invert {
            VH::from_bool(false)
        } else if logic == LogicMode::Sq4vl {
            VH::from_bool(true)
        } else {
            VH::NULL
        }),
        _ => Err(String::from(if invert {
            "not operand must be Bool or nullish"
        } else {
            "VM condition must be Bool or nullish"
        })),
    }
}

fn extract_jq_label_id(val: VH, store: &VmStore<'_>) -> Option<u64> {
    let ASK::Object(o) = &store.arena.slot(val.arena_slot()?)?.kind else {
        return None;
    };
    if o.entries.len() != 1 || store.str_bytes(&o.entries[0].0) != b"__jq" {
        return None;
    }
    let n = handle_as_f64(o.entries[0].1, store)?;
    (n >= 0.0 && n.is_finite()).then_some(n as u64)
}

fn range_val_cond(cur: VH, to: VH, asc: bool, store: &VmStore<'_>) -> bool {
    if let (Some(cf), Some(tf)) = (handle_as_f64(cur, store), handle_as_f64(to, store)) {
        return if asc {
            cf.partial_cmp(&tf)
                .is_none_or(|o| o == core::cmp::Ordering::Less)
        } else {
            cf > tf
        };
    }
    let ord = cmp_jq_checked(cur, to, store, None).unwrap_or(core::cmp::Ordering::Equal);
    if asc {
        ord == core::cmp::Ordering::Less
    } else {
        ord == core::cmp::Ordering::Greater
    }
}

impl JqVm<'_, '_, '_, '_, '_> {
    #[cold]
    #[inline(never)]
    pub(super) fn grow_locals_and_set(&mut self, slot: u16, val: VH, prov: u32) {
        let env = &mut self.s.st.envs[self.s.st.cur_env as usize];
        env.locals.resize(slot as usize + 1, VH::NULL);
        env.local_provs.resize(slot as usize + 1, 0);
        env.locals[slot as usize] = val;
        env.local_provs[slot as usize] = prov;
    }

    #[cold]
    #[inline(never)]
    pub(super) fn grow_acc_and_set(
        &mut self,
        abs: usize,
        val: VH,
        prov: u32,
    ) -> Result<(), JqEvalError> {
        if abs >= MAX_ACC_HEAP {
            return Err(eval_err(
                JqEvalErrorKind::Memory,
                "accumulator heap limit exceeded",
            ));
        }
        self.s.st.acc_heap.resize(abs + 1, (VH::NULL, 0));
        self.s.st.acc_heap[abs] = (val, prov);
        Ok(())
    }

    #[inline]
    fn rearm_tries(forks: &mut [(ForkKind, ForkSnap)], disarmed: &[usize]) {
        let len = forks.len();
        for &ti in disarmed {
            if let Some((ForkKind::Try(_, _, _, a), _)) =
                (ti < len).then(|| forks.get_mut(ti)).flatten()
            {
                *a = true;
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn unwind_throw(&mut self, err_val: Option<VH>) -> Result<usize, JqEvalError> {
        let break_lid = err_val.and_then(|v| extract_jq_label_id(v, self.store));
        let (mut inline, mut ilen, mut ovf) = ([0usize; 8], 0usize, Vec::new());
        while let Some((kind, snap)) = self.s.st.forks.pop() {
            let hit = match kind {
                ForkKind::TryDisarm(ti) => {
                    if ilen < inline.len() {
                        inline[ilen] = ti;
                        ilen += 1;
                    } else {
                        ovf.push(ti);
                    }
                    continue;
                }
                ForkKind::Label(lid, break_pc) if break_lid == Some(lid) => Some((break_pc, None)),
                ForkKind::Try(handler_pc, opt_sup, _, true) => Some((handler_pc, Some(opt_sup))),
                _ => None,
            };
            if let Some((npc, catch)) = hit {
                Self::rearm_tries(&mut self.s.st.forks, &inline[..ilen]);
                if !ovf.is_empty() {
                    Self::rearm_tries(&mut self.s.st.forks, &ovf);
                }
                Self::restore_snap(&mut self.s.st, snap);
                if let Some(opt_sup) = catch {
                    if !opt_sup {
                        let _ = self.pop_val();
                    }
                    match err_val {
                        Some(v) => self.push_val(v)?,
                        None => self.push_val_prov(VH::NULL, 0)?,
                    }
                }
                return Ok(npc);
            }
        }
        Err(eval_err(
            JqEvalErrorKind::Runtime,
            &err_val.map_or_else(
                || String::from("runtime error"),
                |v| self.format_val_or_short(v),
            ),
        ))
    }

    #[cold]
    #[inline(never)]
    pub(super) fn throw_value(&mut self, err_val: VH) -> Result<usize, JqEvalError> {
        self.unwind_throw(Some(err_val))
    }

    #[cold]
    #[inline(never)]
    pub(super) fn format_val_or_short(&self, h: VH) -> String {
        self.store.str_ref(&h).map_or_else(
            || {
                let lim = make_limits(self.cfg, self.s.st.steps, self.hooks.cancel, None);
                let mut out = String::new();
                write_handle_json_checked(
                    h,
                    self.store,
                    &mut out,
                    lim.str_limit(),
                    lim.max_work,
                    lim.cancel,
                )
                .map_or_else(|_| self.short(h), |()| out)
            },
            String::from,
        )
    }

    #[inline(always)]
    pub(super) fn is_error_suppressed(&self) -> bool {
        self.s.st.suppress_err_depth > 0
            && self
                .s
                .st
                .forks
                .iter()
                .rev()
                .find_map(|(k, _)| match *k {
                    ForkKind::Try(_, opt_sup, alt, true) => Some(opt_sup || alt),
                    _ => None,
                })
                .unwrap_or(false)
    }

    /// Zero-alloc unwind to the innermost armed silent `?`/`try` or `?//` handler.
    #[cold]
    #[inline(never)]
    pub(super) fn throw_suppressed(&mut self) -> Result<usize, JqEvalError> {
        self.unwind_throw(None)
    }

    #[cold]
    #[inline(never)]
    pub(super) fn throw_or_cancel(&mut self, msg: String) -> Result<usize, JqEvalError> {
        if let Some(err) = classify_limit_error(&msg, self.hooks.cancel) {
            return Err(err);
        }
        if self.is_error_suppressed() {
            return self.throw_suppressed();
        }
        self.throw_msg(msg)
    }

    #[cold]
    #[inline(never)]
    pub(super) fn throw_msg(&mut self, msg: String) -> Result<usize, JqEvalError> {
        if self.is_error_suppressed() {
            return self.throw_suppressed();
        }
        let h = self.store.alloc_owned_str(msg.as_bytes());
        self.throw_value(h)
    }

    #[cold]
    #[inline(never)]
    pub(super) fn throw_invalid_path_field(
        &mut self,
        imm32: u32,
        kb: &[u8],
        target: VH,
    ) -> Result<usize, JqEvalError> {
        if self.is_error_suppressed() {
            return self.throw_suppressed();
        }
        let kh = self.lens_key_handle(imm32, kb);
        let msg = alloc::format!(
            "Invalid path expression near attempt to access element {} of {}",
            self.short(kh),
            self.short(target)
        );
        self.throw_msg(msg)
    }

    #[cold]
    #[inline(never)]
    pub(super) fn throw_cannot_index_str(
        &mut self,
        target: VH,
        imm32: u32,
        kb: &[u8],
    ) -> Result<usize, JqEvalError> {
        if self.is_error_suppressed() {
            return self.throw_suppressed();
        }
        let kh = self.lens_key_handle(imm32, kb);
        let msg = alloc::format!(
            "Cannot index {} with string ({})",
            type_name_of(target, self.store),
            self.short(kh)
        );
        self.throw_msg(msg)
    }

    #[cold]
    #[inline(never)]
    pub(super) fn throw_bad_obj_key(&mut self, ku: VH) -> Result<usize, JqEvalError> {
        if self.is_error_suppressed() {
            return self.throw_suppressed();
        }
        let msg = alloc::format!(
            "Cannot use {} ({}) as object key",
            type_name_of(ku, self.store),
            self.short(ku)
        );
        self.throw_msg(msg)
    }

    #[cold]
    #[inline(never)]
    pub(super) fn lookup_markup_field_slow(
        &mut self,
        tid: u32,
        nidx: u32,
        kb: &[u8],
        missing: VH,
    ) -> Option<VH> {
        let real_tid = if tid == LINE_TAPE_ID {
            self.store.materialize_line_tape().unwrap_or(tid)
        } else {
            tid
        };
        tree_markup_field(real_tid, nidx, kb, missing, self.store)
    }

    #[cold]
    #[inline(never)]
    pub(super) fn lookup_obj_field_slow(
        &mut self,
        target: VH,
        kb: &[u8],
        missing: VH,
    ) -> Option<VH> {
        let tu = unbox_primitive(target, self.store);
        match type_name_of(tu, self.store) {
            "null" | "absent" => Some(missing),
            "object" => Some(lookup_field_bytes(tu, kb, self.store).unwrap_or(missing)),
            _ => None,
        }
    }

    #[cold]
    #[inline(never)]
    pub(super) fn backtrack_cold(
        &mut self,
        kind: ForkKind,
        snap: ForkSnap,
    ) -> Result<Option<(usize, bool)>, JqEvalError> {
        match kind {
            ForkKind::TryDisarm(ti) => {
                if let Some((ForkKind::Try(_, _, _, a), _)) = self.s.st.forks.get_mut(ti) {
                    *a = true;
                }
            }
            ForkKind::Try(..) | ForkKind::Label(..) => {}
            ForkKind::RangeVal(rv) => {
                let (rpc, cur, to, by, asc) = *rv;
                Self::restore_snap(&mut self.s.st, snap);
                let work = core::cell::Cell::new(0usize);
                let lim = make_limits(self.cfg, self.s.st.steps, self.hooks.cancel, Some(&work));
                let add_res = eval_jq_binop(JqBinOp::Add, cur, by, self.store, lim);
                self.s.st.steps = self.s.st.steps.saturating_add(work.get() as u64);
                match add_res {
                    Ok(nxt) if range_val_cond(nxt, to, asc, self.store) => {
                        self.push_fork(ForkKind::RangeVal(Box::new((rpc, nxt, to, by, asc))))?;
                        self.push_val(nxt)?;
                        return Ok(Some((rpc + 1, false)));
                    }
                    Ok(_) => {}
                    Err(msg) => return Ok(Some((self.throw_or_cancel(msg)?, false))),
                }
            }
            ForkKind::Inputs(ipc) => {
                Self::restore_snap(&mut self.s.st, snap);
                if let Some(&v) = self.hooks.extra_inputs.get(self.s.st.input_cursor) {
                    self.s.st.input_cursor += 1;
                    if self.s.st.input_cursor < self.hooks.extra_inputs.len() {
                        self.push_fork(ForkKind::Inputs(ipc))?;
                    }
                    self.push_val(v)?;
                    return Ok(Some((ipc + 1, false)));
                }
            }
            ForkKind::EmbedStream(mut es) => {
                Self::restore_snap(&mut self.s.st, snap);
                if let Some(&v) = es.1.get(es.2) {
                    let epc = es.0;
                    es.2 += 1;
                    if es.2 < es.1.len() {
                        self.push_fork(ForkKind::EmbedStream(es))?;
                    }
                    self.push_val(v)?;
                    return Ok(Some((epc + 1, false)));
                }
            }
            ForkKind::LensEmpty(epc) => {
                Self::restore_snap(&mut self.s.st, snap);
                return Ok(Some((epc, false)));
            }
            ForkKind::Comma(..)
            | ForkKind::Iter(..)
            | ForkKind::TreeArrIter(..)
            | ForkKind::RangeInt(..) => {
                unreachable!()
            }
        }
        Ok(Some((0, true)))
    }

    #[cold]
    #[inline(never)]
    pub(super) fn exec_bool_dialect_cond(
        &mut self,
        c: VH,
        logic: LogicMode,
    ) -> Result<Result<bool, usize>, JqEvalError> {
        match eval_bool_dialect(c, logic, self.store, false) {
            Ok(v) => Ok(Ok(v.as_bool().unwrap_or(false))),
            Err(m) => Ok(Err(self.throw_msg(m)?)),
        }
    }

    #[inline(never)]
    pub(super) fn exec_binop_slow(
        &mut self,
        op: JqBinOp,
        lhs: VH,
        rhs: VH,
        dcfg: DialectConfig,
    ) -> Result<Option<usize>, JqEvalError> {
        let work = core::cell::Cell::new(0usize);
        let lim = make_limits(self.cfg, self.s.st.steps, self.hooks.cancel, Some(&work));
        let res = eval_binop_dialect(op, lhs, rhs, dcfg, self.store, lim);
        self.s.st.steps = self.s.st.steps.saturating_add(work.get() as u64);
        match res {
            Ok(v) => {
                self.push_val(v)?;
                Ok(None)
            }
            Err(m) => Ok(Some(self.throw_or_cancel(m)?)),
        }
    }

    #[cold]
    #[inline(never)]
    pub(super) fn exec_neg_or_not_slow(
        &mut self,
        is_neg: bool,
        x: VH,
        dcfg: DialectConfig,
    ) -> Result<Option<usize>, JqEvalError> {
        let res = if is_neg {
            eval_neg_dialect(x, dcfg, self.store)
        } else {
            eval_bool_dialect(x, dcfg.logic, self.store, true)
        };
        match res {
            Ok(v) => {
                self.push_val(v)?;
                Ok(None)
            }
            Err(m) => Ok(Some(self.throw_msg(m)?)),
        }
    }

    #[inline(never)]
    pub(super) fn exec_index(
        &mut self,
        pc: usize,
        opt: bool,
        missing: VH,
    ) -> Result<Option<(usize, bool)>, JqEvalError> {
        let (key, _) = self.pop_val_prov();
        let (tgt, tgt_prov) = self.pop_val_prov();
        if self.path_active() && !self.check_path_target(tgt, tgt_prov) {
            let npc = if self.is_error_suppressed() {
                self.throw_suppressed()?
            } else {
                let msg = alloc::format!(
                    "Invalid path expression near attempt to access element {} of {}",
                    self.short(key),
                    self.short(tgt)
                );
                self.throw_msg(msg)?
            };
            return Ok(Some((npc, false)));
        }
        let idx_res = if self.prog.dialect == crate::ir::EvalDialect::Sq
            && let Some((tid, nidx)) = tgt.as_tree_node()
            && let Some(idx_vh) = {
                let real_tid = if tid == LINE_TAPE_ID {
                    self.store.materialize_line_tape().unwrap_or(tid)
                } else {
                    tid
                };
                tree_index_preserve(real_tid, nidx, key, self.store)
            } {
            Ok(idx_vh)
        } else if (opt || self.is_error_suppressed())
            && !matches!(
                type_name_of(tgt, self.store),
                "null" | "absent" | "object" | "array"
            )
        {
            if opt {
                if missing == VH::ABSENT {
                    self.push_val_prov(VH::ABSENT, 0)?;
                    return Ok(None);
                }
                return Ok(Some((pc, true)));
            }
            return Ok(Some((self.throw_suppressed()?, false)));
        } else {
            let work = core::cell::Cell::new(0usize);
            let lim = make_limits(self.cfg, self.s.st.steps, self.hooks.cancel, Some(&work));
            let r = eval_jq_index(tgt, key, missing, self.store, lim);
            self.s.st.steps = self.s.st.steps.saturating_add(work.get() as u64);
            r
        };
        let v = match idx_res {
            Ok(v) => v,
            Err(m) => {
                if let Some(err) = classify_limit_error(&m, self.hooks.cancel) {
                    return Err(err);
                }
                if opt {
                    if missing == VH::ABSENT {
                        VH::ABSENT
                    } else {
                        return Ok(Some((pc, true)));
                    }
                } else {
                    return Ok(Some((self.throw_msg(m)?, false)));
                }
            }
        };
        let child_prov = if self.s.uses_path {
            let cp = step_prov(tgt_prov, tgt, key, self.store).unwrap_or_else(|| self.next_prov());
            if self.path_active() {
                self.record_path_step(key, v, cp)?;
            }
            cp
        } else {
            0
        };
        self.push_val_prov(v, child_prov)?;
        Ok(None)
    }

    #[inline(never)]
    pub(super) fn exec_iter_slow(
        &mut self,
        pc: usize,
        op: Op,
        opt: bool,
        top: VH,
        top_prov: u32,
    ) -> Result<Option<(usize, bool)>, JqEvalError> {
        if self.path_active() && !self.check_path_target(top, top_prov) {
            let npc = if self.is_error_suppressed() {
                self.throw_suppressed()?
            } else {
                let msg = alloc::format!(
                    "Invalid path expression near attempt to iterate through {}",
                    self.short(top)
                );
                self.throw_msg(msg)?
            };
            return Ok(Some((npc, false)));
        }
        let top_mat = self.store.materialize_line_handle(top);
        let iter_target = if let Some((tid, nidx)) = top_mat.as_tree_node()
            && self
                .store
                .tape_view(tid)
                .and_then(|tv| tv.object_len_and_dups(nidx as usize))
                .is_some_and(|(_, dups)| dups)
        {
            promote_tree_object_shallow(self.store, tid, nidx)
                .map_or(top_mat, VH::from_arena_object)
        } else {
            top_mat
        };
        if let Some(st) =
            iter_handle_elem(self.store, iter_target, top_prov, 0, 0, self.path_active())
        {
            if st.more {
                self.store.mark_shared(iter_target);
                self.push_fork(ForkKind::Iter(pc, iter_target, top_prov, 1, st.next_cursor))?;
            }
            if let Some(ps) = st.path_step {
                self.record_path_step(ps, st.elem, st.elem_prov)?;
            }
            self.push_val_prov(st.elem, st.elem_prov)?;
            Ok(None)
        } else if matches!(type_name_of(top, self.store), "array" | "object")
            || opt
            || op == Op::Iter
        {
            Ok(Some((pc, true)))
        } else {
            let npc = if self.is_error_suppressed() {
                self.throw_suppressed()?
            } else {
                let msg = alloc::format!(
                    "Cannot iterate over {} ({})",
                    type_name_of(top, self.store),
                    self.short(top)
                );
                self.throw_msg(msg)?
            };
            Ok(Some((npc, false)))
        }
    }

    #[inline(never)]
    pub(super) fn exec_array_push(
        &mut self,
        reg_a: u16,
        dcfg: DialectConfig,
    ) -> Result<Option<usize>, JqEvalError> {
        let (elem, (arr_h, arr_p)) = (self.pop_val(), self.get_acc_prov(reg_a));
        if dcfg.err_mode == ErrorMode::ErrorOnAbsent && elem.tag() == VT::Absent {
            return Ok(Some(
                self.throw_msg(String::from("absent value in array literal"))?,
            ));
        }
        let (next, np) = if let Some(s) = arr_h.arena_slot() {
            (self.store.array_push(s, elem), arr_p)
        } else {
            (self.store.alloc_array(vec![elem]), self.next_prov())
        };
        self.set_acc(reg_a, next, np)?;
        Ok(None)
    }

    #[inline(never)]
    pub(super) fn exec_obj_init(&mut self) -> Result<(), JqEvalError> {
        let obj = self.store.alloc_object(Vec::new());
        self.push_val(obj)
    }

    #[inline(never)]
    pub(super) fn exec_obj_insert(
        &mut self,
        dcfg: DialectConfig,
    ) -> Result<(Option<usize>, bool), JqEvalError> {
        let (val, key) = self.pop2();
        let (obj_idx, (obj, obj_p)) = (self.s.st.val_top, self.pop_val_prov());
        let ku = unbox_primitive(key, self.store);
        if !matches!(ku.tag(), VT::StrInline | VT::StrSpan) {
            return Ok((Some(self.throw_bad_obj_key(ku)?), false));
        }
        if dcfg.err_mode == ErrorMode::ErrorOnAbsent && val.tag() == VT::Absent {
            self.push_val_prov(obj, obj_p)?;
            return Ok((None, false));
        }
        if self.s.st.forks.last().is_some_and(|f| obj_idx < f.1.val.2) {
            self.store.mark_shared(obj);
        }
        let nv = self
            .store
            .set_object_field(obj.arena_slot().unwrap(), ku, val);
        self.push_val_prov(nv, obj_p)?;
        Ok((None, true))
    }

    #[inline(never)]
    pub(super) fn exec_make_object(
        &mut self,
        instr: Instr,
        dcfg: DialectConfig,
    ) -> Result<(), JqEvalError> {
        let (n, base) = (instr.reg_a as usize, instr.imm32 as usize);
        let (unique, omit_abs) = (
            (instr.flags & 1) != 0,
            dcfg.err_mode == ErrorMode::ErrorOnAbsent,
        );
        let (mut vals_buf, mut vals_heap) = ([VH::NULL; 8], Vec::new());
        let vals_slice: &mut [VH] = if n <= 8 {
            &mut vals_buf[..n]
        } else {
            vals_heap.resize(n, VH::NULL);
            &mut vals_heap
        };
        for v in vals_slice.iter_mut().rev() {
            *v = self.pop_val();
        }
        let _ = self.pop_val();
        let khs = &self.s.key_handles[base..base + n];
        let obj = if unique && !omit_abs {
            self.store
                .alloc_object((0..n).map(|i| (khs[i], vals_slice[i])).collect())
        } else {
            let mut obj = self.store.alloc_object(Vec::with_capacity(n));
            for i in 0..n {
                if !(omit_abs && vals_slice[i].tag() == VT::Absent) {
                    obj = self.store.set_object_field(
                        obj.arena_slot().unwrap(),
                        khs[i],
                        vals_slice[i],
                    );
                }
            }
            obj
        };
        self.push_val(obj)
    }

    #[cold]
    #[inline(never)]
    pub(super) fn exec_select_field_slow(
        &mut self,
        bop: JqBinOp,
        fv: VH,
        rhs: VH,
        dcfg: DialectConfig,
    ) -> Result<Result<bool, usize>, JqEvalError> {
        let work = core::cell::Cell::new(0usize);
        let lim = make_limits(self.cfg, self.s.st.steps, self.hooks.cancel, Some(&work));
        let res = eval_binop_dialect(bop, fv, rhs, dcfg, self.store, lim);
        self.s.st.steps = self.s.st.steps.saturating_add(work.get() as u64);
        match res {
            Ok(v) => Ok(Ok(is_truthy(v, self.store))),
            Err(m) => Ok(Err(self.throw_or_cancel(m)?)),
        }
    }

    #[inline(never)]
    pub(super) fn exec_builtin(
        &mut self,
        pc: usize,
        flags: u8,
        arity: usize,
        imm32: u32,
    ) -> Result<Option<(usize, bool)>, JqEvalError> {
        let by_id = (flags & Op::BUILTIN_BY_ID) != 0;
        if self.prog.dialect == crate::ir::EvalDialect::Sq {
            return self.exec_sq_builtin(pc, by_id, arity, imm32);
        }
        let Some(bid) = (if by_id {
            Some(imm32 as u16)
        } else {
            Op::jq_builtin_id(self.key_str(imm32))
        }) else {
            let msg = alloc::format!("unknown builtin {}/{arity}", self.key_str(imm32));
            return Ok(Some((self.throw_msg(msg)?, false)));
        };
        if matches!(bid, Op::JQ_BI_INPUT | Op::JQ_BI_INPUTS) && arity == 0 {
            return self.exec_inputs_builtin(pc, bid);
        }
        let (mut sa, mut ha) = ([VH::NULL; 4], Vec::new());
        let args: &mut [VH] = if arity <= 4 {
            &mut sa[..arity]
        } else {
            ha.resize(arity, VH::NULL);
            &mut ha
        };
        for i in 0..arity {
            args[if bid == Op::JQ_BI_RANGE {
                arity - 1 - i
            } else {
                i
            }] = self.pop_val();
        }
        let (input, input_prov) = self.pop_val_prov();
        if bid == Op::JQ_BI_RANGE && (1..=3).contains(&arity) {
            return self.exec_range_builtin(pc, args);
        }
        let work = core::cell::Cell::new(0usize);
        let limits = make_limits(self.cfg, self.s.st.steps, self.hooks.cancel, Some(&work));
        let mut benv = BuiltinEnv {
            now_secs: self.hooks.clock.map_or(0.0, |c| c.now_ns() as f64 / 1e9),
            module_meta: &self.prog.module_meta,
            modulemeta_hook: self.hooks.modulemeta_hook,
            json_parse: self.hooks.json_parse,
            input_filename: self.hooks.input_filename.as_deref(),
            input_line_number: self.hooks.input_line_number,
            debug_out: &mut self.hooks.debug_out,
            limits,
            uuid_counter: &mut self.s.uuid_counter,
            regex_cache: &mut self.s.regex_cache,
            regex_scratch: &mut self.s.regex_scratch,
        };
        let res = eval_native_builtin_id(bid, input, args, self.store, &mut benv);
        self.s.st.steps = self.s.st.steps.saturating_add(work.get() as u64);
        match res {
            Ok(BuiltinOutcome::Value(v)) => {
                if Op::jq_builtin_preserves_path(bid) {
                    self.push_val_prov(v, input_prov)?;
                } else {
                    self.push_val(v)?;
                }
                Ok(None)
            }
            Ok(BuiltinOutcome::Backtrack) => Ok(Some((pc, true))),
            Err(msg) => Ok(Some((self.throw_or_cancel(msg)?, false))),
        }
    }

    #[cold]
    #[inline(never)]
    fn exec_sq_builtin(
        &mut self,
        pc: usize,
        by_id: bool,
        arity: usize,
        imm32: u32,
    ) -> Result<Option<(usize, bool)>, JqEvalError> {
        let (mut sa, mut ha) = ([VH::NULL; 8], Vec::new());
        let sq_args: &mut [VH] = if arity <= 8 {
            &mut sa[..arity]
        } else {
            ha.resize(arity, VH::NULL);
            &mut ha
        };
        for i in (0..arity).rev() {
            sq_args[i] = self.pop_val();
        }
        let bid = if by_id {
            Some(imm32 as u16)
        } else {
            Op::sq_builtin_id(self.key_str(imm32))
        };
        let work = core::cell::Cell::new(0usize);
        let limits = make_limits(self.cfg, self.s.st.steps, self.hooks.cancel, Some(&work));
        let out = match bid {
            Some(id) => eval_sq_builtin_id(id, sq_args, self.prog, self.store, self.hooks, limits),
            None => Err(alloc::format!(
                "unknown sq builtin '{}'",
                self.key_str(imm32)
            )),
        };
        self.s.st.steps = self.s.st.steps.saturating_add(work.get() as u64);
        match out {
            Err(m) => Ok(Some((self.throw_or_cancel(m)?, false))),
            Ok(SqBuiltinOut::One(v)) => {
                self.push_val(v)?;
                Ok(None)
            }
            Ok(SqBuiltinOut::Stream(vs)) => Ok(self.emit_stream(pc, vs)?.then_some((pc, true))),
        }
    }

    #[cold]
    #[inline(never)]
    fn exec_inputs_builtin(
        &mut self,
        pc: usize,
        bid: u16,
    ) -> Result<Option<(usize, bool)>, JqEvalError> {
        let _ = self.pop_val();
        if self.s.st.input_cursor < self.hooks.extra_inputs.len() {
            let v = self.hooks.extra_inputs[self.s.st.input_cursor];
            self.s.st.input_cursor += 1;
            if bid == Op::JQ_BI_INPUTS && self.s.st.input_cursor < self.hooks.extra_inputs.len() {
                self.push_fork(ForkKind::Inputs(pc))?;
            }
            self.push_val(v)?;
            Ok(None)
        } else if bid == Op::JQ_BI_INPUT {
            Ok(Some((self.throw_msg(String::from("break"))?, false)))
        } else {
            Ok(Some((pc, true)))
        }
    }

    #[inline(never)]
    fn exec_range_builtin(
        &mut self,
        pc: usize,
        args: &[VH],
    ) -> Result<Option<(usize, bool)>, JqEvalError> {
        let (from_h, to_h, by_h) = match args.len() {
            1 => (VH::from_i64(0), args[0], VH::from_i64(1)),
            2 => (args[0], args[1], VH::from_i64(1)),
            _ => (args[0], args[1], args[2]),
        };
        if let (Some(fi), Some(ti), Some(bi)) = (from_h.as_i64(), to_h.as_i64(), by_h.as_i64()) {
            if !in_range_i64(fi, ti, bi) {
                return Ok(Some((pc, true)));
            }
            if let Some(nxt) = fi.checked_add(bi).filter(|&n| in_range_i64(n, ti, bi)) {
                self.push_fork(ForkKind::RangeInt(pc, nxt, ti, bi))?;
            }
            self.push_val(VH::from_i64(fi))?;
            return Ok(None);
        }
        let ord = (!matches!(by_h.tag(), VT::Null | VT::Absent))
            .then(|| {
                cmp_jq_checked(by_h, VH::from_i64(0), self.store, self.hooks.cancel)
                    .unwrap_or(core::cmp::Ordering::Equal)
            })
            .filter(|&o| o != core::cmp::Ordering::Equal);
        let Some(asc) = ord.map(|o| o == core::cmp::Ordering::Greater) else {
            return Ok(Some((pc, true)));
        };
        if !range_val_cond(from_h, to_h, asc, self.store) {
            return Ok(Some((pc, true)));
        }
        self.push_fork(ForkKind::RangeVal(Box::new((pc, from_h, to_h, by_h, asc))))?;
        self.push_val(from_h)?;
        Ok(None)
    }

    #[cold]
    #[inline(never)]
    pub(super) fn exec_cold_op(
        &mut self,
        pc: usize,
        instr: Instr,
        opt: bool,
        dcfg: DialectConfig,
        missing: VH,
    ) -> Result<(Option<(usize, bool)>, bool), JqEvalError> {
        match instr.op {
            Op::TryBegin | Op::TryEnd | Op::Label | Op::Break | Op::Throw | Op::Halt => {
                Ok((self.exec_control_cold_op(instr, opt)?, false))
            }
            Op::Slice => Ok((self.exec_slice(pc, opt, missing)?, false)),
            Op::SetField => Ok((self.exec_set_field(instr.imm32, dcfg)?, false)),
            Op::PathEnd => Ok((self.exec_path_end()?, false)),
            Op::GetPath => Ok((self.exec_getpath()?, false)),
            Op::SetPath => self.exec_setpath(),
            Op::DelPaths => self.exec_delpaths(),
            Op::FactStep | Op::WithFacts => self.exec_facts_cold_op(pc, instr, opt, dcfg),
            Op::PushBigInt | Op::Format | Op::Embed | Op::CallValClosure => {
                self.exec_misc_cold_op(pc, instr)
            }
            _ => unreachable!(),
        }
    }

    #[cold]
    #[inline(never)]
    fn exec_control_cold_op(
        &mut self,
        instr: Instr,
        opt: bool,
    ) -> Result<Option<(usize, bool)>, JqEvalError> {
        match instr.op {
            Op::TryBegin => {
                let alt = (instr.flags & 2) != 0;
                self.push_fork(ForkKind::Try(instr.imm32 as usize, opt, alt, true))?;
                if opt || alt {
                    self.s.st.suppress_err_depth = self.s.st.suppress_err_depth.saturating_add(1);
                }
            }
            Op::TryEnd => {
                let want = instr.flags == 2;
                if let Some(ti) =
                    self.s.st.forks.iter().rposition(
                        |(k, _)| matches!(k, ForkKind::Try(_, _, alt, true) if *alt == want),
                    )
                {
                    if let ForkKind::Try(_, _, _, ref mut a) = self.s.st.forks[ti].0 {
                        *a = false;
                    }
                    self.push_fork(ForkKind::TryDisarm(ti))?;
                }
            }
            Op::Label => {
                let lid = self.s.st.next_label_id;
                self.s.st.next_label_id += 1;
                self.set_local(instr.reg_a, VH::from_u64(lid), 0);
                self.push_fork(ForkKind::Label(lid, instr.imm32 as usize))?;
            }
            Op::Break => {
                let lid = self
                    .get_local_prov(self.env_up(instr.imm32 as usize), instr.reg_a)
                    .0
                    .as_u64()
                    .unwrap_or(0);
                let k = self.store.alloc_owned_str(b"__jq");
                let obj = self.store.alloc_object(vec![(k, VH::from_i64(lid as i64))]);
                return Ok(Some((self.throw_value(obj)?, false)));
            }
            Op::Throw => {
                let ev = if (instr.flags & THROW_STATIC) != 0 {
                    let m = self
                        .prog
                        .key_consts
                        .get(instr.imm32 as usize)
                        .map_or(&b"error"[..], String::as_bytes);
                    self.store.alloc_owned_str(m)
                } else {
                    self.pop_val()
                };
                return Ok(Some((self.throw_value(ev)?, false)));
            }
            Op::Halt => {
                let (code, message) = if (instr.flags & HALT_WITH_VALUE) != 0 {
                    let (ch, vh) = self.pop2();
                    (
                        handle_as_f64(ch, self.store).unwrap_or(5.0) as i32,
                        self.format_val_or_short(vh),
                    )
                } else {
                    (0, String::new())
                };
                return Err(JqEvalError {
                    kind: JqEvalErrorKind::Halt(code),
                    message,
                    exit_code: code,
                });
            }
            _ => unreachable!(),
        }
        Ok(None)
    }

    #[cold]
    #[inline(never)]
    fn exec_facts_cold_op(
        &mut self,
        pc: usize,
        instr: Instr,
        opt: bool,
        dcfg: DialectConfig,
    ) -> Result<(Option<(usize, bool)>, bool), JqEvalError> {
        match instr.op {
            Op::FactStep => {
                let (tgt, name) = if instr.imm32 == u32::MAX {
                    let (kh, t) = self.pop2();
                    let Some(s) = self.store.str_ref(&kh).map(String::from) else {
                        if opt {
                            return Ok((Some((pc, true)), false));
                        }
                        let npc =
                            self.throw_msg(String::from("fact/attribute name must be a string"))?;
                        return Ok((Some((npc, false)), false));
                    };
                    (t, s)
                } else {
                    (self.pop_val(), String::from(self.key_str(instr.imm32)))
                };
                let v = match eval_fact_step(
                    tgt,
                    &name,
                    (instr.flags & FACT_ATTR) != 0,
                    dcfg.err_mode == ErrorMode::ErrorOnAbsent,
                    self.store,
                ) {
                    Ok(v) => v,
                    Err(m) => {
                        if let Some(err) = classify_limit_error(&m, self.hooks.cancel) {
                            return Err(err);
                        }
                        if opt {
                            return Ok((Some((pc, true)), false));
                        }
                        return Ok((Some((self.throw_msg(m)?, false)), false));
                    }
                };
                self.push_val(v)?;
                Ok((None, false))
            }
            Op::WithFacts => {
                let count = instr.reg_a as usize;
                let mut pairs = Vec::with_capacity(count);
                for _ in 0..count {
                    let (val, key) = self.pop2();
                    let raw_k = self.store.str_ref(&key).unwrap_or("");
                    pairs.push((String::from(raw_k), raw_k.starts_with('&'), val));
                }
                pairs.reverse();
                let base = self.pop_val();
                let res = match apply_with_facts(base, pairs, self.store) {
                    Ok(v) => v,
                    Err(m) => return Ok((Some((self.throw_msg(m)?, false)), false)),
                };
                self.push_val(res)?;
                Ok((None, true))
            }
            _ => unreachable!(),
        }
    }

    #[cold]
    #[inline(never)]
    fn exec_misc_cold_op(
        &mut self,
        pc: usize,
        instr: Instr,
    ) -> Result<(Option<(usize, bool)>, bool), JqEvalError> {
        match instr.op {
            Op::PushBigInt => {
                let Some(bi) = BigIntVal::parse_decimal_ascii(self.key_str(instr.imm32)) else {
                    let npc =
                        self.throw_msg(String::from("BigInt literal exceeds precision limit"))?;
                    return Ok((Some((npc, false)), false));
                };
                let h = self.store.alloc_bigint(bi);
                self.push_val(h)?;
                Ok((None, false))
            }
            Op::Format => {
                let v = self.pop_val();
                let kind = JqFormatKind::from_u32(instr.imm32).unwrap_or(JqFormatKind::Text);
                let work = core::cell::Cell::new(0usize);
                let lim = make_limits(self.cfg, self.s.st.steps, self.hooks.cancel, Some(&work));
                let res = eval_jq_format(kind, v, self.store, lim);
                self.s.st.steps = self.s.st.steps.saturating_add(work.get() as u64);
                match res {
                    Ok(out_h) => {
                        self.push_val(out_h)?;
                        Ok((None, true))
                    }
                    Err(m) => Ok((Some((self.throw_or_cancel(m)?, false)), false)),
                }
            }
            Op::Embed => {
                let arg2 = ((instr.flags & EMBED_HAS_ARG2) != 0).then(|| self.pop_val());
                let input = self.pop_val();
                let Some(spec) = self.prog.embeds.get(instr.imm32 as usize) else {
                    let npc = self.throw_msg(String::from("invalid embed slot"))?;
                    return Ok((Some((npc, false)), false));
                };
                let Some(hook) = self.hooks.embed_hook.as_deref_mut() else {
                    let msg =
                        alloc::format!("~{}{{...}} requires an EmbedRegistry/hook", spec.lang);
                    return Ok((Some((self.throw_msg(msg)?, false)), false));
                };
                let vals = match hook.eval_embed(spec, input, arg2, self.store) {
                    Ok(v) => v,
                    Err(m) => return Ok((Some((self.throw_or_cancel(m)?, false)), false)),
                };
                if self.emit_stream(pc, vals)? {
                    return Ok((Some((pc, true)), false));
                }
                Ok((None, true))
            }
            Op::CallValClosure => {
                let arity = instr.reg_a as usize;
                let mut args = Vec::with_capacity(arity);
                for _ in 0..arity {
                    args.push(self.pop_val_prov());
                }
                args.reverse();
                let callee = self.pop_val();
                let Some((fid, env_id)) = callee.as_closure() else {
                    let msg = alloc::format!(
                        "cannot call non-function value of type '{}'",
                        type_name_of(callee, self.store)
                    );
                    return Ok((Some((self.throw_msg(msg)?, false)), false));
                };
                let Some(meta) = self.prog.funcs.get(fid as usize) else {
                    let npc = self.throw_msg(String::from("invalid closure function id"))?;
                    return Ok((Some((npc, false)), false));
                };
                if meta.num_params as usize != arity {
                    let msg = alloc::format!(
                        "function '{}' expects {} arguments, got {arity}",
                        meta.name,
                        meta.num_params
                    );
                    return Ok((Some((self.throw_msg(msg)?, false)), false));
                }
                let npc = self.enter_func(fid as usize, env_id, Vec::new(), Some(pc + 1))?;
                for (idx, (v, p)) in args.into_iter().enumerate() {
                    self.set_local(idx as u16, v, p);
                }
                Ok((Some((npc, false)), false))
            }
            _ => unreachable!(),
        }
    }
}
