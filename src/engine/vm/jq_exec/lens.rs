//! Path tracking, `getpath`/`setpath`/`delpaths`, slice, `SetField`, and in-place lens update
//! (`Op::ModifyLens`) helpers for [`JqVm`].

use alloc::string::String;
use alloc::{vec, vec::Vec};

use crate::ir::{DialectConfig, ErrorMode};

use super::super::exec::{
    STACK_EMPTY, lookup_field_bytes, mix_prov_bytes, mix_prov_i64, promote_tree_object_shallow,
    promote_variant_object, unbox_primitive,
};
use super::super::jq::{
    array_elements, eval_delpaths, eval_getpath, eval_jq_slice, eval_setpath, promote_container,
    type_name_of,
};
use super::super::jq_math::handle_as_f64;
use super::super::store::{LINE_TAPE_ID, VmStore};
use super::super::value::{ArenaSlotKind as ASK, ValueHandle as VH, ValueTag as VT};
use super::cold::{classify_limit_error, eval_err, make_limits};
use super::session::{ForkKind, LensFrame, LensIterSrc, PathMark};
use super::{JqEvalError, JqEvalErrorKind, JqVm, LENS_DELETED, LENS_NOOP, LENS_WRITTEN};

impl JqVm<'_, '_, '_, '_, '_> {
    #[inline]
    pub(super) fn path_active(&self) -> bool {
        self.s.st.path_mark_top != STACK_EMPTY
    }

    #[inline(always)]
    pub(super) fn next_prov(&mut self) -> u32 {
        if !self.s.uses_path {
            return 0;
        }
        let p = self.s.st.next_prov;
        self.s.st.next_prov = p.wrapping_add(1).max(2);
        p
    }

    #[inline]
    pub(super) fn check_path_target(&self, target: VH, target_prov: u32) -> bool {
        !self.path_active() || {
            let m = self.s.st.path_marks[self.s.st.path_mark_top as usize];
            same_path_val(target, target_prov, m.cur_val, m.cur_prov)
        }
    }

    #[inline]
    pub(super) fn record_path_step(
        &mut self,
        step: VH,
        cur_val: VH,
        cur_prov: u32,
    ) -> Result<(), JqEvalError> {
        if self.path_active() {
            if self.s.st.path_tape.len() >= self.cfg.max_stack_depth {
                return Err(eval_err(
                    JqEvalErrorKind::Depth,
                    "path tape depth limit exceeded",
                ));
            }
            let top = self.s.st.path_mark_top as usize;
            self.s.st.path_tape.push(step);
            self.s.st.path_marks[top].cur_val = cur_val;
            self.s.st.path_marks[top].cur_prov = cur_prov;
            self.store.allocs_since_check = self.store.allocs_since_check.saturating_add(1);
        }
        Ok(())
    }

    #[cold]
    #[inline(never)]
    pub(super) fn record_field_path(
        &mut self,
        imm32: u32,
        kb: &[u8],
        target_prov: u32,
        val: VH,
    ) -> Result<u32, JqEvalError> {
        let cp = mix_prov_bytes(target_prov, kb);
        if self.path_active() {
            let kh = self.lens_key_handle(imm32, kb);
            self.record_path_step(kh, val, cp)?;
        }
        Ok(cp)
    }

    #[inline]
    pub(super) fn lens_key_handle(&mut self, key_id: u32, kb: &[u8]) -> VH {
        self.s
            .key_handles
            .get(key_id as usize)
            .copied()
            .unwrap_or_else(|| self.store.alloc_owned_str(kb))
    }

    #[inline]
    pub(super) fn lens_obj_slot(&mut self, container: VH) -> u32 {
        match container.tag() {
            VT::ArenaObj => container.arena_slot().unwrap(),
            VT::TreeNode => {
                let (tid, nidx) = container.as_tree_node().unwrap();
                let real_tid = if tid == LINE_TAPE_ID {
                    self.store.materialize_line_tape().unwrap_or(tid)
                } else {
                    tid
                };
                promote_tree_object_shallow(self.store, real_tid, nidx).unwrap()
            }
            _ => promote_variant_object(container, self.store).unwrap(),
        }
    }

    #[inline(never)]
    pub(super) fn exec_modify_lens(
        &mut self,
        flags: u8,
        imm32: u32,
    ) -> Result<Option<usize>, JqEvalError> {
        match flags {
            // 0 = EnterField(key_id)
            0 => self.lens_enter_field(imm32),
            // 1 = EnterIndex(const_id)
            1 => self.lens_enter_index(imm32),
            // 2 = EnterIter(done_pc)
            2 => self.lens_enter_iter(imm32),
            3 => {
                self.push_fork(ForkKind::LensEmpty(imm32 as usize))?;
                Ok(None)
            }
            4 => {
                if let Some(pos) = self
                    .s
                    .st
                    .forks
                    .iter()
                    .rposition(|(k, _)| matches!(k, ForkKind::LensEmpty(_)))
                {
                    self.s.st.forks.truncate(pos);
                }
                self.s.st.lens_status = LENS_WRITTEN;
                Ok(None)
            }
            5 => {
                let _ = self.pop_val();
                self.s.st.lens_status = LENS_DELETED;
                self.push_val_prov(VH::ABSENT, 0)?;
                Ok(None)
            }
            // 6 = Exit(loop_pc)
            _ => self.lens_exit(imm32),
        }
    }

    #[inline(never)]
    fn lens_enter_field(&mut self, imm32: u32) -> Result<Option<usize>, JqEvalError> {
        let target = unbox_primitive(self.pop_val(), self.store);
        let kb = self.key_str(imm32).as_bytes();
        let entry = match type_name_of(target, self.store) {
            "null" | "absent" => Some((false, true, VH::NULL)),
            "object" => Some(match lookup_field_bytes(target, kb, self.store) {
                Some(v) => (true, false, v),
                None => (false, false, VH::NULL),
            }),
            _ => None,
        };
        let Some((was_present, is_null, child)) = entry else {
            return Ok(Some(self.throw_cannot_index_str(target, imm32, kb)?));
        };
        self.s.st.lens_stack.push(LensFrame::Field {
            container: target,
            key_id: imm32,
            was_present,
            is_null,
        });
        self.push_val_prov(child, 0)?;
        Ok(None)
    }

    #[inline(never)]
    fn lens_enter_index(&mut self, imm32: u32) -> Result<Option<usize>, JqEvalError> {
        let target = unbox_primitive(self.pop_val(), self.store);
        let raw_idx = self
            .s
            .consts
            .get(imm32 as usize)
            .and_then(|h| h.as_i64())
            .unwrap_or(0);
        let (container, is_null) = match type_name_of(target, self.store) {
            "null" | "absent" => (target, true),
            "array" => match promote_container(target, self.store) {
                Ok(p) => (p, false),
                Err(m) => return Ok(Some(self.throw_msg(m)?)),
            },
            ty => {
                if self.is_error_suppressed() {
                    return Ok(Some(self.throw_suppressed()?));
                }
                let msg = alloc::format!("Cannot index {ty} with number ({raw_idx})");
                return Ok(Some(self.throw_msg(msg)?));
            }
        };
        let (resolved_u, child) = if is_null {
            (None, VH::NULL)
        } else {
            let slot = container.arena_slot().unwrap();
            let len = self.array_slot_len(slot);
            let adj = if raw_idx < 0 {
                raw_idx + len as i64
            } else {
                raw_idx
            };
            if adj >= 0 && (adj as usize) < len {
                let u = adj as usize;
                (
                    Some(u),
                    self.store.get_array_elem(slot, u).unwrap_or(VH::NULL),
                )
            } else {
                (None, VH::NULL)
            }
        };
        self.s.st.lens_stack.push(LensFrame::Index {
            container,
            raw_idx,
            resolved_u,
            is_null,
        });
        self.push_val_prov(child, 0)?;
        Ok(None)
    }

    #[inline(never)]
    fn lens_enter_iter(&mut self, imm32: u32) -> Result<Option<usize>, JqEvalError> {
        macro_rules! finish_empty_lens {
            ($val:expr) => {{
                let v = $val;
                self.s.st.lens_status = LENS_WRITTEN;
                self.push_val(v)?;
                return Ok(Some(imm32 as usize));
            }};
        }
        let target = unbox_primitive(self.pop_val(), self.store);
        let ty = type_name_of(target, self.store);
        match ty {
            "array" => {
                let (src, elem, cap) = if let Some((tid, nidx)) = target.as_tree_node()
                    && let Some((end, len)) = self.store.tape_view(tid).and_then(|tv| {
                        let an = *tv.nodes.get(nidx as usize)?;
                        Some((
                            nidx.saturating_add(an.n()).min(tv.nodes.len() as u32),
                            tv.container_len(nidx).unwrap_or(0) as usize,
                        ))
                    }) {
                    let Some((nxt, elem)) = self.step_tree_elem(tid, nidx + 1, end) else {
                        finish_empty_lens!(self.store.alloc_array(Vec::new()));
                    };
                    (LensIterSrc::Tree { tid, cur: nxt, end }, elem, len)
                } else if target.tag() == VT::ArenaArr {
                    let slot = target.arena_slot().unwrap();
                    self.store.mark_shared(target);
                    let len = self.array_slot_len(slot);
                    if len == 0 {
                        finish_empty_lens!(self.store.alloc_array(Vec::new()));
                    }
                    let e = self.store.get_array_elem(slot, 0).unwrap_or(VH::NULL);
                    (LensIterSrc::Arena { slot, idx: 1, len }, e, len)
                } else {
                    let promoted = match promote_container(target, self.store) {
                        Ok(p) => p,
                        Err(m) => return Ok(Some(self.throw_msg(m)?)),
                    };
                    let elems = array_elements(promoted, self.store).unwrap_or_default();
                    if elems.is_empty() {
                        finish_empty_lens!(self.store.alloc_array(Vec::new()));
                    }
                    let (e, cap) = (elems[0], elems.len());
                    (LensIterSrc::Vec { elems, idx: 1 }, e, cap)
                };
                self.s.st.lens_stack.push(LensFrame::IterArr {
                    src,
                    out: Vec::with_capacity(cap),
                });
                self.push_val_prov(elem, 0)?;
                Ok(None)
            }
            "object" => {
                let pairs: Vec<(VH, VH)> = if let Some((tid, nidx)) = target.as_tree_node() {
                    self.store
                        .tape_view(tid)
                        .map(|tv| tv.object_pairs(nidx as usize))
                        .unwrap_or_default()
                        .into_iter()
                        .map(|(ki, vi)| {
                            (
                                self.store.tree_node_to_handle(tid, ki),
                                self.store.tree_node_to_handle(tid, vi),
                            )
                        })
                        .collect()
                } else {
                    let promoted = match promote_container(target, self.store) {
                        Ok(p) => p,
                        Err(m) => return Ok(Some(self.throw_msg(m)?)),
                    };
                    let slot = promoted.arena_slot().unwrap();
                    let shared = self.store.arena.is_shared(slot);
                    let es = match self.store.arena.slot(slot).map(|s| &s.kind) {
                        Some(ASK::Object(o)) => o.entries.clone(),
                        _ => Vec::new(),
                    };
                    if shared {
                        es.iter().for_each(|&(_, v)| self.store.mark_shared(v));
                    }
                    es
                };
                if pairs.is_empty() {
                    finish_empty_lens!(self.store.alloc_object(Vec::new()));
                }
                let (first_v, cap) = (pairs[0].1, pairs.len());
                self.s.st.lens_stack.push(LensFrame::IterObj {
                    pairs,
                    idx: 0,
                    out: Vec::with_capacity(cap),
                });
                self.push_val_prov(first_v, 0)?;
                Ok(None)
            }
            _ => {
                if self.is_error_suppressed() {
                    return Ok(Some(self.throw_suppressed()?));
                }
                let msg = alloc::format!("Cannot iterate over {ty} ({})", self.short(target));
                Ok(Some(self.throw_msg(msg)?))
            }
        }
    }

    #[inline(never)]
    fn lens_exit(&mut self, imm32: u32) -> Result<Option<usize>, JqEvalError> {
        let (child, status) = (self.pop_val(), self.s.st.lens_status);
        let step = match self.s.st.lens_stack.last_mut() {
            Some(LensFrame::IterArr { src, out }) => {
                if status != LENS_DELETED {
                    out.push(child);
                }
                match src {
                    LensIterSrc::Tree { tid, cur, end } if *cur < *end => {
                        let (t, c, e) = (*tid, *cur, *end);
                        Some(Ok((t, c, e)))
                    }
                    LensIterSrc::Arena { slot, idx, len } if *idx < *len => {
                        let (s, i) = (*slot, *idx);
                        *idx += 1;
                        Some(Err(self.store.get_array_elem(s, i).unwrap_or(VH::NULL)))
                    }
                    LensIterSrc::Vec { elems, idx } if *idx < elems.len() => {
                        let e = elems[*idx];
                        *idx += 1;
                        Some(Err(e))
                    }
                    _ => None,
                }
            }
            Some(LensFrame::IterObj { pairs, idx, out }) => {
                if status != LENS_DELETED {
                    out.push((pairs[*idx].0, child));
                }
                *idx += 1;
                if *idx < pairs.len() {
                    let nv = pairs[*idx].1;
                    self.push_val_prov(nv, 0)?;
                    return Ok(Some(imm32 as usize));
                }
                if let Some(LensFrame::IterObj { out, .. }) = self.s.st.lens_stack.pop() {
                    let obj = self.store.alloc_object(out);
                    self.s.st.lens_status = LENS_WRITTEN;
                    self.push_val(obj)?;
                }
                return Ok(None);
            }
            _ => return self.exit_lens_leaf(child, status),
        };
        match step {
            Some(Ok((tid, cv, end))) => {
                if let Some((nxt, ne)) = self.step_tree_elem(tid, cv, end) {
                    if let Some(LensFrame::IterArr {
                        src: LensIterSrc::Tree { cur, .. },
                        ..
                    }) = self.s.st.lens_stack.last_mut()
                    {
                        *cur = nxt;
                    }
                    self.push_val_prov(ne, 0)?;
                    return Ok(Some(imm32 as usize));
                }
            }
            Some(Err(ne)) => {
                self.push_val_prov(ne, 0)?;
                return Ok(Some(imm32 as usize));
            }
            None => {}
        }
        if let Some(LensFrame::IterArr { out, .. }) = self.s.st.lens_stack.pop() {
            let arr = self.store.alloc_array(out);
            self.s.st.lens_status = LENS_WRITTEN;
            self.push_val(arr)?;
        }
        Ok(None)
    }

    #[inline(never)]
    fn exit_lens_leaf(&mut self, child: VH, status: u8) -> Result<Option<usize>, JqEvalError> {
        let Some(frame) = self.s.st.lens_stack.pop() else {
            return Ok(None);
        };
        let (container, noop) = match &frame {
            LensFrame::Field {
                container,
                was_present,
                is_null,
                ..
            } => (
                *container,
                status == LENS_NOOP || (status == LENS_DELETED && (*is_null || !*was_present)),
            ),
            LensFrame::Index {
                container,
                resolved_u,
                is_null,
                ..
            } => (
                *container,
                status == LENS_NOOP
                    || (status == LENS_DELETED && (*is_null || resolved_u.is_none())),
            ),
            _ => unreachable!(),
        };
        if noop {
            self.s.st.lens_status = LENS_NOOP;
            self.push_val(container)?;
            return Ok(None);
        }
        let out = match frame {
            LensFrame::Field {
                container,
                key_id,
                is_null,
                ..
            } => {
                let kb = self.key_str(key_id).as_bytes();
                if status == LENS_DELETED {
                    let slot = self.lens_obj_slot(container);
                    self.store.remove_object_field_bytes(slot, kb)
                } else {
                    let kh = self.lens_key_handle(key_id, kb);
                    if is_null {
                        self.store.alloc_object(vec![(kh, child)])
                    } else {
                        let slot = self.lens_obj_slot(container);
                        self.store.set_object_field(slot, kh, child)
                    }
                }
            }
            LensFrame::Index {
                container,
                raw_idx,
                resolved_u,
                is_null,
            } => {
                if status == LENS_DELETED {
                    self.store
                        .array_remove(container.arena_slot().unwrap(), resolved_u.unwrap())
                } else {
                    let len = if is_null {
                        0
                    } else {
                        self.array_slot_len(container.arena_slot().unwrap())
                    };
                    let adj = if raw_idx < 0 {
                        raw_idx + len as i64
                    } else {
                        raw_idx
                    };
                    if adj < 0 {
                        return Ok(Some(
                            self.throw_msg(String::from("Out of bounds negative array index"))?,
                        ));
                    }
                    if adj > 1_000_000 {
                        return Ok(Some(self.throw_msg(String::from("Array index too large"))?));
                    }
                    let u = adj as usize;
                    if is_null {
                        let mut v = vec![VH::NULL; u + 1];
                        v[u] = child;
                        self.store.alloc_array(v)
                    } else {
                        self.store
                            .array_set(container.arena_slot().unwrap(), u, child)
                    }
                }
            }
            _ => unreachable!(),
        };
        self.s.st.lens_status = LENS_WRITTEN;
        self.push_val(out)?;
        Ok(None)
    }

    #[cold]
    #[inline(never)]
    pub(super) fn exec_path_begin(&mut self, flags: u8, row_input: VH) -> Result<(), JqEvalError> {
        let s = &mut self.s.st;
        match flags {
            1 if s.path_mark_top != STACK_EMPTY || s.paused_top != STACK_EMPTY => {
                let (cv, cp) = if s.path_mark_top != STACK_EMPTY {
                    let m = s.path_marks[s.path_mark_top as usize];
                    (m.cur_val, m.cur_prov)
                } else {
                    (VH::NULL, 0)
                };
                let nid = s.paused_nodes.len() as u32;
                s.paused_nodes.push((s.path_mark_top, cv, cp, s.paused_top));
                (s.paused_top, s.path_mark_top) = (nid, STACK_EMPTY);
            }
            1 => {}
            2 if s.paused_top != STACK_EMPTY => {
                let (saved, cv, cp, prev) = s.paused_nodes[s.paused_top as usize];
                (s.paused_top, s.path_mark_top) = (prev, saved);
                if saved != STACK_EMPTY {
                    let m = &mut s.path_marks[saved as usize];
                    (m.cur_val, m.cur_prov) = (cv, cp);
                }
            }
            2 => s.path_mark_top = STACK_EMPTY,
            _ => {
                if s.path_marks.len() >= self.cfg.max_stack_depth {
                    return Err(eval_err(
                        JqEvalErrorKind::Depth,
                        "VM path mark depth limit exceeded",
                    ));
                }
                let (root, root_prov) = if s.val_top == STACK_EMPTY {
                    (row_input, 1)
                } else {
                    self.peek_val_prov(0)
                };
                let s = &mut self.s.st;
                let idx = s.path_marks.len() as u32;
                s.path_marks.push(PathMark {
                    start: s.path_tape.len() as u32,
                    prev: s.path_mark_top,
                    cur_val: root,
                    cur_prov: root_prov,
                });
                s.path_mark_top = idx;
                self.store.allocs_since_check = self.store.allocs_since_check.saturating_add(1);
            }
        }
        Ok(())
    }

    #[cold]
    #[inline(never)]
    pub(super) fn exec_path_end(&mut self) -> Result<Option<(usize, bool)>, JqEvalError> {
        let (res, res_prov) = self.pop_val_prov();
        let mark = if self.path_active() {
            self.s.st.path_marks[self.s.st.path_mark_top as usize]
        } else {
            PathMark {
                start: 0,
                prev: STACK_EMPTY,
                cur_val: res,
                cur_prov: res_prov,
            }
        };
        self.s.st.path_mark_top = mark.prev;
        let pin = self.s.st.forks.last().map_or(0, |f| f.1.path.0 as usize);
        if !same_path_val(res, res_prov, mark.cur_val, mark.cur_prov) {
            self.s.st.path_tape.truncate((mark.start as usize).max(pin));
            let msg = alloc::format!("Invalid path expression with result {}", self.short(res));
            return Ok(Some((self.throw_msg(msg)?, false)));
        }
        let elems = self.s.st.path_tape[mark.start as usize..].to_vec();
        self.s.st.path_tape.truncate((mark.start as usize).max(pin));
        let arr = self.store.alloc_array(elems);
        self.push_val(arr)?;
        Ok(None)
    }

    #[cold]
    #[inline(never)]
    pub(super) fn exec_getpath(&mut self) -> Result<Option<(usize, bool)>, JqEvalError> {
        let (ph, _) = self.pop_val_prov();
        let (tgt, tgt_prov) = self.pop_val_prov();
        if self.path_active() && !self.check_path_target(tgt, tgt_prov) {
            let npc = if self.is_error_suppressed() {
                self.throw_suppressed()?
            } else {
                let msg = alloc::format!("Invalid path expression with result {}", self.short(tgt));
                self.throw_msg(msg)?
            };
            return Ok(Some((npc, false)));
        }
        let pp = match promote_container(ph, self.store) {
            Ok(v) => v,
            Err(m) => return Ok(Some((self.throw_msg(m)?, false))),
        };
        let steps = array_elements(pp, self.store).unwrap_or_default();
        let work = core::cell::Cell::new(0usize);
        let lim = make_limits(self.cfg, self.s.st.steps, self.hooks.cancel, Some(&work));
        let res = eval_getpath(tgt, pp, self.store, lim);
        self.s.st.steps = self.s.st.steps.saturating_add(work.get() as u64);
        let v = match res {
            Ok(v) => v,
            Err(m) => return Ok(Some((self.throw_or_cancel(m)?, false))),
        };
        let (mut cur_p, mut cur_v) = (tgt_prov, tgt);
        for st in steps {
            cur_p = step_prov(cur_p, cur_v, st, self.store).unwrap_or_else(|| self.next_prov());
            if self.path_active() {
                self.record_path_step(st, v, cur_p)?;
            }
            cur_v = v;
        }
        if self.path_active() {
            let m = &mut self.s.st.path_marks[self.s.st.path_mark_top as usize];
            (m.cur_val, m.cur_prov) = (v, cur_p);
        }
        self.push_val_prov(v, cur_p)?;
        Ok(None)
    }

    #[cold]
    #[inline(never)]
    pub(super) fn exec_setpath(&mut self) -> Result<(Option<(usize, bool)>, bool), JqEvalError> {
        let ((val, ph), tgt) = (self.pop2(), self.pop_val());
        let v = match eval_setpath(tgt, ph, val, self.store) {
            Ok(v) => v,
            Err(m) => return Ok((Some((self.throw_msg(m)?, false)), false)),
        };
        self.push_val(v)?;
        Ok((None, true))
    }

    #[cold]
    #[inline(never)]
    pub(super) fn exec_delpaths(&mut self) -> Result<(Option<(usize, bool)>, bool), JqEvalError> {
        let (ph, tgt) = self.pop2();
        let v = match eval_delpaths(tgt, ph, self.store) {
            Ok(v) => v,
            Err(m) => return Ok((Some((self.throw_msg(m)?, false)), false)),
        };
        self.push_val(v)?;
        Ok((None, true))
    }

    #[cold]
    #[inline(never)]
    pub(super) fn exec_slice(
        &mut self,
        pc: usize,
        opt: bool,
        missing: VH,
    ) -> Result<Option<(usize, bool)>, JqEvalError> {
        let (end, start) = self.pop2();
        let (tgt, tgt_prov) = self.pop_val_prov();
        if self.path_active() && !self.check_path_target(tgt, tgt_prov) {
            let npc = if self.is_error_suppressed() {
                self.throw_suppressed()?
            } else {
                let msg = alloc::format!(
                    "Invalid path expression near attempt to access element {{\"start\":{},\"end\":{}}} of {}",
                    self.short(start),
                    self.short(end),
                    self.short(tgt)
                );
                self.throw_msg(msg)?
            };
            return Ok(Some((npc, false)));
        }
        let v = match eval_jq_slice(tgt, start, end, self.store) {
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
        let child_prov = self.next_prov();
        if self.path_active() {
            let (ks, ke) = (
                self.store.alloc_owned_str(b"start"),
                self.store.alloc_owned_str(b"end"),
            );
            let so = self.store.alloc_object(vec![(ks, start), (ke, end)]);
            self.record_path_step(so, v, child_prov)?;
        }
        self.push_val_prov(v, child_prov)?;
        Ok(None)
    }

    #[cold]
    #[inline(never)]
    pub(super) fn exec_set_field(
        &mut self,
        imm32: u32,
        dcfg: DialectConfig,
    ) -> Result<Option<(usize, bool)>, JqEvalError> {
        let (nv, raw) = self.pop2();
        let omit = dcfg.err_mode == ErrorMode::ErrorOnAbsent && nv.tag() == VT::Absent;
        let kb = self.key_str(imm32).as_bytes();
        let v = match eval_set_field(raw, kb, nv, omit, self.store) {
            Ok(v) => v,
            Err(m) => return Ok(Some((self.throw_msg(m)?, false))),
        };
        self.push_val(v)?;
        Ok(None)
    }
}

#[inline]
pub(super) fn same_path_val(v: VH, prov: u32, cur_val: VH, cur_prov: u32) -> bool {
    v == cur_val && (prov == cur_prov || matches!(v.tag(), VT::Null | VT::Bool))
}

#[inline]
pub(super) fn step_prov(base: u32, tgt: VH, key: VH, store: &mut VmStore<'_>) -> Option<u32> {
    let key = unbox_primitive(key, store);
    if let Some(s) = store.str_ref(&key) {
        return Some(mix_prov_bytes(base, s.as_bytes()));
    }
    if let Some(f) = handle_as_f64(key, store) {
        if f.is_nan() {
            return None;
        }
        let mut idx = libm::floor(f) as i64;
        if idx < 0 {
            let len = if let Some((tid, nidx)) = tgt.as_tree_node() {
                store
                    .tape_view(tid)
                    .and_then(|tv| tv.container_len(nidx))
                    .map(|n| n as usize)
            } else if let Some(slot) = tgt.arena_slot() {
                match store.arena.slot(slot).map(|s| &s.kind) {
                    Some(ASK::Array(v)) => Some(v.len()),
                    _ => None,
                }
            } else {
                None
            };
            if let Some(l) = len {
                let adj = idx + l as i64;
                if adj >= 0 && (adj as usize) < l {
                    idx = adj;
                }
            }
        }
        return Some(mix_prov_i64(base, idx));
    }
    None
}

fn eval_set_field(
    raw: VH,
    kb: &[u8],
    nv: VH,
    omit: bool,
    store: &mut VmStore<'_>,
) -> Result<VH, String> {
    let obj = unbox_primitive(raw, store);
    let slot = match obj.tag() {
        VT::ArenaObj => obj.arena_slot().unwrap(),
        VT::VariantRef => promote_variant_object(obj, store)
            .ok_or_else(|| String::from("cannot set field on non-object"))?,
        VT::TreeNode => {
            let (tid, nidx) = obj.as_tree_node().unwrap();
            promote_tree_object_shallow(store, tid, nidx)
                .ok_or_else(|| String::from("cannot set field on non-object"))?
        }
        VT::Null | VT::Absent => {
            return Ok(if omit {
                store.alloc_object(Vec::new())
            } else {
                let k = store.alloc_owned_str(kb);
                store.alloc_object(vec![(k, nv)])
            });
        }
        _ => return Err(String::from("cannot set field on non-object")),
    };
    Ok(if omit {
        store.remove_object_field_bytes(slot, kb)
    } else {
        store.set_object_field_bytes(slot, kb, nv)
    })
}
