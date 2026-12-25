//! Unified bytecode compiler lowering ALL `sq` programs (`Query`, `Check`, `Update`, `ShapeOnly`)
//! directly into [`JqProgram`] (`EvalDialect::Sq`) for execution on `JqSession` / `JqVm`.

#![forbid(unsafe_code)]

use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::{vec, vec::Vec};

use crate::ir::{
    EvalDialect, FACT_ATTR, Instr, JqBinOp, JqEmbedSpec, JqFuncMeta, JqProgram, Op, STEP_OPT,
    SqPatternKind, SqPatternSpec,
};
use crate::model::columnar::ScalarValue;

use super::ast::*;
use super::check::lookup_builtin_sig;

/// Lowers any checked `sq` program directly into [`JqProgram`] (`EvalDialect::Sq`).
pub(crate) fn try_lower_to_vm(
    prog: &Program,
    shapes: &[ShapeDecl],
    input_type: Option<&TypeExpr>,
    std_aliases: &BTreeMap<String, String>,
) -> Option<JqProgram> {
    let mut c = VmCompiler::new(shapes, std_aliases);

    // Pre-register all `def` function ids so forward & mutual recursion work cleanly.
    for decl in &prog.decls {
        if let Decl::Def(dd) = decl {
            let fid = c.funcs.len() as u32;
            c.def_ids.insert(dd.name.clone(), fid);
            c.def_meta.insert(dd.name.clone(), dd.clone());
            c.funcs.push(JqFuncMeta {
                name: dd.name.clone(),
                entry_pc: 0,
                num_params: dd.params.len() as u16,
                num_locals: dd.params.len() as u16,
                num_accs: 0,
                capture_depth: 0,
            });
        }
    }

    let jump_main = c.op(Op::Jump);

    for decl in &prog.decls {
        if let Decl::Def(dd) = decl {
            let fid = c.def_ids[&dd.name];
            let entry_pc = c.code.len() as u32;
            c.push_frame(dd.params.len() as u16);
            for (i, p) in dd.params.iter().enumerate() {
                c.bind_local(p.name.clone(), i as u16);
                if matches!(p.ty, Some(TypeExpr::Seq)) {
                    c.mark_seq_local(p.name.clone());
                }
            }
            for (i, p) in dd.params.iter().enumerate() {
                if let Some(ref ty) = p.ty
                    && !matches!(ty, TypeExpr::Seq | TypeExpr::Any)
                {
                    c.load(i as u16);
                    c.validate_ty(
                        ty,
                        &alloc::format!(
                            "parameter '{}' of '{}' validation failed",
                            p.name,
                            dd.name
                        ),
                    );
                    c.op(Op::Pop);
                }
            }
            c.compile_expr(&dd.body);
            if let Some(ref rty) = dd.ret_ty
                && !matches!(rty, TypeExpr::Any)
            {
                c.validate_ty(
                    rty,
                    &alloc::format!("return value of '{}' validation failed", dd.name),
                );
            }
            c.op(Op::FuncRet);
            let (nl, na) = c.pop_frame();
            let fm = &mut c.funcs[fid as usize];
            (fm.entry_pc, fm.num_locals, fm.num_accs) = (entry_pc, nl, na);
        }
    }

    c.patch_here(jump_main);

    if let Some(ty) = input_type
        && matches!(prog.body, ProgramBody::Expr(_))
    {
        c.op(Op::LoadInput);
        c.validate_ty(ty, "input validation failed");
        c.op(Op::Pop);
    }

    for decl in &prog.decls {
        match decl {
            Decl::Source(sd) => {
                let g = intern(&mut c.globals, String::from("sources"));
                c.emit(Instr::new(Op::LoadGlobal, g));
                c.field(&sd.name, true);
                if let Some(ref ty) = sd.ty {
                    c.validate_ty(
                        ty,
                        &alloc::format!("source '{}' validation failed", sd.name),
                    );
                }
                let s = c.alloc_local(sd.name.clone());
                c.store(s);
            }
            Decl::Let { pat, ty, value, .. } => {
                let is_seq = c.is_seq_expr(value);
                c.emit_let(pat, ty.as_ref(), value, is_seq);
            }
            _ => {}
        }
    }

    match &prog.body {
        ProgramBody::Expr(body) => {
            c.compile_expr(body);
            c.op(Op::Ret);
        }
        ProgramBody::Check(items) => {
            let acc = c.acc_list();
            if let Some(ty) = input_type {
                c.emit_input_check_finding(ty, acc);
            }
            let root = c.alloc_temp();
            c.op(Op::LoadInput);
            c.store(root);
            c.compile_check_items(items, root, acc);
            c.op_r(Op::AccLoad, acc);
            c.builtin("__sq_iter_arr", 1);
            c.op(Op::Ret);
        }
        ProgramBody::Update(items) => {
            let acc = c.acc_list();
            let mut lval_paths = BTreeMap::new();
            c.compile_update_items(items, acc, &mut lval_paths);
            c.op_r(Op::AccLoad, acc);
            c.op(Op::Ret);
        }
        ProgramBody::ShapeOnly => {
            if let Some(ty) = input_type {
                let acc = c.acc_list();
                c.emit_input_check_finding(ty, acc);
                c.op_r(Op::AccLoad, acc);
                c.builtin("__sq_iter_arr", 1);
                c.op(Op::Ret);
            } else {
                c.op(Op::Empty);
            }
        }
    }

    if c.failed {
        return None;
    }
    let mut program = JqProgram::new(c.code, c.consts, c.key_consts, EvalDialect::Sq);
    program.funcs = c.funcs;
    program.globals = c.globals;
    program.embeds = c.embeds;
    program.patterns = c.patterns;
    program.entry_locals = c.frames[0].next_local;
    program.entry_accs = c.frames[0].next_acc;
    Some(program)
}

fn intern<T: PartialEq>(list: &mut Vec<T>, val: T) -> u32 {
    if let Some(p) = list.iter().position(|x| x == &val) {
        return p as u32;
    }
    let id = list.len() as u32;
    list.push(val);
    id
}

struct Frame {
    locals: Vec<BTreeMap<String, u16>>,
    seq_locals: Vec<String>,
    next_local: u16,
    next_acc: u16,
}

impl Frame {
    fn new(n: u16) -> Self {
        Self {
            locals: vec![BTreeMap::new()],
            seq_locals: Vec::new(),
            next_local: n,
            next_acc: 0,
        }
    }
    fn lookup(&self, name: &str) -> Option<u16> {
        self.locals.iter().rev().find_map(|s| s.get(name).copied())
    }
}

struct VmCompiler<'a> {
    code: Vec<Instr>,
    consts: Vec<ScalarValue>,
    key_consts: Vec<String>,
    funcs: Vec<JqFuncMeta>,
    globals: Vec<String>,
    embeds: Vec<JqEmbedSpec>,
    patterns: Vec<SqPatternSpec>,
    def_ids: BTreeMap<String, u32>,
    def_meta: BTreeMap<String, DefDecl>,
    std_aliases: &'a BTreeMap<String, String>,
    shapes_desc: String,
    frames: Vec<Frame>,
    win_slots: BTreeMap<usize, u16>,
    failed: bool,
}

impl<'a> VmCompiler<'a> {
    fn new(shapes: &[ShapeDecl], std_aliases: &'a BTreeMap<String, String>) -> Self {
        Self {
            code: Vec::new(),
            consts: Vec::new(),
            key_consts: Vec::new(),
            funcs: Vec::new(),
            globals: Vec::new(),
            embeds: Vec::new(),
            patterns: Vec::new(),
            def_ids: BTreeMap::new(),
            def_meta: BTreeMap::new(),
            std_aliases,
            shapes_desc: serialize_shapes(shapes),
            frames: vec![Frame::new(0)],
            win_slots: BTreeMap::new(),
            failed: false,
        }
    }

    fn push_frame(&mut self, n: u16) {
        self.frames.push(Frame::new(n));
    }
    fn pop_frame(&mut self) -> (u16, u16) {
        let f = self.frames.pop().unwrap();
        (f.next_local, f.next_acc)
    }
    fn push_block(&mut self) {
        self.frames.last_mut().unwrap().locals.push(BTreeMap::new());
    }
    fn pop_block(&mut self) {
        let f = self.frames.last_mut().unwrap();
        if f.locals.len() > 1 {
            f.locals.pop();
        }
    }
    fn bind_local(&mut self, name: String, slot: u16) {
        self.frames
            .last_mut()
            .unwrap()
            .locals
            .last_mut()
            .unwrap()
            .insert(name, slot);
    }
    fn cur_block_slot(&mut self, name: &str) -> u16 {
        self.frames
            .last()
            .unwrap()
            .locals
            .last()
            .unwrap()
            .get(name)
            .copied()
            .unwrap_or_else(|| self.alloc_local(String::from(name)))
    }
    fn mark_seq_local(&mut self, name: String) {
        let sl = &mut self.frames.last_mut().unwrap().seq_locals;
        if !sl.contains(&name) {
            sl.push(name);
        }
    }
    fn is_seq_local(&self, name: &str) -> bool {
        self.frames
            .iter()
            .rev()
            .any(|f| f.seq_locals.iter().any(|s| s == name))
    }
    fn alloc_local(&mut self, name: String) -> u16 {
        let s = self.alloc_temp();
        self.bind_local(name, s);
        s
    }
    fn alloc_temp(&mut self) -> u16 {
        let f = self.frames.last_mut().unwrap();
        let s = f.next_local;
        f.next_local += 1;
        s
    }
    fn alloc_acc(&mut self) -> u16 {
        let f = self.frames.last_mut().unwrap();
        let a = f.next_acc;
        f.next_acc += 1;
        a
    }
    fn lookup_local(&self, name: &str) -> Option<(usize, u16)> {
        self.frames
            .iter()
            .rev()
            .enumerate()
            .find_map(|(h, f)| f.lookup(name).map(|s| (h, s)))
    }

    fn emit(&mut self, i: Instr) -> usize {
        let idx = self.code.len();
        self.code.push(i);
        idx
    }
    fn op(&mut self, o: Op) -> usize {
        self.emit(Instr::new(o, 0))
    }
    fn op_r(&mut self, o: Op, r: u16) -> usize {
        self.emit(Instr::with_reg(o, r, 0))
    }
    fn op_f(&mut self, o: Op, f: u8, imm: u32) -> usize {
        self.emit(Instr::with_flags(o, f, 0, imm))
    }
    fn bop(&mut self, b: JqBinOp) {
        self.op_f(Op::BinOp, b as u8, 0);
    }
    fn patch(&mut self, idx: usize, target: u32) {
        self.code[idx].imm32 = target;
    }
    fn patch_here(&mut self, idx: usize) {
        self.code[idx].imm32 = self.code.len() as u32;
    }
    fn load(&mut self, s: u16) {
        self.op_r(Op::LoadLocal, s);
    }
    fn store(&mut self, s: u16) {
        self.op_r(Op::StoreLocal, s);
    }
    fn load_var(&mut self, hops: usize, s: u16) {
        if hops == 0 {
            self.load(s);
        } else {
            self.emit(Instr::with_reg(Op::LoadUpLocal, s, hops as u32));
        }
    }
    fn field(&mut self, name: &str, opt: bool) {
        let k = intern(&mut self.key_consts, String::from(name));
        self.op_f(Op::Field, if opt { STEP_OPT } else { 0 }, k);
    }
    fn builtin(&mut self, name: &str, arity: u16) {
        let k = intern(&mut self.key_consts, String::from(name));
        self.emit(Instr::with_reg(Op::CallBuiltin, arity, k));
    }
    fn k(&mut self, v: ScalarValue) {
        let c = intern(&mut self.consts, v);
        self.emit(Instr::new(Op::PushConst, c));
    }
    fn k_str(&mut self, s: &str) {
        self.k(ScalarValue::Utf8(String::from(s)));
    }
    fn k_i64(&mut self, n: i64) {
        self.k(ScalarValue::Int64(n));
    }

    fn begin_fork(&mut self) -> usize {
        self.k(ScalarValue::Null);
        let j = self.op(Op::Comma);
        self.op(Op::Pop);
        j
    }
    fn end_fork(&mut self, j: usize) {
        self.patch_here(j);
        self.op(Op::Pop);
    }
    fn push_end(&mut self, acc: u16, j: usize) {
        self.op_r(Op::ArrayPush, acc);
        self.end_fork(j);
    }
    fn acc_list(&mut self) -> u16 {
        let a = self.alloc_acc();
        self.k(ScalarValue::List(Vec::new()));
        self.op_r(Op::AccInit, a);
        a
    }
    fn inc_acc(&mut self, acc: u16) -> u16 {
        let i = self.alloc_temp();
        self.op_r(Op::AccLoad, acc);
        self.store(i);
        self.load(i);
        self.k_i64(1);
        self.bop(JqBinOp::Add);
        self.op_r(Op::AccStep, acc);
        i
    }
    fn kv_str(&mut self, key: &str, val: &str) {
        self.k_str(key);
        self.k_str(val);
        self.op(Op::ObjInsert);
    }
    fn kv_load(&mut self, key: &str, slot: u16) {
        self.k_str(key);
        self.load(slot);
        self.op(Op::ObjInsert);
    }
    fn kv_expr(&mut self, key: &str, expr: &Expr) {
        self.k_str(key);
        self.compile_expr(expr);
        self.op(Op::ObjInsert);
    }

    fn emit_let(&mut self, pat: &Pattern, ty: Option<&TypeExpr>, value: &Expr, is_seq: bool) {
        if is_seq {
            self.compile_collect_array(value);
        } else {
            self.compile_expr(value);
        }
        if let Some(t) = ty {
            self.validate_ty(t, "let validation failed");
        }
        if let PatternKind::Bind(name) = &pat.kind {
            let s = self.alloc_local(name.clone());
            if is_seq {
                self.mark_seq_local(name.clone());
            }
            self.store(s);
            return;
        }
        let subj = self.alloc_temp();
        self.store(subj);
        let mut fail = Vec::new();
        self.compile_pat_match(pat, subj, &mut fail);
        let j_ok = self.op(Op::Jump);
        let fpc = self.code.len() as u32;
        for j in fail {
            self.patch(j, fpc);
        }
        self.builtin("__sq_let_fail", 0);
        self.patch_here(j_ok);
    }

    fn pat_or_empty(&mut self, pat: &Pattern, subj: u16) {
        let mut fail = Vec::new();
        self.compile_pat_match(pat, subj, &mut fail);
        let j_ok = self.op(Op::Jump);
        let fpc = self.code.len() as u32;
        for j in fail {
            self.patch(j, fpc);
        }
        self.op(Op::Empty);
        self.patch_here(j_ok);
    }

    fn emit_for_step(&mut self, pat: &Pattern, source: &Expr, hw: Option<&Expr>) -> u16 {
        self.compile_iter_source(source);
        let item = if let PatternKind::Bind(name) = &pat.kind {
            let j_abs = self.op_f(Op::JumpIfAbsent, STEP_OPT, 0);
            let s = self.cur_block_slot(name);
            self.store(s);
            let j_ok = self.op(Op::Jump);
            self.patch_here(j_abs);
            self.op(Op::Empty);
            self.patch_here(j_ok);
            s
        } else {
            let item = self.alloc_temp();
            self.store(item);
            self.pat_or_empty(pat, item);
            item
        };
        if let Some(cond) = hw {
            self.compile_expr(cond);
            self.op(Op::Select);
        }
        item
    }

    fn emit_exists_flag(&mut self, matched: u16, body: impl FnOnce(&mut Self)) {
        let lbl = self.alloc_temp();
        self.k(ScalarValue::Bool(false));
        self.op_r(Op::AccInit, matched);
        let j_after = self.begin_fork();
        let j_lbl = self.op_r(Op::Label, lbl);
        self.push_block();
        body(self);
        self.pop_block();
        self.k(ScalarValue::Bool(true));
        self.op_r(Op::AccStep, matched);
        self.op_r(Op::Break, lbl);
        self.patch_here(j_lbl);
        self.op(Op::Empty);
        self.end_fork(j_after);
    }

    fn iter_rows(&mut self, rows_slot: u16, vars: &[String]) -> u16 {
        self.load(rows_slot);
        self.op(Op::Iter);
        let rs = self.alloc_temp();
        self.store(rs);
        for v in vars {
            self.load(rs);
            self.field(v, true);
            let s = self.alloc_local(v.clone());
            self.store(s);
        }
        rs
    }

    fn pack_row_obj(&mut self, vars: &[String]) {
        self.op(Op::ObjInit);
        for v in vars {
            if let Some((hops, slot)) = self.lookup_local(v) {
                self.k_str(v);
                self.load_var(hops, slot);
                self.op(Op::ObjInsert);
            }
        }
    }

    fn validate_ty(&mut self, ty: &TypeExpr, label: &str) {
        let (td, sd) = (serialize_type_expr(ty), self.shapes_desc.clone());
        self.k_str(&td);
        self.k_str(&sd);
        self.k_str(label);
        self.builtin("__sq_validate_type", 4);
    }

    fn emit_input_check_finding(&mut self, ty: &TypeExpr, acc: u16) {
        let j_ok = self.op(Op::TryBegin);
        self.op(Op::LoadInput);
        self.validate_ty(ty, "input validation failed");
        self.op(Op::Pop);
        self.op(Op::TryEnd);
        let j_done = self.op(Op::Jump);
        self.patch_here(j_ok);
        let err_s = self.alloc_temp();
        self.store(err_s);
        let j = self.begin_fork();
        self.k_str("error");
        self.load(err_s);
        self.op(Op::LoadInput);
        self.builtin("__sq_finding", 3);
        self.push_end(acc, j);
        self.patch_here(j_done);
    }

    fn is_seq_expr(&self, expr: &Expr) -> bool {
        let mut vis = Vec::new();
        self.is_seq_inner(expr, &mut vis)
    }

    fn is_seq_inner<'b>(&'b self, expr: &'b Expr, vis: &mut Vec<&'b str>) -> bool {
        match &expr.kind {
            ExprKind::ProjectAll(_) | ExprKind::For(_) | ExprKind::Group(_) => true,
            ExprKind::Ident(n) => n == "inputs" || self.is_seq_local(n),
            ExprKind::Field { base, .. }
            | ExprKind::Index { base, .. }
            | ExprKind::Slice { base, .. }
            | ExprKind::FactStep { base, .. } => self.is_seq_inner(base, vis),
            ExprKind::Call { callee, args } => {
                if let Some(name) = self.resolve_static_call_name(callee) {
                    if matches!(name.as_str(), "search" | "zip") {
                        return true;
                    }
                    if let Some(dd) = self.def_meta.get(&name) {
                        let any_seq = args.iter().enumerate().any(|(i, a)| {
                            self.is_seq_inner(a, vis)
                                && !dd
                                    .params
                                    .get(i)
                                    .is_some_and(|p| matches!(p.ty, Some(TypeExpr::Seq)))
                        });
                        if any_seq {
                            return true;
                        }
                        if vis.contains(&dd.name.as_str()) {
                            return false;
                        }
                        vis.push(dd.name.as_str());
                        let r = self.is_seq_inner(&dd.body, vis);
                        vis.pop();
                        return r;
                    }
                    if let Some(sig) = lookup_builtin_sig(&name) {
                        let all_seq = (sig.seq_mask & (1 << 31)) != 0;
                        return sig.returns_seq
                            || args.iter().enumerate().any(|(i, a)| {
                                self.is_seq_inner(a, vis)
                                    && !(all_seq || (i < 31 && ((sig.seq_mask >> i) & 1) != 0))
                            });
                    }
                }
                args.iter().any(|a| self.is_seq_inner(a, vis))
            }
            _ => false,
        }
    }

    fn resolve_static_call_name(&self, callee: &Expr) -> Option<String> {
        match &callee.kind {
            ExprKind::Ident(n) if self.lookup_local(n).is_none() => Some(n.clone()),
            ExprKind::Field {
                base,
                name,
                optional: false,
            } => {
                let ExprKind::Ident(alias) = &base.kind else {
                    return None;
                };
                if self.std_aliases.contains_key(alias) {
                    return Some(name.clone());
                }
                let qn = alloc::format!("{alias}.{name}");
                self.def_ids.contains_key(&qn).then_some(qn)
            }
            _ => None,
        }
    }

    fn compile_collect_array(&mut self, expr: &Expr) {
        if !self.is_seq_expr(expr) {
            self.compile_expr(expr);
            return;
        }
        let acc = self.acc_list();
        let j = self.begin_fork();
        self.compile_expr(expr);
        let j_skip = self.op_f(Op::JumpIfAbsent, STEP_OPT, 0);
        self.op_r(Op::ArrayPush, acc);
        self.patch_here(j_skip);
        self.op(Op::Empty);
        self.end_fork(j);
        self.op_r(Op::AccLoad, acc);
    }

    fn compile_iter_source(&mut self, expr: &Expr) {
        self.compile_expr(expr);
        if !self.is_seq_expr(expr) {
            // Preserve exact `[LoadInput, CallBuiltin("__sq_iter_arr")]` bytecode prefix for
            // bare `for x in input` so CLI NDJSON table-row detection matches unchanged.
            if matches!(&expr.kind, ExprKind::Ident(n) if n == "input") {
                self.builtin("__sq_iter_arr", 1);
                return;
            }
            self.op(Op::Dup);
            self.builtin("__sq_can_fast_iter", 1);
            let j_fast = self.op(Op::JumpIfTrue);
            self.builtin("__sq_iter_arr", 1);
            let j_done = self.op(Op::Jump);
            self.patch_here(j_fast);
            self.op(Op::Iter);
            self.patch_here(j_done);
        }
    }

    // -----------------------------------------------------------------------
    // Expressions
    // -----------------------------------------------------------------------

    fn compile_expr(&mut self, expr: &Expr) {
        match &expr.kind {
            ExprKind::Lit(Literal::BigInt(s)) => {
                let k = intern(&mut self.key_consts, s.clone());
                self.emit(Instr::new(Op::PushBigInt, k));
            }
            ExprKind::Lit(lit) => self.k(match lit {
                Literal::Null => ScalarValue::Null,
                Literal::Absent => ScalarValue::Absent,
                Literal::Bool(b) => ScalarValue::Bool(*b),
                Literal::Int(v) => ScalarValue::Int64(*v),
                Literal::Float(f) => ScalarValue::Float64(*f),
                Literal::Str(s) => ScalarValue::Utf8(s.clone()),
                Literal::BigInt(_) => unreachable!(),
            }),
            ExprKind::Ident(name) => {
                if name == "input" {
                    if let Some((h, s)) = self.lookup_local("input") {
                        self.load_var(h, s);
                    } else {
                        self.op(Op::LoadInput);
                    }
                } else if name == "inputs" {
                    self.builtin("__sq_inputs", 0);
                } else if name == "args" || name == "sources" {
                    let g = intern(&mut self.globals, name.clone());
                    self.emit(Instr::new(Op::LoadGlobal, g));
                } else if let Some((h, s)) = self.lookup_local(name) {
                    self.load_var(h, s);
                    if self.is_seq_local(name) {
                        self.builtin("__sq_iter_arr", 1);
                    }
                } else if let Some(&fid) = self.def_ids.get(name) {
                    self.emit(Instr::new(Op::MakeValClosure, fid));
                } else {
                    self.failed = true;
                }
            }
            ExprKind::FStr(parts) => {
                for p in parts {
                    match p {
                        FStrPart::Lit(s) => self.k_str(s),
                        FStrPart::Expr(e) => self.compile_expr(e),
                    }
                }
                self.builtin("__sq_fstr", parts.len() as u16);
            }
            ExprKind::Array(items) => {
                if items.len() == 1
                    && let ArrayItem::Elem(e) = &items[0]
                    && self.is_seq_expr(e)
                {
                    self.compile_collect_array(e);
                    return;
                }
                let acc = self.acc_list();
                for item in items {
                    let j = self.begin_fork();
                    match item {
                        ArrayItem::Elem(e) => {
                            self.compile_expr(e);
                            self.push_end(acc, j);
                        }
                        ArrayItem::Spread(e) => {
                            self.compile_iter_source(e);
                            let j_skip = self.op_f(Op::JumpIfAbsent, STEP_OPT, 0);
                            self.op_r(Op::ArrayPush, acc);
                            self.patch_here(j_skip);
                            self.op(Op::Empty);
                            self.end_fork(j);
                        }
                    }
                }
                self.op_r(Op::AccLoad, acc);
            }
            ExprKind::Object(items) => {
                self.op(Op::ObjInit);
                for it in items {
                    match it {
                        ObjectItem::KeyVal { key, value } => self.kv_expr(key, value),
                        ObjectItem::Computed { key, value } => {
                            self.compile_expr(key);
                            self.compile_expr(value);
                            self.op(Op::ObjInsert);
                        }
                        ObjectItem::Spread(e) => {
                            self.compile_expr(e);
                            self.builtin("__sq_obj_spread", 2);
                        }
                    }
                }
            }
            ExprKind::Unary { op, expr: inner } => {
                self.compile_expr(inner);
                self.op(match op {
                    UnaryOp::Neg => Op::Neg,
                    UnaryOp::Not => Op::Not,
                });
            }
            ExprKind::Binary { op, lhs, rhs } => self.compile_binary(*op, lhs, rhs),
            ExprKind::If { branches, else_br } => {
                let mut ends = Vec::new();
                for (cond, br) in branches {
                    self.compile_expr(cond);
                    let j_next = self.op(Op::JumpIfFalse);
                    self.compile_expr(br);
                    ends.push(self.op(Op::Jump));
                    self.patch_here(j_next);
                }
                match else_br {
                    Some(eb) => self.compile_expr(eb),
                    None => self.k(ScalarValue::Absent),
                }
                for j in ends {
                    self.patch_here(j);
                }
            }
            ExprKind::Field {
                base,
                name,
                optional,
            } => {
                if !*optional && let ExprKind::Ident(alias) = &base.kind {
                    let qn = alloc::format!("{alias}.{name}");
                    if let Some((h, s)) = self.lookup_local(&qn) {
                        self.load_var(h, s);
                        return;
                    }
                }
                self.compile_expr(base);
                self.field(name, *optional);
            }
            ExprKind::Index {
                base,
                index,
                optional,
            } => {
                self.compile_expr(base);
                self.compile_expr(index);
                self.op_f(Op::Index, if *optional { STEP_OPT } else { 0 }, 0);
            }
            ExprKind::Slice {
                base,
                lo,
                hi,
                optional,
            } => {
                self.compile_expr(base);
                match lo {
                    Some(e) => self.compile_expr(e),
                    None => self.k(ScalarValue::Null),
                }
                match hi {
                    Some(e) => self.compile_expr(e),
                    None => self.k(ScalarValue::Null),
                }
                self.op_f(Op::Slice, if *optional { STEP_OPT } else { 0 }, 0);
            }
            ExprKind::ProjectAll(base) => {
                if let ExprKind::Ident(n) = &base.kind
                    && (n == "inputs" || self.is_seq_local(n))
                {
                    self.compile_expr(base);
                    return;
                }
                self.compile_expr(base);
                self.builtin("__sq_iter_arr", 1);
            }
            ExprKind::FactStep {
                base,
                name,
                is_attr,
            } => {
                self.compile_expr(base);
                let k = intern(&mut self.key_consts, name.clone());
                self.op_f(Op::FactStep, if *is_attr { FACT_ATTR } else { 0 }, k);
            }
            ExprKind::WithFacts { base, entries } => {
                self.compile_expr(base);
                for ent in entries {
                    let prefix = if ent.is_attr { "&" } else { "@" };
                    self.k_str(&alloc::format!("{prefix}{}", ent.name));
                    self.compile_expr(&ent.value);
                }
                self.op_r(Op::WithFacts, entries.len() as u16);
            }
            ExprKind::Lambda { params, body } => {
                let fid = self.funcs.len() as u32;
                let j_skip = self.op(Op::Jump);
                let entry_pc = self.code.len() as u32;
                self.funcs.push(JqFuncMeta {
                    name: alloc::format!("<lambda#{fid}>"),
                    entry_pc,
                    num_params: params.len() as u16,
                    num_locals: params.len() as u16,
                    num_accs: 0,
                    capture_depth: 0,
                });
                self.push_frame(params.len() as u16);
                for (i, p) in params.iter().enumerate() {
                    self.bind_local(p.clone(), i as u16);
                }
                self.compile_expr(body);
                self.op(Op::FuncRet);
                let (nl, na) = self.pop_frame();
                let fm = &mut self.funcs[fid as usize];
                (fm.num_locals, fm.num_accs) = (nl, na);
                self.patch_here(j_skip);
                self.emit(Instr::new(Op::MakeValClosure, fid));
            }
            ExprKind::Call { callee, args } => self.compile_call(callee, args),
            ExprKind::PatternLit(pl) => {
                let slot = self.intern_pattern_lit(pl);
                self.k_i64(i64::from(slot));
                self.builtin("__sq_pat_lit", 1);
            }
            ExprKind::Embed(em) => {
                match &em.target {
                    Some(t) => self.compile_expr(t),
                    None => {
                        self.op(Op::LoadInput);
                    }
                }
                let eid = self.embeds.len() as u32;
                self.embeds.push(JqEmbedSpec {
                    lang: em.lang.clone(),
                    body: em.body.trim().to_string(),
                    mode: em.mode,
                    raw: em.raw,
                });
                self.emit(Instr::new(Op::Embed, eid));
            }
            ExprKind::Match(mx) => self.compile_match(mx),
            ExprKind::For(fb) => self.compile_for(fb),
            ExprKind::Group(gb) => self.compile_group(gb, None),
            ExprKind::DocUpdate { target, items } => {
                let ts = self.alloc_temp();
                self.compile_expr(target);
                self.store(ts);
                let acc = self.acc_list();
                self.push_block();
                self.bind_local(String::from("input"), ts);
                let mut lval_paths = BTreeMap::new();
                self.compile_update_items(items, acc, &mut lval_paths);
                self.pop_block();
                self.load(ts);
                self.op_r(Op::AccLoad, acc);
                self.builtin("__sq_doc_update", 2);
            }
            ExprKind::Window(_) => {
                if let Some(&s) = self.win_slots.get(&expr.span.start) {
                    self.load(s);
                } else {
                    self.failed = true;
                }
            }
        }
    }

    fn compile_binary(&mut self, op: BinOp, lhs: &Expr, rhs: &Expr) {
        match op {
            BinOp::Coalesce => {
                self.compile_expr(lhs);
                let j_rhs = self.op_f(Op::JumpIfAbsent, STEP_OPT | 2, 0);
                let j_end = self.op(Op::Jump);
                self.patch_here(j_rhs);
                self.compile_expr(rhs);
                self.patch_here(j_end);
            }
            BinOp::And | BinOp::Or => {
                let is_and = op == BinOp::And;
                self.compile_expr(lhs);
                let j_short = self.op(if is_and {
                    Op::JumpIfFalse
                } else {
                    Op::JumpIfTrue
                });
                self.compile_expr(rhs);
                self.op(Op::Not);
                self.op(Op::Not);
                let j_end = self.op(Op::Jump);
                self.patch_here(j_short);
                self.k(ScalarValue::Bool(!is_and));
                self.patch_here(j_end);
            }
            BinOp::NotIn => {
                self.compile_expr(lhs);
                self.compile_expr(rhs);
                self.bop(JqBinOp::In);
                self.op(Op::Not);
            }
            _ => {
                self.compile_expr(lhs);
                self.compile_expr(rhs);
                self.bop(match op {
                    BinOp::Add => JqBinOp::Add,
                    BinOp::Sub => JqBinOp::Sub,
                    BinOp::Mul => JqBinOp::Mul,
                    BinOp::Div => JqBinOp::Div,
                    BinOp::Mod => JqBinOp::Mod,
                    BinOp::Eq => JqBinOp::Eq,
                    BinOp::Ne => JqBinOp::Ne,
                    BinOp::Lt => JqBinOp::Lt,
                    BinOp::Le => JqBinOp::Le,
                    BinOp::Gt => JqBinOp::Gt,
                    BinOp::Ge => JqBinOp::Ge,
                    BinOp::Same => JqBinOp::Same,
                    BinOp::Is => JqBinOp::Is,
                    BinOp::In => JqBinOp::In,
                    _ => unreachable!(),
                });
            }
        }
    }

    fn compile_call(&mut self, callee: &Expr, args: &[Expr]) {
        if let Some(name) = self.resolve_static_call_name(callee) {
            if name == "first" && args.len() == 1 {
                let (acc, lbl) = (self.alloc_acc(), self.alloc_temp());
                self.k(ScalarValue::Absent);
                self.op_r(Op::AccInit, acc);
                let j_after = self.begin_fork();
                let j_lbl = self.op_r(Op::Label, lbl);
                self.compile_iter_source(&args[0]);
                let j_skip = self.op_f(Op::JumpIfAbsent, STEP_OPT, 0);
                self.op_r(Op::AccStep, acc);
                self.op_r(Op::Break, lbl);
                self.patch_here(j_skip);
                self.op(Op::Empty);
                self.patch_here(j_lbl);
                self.op(Op::Empty);
                self.end_fork(j_after);
                self.op_r(Op::AccLoad, acc);
                return;
            }
            if let Some(&fid) = self.def_ids.get(&name) {
                let dd = self.def_meta[&name].clone();
                self.emit(Instr::new(Op::MakeValClosure, fid));
                for (i, a) in args.iter().enumerate() {
                    if dd
                        .params
                        .get(i)
                        .is_some_and(|p| matches!(p.ty, Some(TypeExpr::Seq)))
                    {
                        self.compile_collect_array(a);
                    } else {
                        self.compile_expr(a);
                    }
                }
                self.op_r(Op::CallValClosure, args.len() as u16);
                return;
            }
            if let Some(sig) = lookup_builtin_sig(&name) {
                let all_seq = (sig.seq_mask & (1 << 31)) != 0;
                for (i, a) in args.iter().enumerate() {
                    if all_seq || (i < 31 && ((sig.seq_mask >> i) & 1) != 0) {
                        self.compile_collect_array(a);
                    } else {
                        self.compile_expr(a);
                    }
                }
                self.builtin(&name, args.len() as u16);
                return;
            }
        }
        self.compile_expr(callee);
        for a in args {
            self.compile_expr(a);
        }
        self.op_r(Op::CallValClosure, args.len() as u16);
    }

    // -----------------------------------------------------------------------
    // Patterns (`let`, `match`, `for`, `~p{...}`)
    // -----------------------------------------------------------------------

    fn intern_pattern_lit(&mut self, pl: &PatternLit) -> u32 {
        let spec = match pl {
            PatternLit::Regex {
                source,
                flags,
                typed_captures,
            } => SqPatternSpec {
                kind: SqPatternKind::Regex,
                source: source.clone(),
                flags: flags.clone(),
                typed_captures: typed_captures.clone(),
            },
            PatternLit::Glob(g) => SqPatternSpec {
                kind: SqPatternKind::Glob,
                source: g.clone(),
                flags: String::new(),
                typed_captures: Vec::new(),
            },
            PatternLit::Peg { source, .. } => SqPatternSpec {
                kind: SqPatternKind::Peg,
                source: source.clone(),
                flags: String::new(),
                typed_captures: Vec::new(),
            },
            PatternLit::Struct(pat) => SqPatternSpec {
                kind: SqPatternKind::Struct,
                source: serialize_struct_pat(pat),
                flags: String::new(),
                typed_captures: Vec::new(),
            },
        };
        let slot = self.patterns.len() as u32;
        self.patterns.push(spec);
        slot
    }

    fn compile_match(&mut self, mx: &MatchExpr) {
        let subj = self.alloc_temp();
        self.compile_expr(&mx.subject);
        self.store(subj);
        let mut ends = Vec::new();
        for arm in &mx.arms {
            self.push_block();
            let mut fail = Vec::new();
            self.compile_pat_match(&arm.pat, subj, &mut fail);
            if let Some(ref g) = arm.guard {
                self.compile_expr(g);
                fail.push(self.op(Op::JumpIfFalse));
            }
            self.compile_expr(&arm.body);
            self.pop_block();
            ends.push(self.op(Op::Jump));
            let npc = self.code.len() as u32;
            for j in fail {
                self.patch(j, npc);
            }
        }
        self.load(subj);
        self.builtin("__sq_match_fail", 1);
        for j in ends {
            self.patch_here(j);
        }
    }

    fn compile_pat_match(&mut self, pat: &Pattern, subj: u16, fail: &mut Vec<usize>) {
        match &pat.kind {
            PatternKind::Wildcard => {
                self.load(subj);
                fail.push(self.op(Op::JumpIfAbsent));
            }
            PatternKind::Absent => {
                self.load(subj);
                let j_ok = self.op(Op::JumpIfAbsent);
                fail.push(self.op(Op::Jump));
                self.patch_here(j_ok);
            }
            PatternKind::Bind(name) => {
                self.load(subj);
                fail.push(self.op_f(Op::JumpIfAbsent, STEP_OPT, 0));
                let s = self.cur_block_slot(name);
                self.store(s);
            }
            PatternKind::Lit(lit) => {
                self.load(subj);
                self.compile_expr(&Expr::new(ExprKind::Lit(lit.clone()), pat.span));
                self.bop(JqBinOp::Eq);
                fail.push(self.op(Op::JumpIfFalse));
            }
            PatternKind::PatLit(pl) => {
                let (slot, caps) = (self.intern_pattern_lit(pl), extract_pat_lit_binds(pl));
                self.load(subj);
                self.k_i64(i64::from(slot));
                self.builtin("__sq_match_pat", 2);
                fail.push(self.op_f(Op::JumpIfAbsent, STEP_OPT, 0));
                let cs = self.alloc_temp();
                self.store(cs);
                for cname in caps {
                    self.load(cs);
                    self.field(&cname, true);
                    let vs = self.cur_block_slot(&cname);
                    self.store(vs);
                }
            }
            PatternKind::Array { items, rest } => {
                self.load(subj);
                self.k_i64(items.len() as i64);
                self.k_i64(i64::from(rest.is_some()));
                self.builtin("__sq_pat_arr", 3);
                self.match_destr_slots(items.iter(), rest, fail);
            }
            PatternKind::Object { fields, rest } => {
                let joined = fields
                    .iter()
                    .map(|(k, _)| k.as_str())
                    .collect::<Vec<_>>()
                    .join("\x1f");
                self.load(subj);
                self.k_str(&joined);
                self.k_i64(i64::from(rest.is_some()));
                self.builtin("__sq_pat_obj", 3);
                self.match_destr_slots(fields.iter().map(|(_, p)| p), rest, fail);
            }
            PatternKind::Or(alts) => {
                let mut names = Vec::new();
                if let Some(first) = alts.first() {
                    collect_pat_names(first, &mut names);
                }
                for n in names {
                    let _ = self.alloc_local(n);
                }
                let mut oks = Vec::new();
                for (idx, alt) in alts.iter().enumerate() {
                    let mut af = Vec::new();
                    self.compile_pat_match(alt, subj, &mut af);
                    oks.push(self.op(Op::Jump));
                    if idx + 1 == alts.len() {
                        fail.extend(af);
                    } else {
                        let npc = self.code.len() as u32;
                        for j in af {
                            self.patch(j, npc);
                        }
                    }
                }
                for j in oks {
                    self.patch_here(j);
                }
            }
        }
    }

    fn match_destr_slots<'p>(
        &mut self,
        subs: impl ExactSizeIterator<Item = &'p Pattern>,
        rest: &Option<Option<String>>,
        fail: &mut Vec<usize>,
    ) {
        let len = subs.len();
        fail.push(self.op_f(Op::JumpIfAbsent, STEP_OPT, 0));
        let arr_s = self.alloc_temp();
        self.store(arr_s);
        for (i, sub) in subs.enumerate() {
            self.load(arr_s);
            self.k_i64(i as i64);
            self.op(Op::Index);
            let es = self.alloc_temp();
            self.store(es);
            self.compile_pat_match(sub, es, fail);
        }
        if let Some(Some(rn)) = rest {
            self.load(arr_s);
            self.k_i64(len as i64);
            self.op(Op::Index);
            let rs = self.alloc_local(rn.clone());
            self.store(rs);
        }
    }

    // -----------------------------------------------------------------------
    // `for` blocks (streaming + materialized joins/windows/order/group)
    // -----------------------------------------------------------------------

    fn compile_for(&mut self, fb: &ForBlock) {
        let has_win = matches!(&fb.terminal, ForTerminal::Yield(y) if has_window_expr(y));
        let needs_mat = !fb.order_by.is_empty()
            || fb.limit.is_some()
            || fb.offset.is_some()
            || has_win
            || matches!(fb.terminal, ForTerminal::Group(_))
            || fb.clauses.iter().any(|c| {
                matches!(
                    c,
                    ForClause::Join {
                        kind: JoinKind::Right | JoinKind::Full,
                        ..
                    }
                )
            });

        if !needs_mat {
            self.push_block();
            self.emit_for_step(&fb.pat, &fb.source, fb.header_where.as_ref());
            for cl in &fb.clauses {
                self.compile_streaming_clause(cl);
            }
            match &fb.terminal {
                ForTerminal::Yield(y) => self.compile_expr(y),
                ForTerminal::For(inner) => self.compile_for(inner),
                ForTerminal::Group(_) => unreachable!(),
            }
            self.pop_block();
            return;
        }

        let (lim_s, off_s) = (
            self.eval_opt_temp(fb.limit.as_ref()),
            self.eval_opt_temp(fb.offset.as_ref()),
        );
        let mut vars = Vec::new();
        collect_pat_names(&fb.pat, &mut vars);
        let (rows, acc) = (self.alloc_temp(), self.acc_list());

        let j = self.begin_fork();
        self.push_block();
        self.emit_for_step(&fb.pat, &fb.source, fb.header_where.as_ref());
        self.pack_row_obj(&vars);
        self.pop_block();
        self.push_end(acc, j);
        self.op_r(Op::AccLoad, acc);
        self.store(rows);

        for cl in &fb.clauses {
            self.compile_materialized_clause(cl, rows, &mut vars);
        }
        if let ForTerminal::Group(gb) = &fb.terminal {
            self.compile_group(gb, Some((rows, vars)));
            return;
        }
        if !fb.order_by.is_empty() {
            self.compile_order_rows(rows, &vars, &fb.order_by);
        }
        self.apply_offset_limit(rows, off_s, lim_s);

        match &fb.terminal {
            ForTerminal::Yield(yexpr) => {
                let mut wins = Vec::new();
                collect_window_exprs(yexpr, &mut wins);
                if wins.is_empty() {
                    self.push_block();
                    self.iter_rows(rows, &vars);
                    self.compile_expr(yexpr);
                    self.pop_block();
                    return;
                }
                let wcols: Vec<_> = wins
                    .iter()
                    .map(|(sp, w)| (*sp, self.compile_window_col(rows, &vars, w)))
                    .collect();
                let idx_acc = self.alloc_acc();
                self.k_i64(0);
                self.op_r(Op::AccInit, idx_acc);
                self.push_block();
                self.iter_rows(rows, &vars);
                let i_slot = self.inc_acc(idx_acc);
                let saved = core::mem::take(&mut self.win_slots);
                for (sp, warr) in wcols {
                    self.load(warr);
                    self.load(i_slot);
                    self.op(Op::Index);
                    let ws = self.alloc_temp();
                    self.store(ws);
                    self.win_slots.insert(sp, ws);
                }
                self.compile_expr(yexpr);
                self.win_slots = saved;
                self.pop_block();
            }
            ForTerminal::For(inner) => {
                self.push_block();
                self.iter_rows(rows, &vars);
                self.compile_for(inner);
                self.pop_block();
            }
            ForTerminal::Group(_) => unreachable!(),
        }
    }

    fn eval_opt_temp(&mut self, expr: Option<&Expr>) -> Option<u16> {
        let e = expr?;
        let s = self.alloc_temp();
        self.compile_expr(e);
        self.store(s);
        Some(s)
    }

    fn apply_offset_limit(&mut self, rows: u16, off: Option<u16>, lim: Option<u16>) {
        if let Some(os) = off {
            self.load(rows);
            self.load(os);
            self.k(ScalarValue::Null);
            self.op(Op::Slice);
            self.store(rows);
        }
        if let Some(ls) = lim {
            self.load(rows);
            self.k_i64(0);
            self.load(ls);
            self.op(Op::Slice);
            self.store(rows);
        }
    }

    fn compile_streaming_clause(&mut self, cl: &ForClause) {
        match cl {
            ForClause::Let { pat, ty, value, .. } => self.emit_let(pat, ty.as_ref(), value, false),
            ForClause::Where { cond, .. } => {
                self.compile_expr(cond);
                self.op(Op::Select);
            }
            ForClause::Join {
                kind,
                pat,
                source,
                on,
                ..
            } => match kind {
                JoinKind::Inner => {
                    self.emit_for_step(pat, source, Some(on));
                }
                JoinKind::Left => {
                    let mut rnames = Vec::new();
                    collect_pat_names(pat, &mut rnames);
                    let matched = self.alloc_acc();
                    self.k(ScalarValue::Bool(false));
                    self.op_r(Op::AccInit, matched);
                    let slots: Vec<u16> =
                        rnames.iter().map(|n| self.alloc_local(n.clone())).collect();
                    let j_unm = self.begin_fork();
                    self.emit_for_step(pat, source, Some(on));
                    self.k(ScalarValue::Bool(true));
                    self.op_r(Op::AccStep, matched);
                    let j_done = self.op(Op::Jump);
                    self.end_fork(j_unm);
                    self.op_r(Op::AccLoad, matched);
                    self.op(Op::Not);
                    self.op(Op::Select);
                    for s in slots {
                        self.k(ScalarValue::Absent);
                        self.store(s);
                    }
                    self.patch_here(j_done);
                }
                JoinKind::Semi | JoinKind::Anti => {
                    let matched = self.alloc_acc();
                    self.emit_exists_flag(matched, |c| {
                        c.emit_for_step(pat, source, Some(on));
                    });
                    self.op_r(Op::AccLoad, matched);
                    if *kind == JoinKind::Anti {
                        self.op(Op::Not);
                    }
                    self.op(Op::Select);
                }
                _ => unreachable!(),
            },
        }
    }

    fn compile_materialized_clause(&mut self, cl: &ForClause, rows: u16, vars: &mut Vec<String>) {
        let acc = self.acc_list();
        if let ForClause::Join {
            kind: kind @ (JoinKind::Right | JoinKind::Full),
            pat,
            source,
            on,
            ..
        } = cl
        {
            let r_arr = self.alloc_temp();
            self.compile_collect_array(source);
            self.store(r_arr);
            let lvars = vars.clone();
            collect_pat_names(pat, vars);
            let p1 = ForClause::Join {
                kind: if *kind == JoinKind::Full {
                    JoinKind::Left
                } else {
                    JoinKind::Inner
                },
                pat: pat.clone(),
                source: source.clone(),
                on: on.clone(),
                span: pat.span,
            };
            let j1 = self.begin_fork();
            self.push_block();
            self.iter_rows(rows, &lvars);
            self.compile_streaming_clause(&p1);
            self.pack_row_obj(vars);
            self.pop_block();
            self.push_end(acc, j1);

            let j2 = self.begin_fork();
            self.push_block();
            self.load(r_arr);
            self.builtin("__sq_iter_arr", 1);
            let ri = self.alloc_temp();
            self.store(ri);
            self.pat_or_empty(pat, ri);
            let matched = self.alloc_acc();
            self.emit_exists_flag(matched, |c| {
                c.iter_rows(rows, &lvars);
                c.compile_expr(on);
                c.op(Op::Select);
            });
            self.op_r(Op::AccLoad, matched);
            self.op(Op::Not);
            self.op(Op::Select);
            for lv in &lvars {
                let s = self.alloc_local(lv.clone());
                self.k(ScalarValue::Absent);
                self.store(s);
            }
            self.pack_row_obj(vars);
            self.pop_block();
            self.push_end(acc, j2);
        } else {
            let j = self.begin_fork();
            self.push_block();
            self.iter_rows(rows, vars);
            self.compile_streaming_clause(cl);
            match cl {
                ForClause::Let { pat, .. } => collect_pat_names(pat, vars),
                ForClause::Join {
                    kind: JoinKind::Inner | JoinKind::Left,
                    pat,
                    ..
                } => collect_pat_names(pat, vars),
                _ => {}
            }
            self.pack_row_obj(vars);
            self.pop_block();
            self.push_end(acc, j);
        }
        self.op_r(Op::AccLoad, acc);
        self.store(rows);
    }

    fn emit_pack_exprs<'e>(&mut self, exprs: impl IntoIterator<Item = &'e Expr>) {
        let mut n = 0u16;
        for e in exprs {
            self.compile_expr(e);
            n += 1;
        }
        if n == 0 {
            self.k(ScalarValue::List(Vec::new()));
        } else {
            self.builtin("__sq_pack", n);
        }
    }

    fn eval_row_tuple_array<'e>(
        &mut self,
        rows: u16,
        vars: &[String],
        exprs: impl IntoIterator<Item = &'e Expr>,
    ) -> u16 {
        let acc = self.acc_list();
        let j = self.begin_fork();
        self.push_block();
        self.iter_rows(rows, vars);
        self.emit_pack_exprs(exprs);
        self.pop_block();
        self.push_end(acc, j);
        let out = self.alloc_temp();
        self.op_r(Op::AccLoad, acc);
        self.store(out);
        out
    }

    fn eval_row_expr_array(&mut self, rows: u16, vars: &[String], body: &Expr) -> u16 {
        let acc = self.acc_list();
        let j = self.begin_fork();
        self.push_block();
        self.iter_rows(rows, vars);
        self.compile_expr(body);
        self.pop_block();
        self.push_end(acc, j);
        let out = self.alloc_temp();
        self.op_r(Op::AccLoad, acc);
        self.store(out);
        out
    }

    fn compile_order_rows(&mut self, rows: u16, vars: &[String], order_by: &[OrderKey]) {
        let keys_s = self.eval_row_tuple_array(rows, vars, order_by.iter().map(|ok| &ok.expr));
        self.load(rows);
        self.load(keys_s);
        self.k_str(&encode_order_dirs(order_by));
        self.builtin("__sq_sort_by_keys", 3);
        self.store(rows);
    }

    fn compile_window_col(&mut self, rows: u16, vars: &[String], w: &WindowExpr) -> u16 {
        let part_s = self.eval_row_tuple_array(rows, vars, w.partition_by.iter());
        let ord_s = self.eval_row_tuple_array(rows, vars, w.order_by.iter().map(|ok| &ok.expr));
        let arg0_s = match w.args.first() {
            Some(a0) => self.eval_row_expr_array(rows, vars, a0),
            None => {
                let s = self.alloc_temp();
                self.k(ScalarValue::List(Vec::new()));
                self.store(s);
                s
            }
        };
        let extra_s = self.alloc_temp();
        self.emit_pack_exprs(w.args.iter().skip(1));
        self.store(extra_s);

        self.k_str(&w.func);
        self.k_str(&encode_window_spec(w));
        for s in [part_s, ord_s, arg0_s, extra_s] {
            self.load(s);
        }
        self.builtin("__sq_eval_window", 6);
        let out = self.alloc_temp();
        self.store(out);
        out
    }

    // -----------------------------------------------------------------------
    // `group` blocks (`plain` / `rollup` / `cube` / `grouping_sets`)
    // -----------------------------------------------------------------------

    fn compile_group(&mut self, gb: &GroupBlock, nested: Option<(u16, Vec<String>)>) {
        let (lim_s, off_s) = (
            self.eval_opt_temp(gb.limit.as_ref()),
            self.eval_opt_temp(gb.offset.as_ref()),
        );
        let (keys, spec_str) = encode_group_spec(&gb.by);
        let (items_acc, keys_acc) = (self.acc_list(), self.acc_list());

        let j_g = self.begin_fork();
        self.push_block();
        let item_val = if let Some((rows_slot, ref outer_vars)) = nested {
            let rs = self.iter_rows(rows_slot, outer_vars);
            let iv = self.alloc_temp();
            match &gb.nested_item {
                Some(ne) => self.compile_expr(ne),
                None => self.load(rs),
            }
            self.store(iv);
            iv
        } else if let Some((ref pat, ref src)) = gb.source {
            self.emit_for_step(pat, src, None)
        } else {
            self.alloc_temp()
        };
        self.emit_pack_exprs(keys.iter().map(|k| &k.expr));
        let k_slot = self.alloc_temp();
        self.store(k_slot);
        self.pop_block();
        let j_kp = self.begin_fork();
        self.load(item_val);
        self.push_end(items_acc, j_kp);
        self.load(k_slot);
        self.push_end(keys_acc, j_g);

        self.op_r(Op::AccLoad, items_acc);
        self.op_r(Op::AccLoad, keys_acc);
        self.k_str(&spec_str);
        self.builtin("__sq_group_by_keys", 3);
        let buckets = self.alloc_temp();
        self.store(buckets);

        let mut g_vars: Vec<String> = keys
            .iter()
            .enumerate()
            .map(|(ki, k)| {
                k.alias
                    .clone()
                    .unwrap_or_else(|| alloc::format!("__gk_{ki}"))
            })
            .collect();
        g_vars.push(String::from("grouping"));
        g_vars.push(gb.into_name.clone());

        let (grows, acc) = (self.alloc_temp(), self.acc_list());
        let j = self.begin_fork();
        self.push_block();
        self.load(buckets);
        self.builtin("__sq_iter_arr", 1);
        let bs = self.alloc_temp();
        self.store(bs);
        let k_arr = self.alloc_temp();
        self.load(bs);
        self.field("keys", true);
        self.store(k_arr);
        for (ki, k) in keys.iter().enumerate() {
            let kn = k
                .alias
                .clone()
                .unwrap_or_else(|| alloc::format!("__gk_{ki}"));
            self.load(k_arr);
            self.k_i64(ki as i64);
            self.op(Op::Index);
            let ks = self.alloc_local(kn);
            self.store(ks);
        }
        for (f, ln, is_seq) in [
            ("grouping", "grouping", false),
            ("rows", gb.into_name.as_str(), true),
        ] {
            self.load(bs);
            self.field(f, true);
            let ls = self.alloc_local(String::from(ln));
            if is_seq {
                self.mark_seq_local(String::from(ln));
            }
            self.store(ls);
        }
        if let Some(ref hw) = gb.header_where {
            self.compile_expr(hw);
            self.op(Op::Select);
        }
        for cl in &gb.clauses {
            self.compile_streaming_clause(cl);
            if let ForClause::Let { pat, .. } = cl {
                collect_pat_names(pat, &mut g_vars);
            }
        }
        self.pack_row_obj(&g_vars);
        self.pop_block();
        self.push_end(acc, j);
        self.op_r(Op::AccLoad, acc);
        self.store(grows);

        if !gb.order_by.is_empty() {
            self.compile_order_rows(grows, &g_vars, &gb.order_by);
        }
        self.apply_offset_limit(grows, off_s, lim_s);

        self.push_block();
        self.iter_rows(grows, &g_vars);
        self.mark_seq_local(gb.into_name.clone());
        self.compile_expr(&gb.yield_expr);
        self.pop_block();
    }

    // -----------------------------------------------------------------------
    // `check { ... }` & `update { ... }`
    // -----------------------------------------------------------------------

    fn compile_check_items(&mut self, items: &[CheckItem], def_view: u16, acc: u16) {
        for item in items {
            match item {
                CheckItem::Let { pat, ty, value, .. } => {
                    self.emit_let(pat, ty.as_ref(), value, false);
                }
                CheckItem::Where { cond, .. } => {
                    self.compile_expr(cond);
                    self.op(Op::Select);
                }
                CheckItem::Rule {
                    is_warn,
                    on_view,
                    cond,
                    message,
                    ..
                } => {
                    self.compile_expr(cond);
                    let j_pass = self.op(Op::JumpIfTrue);
                    let j = self.begin_fork();
                    self.k_str(if *is_warn { "warning" } else { "error" });
                    match message {
                        Some(m) => self.compile_expr(m),
                        None => self.k_str(if *is_warn {
                            "warning check failed"
                        } else {
                            "assertion failed"
                        }),
                    }
                    match on_view {
                        Some(ov) => self.compile_expr(ov),
                        None => self.load(def_view),
                    }
                    self.builtin("__sq_finding", 3);
                    self.push_end(acc, j);
                    self.patch_here(j_pass);
                }
                CheckItem::For {
                    pat,
                    source,
                    header_where,
                    items: body,
                    ..
                } => {
                    if header_where.is_none()
                        && let PatternKind::Bind(var) = &pat.kind
                        && !self.is_seq_expr(source)
                        && !matches!(&source.kind, ExprKind::Ident(n) if n == "input")
                        && let Some(spec) = try_encode_fast_check_for(var, body)
                    {
                        let src_slot = self.alloc_temp();
                        self.compile_expr(source);
                        self.store(src_slot);
                        self.load(src_slot);
                        self.k_str(&spec);
                        self.builtin("__sq_check_tree_for", 2);
                        let j_done = self.op(Op::JumpIfTrue);

                        let j = self.begin_fork();
                        self.push_block();
                        self.load(src_slot);
                        self.op(Op::Dup);
                        self.builtin("__sq_can_fast_iter", 1);
                        let j_fast = self.op(Op::JumpIfTrue);
                        self.builtin("__sq_iter_arr", 1);
                        let j_it_done = self.op(Op::Jump);
                        self.patch_here(j_fast);
                        self.op(Op::Iter);
                        self.patch_here(j_it_done);
                        let j_abs = self.op_f(Op::JumpIfAbsent, STEP_OPT, 0);
                        let es = self.cur_block_slot(var);
                        self.store(es);
                        self.compile_check_items(body, es, acc);
                        self.pop_block();
                        self.patch_here(j_abs);
                        self.op(Op::Empty);
                        self.end_fork(j);
                        self.patch_here(j_done);
                        continue;
                    }
                    let j = self.begin_fork();
                    self.push_block();
                    let es = self.emit_for_step(pat, source, header_where.as_ref());
                    self.compile_check_items(body, es, acc);
                    self.pop_block();
                    self.op(Op::Empty);
                    self.end_fork(j);
                }
            }
        }
    }

    fn compile_update_items(
        &mut self,
        items: &[UpdateItem],
        acc: u16,
        lval_paths: &mut BTreeMap<String, u16>,
    ) {
        for item in items {
            match item {
                UpdateItem::Let { pat, ty, value, .. } => {
                    let vp = self.try_compile_expr_path(value, lval_paths, false);
                    self.emit_let(pat, ty.as_ref(), value, false);
                    if let PatternKind::Bind(ref bname) = pat.kind {
                        if let Some(p) = vp {
                            lval_paths.insert(bname.clone(), p);
                        } else {
                            lval_paths.remove(bname);
                        }
                    }
                }
                UpdateItem::Where { cond, .. } => {
                    self.compile_expr(cond);
                    self.op(Op::Select);
                }
                UpdateItem::For {
                    pat,
                    source,
                    header_where,
                    items: body,
                    ..
                } => {
                    let j = self.begin_fork();
                    self.push_block();
                    let base_p = self.try_compile_expr_path(source, lval_paths, true);
                    let idx_acc = self.alloc_acc();
                    self.k_i64(0);
                    self.op_r(Op::AccInit, idx_acc);
                    self.compile_iter_source(source);
                    let es = self.alloc_temp();
                    self.store(es);
                    let i_slot = self.inc_acc(idx_acc);
                    self.pat_or_empty(pat, es);
                    if let Some(hw) = header_where {
                        self.compile_expr(hw);
                        self.op(Op::Select);
                    }
                    let mut child_paths = lval_paths.clone();
                    if let PatternKind::Bind(ref bname) = pat.kind
                        && let Some(bp) = base_p
                    {
                        let p_acc = self.acc_list();
                        let j1 = self.begin_fork();
                        self.load(bp);
                        self.builtin("__sq_iter_arr", 1);
                        self.push_end(p_acc, j1);
                        let j2 = self.begin_fork();
                        self.load(i_slot);
                        self.push_end(p_acc, j2);
                        let ps = self.alloc_temp();
                        self.op_r(Op::AccLoad, p_acc);
                        self.store(ps);
                        child_paths.insert(bname.clone(), ps);
                    }
                    self.compile_update_items(body, acc, &mut child_paths);
                    self.pop_block();
                    self.op(Op::Empty);
                    self.end_fork(j);
                }
                _ => self.emit_update_verb(item, acc, lval_paths),
            }
        }
    }

    fn emit_update_verb(
        &mut self,
        item: &UpdateItem,
        acc: u16,
        lval_paths: &BTreeMap<String, u16>,
    ) {
        let j = self.begin_fork();
        match item {
            UpdateItem::Set {
                optional,
                target,
                value,
                ..
            } => {
                self.emit_intent_head("set", target, lval_paths);
                self.k_str("optional");
                self.k(ScalarValue::Bool(*optional));
                self.op(Op::ObjInsert);
                self.compile_expr(value);
                let j_abs = self.op_f(Op::JumpIfAbsent, STEP_OPT, 0);
                let vs = self.alloc_temp();
                self.store(vs);
                self.kv_load("value", vs);
                let j_done = self.op(Op::Jump);
                self.patch_here(j_abs);
                self.k_str("rhs_absent");
                self.k(ScalarValue::Bool(true));
                self.op(Op::ObjInsert);
                self.patch_here(j_done);
            }
            UpdateItem::Drop { target, .. } => self.emit_intent_head("drop", target, lval_paths),
            UpdateItem::Rename {
                target, new_key, ..
            } => {
                self.emit_intent_head("rename", target, lval_paths);
                self.kv_str("new_key", new_key);
            }
            UpdateItem::Insert {
                key,
                value,
                pos,
                anchor,
                ..
            } => {
                self.emit_intent_head("insert", anchor, lval_paths);
                if let Some(k) = key {
                    self.kv_str("key", k);
                }
                self.kv_str(
                    "pos",
                    if *pos == RelPos::Before {
                        "before"
                    } else {
                        "after"
                    },
                );
                self.kv_expr("value", value);
            }
            UpdateItem::Move {
                target,
                pos,
                anchor,
                ..
            } => {
                self.emit_intent_head("move", anchor, lval_paths);
                self.kv_str(
                    "pos",
                    if *pos == RelPos::Before {
                        "before"
                    } else {
                        "after"
                    },
                );
                let (sp, sn, _) = self.compile_lvalue_path(target, lval_paths);
                self.kv_load("src_path", sp);
                self.kv_load("src_node_idx", sn);
            }
            UpdateItem::Append { target, value, .. }
            | UpdateItem::Prepend { target, value, .. }
            | UpdateItem::Merge { target, value, .. } => {
                let op_name = match item {
                    UpdateItem::Append { .. } => "append",
                    UpdateItem::Prepend { .. } => "prepend",
                    _ => "merge",
                };
                self.emit_intent_head(op_name, target, lval_paths);
                self.kv_expr("value", value);
            }
            _ => unreachable!(),
        }
        self.push_end(acc, j);
    }

    fn try_compile_expr_path(
        &mut self,
        expr: &Expr,
        lval_paths: &BTreeMap<String, u16>,
        unwrap_project_all: bool,
    ) -> Option<u16> {
        let mut cur = expr;
        if unwrap_project_all && let ExprKind::ProjectAll(inner) = &cur.kind {
            cur = inner;
        }
        let mut steps = Vec::new();
        loop {
            match &cur.kind {
                ExprKind::Field { base, name, .. } => {
                    steps.push(LValueStep::Field(name.clone()));
                    cur = base;
                }
                ExprKind::Index { base, index, .. } => {
                    steps.push(LValueStep::Index((**index).clone()));
                    cur = base;
                }
                ExprKind::Ident(root) if root == "input" || lval_paths.contains_key(root) => {
                    steps.reverse();
                    let lv = LValue {
                        root: root.clone(),
                        steps,
                        span: expr.span,
                    };
                    return Some(self.compile_lvalue_path(&lv, lval_paths).0);
                }
                _ => return None,
            }
        }
    }

    fn compile_lvalue_path(
        &mut self,
        lv: &LValue,
        lval_paths: &BTreeMap<String, u16>,
    ) -> (u16, u16, Option<String>) {
        let p_acc = self.acc_list();
        if let Some(&bp) = lval_paths.get(&lv.root) {
            let j = self.begin_fork();
            self.load(bp);
            self.builtin("__sq_iter_arr", 1);
            self.push_end(p_acc, j);
        }
        let cur_val = self.alloc_temp();
        self.compile_expr(&Expr::new(ExprKind::Ident(lv.root.clone()), lv.span));
        self.store(cur_val);
        let mut facet = None;
        for step in &lv.steps {
            match step {
                LValueStep::Field(f) => {
                    let j = self.begin_fork();
                    self.k_str(f);
                    self.push_end(p_acc, j);
                    self.load(cur_val);
                    self.field(f, true);
                    self.store(cur_val);
                }
                LValueStep::Index(ix) => {
                    let is = self.alloc_temp();
                    self.compile_expr(ix);
                    self.store(is);
                    let j = self.begin_fork();
                    self.load(is);
                    self.push_end(p_acc, j);
                    self.load(cur_val);
                    self.load(is);
                    self.op_f(Op::Index, STEP_OPT, 0);
                    self.store(cur_val);
                }
                LValueStep::Fact(f) => facet = Some(alloc::format!("@{f}")),
                LValueStep::Attr(a) => facet = Some(alloc::format!("&{a}")),
            }
        }
        let (ps, ns) = (self.alloc_temp(), self.alloc_temp());
        self.op_r(Op::AccLoad, p_acc);
        self.store(ps);
        self.load(cur_val);
        self.builtin("__sq_tree_node_idx", 1);
        self.store(ns);
        (ps, ns, facet)
    }

    fn emit_intent_head(&mut self, op_name: &str, target: &LValue, lp: &BTreeMap<String, u16>) {
        let (ps, ns, facet) = self.compile_lvalue_path(target, lp);
        self.op(Op::ObjInit);
        self.kv_str("op", op_name);
        self.kv_load("path", ps);
        self.kv_load("node_idx", ns);
        if let Some(f) = facet {
            self.kv_str("facet", &f);
        }
    }
}

// ---------------------------------------------------------------------------
// Compact AST serialization & window-extraction helpers
// ---------------------------------------------------------------------------

fn serialize_struct_pat(pat: &Pattern) -> String {
    match &pat.kind {
        PatternKind::Wildcard | PatternKind::Bind(_) => String::from("any"),
        PatternKind::Absent => String::from("absent"),
        PatternKind::Lit(l) => match l {
            Literal::Null => String::from("lit:null"),
            Literal::Absent => String::from("absent"),
            Literal::Bool(b) => alloc::format!("lit:{b}"),
            Literal::Int(i) => alloc::format!("lit:{i}"),
            Literal::BigInt(s) => alloc::format!("lit:{s}"),
            Literal::Float(f) => alloc::format!("lit:{f}"),
            Literal::Str(s) => alloc::format!("lit:\"{s}\""),
        },
        PatternKind::PatLit(PatternLit::Glob(g)) => alloc::format!("glob:{g}"),
        PatternKind::PatLit(PatternLit::Regex { source, flags, .. }) => {
            alloc::format!("regex:{flags}:{source}")
        }
        PatternKind::Object { fields, .. } => {
            let pairs = fields
                .iter()
                .map(|(k, p)| alloc::format!("{k}={}", serialize_struct_pat(p)))
                .collect::<Vec<_>>()
                .join("\x1e");
            alloc::format!("obj:{pairs}")
        }
        _ => String::from("any"),
    }
}

fn serialize_fields(fields: &[ShapeField], open: bool) -> String {
    let fs = fields
        .iter()
        .map(|f| {
            let opt = if f.optional { "?" } else { "" };
            alloc::format!("{}{opt}:{}", f.name, serialize_type_expr(&f.ty))
        })
        .collect::<Vec<_>>()
        .join(";");
    alloc::format!("{{{}{}}}", fs, if open { "..." } else { "" })
}

fn serialize_shapes(shapes: &[ShapeDecl]) -> String {
    shapes
        .iter()
        .map(|sd| alloc::format!("{}={}", sd.name, serialize_fields(&sd.fields, sd.open)))
        .collect::<Vec<_>>()
        .join("\x1d")
}

fn serialize_type_expr(ty: &TypeExpr) -> String {
    match ty {
        TypeExpr::Prim(p) => String::from(match p {
            PrimType::Bool => "bool",
            PrimType::Int => "int",
            PrimType::Float => "float",
            PrimType::Number => "number",
            PrimType::String => "string",
            PrimType::Bytes => "bytes",
            PrimType::Date => "date",
            PrimType::Time => "time",
            PrimType::DateTime => "datetime",
        }),
        TypeExpr::Any => String::from("any"),
        TypeExpr::Seq => String::from("seq"),
        TypeExpr::Named { alias, name } => alias
            .as_ref()
            .map_or_else(|| name.clone(), |a| alloc::format!("{a}.{name}")),
        TypeExpr::List(e) => alloc::format!("[{}]", serialize_type_expr(e)),
        TypeExpr::Map(v) => alloc::format!("map:{}", serialize_type_expr(v)),
        TypeExpr::InlineObj { fields, open } => serialize_fields(fields, *open),
        TypeExpr::Nullable(e) => alloc::format!("{}?", serialize_type_expr(e)),
        TypeExpr::Union(ts) => ts
            .iter()
            .map(serialize_type_expr)
            .collect::<Vec<_>>()
            .join("|"),
    }
}

fn encode_order_dirs(order_by: &[OrderKey]) -> String {
    order_by
        .iter()
        .map(|ok| {
            let mut s = String::from(if ok.desc { "d" } else { "a" });
            match ok.nulls_first {
                Some(true) => s.push('f'),
                Some(false) => s.push('l'),
                None => {}
            }
            s
        })
        .collect::<Vec<_>>()
        .join(",")
}

fn encode_window_spec(w: &WindowExpr) -> String {
    let dirs = encode_order_dirs(&w.order_by);
    let ign = if w.ignore_nulls { "1" } else { "0" };
    let frame = w.frame.map_or_else(String::new, |f| {
        let u = match f.kind {
            FrameKind::Rows => "rows",
            FrameKind::Range => "range",
            FrameKind::Groups => "groups",
        };
        let b = |bd: FrameBound| match bd {
            FrameBound::UnboundedPreceding => String::from("up"),
            FrameBound::UnboundedFollowing => String::from("uf"),
            FrameBound::Preceding(n) => alloc::format!("p{n}"),
            FrameBound::Following(n) => alloc::format!("f{n}"),
            FrameBound::CurrentRow
            | FrameBound::PrecedingInterval(_)
            | FrameBound::FollowingInterval(_) => String::from("cr"),
        };
        let ex = match f.exclude {
            FrameExclude::NoOthers => "no",
            FrameExclude::CurrentRow => "cr",
            FrameExclude::Group => "grp",
            FrameExclude::Ties => "ties",
        };
        alloc::format!("{u}:{}:{}:{ex}", b(f.start), b(f.end))
    });
    alloc::format!("{dirs}|{ign}|{frame}")
}

fn encode_group_spec(by: &GroupByMode) -> (&[GroupKey], String) {
    let (keys, sets): (&[GroupKey], Vec<Vec<usize>>) = match by {
        GroupByMode::Plain(ks) => (ks, vec![(0..ks.len()).collect()]),
        GroupByMode::Rollup(ks) => (ks, (0..=ks.len()).rev().map(|k| (0..k).collect()).collect()),
        GroupByMode::Cube(ks) => {
            let n = ks.len();
            let all = (0..(1usize << n))
                .rev()
                .map(|m| {
                    (0..n)
                        .filter(|&i| (m & (1usize << (n - 1 - i))) != 0)
                        .collect()
                })
                .collect();
            (ks, all)
        }
        GroupByMode::GroupingSets { keys, sets } => (keys, sets.clone()),
    };
    let kn = keys
        .iter()
        .enumerate()
        .map(|(i, k)| {
            k.alias
                .clone()
                .unwrap_or_else(|| alloc::format!("__gk_{i}"))
        })
        .collect::<Vec<_>>()
        .join(",");
    let ss = sets
        .iter()
        .map(|s| s.iter().map(usize::to_string).collect::<Vec<_>>().join(","))
        .collect::<Vec<_>>()
        .join(";");
    (keys, alloc::format!("{kn}|{ss}"))
}

fn has_window_expr(e: &Expr) -> bool {
    let mut out = Vec::new();
    collect_window_exprs(e, &mut out);
    !out.is_empty()
}

pub(super) fn collect_window_exprs<'e>(e: &'e Expr, out: &mut Vec<(usize, &'e WindowExpr)>) {
    match &e.kind {
        ExprKind::Window(w) => out.push((e.span.start, w)),
        ExprKind::Unary { expr, .. }
        | ExprKind::ProjectAll(expr)
        | ExprKind::Field { base: expr, .. }
        | ExprKind::FactStep { base: expr, .. } => collect_window_exprs(expr, out),
        ExprKind::Binary { lhs, rhs, .. } => {
            collect_window_exprs(lhs, out);
            collect_window_exprs(rhs, out);
        }
        ExprKind::Index { base, index, .. } => {
            collect_window_exprs(base, out);
            collect_window_exprs(index, out);
        }
        ExprKind::If { branches, else_br } => {
            for (c, b) in branches {
                collect_window_exprs(c, out);
                collect_window_exprs(b, out);
            }
            if let Some(eb) = else_br {
                collect_window_exprs(eb, out);
            }
        }
        ExprKind::Array(xs) => {
            for it in xs {
                match it {
                    ArrayItem::Elem(x) | ArrayItem::Spread(x) => collect_window_exprs(x, out),
                }
            }
        }
        ExprKind::Object(xs) => {
            for it in xs {
                match it {
                    ObjectItem::KeyVal { value, .. } | ObjectItem::Spread(value) => {
                        collect_window_exprs(value, out);
                    }
                    ObjectItem::Computed { key, value } => {
                        collect_window_exprs(key, out);
                        collect_window_exprs(value, out);
                    }
                }
            }
        }
        ExprKind::Call { callee, args } => {
            collect_window_exprs(callee, out);
            for a in args {
                collect_window_exprs(a, out);
            }
        }
        ExprKind::FStr(parts) => {
            for p in parts {
                if let FStrPart::Expr(x) = p {
                    collect_window_exprs(x, out);
                }
            }
        }
        _ => {}
    }
}

/// Encodes a simple `for <var> in <arr> { assert/warn ... }` check loop into a compact
/// length-prefixed specification executed directly over [`crate::model::TreeTape`] without
/// per-element VM dispatch. Returns `None` for any complex expression (falling back cleanly to VM).
fn try_encode_fast_check_for(var: &str, items: &[CheckItem]) -> Option<String> {
    use core::fmt::Write as _;
    const MAX_FIELDS: usize = 16;
    if items.is_empty() {
        return None;
    }
    fn intern_field<'a>(fields: &mut Vec<&'a str>, name: &'a str) -> Option<usize> {
        if let Some(pos) = fields.iter().position(|&f| f == name) {
            return Some(pos);
        }
        if fields.len() >= MAX_FIELDS {
            return None;
        }
        fields.push(name);
        Some(fields.len() - 1)
    }
    fn as_var_field<'a>(e: &'a Expr, var: &str) -> Option<&'a str> {
        if let ExprKind::Field {
            base,
            name,
            optional: false,
        } = &e.kind
            && let ExprKind::Ident(id) = &base.kind
            && id == var
        {
            Some(name.as_str())
        } else {
            None
        }
    }
    let mut fields: Vec<&str> = Vec::new();

    enum MsgPart<'a> {
        Lit(&'a str),
        Field(usize),
    }
    enum Rhs<'a> {
        Int(i64),
        Str(&'a str),
        Bool(bool),
    }
    struct RuleEnc<'a> {
        is_warn: bool,
        cond_field: usize,
        op: char,
        rhs: Rhs<'a>,
        on_field: Option<usize>,
        msg: Vec<MsgPart<'a>>,
    }

    let mut rules = Vec::with_capacity(items.len());
    for item in items {
        let CheckItem::Rule {
            is_warn,
            on_view,
            cond,
            message,
            ..
        } = item
        else {
            return None;
        };
        let ExprKind::Binary { op, lhs, rhs } = &cond.kind else {
            return None;
        };
        let cond_fname = as_var_field(lhs, var)?;
        let cond_field = intern_field(&mut fields, cond_fname)?;
        let op_ch = match op {
            BinOp::Lt => '<',
            BinOp::Le => 'L',
            BinOp::Gt => '>',
            BinOp::Ge => 'G',
            BinOp::Eq => '=',
            BinOp::Ne => '!',
            _ => return None,
        };
        let rhs_enc = match &rhs.kind {
            ExprKind::Lit(Literal::Int(v)) => Rhs::Int(*v),
            ExprKind::Lit(Literal::Str(s)) if matches!(op, BinOp::Eq | BinOp::Ne) => {
                Rhs::Str(s.as_str())
            }
            ExprKind::Lit(Literal::Bool(b)) if matches!(op, BinOp::Eq | BinOp::Ne) => Rhs::Bool(*b),
            _ => return None,
        };
        let on_field = match on_view {
            None => None,
            Some(e) => match &e.kind {
                ExprKind::Ident(id) if id == var => None,
                _ => Some(intern_field(&mut fields, as_var_field(e, var)?)?),
            },
        };
        let mut msg_parts = Vec::new();
        match message {
            None => msg_parts.push(MsgPart::Lit(if *is_warn {
                "warning check failed"
            } else {
                "assertion failed"
            })),
            Some(e) => match &e.kind {
                ExprKind::Lit(Literal::Str(s)) => msg_parts.push(MsgPart::Lit(s.as_str())),
                ExprKind::FStr(ps) => {
                    for p in ps {
                        match p {
                            FStrPart::Lit(s) => msg_parts.push(MsgPart::Lit(s.as_str())),
                            FStrPart::Expr(fe) => {
                                let fi = intern_field(&mut fields, as_var_field(fe, var)?)?;
                                msg_parts.push(MsgPart::Field(fi));
                            }
                        }
                    }
                }
                _ => return None,
            },
        }
        rules.push(RuleEnc {
            is_warn: *is_warn,
            cond_field,
            op: op_ch,
            rhs: rhs_enc,
            on_field,
            msg: msg_parts,
        });
    }

    let mut out = String::new();
    let _ = write!(out, "{};", fields.len());
    for f in &fields {
        let _ = write!(out, "{}:{}", f.len(), f);
    }
    let _ = write!(out, "{};", rules.len());
    for r in &rules {
        out.push(if r.is_warn { 'W' } else { 'E' });
        let _ = write!(out, "{};{}", r.cond_field, r.op);
        match r.rhs {
            Rhs::Int(v) => {
                let s = v.to_string();
                let _ = write!(out, "I{}:{}", s.len(), s);
            }
            Rhs::Str(s) => {
                let _ = write!(out, "S{}:{}", s.len(), s);
            }
            Rhs::Bool(b) => {
                out.push(if b { 'T' } else { 'F' });
            }
        }
        match r.on_field {
            None => out.push('-'),
            Some(fi) => {
                let _ = write!(out, "{fi};");
            }
        }
        let _ = write!(out, "{};", r.msg.len());
        for p in &r.msg {
            match p {
                MsgPart::Lit(s) => {
                    let _ = write!(out, "T{}:{}", s.len(), s);
                }
                MsgPart::Field(fi) => {
                    let _ = write!(out, "F{fi};");
                }
            }
        }
    }
    Some(out)
}
