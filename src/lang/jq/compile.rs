//! Bytecode compiler lowering jq 1.8.2 AST, lazily-pulled prelude definitions, and linked modules
//! into compact 64-bit [`JqProgram`] instructions.

use alloc::boxed::Box;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::ir::{
    ACC_STEP_BACKTRACK, EMBED_HAS_ARG2, EvalDialect, FACT_ATTR, HALT_WITH_VALUE, Instr, JqBinOp,
    JqEmbedSpec, JqFuncMeta, JqProgram, Op, STEP_OPT,
};
use crate::model::columnar::ScalarValue;

use super::ast::*;
use super::modules::LinkedModules;
use super::parse::parse_prelude_def;
use super::prelude::{find_prelude_def, is_known_builtin};
use super::{JqCompileOptions, JqError, JqErrorKind, line_col_of};

#[derive(Debug, Clone)]
struct FuncEntry {
    func_id: u32,
    /// Lexical frame depth at which this function was defined (`0` = top-level).
    def_depth: usize,
}

#[derive(Debug, Clone)]
struct ScopeFrame {
    locals: BTreeMap<String, u16>,
    /// Filter parameters of the current `def` (`name -> param_idx`).
    params: BTreeMap<String, u16>,
    /// Defined functions visible in this scope (`(name, arity) -> FuncEntry`).
    defs: BTreeMap<(String, u16), FuncEntry>,
    /// Active `label $name -> local_slot`.
    labels: BTreeMap<String, u16>,
    next_local: u16,
    next_acc: u16,
}

impl ScopeFrame {
    fn new() -> Self {
        Self {
            locals: BTreeMap::new(),
            params: BTreeMap::new(),
            defs: BTreeMap::new(),
            labels: BTreeMap::new(),
            next_local: 0,
            next_acc: 0,
        }
    }

    fn alloc_local(&mut self) -> u16 {
        let s = self.next_local;
        self.next_local = self.next_local.saturating_add(1);
        s
    }

    fn alloc_acc(&mut self) -> u16 {
        let s = self.next_acc;
        self.next_acc = self.next_acc.saturating_add(1);
        s
    }
}

struct PendingFunc {
    func_id: u32,
    decl: DefDecl,
    parent_scopes: Vec<ScopeFrame>,
    file: String,
    src: String,
    own_ns: Option<String>,
    visible_aliases: Vec<(String, String)>,
}

struct PendingThunk {
    func_id: u32,
    expr: Expr,
    parent_scopes: Vec<ScopeFrame>,
    file: String,
    src: String,
    own_ns: Option<String>,
    visible_aliases: Vec<(String, String)>,
}

struct Compiler {
    code: Vec<Instr>,
    consts: Vec<ScalarValue>,
    key_consts: Vec<String>,
    key_map: BTreeMap<String, u32>,
    funcs: Vec<JqFuncMeta>,
    globals: Vec<String>,
    global_inits: Vec<Option<(bool, String)>>,
    global_map: BTreeMap<String, u32>,
    embeds: Vec<JqEmbedSpec>,
    scopes: Vec<ScopeFrame>,
    pending_funcs: Vec<PendingFunc>,
    pending_thunks: Vec<PendingThunk>,
    pulled_prelude: BTreeMap<(String, u16), u32>,
    used_prelude: BTreeSet<String>,
    cur_file: String,
    cur_src: String,
    cur_own_ns: Option<String>,
    cur_aliases: Vec<(String, String)>,
    max_depth: usize,
    rec_depth: usize,
}

pub(crate) fn compile_program(
    parsed: &ParsedProgram,
    linked: &LinkedModules,
    src: &str,
    file: &str,
    opts: &JqCompileOptions<'_>,
    max_depth: usize,
) -> Result<(JqProgram, Vec<String>), JqError> {
    let mut c = Compiler {
        code: Vec::with_capacity(64),
        consts: Vec::new(),
        key_consts: Vec::new(),
        key_map: BTreeMap::new(),
        funcs: Vec::new(),
        globals: Vec::new(),
        global_inits: Vec::new(),
        global_map: BTreeMap::new(),
        embeds: Vec::new(),
        scopes: vec![ScopeFrame::new()],
        pending_funcs: Vec::new(),
        pending_thunks: Vec::new(),
        pulled_prelude: BTreeMap::new(),
        used_prelude: BTreeSet::new(),
        cur_file: String::from(file),
        cur_src: String::from(src),
        cur_own_ns: None,
        cur_aliases: Vec::new(),
        max_depth,
        rec_depth: 0,
    };

    // Standard built-in globals.
    for g in ["ENV", "DOCINDEX", "FILEINDEX", "FILENAME"] {
        c.intern_global(g, None);
    }
    for &v in opts.variables {
        c.intern_global(v, None);
    }
    for d in &linked.data {
        for vn in &d.var_names {
            c.intern_global(vn, Some((d.raw_text, d.content.clone())));
        }
    }

    // Pre-register all linked module `def`s in root scope.
    for ld in &linked.defs {
        let fid = c.reserve_func(&ld.qualified_name, ld.decl.params.len() as u16);
        c.scopes[0].defs.insert(
            (ld.qualified_name.clone(), ld.decl.params.len() as u16),
            FuncEntry {
                func_id: fid,
                def_depth: 0,
            },
        );
    }
    let root_snapshot = c.scopes.clone();
    for (idx, ld) in linked.defs.iter().enumerate() {
        c.pending_funcs.push(PendingFunc {
            func_id: idx as u32,
            decl: ld.decl.clone(),
            parent_scopes: root_snapshot.clone(),
            file: ld.file.clone(),
            src: ld.src.clone(),
            own_ns: ld.own_ns.clone(),
            visible_aliases: ld.visible_aliases.clone(),
        });
    }

    // Entry sequence: LoadInput -> body -> Ret.
    c.emit(Instr::new(Op::LoadInput, 0));
    c.compile_expr(&parsed.body, false)?;
    c.emit(Instr::new(Op::Ret, 0));
    let entry_locals = c.scopes[0].next_local;
    let entry_accs = c.scopes[0].next_acc;

    // Drain all deferred functions, prelude defs, and thunks until fixpoint.
    c.drain_pending()?;

    let mut prog = JqProgram::new(c.code, c.consts, c.key_consts, EvalDialect::Jq2vl);
    prog.funcs = c.funcs;
    prog.globals = c.globals;
    prog.global_inits = c.global_inits;
    prog.embeds = c.embeds;
    prog.module_meta = linked.module_meta.clone();
    prog.entry_locals = entry_locals;
    prog.entry_accs = entry_accs;
    Ok((prog, c.used_prelude.into_iter().collect()))
}

impl Compiler {
    #[inline]
    fn emit(&mut self, ins: Instr) -> usize {
        let pc = self.code.len();
        self.code.push(ins);
        pc
    }

    #[inline]
    fn patch_imm(&mut self, pc: usize, target: usize) {
        self.code[pc].imm32 = target as u32;
    }

    fn intern_const(&mut self, val: ScalarValue) -> u32 {
        if let Some(pos) = self.consts.iter().position(|c| const_eq(c, &val)) {
            return pos as u32;
        }
        let id = self.consts.len() as u32;
        self.consts.push(val);
        id
    }

    fn intern_key(&mut self, key: &str) -> u32 {
        if let Some(&id) = self.key_map.get(key) {
            return id;
        }
        let id = self.key_consts.len() as u32;
        self.key_consts.push(String::from(key));
        self.key_map.insert(String::from(key), id);
        id
    }

    fn intern_global(&mut self, name: &str, init: Option<(bool, String)>) -> u32 {
        if let Some(&id) = self.global_map.get(name) {
            if init.is_some() {
                self.global_inits[id as usize] = init;
            }
            return id;
        }
        let id = self.globals.len() as u32;
        self.globals.push(String::from(name));
        self.global_inits.push(init);
        self.global_map.insert(String::from(name), id);
        id
    }

    fn reserve_func(&mut self, name: &str, num_params: u16) -> u32 {
        let id = self.funcs.len() as u32;
        self.funcs.push(JqFuncMeta {
            name: String::from(name),
            entry_pc: 0,
            num_params,
            num_locals: 0,
            num_accs: 0,
            capture_depth: 0,
        });
        id
    }

    fn cur_scope_mut(&mut self) -> &mut ScopeFrame {
        self.scopes.last_mut().expect("non-empty scope stack")
    }

    fn err(&self, off: usize, kind: JqErrorKind, msg: impl Into<String>) -> JqError {
        JqError::at(&self.cur_src, &self.cur_file, off, kind, msg)
    }

    fn drain_pending(&mut self) -> Result<(), JqError> {
        loop {
            if let Some(pf) = self.pending_funcs.pop() {
                self.compile_pending_func(pf)?;
            } else if let Some(pt) = self.pending_thunks.pop() {
                self.compile_pending_thunk(pt)?;
            } else {
                break;
            }
        }
        Ok(())
    }

    fn compile_pending_func(&mut self, pf: PendingFunc) -> Result<(), JqError> {
        let saved_scopes = core::mem::replace(&mut self.scopes, pf.parent_scopes);
        let saved_file = core::mem::replace(&mut self.cur_file, pf.file);
        let saved_src = core::mem::replace(&mut self.cur_src, pf.src);
        let saved_ns = core::mem::replace(&mut self.cur_own_ns, pf.own_ns);
        let saved_aliases = core::mem::replace(&mut self.cur_aliases, pf.visible_aliases);

        let entry_pc = self.code.len() as u32;
        let mut frame = ScopeFrame::new();
        for (idx, param) in pf.decl.params.iter().enumerate() {
            let pname = if param.is_value {
                alloc::format!("__vparam_{idx}")
            } else {
                param.name.clone()
            };
            frame.params.insert(pname, idx as u16);
        }
        self.scopes.push(frame);

        // Desugar value parameters `def f($x): body` -> `_vparam_i as $x | body`.
        let mut body = (*pf.decl.body).clone();
        for (idx, param) in pf.decl.params.iter().enumerate().rev() {
            if param.is_value {
                let pcall = Expr::new(
                    pf.decl.offset,
                    ExprKind::Call {
                        name: alloc::format!("__vparam_{idx}"),
                        args: Vec::new(),
                    },
                );
                body = Expr::new(
                    pf.decl.offset,
                    ExprKind::Bind(Box::new((
                        pcall,
                        vec![Pattern::Var(param.name.clone())],
                        body,
                    ))),
                );
            }
        }

        let res = self.compile_expr(&body, true);
        let finished = self.scopes.pop().expect("func frame");
        self.emit(Instr::new(Op::FuncRet, 0));

        self.funcs[pf.func_id as usize].entry_pc = entry_pc;
        self.funcs[pf.func_id as usize].num_locals = finished.next_local;
        self.funcs[pf.func_id as usize].num_accs = finished.next_acc;

        self.scopes = saved_scopes;
        self.cur_file = saved_file;
        self.cur_src = saved_src;
        self.cur_own_ns = saved_ns;
        self.cur_aliases = saved_aliases;
        res
    }

    fn compile_pending_thunk(&mut self, pt: PendingThunk) -> Result<(), JqError> {
        let saved_scopes = core::mem::replace(&mut self.scopes, pt.parent_scopes);
        let saved_file = core::mem::replace(&mut self.cur_file, pt.file);
        let saved_src = core::mem::replace(&mut self.cur_src, pt.src);
        let saved_ns = core::mem::replace(&mut self.cur_own_ns, pt.own_ns);
        let saved_aliases = core::mem::replace(&mut self.cur_aliases, pt.visible_aliases);

        let entry_pc = self.code.len() as u32;
        self.scopes.push(ScopeFrame::new());
        let res = self.compile_expr(&pt.expr, true);
        let finished = self.scopes.pop().expect("thunk frame");
        self.emit(Instr::new(Op::FuncRet, 0));

        self.funcs[pt.func_id as usize].entry_pc = entry_pc;
        self.funcs[pt.func_id as usize].num_locals = finished.next_local;
        self.funcs[pt.func_id as usize].num_accs = finished.next_acc;

        self.scopes = saved_scopes;
        self.cur_file = saved_file;
        self.cur_src = saved_src;
        self.cur_own_ns = saved_ns;
        self.cur_aliases = saved_aliases;
        res
    }

    fn ensure_prelude_func(&mut self, name: &str, arity: u16) -> Result<Option<u32>, JqError> {
        let key = (String::from(name), arity);
        if let Some(&fid) = self.pulled_prelude.get(&key) {
            return Ok(Some(fid));
        }
        let Some(pdef_src) = find_prelude_def(name, arity as usize) else {
            return Ok(None);
        };
        let decl = parse_prelude_def(pdef_src, self.max_depth)?;
        let fid = self.reserve_func(name, arity);
        self.pulled_prelude.insert(key, fid);
        self.used_prelude.insert(alloc::format!("{name}/{arity}"));
        // Isolate prelude defs from user and `include`d top-level `def`s by compiling them
        // against a fresh empty root scope; recursive / cross-prelude calls resolve via
        // `pulled_prelude` and `ensure_prelude_func`.
        self.pending_funcs.push(PendingFunc {
            func_id: fid,
            decl,
            parent_scopes: vec![ScopeFrame::new()],
            file: String::from("<builtin>"),
            src: String::from(pdef_src),
            own_ns: None,
            visible_aliases: Vec::new(),
        });
        Ok(Some(fid))
    }

    fn compile_expr(&mut self, expr: &Expr, tail: bool) -> Result<(), JqError> {
        self.rec_depth += 1;
        if self.rec_depth > self.max_depth {
            return Err(self.err(
                expr.offset,
                JqErrorKind::Depth,
                "compiler recursion depth limit exceeded",
            ));
        }
        let res = self.compile_expr_inner(expr, tail);
        self.rec_depth -= 1;
        res
    }

    fn compile_expr_inner(&mut self, expr: &Expr, tail: bool) -> Result<(), JqError> {
        match &expr.kind {
            ExprKind::Identity => {}
            ExprKind::RecurseDot => {
                // `..` is identical to `recurse` (`recurse/0`).
                let call = Expr::new(
                    expr.offset,
                    ExprKind::Call {
                        name: String::from("recurse"),
                        args: Vec::new(),
                    },
                );
                self.compile_expr(&call, tail)?;
            }
            ExprKind::Null => {
                self.emit(Instr::new(Op::CheckPath, 0));
                self.emit(Instr::new(Op::Pop, 0));
                let c = self.intern_const(ScalarValue::Null);
                self.emit(Instr::new(Op::PushConst, c));
            }
            ExprKind::Bool(b) => {
                self.emit(Instr::new(Op::CheckPath, 0));
                self.emit(Instr::new(Op::Pop, 0));
                let c = self.intern_const(ScalarValue::Bool(*b));
                self.emit(Instr::new(Op::PushConst, c));
            }
            ExprKind::Num(nl) => {
                self.emit(Instr::new(Op::CheckPath, 0));
                self.emit(Instr::new(Op::Pop, 0));
                match nl {
                    NumLit::Int(n) => {
                        let c = self.intern_const(ScalarValue::Int64(*n));
                        self.emit(Instr::new(Op::PushConst, c));
                    }
                    NumLit::Float(f) => {
                        let c = self.intern_const(ScalarValue::Float64(*f));
                        self.emit(Instr::new(Op::PushConst, c));
                    }
                    NumLit::BigInt(s) => {
                        let k = self.intern_key(s);
                        self.emit(Instr::new(Op::PushBigInt, k));
                    }
                }
            }
            ExprKind::Str(s) => {
                self.emit(Instr::new(Op::CheckPath, 0));
                self.emit(Instr::new(Op::Pop, 0));
                let c = self.intern_const(ScalarValue::Utf8(s.clone()));
                self.emit(Instr::new(Op::PushConst, c));
            }
            ExprKind::Interp { format, parts } => {
                self.emit(Instr::new(Op::CheckPath, 0));
                if parts.is_empty() {
                    self.emit(Instr::new(Op::Pop, 0));
                    let c = self.intern_const(ScalarValue::Utf8(String::new()));
                    self.emit(Instr::new(Op::PushConst, c));
                } else {
                    let in_slot = self.cur_scope_mut().alloc_local();
                    self.emit(Instr::with_reg(Op::StoreLocal, in_slot, 0));
                    for (idx, part) in parts.iter().enumerate() {
                        match part {
                            InterpPart::Lit(s) => {
                                let c = self.intern_const(ScalarValue::Utf8(s.clone()));
                                self.emit(Instr::new(Op::PushConst, c));
                            }
                            InterpPart::Expr(e) => {
                                self.emit(Instr::with_reg(Op::LoadLocal, in_slot, 0));
                                self.compile_expr(e, false)?;
                                self.emit(Instr::new(Op::Format, *format as u32));
                            }
                        }
                        if idx > 0 {
                            self.emit(Instr::with_flags(Op::BinOp, JqBinOp::Add as u8, 0, 0));
                        }
                    }
                }
            }
            ExprKind::Format(fmt) => {
                self.emit(Instr::new(Op::CheckPath, 0));
                self.emit(Instr::new(Op::Format, *fmt as u32));
            }
            ExprKind::Loc => {
                self.emit(Instr::new(Op::CheckPath, 0));
                self.emit(Instr::new(Op::Pop, 0));
                let (line, _) = line_col_of(&self.cur_src, expr.offset);
                let obj = ScalarValue::Struct(vec![
                    (
                        String::from("file").into_boxed_str(),
                        ScalarValue::Utf8(self.cur_file.clone()),
                    ),
                    (
                        String::from("line").into_boxed_str(),
                        ScalarValue::Int64(line as i64),
                    ),
                ]);
                let c = self.intern_const(obj);
                self.emit(Instr::new(Op::PushConst, c));
            }
            ExprKind::Var(name) => {
                self.emit(Instr::new(Op::Pop, 0));
                self.emit_load_var(name, expr.offset)?;
            }
            ExprKind::Array(inner) => {
                let Some(inner_expr) = inner else {
                    self.emit(Instr::new(Op::CheckPath, 0));
                    self.emit(Instr::new(Op::Pop, 0));
                    let c = self.intern_const(ScalarValue::List(Vec::new()));
                    self.emit(Instr::new(Op::PushConst, c));
                    return Ok(());
                };
                self.emit(Instr::with_flags(Op::PathBegin, 1, 0, 0));
                let acc = self.cur_scope_mut().alloc_acc();
                let empty = self.intern_const(ScalarValue::List(Vec::new()));
                self.emit(Instr::new(Op::PushConst, empty));
                self.emit(Instr::with_reg(Op::AccInit, acc, 0));
                let comma_pc = self.emit(Instr::new(Op::Comma, 0));
                self.compile_expr(inner_expr, false)?;
                self.emit(Instr::with_reg(Op::ArrayPush, acc, 0));
                let done_pc = self.code.len();
                self.patch_imm(comma_pc, done_pc);
                self.emit(Instr::new(Op::Pop, 0));
                self.emit(Instr::with_reg(Op::AccLoad, acc, 0));
                self.emit(Instr::with_flags(Op::PathBegin, 2, 0, 0));
                self.emit(Instr::new(Op::CheckPath, 0));
            }
            ExprKind::Object(entries) => {
                if entries.is_empty() {
                    self.emit(Instr::new(Op::CheckPath, 0));
                    self.emit(Instr::new(Op::Pop, 0));
                    self.emit(Instr::new(Op::ObjInit, 0));
                    return Ok(());
                }
                self.emit(Instr::with_flags(Op::PathBegin, 1, 0, 0));
                // Stack: [input] -> [input, {}]
                self.emit(Instr::new(Op::ObjInit, 0));
                for ent in entries {
                    // Key -> [input, obj, k]
                    match (&ent.key, &ent.value) {
                        (ObjKey::Ident(s), _) => {
                            let c = self.intern_const(ScalarValue::Utf8(s.clone()));
                            self.emit(Instr::new(Op::PushConst, c));
                        }
                        (ObjKey::Loc, _) => {
                            let c = self.intern_const(ScalarValue::Utf8(String::from("__loc__")));
                            self.emit(Instr::new(Op::PushConst, c));
                        }
                        (ObjKey::Var(v), None) => {
                            let k = v.rsplit("::").next().unwrap_or(v);
                            let c = self.intern_const(ScalarValue::Utf8(String::from(k)));
                            self.emit(Instr::new(Op::PushConst, c));
                        }
                        (ObjKey::Var(v), Some(_)) => {
                            // `{$y: 4}` uses the runtime value of `$y` as the key!
                            self.emit_load_var(v, expr.offset)?;
                        }
                        (ObjKey::Expr(ke), _) => {
                            self.emit(Instr::with_reg(Op::Pick, 1, 0));
                            self.compile_expr(ke, false)?;
                        }
                    }
                    // Value -> [input, obj, k, v]
                    match (&ent.key, &ent.value) {
                        (_, Some(ve)) => {
                            self.emit(Instr::with_reg(Op::Pick, 2, 0));
                            self.compile_expr(ve, false)?;
                        }
                        (ObjKey::Ident(s), None) => {
                            self.emit(Instr::with_reg(Op::Pick, 2, 0));
                            let kc = self.intern_const(ScalarValue::Utf8(s.clone()));
                            self.emit(Instr::new(Op::PushConst, kc));
                            self.emit(Instr::new(Op::Index, 0));
                        }
                        (ObjKey::Loc, None) => {
                            let (line, _) = line_col_of(&self.cur_src, expr.offset);
                            let obj = ScalarValue::Struct(vec![
                                (
                                    String::from("file").into_boxed_str(),
                                    ScalarValue::Utf8(self.cur_file.clone()),
                                ),
                                (
                                    String::from("line").into_boxed_str(),
                                    ScalarValue::Int64(line as i64),
                                ),
                            ]);
                            let c = self.intern_const(obj);
                            self.emit(Instr::new(Op::PushConst, c));
                        }
                        (ObjKey::Var(v), None) => {
                            self.emit_load_var(v, expr.offset)?;
                        }
                        (ObjKey::Expr(_), None) => {
                            // Shorthand `{"k"}` or `{"\(e)"}` indexes input by evaluated key!
                            self.emit(Instr::with_reg(Op::Pick, 2, 0));
                            self.emit(Instr::with_reg(Op::Pick, 1, 0));
                            self.emit(Instr::new(Op::Index, 0));
                        }
                    }
                    self.emit(Instr::new(Op::ObjInsert, 0));
                }
                self.emit(Instr::new(Op::Swap, 0));
                self.emit(Instr::new(Op::Pop, 0));
                self.emit(Instr::with_flags(Op::PathBegin, 2, 0, 0));
                self.emit(Instr::new(Op::CheckPath, 0));
            }
            ExprKind::Field { .. } => {
                // Flatten chained `.a.b.c...` iteratively so deep field chains use O(1) stack.
                let mut chain: Vec<(&str, bool)> = Vec::new();
                let mut cur = expr;
                while let ExprKind::Field { target, name, opt } = &cur.kind {
                    chain.push((name.as_str(), *opt));
                    cur = target.as_ref();
                }
                self.compile_expr(cur, false)?;
                for (name, opt) in chain.into_iter().rev() {
                    let c = self.intern_const(ScalarValue::Utf8(String::from(name)));
                    self.emit(Instr::new(Op::PushConst, c));
                    self.emit(Instr::with_flags(
                        Op::Index,
                        if opt { STEP_OPT } else { 0 },
                        0,
                        0,
                    ));
                }
            }
            ExprKind::Index { target, index, opt } => {
                // Save outer input `.` for evaluating `index`!
                // Wait: in jq `a[b]`, `b` is evaluated on the SAME input as `a`, NOT on the output of `a`!
                // e.g. `{"a":[10,20],"i":1} | .a[.i]` -> `.a` and `.i` BOTH see `{"a":[10,20],"i":1}`!
                let is_id = matches!(target.kind, ExprKind::Identity);
                if is_id {
                    self.emit(Instr::new(Op::Dup, 0));
                    self.emit(Instr::with_flags(Op::PathBegin, 1, 0, 0));
                    self.compile_expr(index, false)?;
                    self.emit(Instr::with_flags(Op::PathBegin, 2, 0, 0));
                    self.emit(Instr::with_flags(
                        Op::Index,
                        if *opt { STEP_OPT } else { 0 },
                        0,
                        0,
                    ));
                } else {
                    self.emit(Instr::new(Op::Dup, 0));
                    self.emit(Instr::with_flags(Op::PathBegin, 1, 0, 0));
                    self.compile_expr(index, false)?;
                    self.emit(Instr::with_flags(Op::PathBegin, 2, 0, 0));
                    self.emit(Instr::new(Op::Swap, 0));
                    self.compile_expr(target, false)?;
                    self.emit(Instr::new(Op::Swap, 0));
                    self.emit(Instr::with_flags(
                        Op::Index,
                        if *opt { STEP_OPT } else { 0 },
                        0,
                        0,
                    ));
                }
            }
            ExprKind::Slice {
                target,
                start,
                end,
                opt,
            } => {
                // jq evaluates slice bounds outside target: `start` outermost, then `end`, then `target`!
                // Wait: check `([1,2,3],[3,4,5])[(0,1):(2,3)]` -> start=0,end=2 (t=a,b), start=0,end=3 (t=a,b), start=1,end=2 (t=a,b), start=1,end=3 (t=a,b)!
                // And `error("t")[:error("b")]` -> `"b"` (bounds evaluated BEFORE target!).
                let in_slot = self.cur_scope_mut().alloc_local();
                let s_slot = self.cur_scope_mut().alloc_local();
                let e_slot = self.cur_scope_mut().alloc_local();
                self.emit(Instr::with_reg(Op::StoreLocal, in_slot, 0));
                self.emit(Instr::with_flags(Op::PathBegin, 1, 0, 0));
                if let Some(s) = start {
                    self.emit(Instr::with_reg(Op::LoadLocal, in_slot, 0));
                    self.compile_expr(s, false)?;
                } else {
                    let c = self.intern_const(ScalarValue::Null);
                    self.emit(Instr::new(Op::PushConst, c));
                }
                self.emit(Instr::with_reg(Op::StoreLocal, s_slot, 0));
                if let Some(e) = end {
                    self.emit(Instr::with_reg(Op::LoadLocal, in_slot, 0));
                    self.compile_expr(e, false)?;
                } else {
                    let c = self.intern_const(ScalarValue::Null);
                    self.emit(Instr::new(Op::PushConst, c));
                }
                self.emit(Instr::with_reg(Op::StoreLocal, e_slot, 0));
                self.emit(Instr::with_flags(Op::PathBegin, 2, 0, 0));
                self.emit(Instr::with_reg(Op::LoadLocal, in_slot, 0));
                self.compile_expr(target, false)?;
                self.emit(Instr::with_reg(Op::LoadLocal, s_slot, 0));
                self.emit(Instr::with_reg(Op::LoadLocal, e_slot, 0));
                self.emit(Instr::with_flags(
                    Op::Slice,
                    if *opt { STEP_OPT } else { 0 },
                    0,
                    0,
                ));
            }
            ExprKind::Iter { target, opt } => {
                self.compile_expr(target, false)?;
                self.emit(Instr::with_flags(
                    Op::JqIter,
                    if *opt { STEP_OPT } else { 0 },
                    0,
                    0,
                ));
            }
            ExprKind::Fact {
                target,
                name,
                is_attr,
                opt,
            } => {
                let mut flags = if *opt { STEP_OPT } else { 0 };
                if *is_attr {
                    flags |= FACT_ATTR;
                }
                match name {
                    FactKey::Static(s) => {
                        self.compile_expr(target, false)?;
                        let k = self.intern_key(s);
                        self.emit(Instr::with_flags(Op::FactStep, flags, 0, k));
                    }
                    FactKey::Dynamic(ke) => {
                        self.emit(Instr::new(Op::Dup, 0));
                        self.compile_expr(ke, false)?;
                        self.emit(Instr::new(Op::Swap, 0));
                        self.compile_expr(target, false)?;
                        self.emit(Instr::new(Op::Swap, 0));
                        self.emit(Instr::with_flags(Op::FactStep, flags, 0, u32::MAX));
                    }
                }
            }
            ExprKind::Optional(inner) => {
                let try_pc = self.emit(Instr::with_flags(Op::TryBegin, STEP_OPT, 0, 0));
                self.compile_expr(inner, false)?;
                self.emit(Instr::new(Op::TryEnd, 0));
                let end_jump = self.emit(Instr::new(Op::Jump, 0));
                let handler_pc = self.code.len();
                self.patch_imm(try_pc, handler_pc);
                self.emit(Instr::new(Op::Pop, 0));
                self.emit(Instr::new(Op::Empty, 0));
                let end_pc = self.code.len();
                self.patch_imm(end_jump, end_pc);
            }
            ExprKind::Pipe(_, _) => {
                let mut stages = Vec::new();
                let mut cur = expr;
                while let ExprKind::Pipe(a, b) = &cur.kind {
                    stages.push(a.as_ref());
                    cur = b.as_ref();
                }
                stages.push(cur);
                let last = stages.len() - 1;
                for (i, st) in stages.into_iter().enumerate() {
                    self.compile_expr(st, tail && i == last)?;
                }
            }
            ExprKind::Comma(_, _) => {
                let mut items = Vec::new();
                let mut cur = expr;
                while let ExprKind::Comma(a, b) = &cur.kind {
                    items.push(b.as_ref());
                    cur = a.as_ref();
                }
                items.push(cur);
                items.reverse();
                let mut end_jumps = Vec::with_capacity(items.len().saturating_sub(1));
                let last = items.len() - 1;
                for (i, it) in items.into_iter().enumerate() {
                    if i < last {
                        let comma_pc = self.emit(Instr::new(Op::Comma, 0));
                        self.compile_expr(it, false)?;
                        end_jumps.push(self.emit(Instr::new(Op::Jump, 0)));
                        let next_pc = self.code.len();
                        self.patch_imm(comma_pc, next_pc);
                    } else {
                        self.compile_expr(it, tail)?;
                    }
                }
                let end_pc = self.code.len();
                for j in end_jumps {
                    self.patch_imm(j, end_pc);
                }
            }
            ExprKind::Alt(a, b) => {
                let acc = self.cur_scope_mut().alloc_acc();
                let f_const = self.intern_const(ScalarValue::Bool(false));
                let t_const = self.intern_const(ScalarValue::Bool(true));
                self.emit(Instr::new(Op::PushConst, f_const));
                self.emit(Instr::with_reg(Op::AccInit, acc, 0));
                let comma_pc = self.emit(Instr::new(Op::Comma, 0));
                self.compile_expr(a, false)?;
                self.emit(Instr::new(Op::Dup, 0));
                let falsy_j = self.emit(Instr::new(Op::JumpIfFalse, 0));
                self.emit(Instr::new(Op::PushConst, t_const));
                self.emit(Instr::with_reg(Op::AccStep, acc, 0));
                let end_j1 = self.emit(Instr::new(Op::Jump, 0));
                let falsy_pc = self.code.len();
                self.patch_imm(falsy_j, falsy_pc);
                self.emit(Instr::new(Op::Pop, 0));
                self.emit(Instr::new(Op::Empty, 0));
                let alt_pc = self.code.len();
                self.patch_imm(comma_pc, alt_pc);
                self.emit(Instr::with_reg(Op::AccLoad, acc, 0));
                let skip_b = self.emit(Instr::new(Op::JumpIfTrue, 0));
                self.compile_expr(b, tail)?;
                let end_j2 = self.emit(Instr::new(Op::Jump, 0));
                let skip_pc = self.code.len();
                self.patch_imm(skip_b, skip_pc);
                self.emit(Instr::new(Op::Pop, 0));
                self.emit(Instr::new(Op::Empty, 0));
                let end_pc = self.code.len();
                self.patch_imm(end_j1, end_pc);
                self.patch_imm(end_j2, end_pc);
            }
            ExprKind::And(a, b) => self.compile_short_circuit(a, b, true)?,
            ExprKind::Or(a, b) => self.compile_short_circuit(a, b, false)?,
            ExprKind::Binary { op, lhs, rhs } => {
                self.emit(Instr::new(Op::CheckPath, 0));
                // Evaluate RHS outer, LHS inner (matches jq 1.8.2 generator order).
                self.emit(Instr::new(Op::Dup, 0));
                self.compile_expr(rhs, false)?;
                self.emit(Instr::new(Op::Swap, 0));
                self.compile_expr(lhs, false)?;
                self.emit(Instr::new(Op::Swap, 0));
                self.emit(Instr::with_flags(Op::BinOp, *op as u8, 0, 0));
            }
            ExprKind::Neg(inner) => {
                self.emit(Instr::new(Op::CheckPath, 0));
                self.compile_expr(inner, false)?;
                self.emit(Instr::new(Op::Neg, 0));
            }
            ExprKind::Update { op, lhs, rhs } => {
                self.compile_update(*op, lhs, rhs, expr.offset)?;
            }
            ExprKind::If { branches, else_br } => {
                let mut end_jumps = Vec::with_capacity(branches.len());
                for (cond, then_br) in branches {
                    self.emit(Instr::new(Op::Dup, 0));
                    self.emit(Instr::with_flags(Op::PathBegin, 1, 0, 0));
                    self.compile_expr(cond, false)?;
                    self.emit(Instr::with_flags(Op::PathBegin, 2, 0, 0));
                    let j_next = self.emit(Instr::new(Op::JumpIfFalse, 0));
                    self.compile_expr(then_br, tail)?;
                    end_jumps.push(self.emit(Instr::new(Op::Jump, 0)));
                    let next_pc = self.code.len();
                    self.patch_imm(j_next, next_pc);
                }
                if let Some(eb) = else_br {
                    self.compile_expr(eb, tail)?;
                }
                let end_pc = self.code.len();
                for j in end_jumps {
                    self.patch_imm(j, end_pc);
                }
            }
            ExprKind::Try { body, catch } => {
                let flags = if catch.is_none() { STEP_OPT } else { 0 };
                let try_pc = self.emit(Instr::with_flags(Op::TryBegin, flags, 0, 0));
                self.compile_expr(body, false)?;
                self.emit(Instr::new(Op::TryEnd, 0));
                let end_jump = self.emit(Instr::new(Op::Jump, 0));
                let handler_pc = self.code.len();
                self.patch_imm(try_pc, handler_pc);
                if let Some(h) = catch {
                    self.compile_expr(h, tail)?;
                } else {
                    self.emit(Instr::new(Op::Pop, 0));
                    self.emit(Instr::new(Op::Empty, 0));
                }
                let end_pc = self.code.len();
                self.patch_imm(end_jump, end_pc);
            }
            ExprKind::Bind(b) => {
                let (source, patterns, body) = b.as_ref();
                let in_slot = self.cur_scope_mut().alloc_local();
                self.emit(Instr::new(Op::Dup, 0));
                self.emit(Instr::with_reg(Op::StoreLocal, in_slot, 0));
                self.emit(Instr::with_flags(Op::PathBegin, 1, 0, 0));
                self.compile_expr(source, false)?;
                self.emit(Instr::with_flags(Op::PathBegin, 2, 0, 0));
                let saved_locals = self.cur_scope_mut().locals.clone();
                self.compile_patterns_bind(patterns, in_slot)?;
                self.emit(Instr::with_reg(Op::LoadLocal, in_slot, 0));
                self.compile_expr(body, tail)?;
                self.cur_scope_mut().locals = saved_locals;
            }
            ExprKind::Reduce(b) => {
                let (source, patterns, init, update) = b.as_ref();
                let acc = self.cur_scope_mut().alloc_acc();
                let in_slot = self.cur_scope_mut().alloc_local();
                self.emit(Instr::new(Op::Dup, 0));
                self.emit(Instr::with_reg(Op::StoreLocal, in_slot, 0));
                self.emit(Instr::new(Op::Dup, 0));
                self.compile_expr(init, false)?;
                self.emit(Instr::with_reg(Op::AccInit, acc, 0));
                let comma_pc = self.emit(Instr::new(Op::Comma, 0));
                self.emit(Instr::with_flags(Op::PathBegin, 1, 0, 0));
                self.compile_expr(source, false)?;
                self.emit(Instr::with_flags(Op::PathBegin, 2, 0, 0));
                let saved_locals = self.cur_scope_mut().locals.clone();
                self.compile_patterns_bind(patterns, in_slot)?;
                self.emit(Instr::with_flags(Op::AccLoad, 1, acc, 0));
                self.compile_expr(update, false)?;
                self.emit(Instr::with_flags(Op::AccStep, ACC_STEP_BACKTRACK, acc, 0));
                self.cur_scope_mut().locals = saved_locals;
                let done_pc = self.code.len();
                self.patch_imm(comma_pc, done_pc);
                self.emit(Instr::new(Op::Pop, 0));
                self.emit(Instr::with_flags(Op::AccLoad, 1, acc, 0));
            }
            ExprKind::Foreach(b) => {
                let ForeachExpr {
                    source,
                    patterns,
                    init,
                    update,
                    extract,
                } = b.as_ref();
                let acc = self.cur_scope_mut().alloc_acc();
                let in_slot = self.cur_scope_mut().alloc_local();
                self.emit(Instr::new(Op::Dup, 0));
                self.emit(Instr::with_reg(Op::StoreLocal, in_slot, 0));
                self.emit(Instr::new(Op::Dup, 0));
                self.compile_expr(init, false)?;
                self.emit(Instr::with_reg(Op::AccInit, acc, 0));
                self.emit(Instr::with_flags(Op::PathBegin, 1, 0, 0));
                self.compile_expr(source, false)?;
                self.emit(Instr::with_flags(Op::PathBegin, 2, 0, 0));
                let saved_locals = self.cur_scope_mut().locals.clone();
                self.compile_patterns_bind(patterns, in_slot)?;
                self.emit(Instr::with_flags(Op::AccLoad, 1, acc, 0));
                self.compile_expr(update, false)?;
                self.emit(Instr::new(Op::Dup, 0));
                self.emit(Instr::with_reg(Op::AccStep, acc, 0));
                if let Some(ex) = extract {
                    self.compile_expr(ex, tail)?;
                }
                self.cur_scope_mut().locals = saved_locals;
            }
            ExprKind::Label { name, body } => {
                let slot = self.cur_scope_mut().alloc_local();
                let saved_labels = self.cur_scope_mut().labels.clone();
                self.cur_scope_mut().labels.insert(name.clone(), slot);
                let label_pc = self.emit(Instr::with_reg(Op::Label, slot, 0));
                self.compile_expr(body, false)?;
                let end_jump = self.emit(Instr::new(Op::Jump, 0));
                let break_pc = self.code.len();
                self.patch_imm(label_pc, break_pc);
                self.emit(Instr::new(Op::Empty, 0));
                let end_pc = self.code.len();
                self.patch_imm(end_jump, end_pc);
                self.cur_scope_mut().labels = saved_labels;
            }
            ExprKind::Break(name) => {
                let mut found = None;
                for (hops, sc) in self.scopes.iter().rev().enumerate() {
                    if let Some(&slot) = sc.labels.get(name) {
                        found = Some((slot, hops as u32));
                        break;
                    }
                }
                let Some((slot, hops)) = found else {
                    return Err(self.err(
                        expr.offset,
                        JqErrorKind::Semantic,
                        alloc::format!("$*{name} is not defined (break label)"),
                    ));
                };
                self.emit(Instr::with_reg(Op::Break, slot, hops));
            }
            ExprKind::Def { .. } => {
                let saved_defs = self.cur_scope_mut().defs.clone();
                let mut cur = expr;
                while let ExprKind::Def { decl, rest } = &cur.kind {
                    let arity = decl.params.len() as u16;
                    let fid = self.reserve_func(&decl.name, arity);
                    let def_depth = self.scopes.len() - 1;
                    self.cur_scope_mut().defs.insert(
                        (decl.name.clone(), arity),
                        FuncEntry {
                            func_id: fid,
                            def_depth,
                        },
                    );
                    let snap = self.scopes.clone();
                    self.pending_funcs.push(PendingFunc {
                        func_id: fid,
                        decl: (**decl).clone(),
                        parent_scopes: snap,
                        file: self.cur_file.clone(),
                        src: self.cur_src.clone(),
                        own_ns: self.cur_own_ns.clone(),
                        visible_aliases: self.cur_aliases.clone(),
                    });
                    cur = rest.as_ref();
                }
                self.compile_expr(cur, tail)?;
                self.cur_scope_mut().defs = saved_defs;
            }
            ExprKind::Call { name, args } => {
                self.compile_call(name, args, expr.offset, tail)?;
            }
            ExprKind::Embed(eb) => {
                let embed_idx = self.embeds.len() as u32;
                self.embeds.push(JqEmbedSpec {
                    lang: eb.lang.clone(),
                    body: eb.body.clone(),
                    mode: eb.mode,
                    raw: eb.raw,
                });
                if let Some(a2) = &eb.arg2 {
                    self.emit(Instr::new(Op::Dup, 0));
                    self.compile_expr(a2, false)?;
                    self.emit(Instr::with_flags(Op::Embed, EMBED_HAS_ARG2, 0, embed_idx));
                } else {
                    self.emit(Instr::new(Op::Embed, embed_idx));
                }
            }
        }
        Ok(())
    }

    fn emit_load_var(&mut self, name: &str, off: usize) -> Result<(), JqError> {
        for (hops, sc) in self.scopes.iter().rev().enumerate() {
            if let Some(&slot) = sc.locals.get(name) {
                if hops == 0 {
                    // `flags = 1` distinguishes user variable loads from compiler temp slots.
                    self.emit(Instr::with_flags(Op::LoadLocal, 1, slot, 0));
                } else {
                    self.emit(Instr::with_flags(Op::LoadUpLocal, 1, slot, hops as u32));
                }
                return Ok(());
            }
        }
        // Check own-namespace module globals before unqualified top-level globals.
        if let Some(ref ns) = self.cur_own_ns {
            let qual = alloc::format!("{ns}::{name}");
            if let Some(&gid) = self.global_map.get(&qual) {
                self.emit(Instr::new(Op::LoadGlobal, gid));
                return Ok(());
            }
        }
        if let Some(&gid) = self.global_map.get(name) {
            self.emit(Instr::new(Op::LoadGlobal, gid));
            return Ok(());
        }
        Err(self.err(
            off,
            JqErrorKind::Semantic,
            alloc::format!("${name} is not defined"),
        ))
    }

    fn compile_short_circuit(&mut self, a: &Expr, b: &Expr, is_and: bool) -> Result<(), JqError> {
        let short_c = self.intern_const(ScalarValue::Bool(!is_and));
        let pass_c = self.intern_const(ScalarValue::Bool(is_and));
        let jmp_op = if is_and {
            Op::JumpIfFalse
        } else {
            Op::JumpIfTrue
        };
        self.emit(Instr::new(Op::Dup, 0));
        self.emit(Instr::with_flags(Op::PathBegin, 1, 0, 0));
        self.compile_expr(a, false)?;
        self.emit(Instr::with_flags(Op::PathBegin, 2, 0, 0));
        let j1 = self.emit(Instr::new(jmp_op, 0));
        self.emit(Instr::with_flags(Op::PathBegin, 1, 0, 0));
        self.compile_expr(b, false)?;
        self.emit(Instr::with_flags(Op::PathBegin, 2, 0, 0));
        let j2 = self.emit(Instr::new(jmp_op, 0));
        self.emit(Instr::new(Op::PushConst, pass_c));
        let j_end = self.emit(Instr::new(Op::Jump, 0));
        let p1 = self.code.len();
        self.patch_imm(j1, p1);
        self.emit(Instr::new(Op::Pop, 0));
        let p2 = self.code.len();
        self.patch_imm(j2, p2);
        self.emit(Instr::new(Op::PushConst, short_c));
        let end_pc = self.code.len();
        self.patch_imm(j_end, end_pc);
        Ok(())
    }

    fn compile_patterns_bind(&mut self, patterns: &[Pattern], in_slot: u16) -> Result<(), JqError> {
        let mut all_vars = Vec::new();
        for p in patterns {
            collect_pattern_vars(p, &mut all_vars);
        }
        let null_c = self.intern_const(ScalarValue::Null);
        for v in &all_vars {
            let s = self.cur_scope_mut().alloc_local();
            self.cur_scope_mut().locals.insert(v.clone(), s);
        }
        if patterns.len() == 1 {
            return self.compile_pattern_bind(&patterns[0], in_slot);
        }
        let val_slot = self.cur_scope_mut().alloc_local();
        self.emit(Instr::with_reg(Op::StoreLocal, val_slot, 0));
        let mut ok_jumps = Vec::new();
        for (idx, p) in patterns.iter().enumerate() {
            let is_last = idx + 1 == patterns.len();
            if !is_last {
                let try_pc = self.emit(Instr::with_flags(Op::TryBegin, 2, 0, 0));
                for v in &all_vars {
                    if let Some(&s) = self.cur_scope_mut().locals.get(v) {
                        self.emit(Instr::new(Op::PushConst, null_c));
                        self.emit(Instr::with_reg(Op::StoreLocal, s, 0));
                    }
                }
                self.emit(Instr::with_reg(Op::LoadLocal, val_slot, 0));
                self.compile_pattern_bind(p, in_slot)?;
                ok_jumps.push(self.emit(Instr::new(Op::Jump, 0)));
                let catch_pc = self.code.len();
                self.patch_imm(try_pc, catch_pc);
                self.emit(Instr::new(Op::Pop, 0));
            } else {
                for v in &all_vars {
                    if let Some(&s) = self.cur_scope_mut().locals.get(v) {
                        self.emit(Instr::new(Op::PushConst, null_c));
                        self.emit(Instr::with_reg(Op::StoreLocal, s, 0));
                    }
                }
                self.emit(Instr::with_reg(Op::LoadLocal, val_slot, 0));
                self.compile_pattern_bind(p, in_slot)?;
            }
        }
        let done_pc = self.code.len();
        for j in ok_jumps {
            self.patch_imm(j, done_pc);
        }
        Ok(())
    }

    fn compile_pattern_bind(&mut self, pat: &Pattern, in_slot: u16) -> Result<(), JqError> {
        // Expects matched value on top of stack; consumes it!
        match pat {
            Pattern::Var(v) => {
                let slot = *self
                    .cur_scope_mut()
                    .locals
                    .get(v)
                    .expect("pattern var pre-allocated");
                self.emit(Instr::with_reg(Op::StoreLocal, slot, 0));
            }
            Pattern::Array(pats) => {
                // jq evaluates array destructuring elements right-to-left (`ported.test:2791`).
                let tmp = self.cur_scope_mut().alloc_local();
                self.emit(Instr::with_reg(Op::StoreLocal, tmp, 0));
                for (i, sub) in pats.iter().enumerate().rev() {
                    self.emit(Instr::with_reg(Op::LoadLocal, tmp, 0));
                    let idx_c = self.intern_const(ScalarValue::Int64(i as i64));
                    self.emit(Instr::new(Op::PushConst, idx_c));
                    self.emit(Instr::new(Op::Index, 0));
                    self.compile_pattern_bind(sub, in_slot)?;
                }
            }
            Pattern::Object(entries) => {
                let tmp = self.cur_scope_mut().alloc_local();
                self.emit(Instr::with_reg(Op::StoreLocal, tmp, 0));
                for ent in entries {
                    self.emit(Instr::with_reg(Op::LoadLocal, tmp, 0));
                    match &ent.key {
                        ObjPatKey::Static(k) => {
                            let kc = self.intern_const(ScalarValue::Utf8(k.clone()));
                            self.emit(Instr::new(Op::PushConst, kc));
                        }
                        ObjPatKey::Dynamic(ke) => {
                            self.emit(Instr::with_reg(Op::LoadLocal, in_slot, 0));
                            self.compile_expr(ke, false)?;
                        }
                    }
                    self.emit(Instr::new(Op::Index, 0));
                    if let Some(vb) = &ent.var_binding {
                        let vs = *self
                            .cur_scope_mut()
                            .locals
                            .get(vb)
                            .expect("shorthand var pre-allocated");
                        self.emit(Instr::new(Op::Dup, 0));
                        self.emit(Instr::with_reg(Op::StoreLocal, vs, 0));
                    }
                    self.compile_pattern_bind(&ent.pat, in_slot)?;
                }
            }
        }
        Ok(())
    }

    fn compile_update(
        &mut self,
        op: UpdateOp,
        lhs: &Expr,
        rhs: &Expr,
        off: usize,
    ) -> Result<(), JqError> {
        match op {
            UpdateOp::Assign => {
                // `lhs = rhs`: evaluate `rhs` on outer input `.`; for each `$v`, set all paths of `lhs`!
                let v_slot = self.cur_scope_mut().alloc_local();
                let acc = self.cur_scope_mut().alloc_acc();
                // Stack: [input]
                self.emit(Instr::new(Op::Dup, 0));
                self.compile_expr(rhs, false)?;
                self.emit(Instr::with_reg(Op::StoreLocal, v_slot, 0));
                // Now [input]
                self.emit(Instr::new(Op::Dup, 0));
                self.emit(Instr::with_reg(Op::AccInit, acc, 0));
                let comma_pc = self.emit(Instr::new(Op::Comma, 0));
                self.emit(Instr::new(Op::PathBegin, 0));
                self.compile_expr(lhs, false)?;
                self.emit(Instr::new(Op::PathEnd, 0));
                // Stack: [path_arr]
                self.emit(Instr::with_reg(Op::AccLoad, acc, 0));
                self.emit(Instr::new(Op::Swap, 0));
                self.emit(Instr::with_reg(Op::LoadLocal, v_slot, 0));
                self.emit(Instr::new(Op::SetPath, 0));
                self.emit(Instr::with_flags(Op::AccStep, ACC_STEP_BACKTRACK, acc, 0));
                let done_pc = self.code.len();
                self.patch_imm(comma_pc, done_pc);
                self.emit(Instr::new(Op::Pop, 0));
                self.emit(Instr::with_reg(Op::AccLoad, acc, 0));
            }
            UpdateOp::Modify => {
                // `lhs |= rhs`:
                // Iterate all `path(lhs)`; for each path `$p`, evaluate `first(rhs)` on
                // `getpath($p)` wrapped in a hidden `Op::Label`/`Op::Break` so extra outputs or
                // infinite generators in `rhs` terminate immediately after the first output.
                // If `rhs` produces `empty`, record `$p` in `del_acc`; apply `delpaths` at end.
                let val_acc = self.cur_scope_mut().alloc_acc();
                let del_acc = self.cur_scope_mut().alloc_acc();
                let path_slot = self.cur_scope_mut().alloc_local();
                let lbl_slot = self.cur_scope_mut().alloc_local();
                let nv_slot = self.cur_scope_mut().alloc_local();
                let empty_list = self.intern_const(ScalarValue::List(Vec::new()));

                self.emit(Instr::new(Op::Dup, 0));
                self.emit(Instr::with_reg(Op::AccInit, val_acc, 0));
                self.emit(Instr::new(Op::PushConst, empty_list));
                self.emit(Instr::with_reg(Op::AccInit, del_acc, 0));

                let done_comma = self.emit(Instr::new(Op::Comma, 0));
                self.emit(Instr::new(Op::PathBegin, 0));
                self.compile_expr(lhs, false)?;
                self.emit(Instr::new(Op::PathEnd, 0));
                self.emit(Instr::with_reg(Op::StoreLocal, path_slot, 0));

                let label_pc = self.emit(Instr::with_reg(Op::Label, lbl_slot, 0));
                let after_rhs = self.emit(Instr::new(Op::Comma, 0));
                self.emit(Instr::with_flags(Op::AccLoad, 2, val_acc, 0));
                self.emit(Instr::with_reg(Op::LoadLocal, path_slot, 0));
                self.emit(Instr::new(Op::GetPath, 0));
                self.compile_expr(rhs, false)?;
                self.emit(Instr::with_reg(Op::StoreLocal, nv_slot, 0));
                self.emit(Instr::with_flags(Op::AccLoad, 1, val_acc, 0));
                self.emit(Instr::with_reg(Op::LoadLocal, path_slot, 0));
                self.emit(Instr::with_reg(Op::LoadLocal, nv_slot, 0));
                self.emit(Instr::new(Op::SetPath, 0));
                self.emit(Instr::with_reg(Op::AccStep, val_acc, 0));
                self.emit(Instr::with_reg(Op::Break, lbl_slot, 0));

                let after_rhs_pc = self.code.len();
                self.patch_imm(after_rhs, after_rhs_pc);
                self.emit(Instr::new(Op::Pop, 0));
                self.emit(Instr::with_reg(Op::LoadLocal, path_slot, 0));
                self.emit(Instr::with_reg(Op::ArrayPush, del_acc, 0));

                let break_pc = self.code.len();
                self.patch_imm(label_pc, break_pc);
                self.emit(Instr::new(Op::Empty, 0));

                let done_pc = self.code.len();
                self.patch_imm(done_comma, done_pc);
                self.emit(Instr::new(Op::Pop, 0));
                self.emit(Instr::with_reg(Op::AccLoad, val_acc, 0));
                self.emit(Instr::with_reg(Op::AccLoad, del_acc, 0));
                self.emit(Instr::new(Op::DelPaths, 0));
            }
            UpdateOp::Add
            | UpdateOp::Sub
            | UpdateOp::Mul
            | UpdateOp::Div
            | UpdateOp::Mod
            | UpdateOp::Alt => {
                // `lhs <op>= rhs` -> `rhs as $__u | lhs |= (. <op> $__u)`
                let tmp_name = alloc::format!("__upd_{}", self.cur_scope_mut().next_local);
                let var_expr = Expr::new(off, ExprKind::Var(tmp_name.clone()));
                let id_expr = Expr::new(off, ExprKind::Identity);
                let combined = match op {
                    UpdateOp::Alt => {
                        Expr::new(off, ExprKind::Alt(Box::new(id_expr), Box::new(var_expr)))
                    }
                    _ => {
                        let bop = match op {
                            UpdateOp::Add => JqBinOp::Add,
                            UpdateOp::Sub => JqBinOp::Sub,
                            UpdateOp::Mul => JqBinOp::Mul,
                            UpdateOp::Div => JqBinOp::Div,
                            UpdateOp::Mod => JqBinOp::Mod,
                            _ => unreachable!(),
                        };
                        Expr::new(
                            off,
                            ExprKind::Binary {
                                op: bop,
                                lhs: Box::new(id_expr),
                                rhs: Box::new(var_expr),
                            },
                        )
                    }
                };
                let desugared = Expr::new(
                    off,
                    ExprKind::Bind(Box::new((
                        rhs.clone(),
                        vec![Pattern::Var(tmp_name)],
                        Expr::new(
                            off,
                            ExprKind::Update {
                                op: UpdateOp::Modify,
                                lhs: Box::new(lhs.clone()),
                                rhs: Box::new(combined),
                            },
                        ),
                    ))),
                );
                self.compile_expr(&desugared, false)?;
            }
        }
        Ok(())
    }

    fn compile_call(
        &mut self,
        name: &str,
        args: &[Expr],
        off: usize,
        tail: bool,
    ) -> Result<(), JqError> {
        let arity = args.len();
        let arity_u16 = arity as u16;
        let cur_depth = self.scopes.len() - 1;

        // 1. Module-internal aliased call (`local_alias::fn` -> `resolved_ns::fn`, last import wins).
        if let Some((alias, rest)) = name.split_once("::") {
            for (local, resolved) in self.cur_aliases.iter().rev() {
                if local == alias {
                    let qual = alloc::format!("{resolved}::{rest}");
                    if let Some(e) = self.scopes[0].defs.get(&(qual, arity_u16)) {
                        return self.emit_call_def(e.func_id, cur_depth, args, tail);
                    }
                }
            }
        }

        // 2. Lexical walk innermost-to-outermost, checking `defs` before `params` in each frame so
        // an inner `def x: ...` properly shadows an enclosing filter parameter `x`.
        let name_key = (String::from(name), arity_u16);
        for (hops, sc) in self.scopes.iter().rev().enumerate() {
            if let Some(e) = sc.defs.get(&name_key) {
                return self.emit_call_def(
                    e.func_id,
                    cur_depth.saturating_sub(e.def_depth),
                    args,
                    tail,
                );
            }
            if arity == 0
                && let Some(&param_idx) = sc.params.get(name)
            {
                self.emit(Instr::with_reg(Op::CallClosure, param_idx, hops as u32));
                return Ok(());
            }
        }

        // 3. Module-internal unqualified call (`own_ns::name`).
        if !name.contains("::")
            && let Some(ref ns) = self.cur_own_ns
        {
            let qual = alloc::format!("{ns}::{name}");
            if let Some(e) = self.scopes[0].defs.get(&(qual, arity_u16)) {
                return self.emit_call_def(e.func_id, cur_depth, args, tail);
            }
        }

        // 3. Special compiler-handled builtins (filter-taking or control-flow).
        match (name, arity) {
            ("empty", 0) => {
                self.emit(Instr::new(Op::Pop, 0));
                self.emit(Instr::new(Op::Empty, 0));
                return Ok(());
            }
            ("not", 0) => {
                self.emit(Instr::new(Op::CheckPath, 0));
                self.emit(Instr::new(Op::Not, 0));
                return Ok(());
            }
            ("select", 1) => {
                self.emit(Instr::new(Op::Dup, 0));
                self.emit(Instr::with_flags(Op::PathBegin, 1, 0, 0));
                self.compile_expr(&args[0], false)?;
                self.emit(Instr::with_flags(Op::PathBegin, 2, 0, 0));
                self.emit(Instr::new(Op::Select, 0));
                return Ok(());
            }
            ("error", 0) => {
                self.emit(Instr::new(Op::Throw, 0));
                return Ok(());
            }
            ("error", 1) => {
                self.compile_expr(&args[0], false)?;
                self.emit(Instr::new(Op::Throw, 0));
                return Ok(());
            }
            ("halt", 0) => {
                self.emit(Instr::new(Op::Halt, 0));
                return Ok(());
            }
            ("halt_error", 1) => {
                self.emit(Instr::new(Op::Dup, 0));
                self.compile_expr(&args[0], false)?;
                self.emit(Instr::with_flags(Op::Halt, HALT_WITH_VALUE, 0, 0));
                return Ok(());
            }
            ("path", 1) => {
                self.emit(Instr::new(Op::PathBegin, 0));
                self.compile_expr(&args[0], false)?;
                self.emit(Instr::new(Op::PathEnd, 0));
                return Ok(());
            }
            ("getpath", 1) => {
                self.emit(Instr::new(Op::Dup, 0));
                self.emit(Instr::with_flags(Op::PathBegin, 1, 0, 0));
                self.compile_expr(&args[0], false)?;
                self.emit(Instr::with_flags(Op::PathBegin, 2, 0, 0));
                self.emit(Instr::new(Op::GetPath, 0));
                return Ok(());
            }
            ("setpath", 2) => {
                self.emit(Instr::new(Op::CheckPath, 0));
                // jq evaluates `setpath(path; val)` right-to-left: `val` outer, `path` inner!
                let in_slot = self.cur_scope_mut().alloc_local();
                self.emit(Instr::new(Op::Dup, 0));
                self.emit(Instr::with_reg(Op::StoreLocal, in_slot, 0));
                self.emit(Instr::with_reg(Op::LoadLocal, in_slot, 0));
                self.compile_expr(&args[1], false)?;
                self.emit(Instr::with_reg(Op::LoadLocal, in_slot, 0));
                self.compile_expr(&args[0], false)?;
                self.emit(Instr::new(Op::Swap, 0));
                self.emit(Instr::new(Op::SetPath, 0));
                return Ok(());
            }
            ("delpaths", 1) => {
                self.emit(Instr::new(Op::CheckPath, 0));
                self.emit(Instr::new(Op::Dup, 0));
                self.compile_expr(&args[0], false)?;
                self.emit(Instr::new(Op::DelPaths, 0));
                return Ok(());
            }
            _ => {}
        }

        // 4. Native value builtins (evaluate each arg on outer input `.`, then `Op::CallBuiltin`).
        if is_known_builtin(name, arity) {
            if !matches!(
                name,
                "arrays"
                    | "booleans"
                    | "iterables"
                    | "nulls"
                    | "numbers"
                    | "objects"
                    | "scalars"
                    | "strings"
                    | "values"
                    | "debug"
                    | "stderr"
                    | "input"
                    | "inputs"
            ) {
                self.emit(Instr::new(Op::CheckPath, 0));
            }
            if arity > 0 {
                let in_slot = self.cur_scope_mut().alloc_local();
                self.emit(Instr::new(Op::Dup, 0));
                self.emit(Instr::with_reg(Op::StoreLocal, in_slot, 0));
                if name == "range" {
                    // `range($from; $to; $by)` is a jq value-param `def` evaluated left-to-right!
                    for a in args {
                        self.emit(Instr::with_reg(Op::LoadLocal, in_slot, 0));
                        self.compile_expr(a, false)?;
                    }
                } else {
                    // Native C builtins (`pow`, `atan2`, `fma`, etc.) evaluate right-to-left.
                    for a in args.iter().rev() {
                        self.emit(Instr::with_reg(Op::LoadLocal, in_slot, 0));
                        self.compile_expr(a, false)?;
                    }
                }
            }
            let kid = self.intern_key(name);
            self.emit(Instr::with_reg(Op::CallBuiltin, arity as u16, kid));
            return Ok(());
        }

        // 5. Lazy prelude definition (parsed & compiled only on demand!).
        if let Some(fid) = self.ensure_prelude_func(name, arity_u16)? {
            let hops = self.scopes.len() - 1;
            return self.emit_call_def(fid, hops, args, tail);
        }

        Err(self.err(
            off,
            JqErrorKind::Semantic,
            alloc::format!("{name}/{arity} is not defined"),
        ))
    }

    fn emit_call_def(
        &mut self,
        func_id: u32,
        def_hops: usize,
        args: &[Expr],
        tail: bool,
    ) -> Result<(), JqError> {
        // Compile each filter argument as a closure thunk captured in the current lexical scope.
        for arg in args {
            let tid = self.reserve_func("<arg>", 0);
            self.pending_thunks.push(PendingThunk {
                func_id: tid,
                expr: arg.clone(),
                parent_scopes: self.scopes.clone(),
                file: self.cur_file.clone(),
                src: self.cur_src.clone(),
                own_ns: self.cur_own_ns.clone(),
                visible_aliases: self.cur_aliases.clone(),
            });
            self.emit(Instr::new(Op::MakeClosure, tid));
        }
        let op = if tail && def_hops <= u8::MAX as usize {
            Op::TailCallDef
        } else {
            Op::CallDef
        };
        let hops_u8 = u8::try_from(def_hops).unwrap_or(u8::MAX);
        self.emit(Instr::with_flags(op, hops_u8, args.len() as u16, func_id));
        Ok(())
    }
}

fn collect_pattern_vars(pat: &Pattern, out: &mut Vec<String>) {
    match pat {
        Pattern::Var(v) => {
            if !out.contains(v) {
                out.push(v.clone());
            }
        }
        Pattern::Array(ps) => {
            for p in ps {
                collect_pattern_vars(p, out);
            }
        }
        Pattern::Object(es) => {
            for e in es {
                if let Some(vb) = &e.var_binding
                    && !out.contains(vb)
                {
                    out.push(vb.clone());
                }
                collect_pattern_vars(&e.pat, out);
            }
        }
    }
}

fn const_eq(a: &ScalarValue, b: &ScalarValue) -> bool {
    match (a, b) {
        (ScalarValue::Float64(x), ScalarValue::Float64(y)) => x.to_bits() == y.to_bits(),
        _ => a == b,
    }
}
