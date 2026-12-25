//! Static analysis (nullable/`FIRST` sets, Ford left-recursion check, nullable-loop check,
//! selective memoization, auto-LL(1) cuts) and LPEG bytecode emission for `~peg` grammars.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::ir::auto::{
    CapField, CharClass, CoerceKind, ConstVal, FirstSet, MAX_MEMO_SLOTS, PegInstr, PegProgram,
    PegRuleInfo, RegexSpec, UNNAMED_FIELD,
};
use crate::lang::{CompileError, CompileErrorKind};

use super::PegCompileOptions;
use super::parser::{AstGrammar, AstKind, AstNode, MAX_NESTING};

const MAX_INSTS: usize = 32_768;

const fn sem(o: usize, m: &'static str) -> CompileError {
    CompileError::new(o, CompileErrorKind::Semantic, m)
}

fn for_each_child(n: &AstNode, f: &mut impl FnMut(&AstNode)) {
    match &n.kind {
        AstKind::Seq(v) | AstKind::Choice(v) => v.iter().for_each(f),
        AstKind::Repeat(c, _, _)
        | AstKind::And(c)
        | AstKind::Not(c)
        | AstKind::Obj(c)
        | AstKind::Arr(c)
        | AstKind::Capture(c)
        | AstKind::Field(_, c, _)
        | AstKind::Coerce(c, _) => f(c),
        _ => {}
    }
}

pub(super) fn compile_ast(
    mut g: AstGrammar,
    opts: &PegCompileOptions,
) -> Result<PegProgram, CompileError> {
    let n = g.rules.len();
    let names: Vec<String> = g.rules.iter().map(|r| r.name.clone()).collect();
    g.rules
        .iter_mut()
        .try_for_each(|r| resolve_calls(&mut r.body, &names))?;

    let mut rf = vec![FirstSet::EMPTY; n];
    for _ in 0..(n * 2 + 2) {
        let (mut chg, sfs) = (false, g.skip_rule.map(|s| rf[s as usize]));
        for i in 0..n {
            let r = &mut g.rules[i];
            let fs = FirstCtx {
                rf: &rf,
                cls: &g.classes,
                sfs,
            }
            .of(&mut r.body, r.is_lexical);
            if fs != rf[i] {
                (rf[i], chg) = (fs, true);
            }
        }
        if !chg {
            break;
        }
    }

    let mut edges = vec![Vec::new(); n];
    g.rules.iter().enumerate().for_each(|(i, r)| {
        collect_leading(&r.body, r.is_lexical, g.skip_rule, &mut edges[i]);
    });
    let mut color = vec![0u8; n];
    for i in 0..n {
        if color[i] == 0 {
            dfs_left_rec(i, &edges, &mut color)?;
        }
    }
    g.rules
        .iter()
        .try_for_each(|r| check_empty_loops(&r.body))?;

    let mut emits = vec![false; n];
    for _ in 0..=n {
        let mut chg = false;
        for (i, r) in g.rules.iter().enumerate() {
            if !emits[i] && node_emits_caps(&r.body, &emits) {
                (emits[i], chg) = (true, true);
            }
        }
        if !chg {
            break;
        }
    }
    let rule_coerce = g
        .rules
        .iter()
        .map(|r| match r.body.kind {
            AstKind::Coerce(_, k) => k,
            _ => CoerceKind::None,
        })
        .collect();
    let (memo_slots, memo_count) = assign_selective_memo(&g);
    let mut c = Emitter {
        classes: g.classes,
        skip_rule: g.skip_rule,
        rule_emits_caps: emits.clone(),
        rule_coerce,
        auto_ll1_cuts: opts.auto_ll1_cuts,
        ..Default::default()
    };
    let mut rules = Vec::with_capacity(n);
    for (i, r) in g.rules.iter().enumerate() {
        let entry_pc = c.insts.len() as u32;
        c.in_lexical = r.is_lexical;
        c.emit_node(&r.body)?;
        c.push(PegInstr::Return, r.offset)?;
        rules.push(PegRuleInfo {
            name: r.name.clone(),
            entry_pc,
            is_lexical: r.is_lexical,
            is_silent: r.is_silent,
            memo_slot: memo_slots[i],
            emits_captures: emits[i],
            first: rf[i],
        });
    }
    let skip_pc = g
        .skip_rule
        .is_some()
        .then(|| -> Result<u32, CompileError> {
            let pc = c.insts.len() as u32;
            c.emit_skip_call(0)?;
            c.push(PegInstr::End, 0)?;
            Ok(pc)
        })
        .transpose()?;
    Ok(PegProgram {
        insts: c.insts,
        bytes: c.bytes,
        classes: c.classes,
        regexes: c.regexes,
        fields: c.fields,
        consts: c.consts,
        rules,
        entry_rule: g.entry_rule,
        skip_rule: g.skip_rule,
        skip_pc,
        memo_count,
        auto_cuts: c.auto_cuts,
    })
}

fn resolve_calls(n: &mut AstNode, names: &[String]) -> Result<(), CompileError> {
    match &mut n.kind {
        AstKind::Call(name, id) => {
            *id = names
                .iter()
                .position(|r| r == name)
                .ok_or_else(|| sem(n.offset, "undefined PEG rule"))? as u16;
            Ok(())
        }
        AstKind::Seq(v) | AstKind::Choice(v) => {
            v.iter_mut().try_for_each(|c| resolve_calls(c, names))
        }
        AstKind::Repeat(c, _, _)
        | AstKind::And(c)
        | AstKind::Not(c)
        | AstKind::Obj(c)
        | AstKind::Arr(c)
        | AstKind::Capture(c)
        | AstKind::Field(_, c, _)
        | AstKind::Coerce(c, _) => resolve_calls(c, names),
        _ => Ok(()),
    }
}

struct FirstCtx<'a> {
    rf: &'a [FirstSet],
    cls: &'a [CharClass],
    sfs: Option<FirstSet>,
}

impl FirstCtx<'_> {
    fn of(&self, n: &mut AstNode, lex: bool) -> FirstSet {
        let fs = match &mut n.kind {
            AstKind::Lit(s) => s
                .as_bytes()
                .first()
                .copied()
                .map_or(FirstSet::NULLABLE, FirstSet::from_byte),
            AstKind::Class(id) => self.cls[*id as usize].first_set(),
            AstKind::Any => FirstSet::ANY_UTF8,
            AstKind::Regex(s) => FirstSet {
                bits: FirstSet::ANY_UTF8.bits,
                nullable: regex_may_be_empty(&s.pattern, 0),
            },
            AstKind::Call(_, id) => self.rf[*id as usize],
            AstKind::Cut | AstKind::ConstField(..) => FirstSet::NULLABLE,
            AstKind::And(c) | AstKind::Not(c) => {
                self.of(c, lex);
                FirstSet::NULLABLE
            }
            AstKind::Obj(c) | AstKind::Arr(c) | AstKind::Field(_, c, _) | AstKind::Coerce(c, _) => {
                self.of(c, lex)
            }
            AstKind::Capture(c) => self.of(c, true),
            AstKind::Repeat(c, min, _) => {
                let cf = self.of(c, lex);
                FirstSet {
                    bits: cf.bits,
                    nullable: *min == 0 || cf.nullable,
                }
            }
            AstKind::Choice(alts) => alts.iter_mut().fold(FirstSet::EMPTY, |mut acc, a| {
                let af = self.of(a, lex);
                acc.union_bits(af);
                acc.nullable |= af.nullable;
                acc
            }),
            AstKind::Seq(terms) => {
                let (mut acc, mut seen) = (FirstSet::NULLABLE, false);
                for t in terms {
                    let meta = matches!(t.kind, AstKind::ConstField(..) | AstKind::Cut);
                    let tf = self.of(t, lex);
                    if acc.nullable {
                        if seen
                            && !lex
                            && !meta
                            && let Some(s) = self.sfs
                        {
                            acc.union_bits(s);
                        }
                        acc.union_bits(tf);
                        acc.nullable = tf.nullable;
                    }
                    seen |= !meta;
                }
                acc
            }
        };
        n.first = fs;
        fs
    }
}

fn next_ch(s: &str, i: usize) -> usize {
    i + s[i..].chars().next().map_or(1, char::len_utf8)
}
fn skip_esc(s: &str, i: usize) -> usize {
    i + 1
        + s.get(i + 1..)
            .and_then(|x| x.chars().next())
            .map_or(0, char::len_utf8)
}

fn regex_may_be_empty(pat: &str, depth: usize) -> bool {
    if depth >= MAX_NESTING {
        return true;
    }
    let (b, mut i, mut empty) = (pat.as_bytes(), 0usize, true);
    while i < b.len() {
        if b[i] == b'|' {
            if empty {
                return true;
            }
            (empty, i) = (true, i + 1);
            continue;
        }
        let (ae, mut q) = match b[i] {
            b'\\' => match b.get(i + 1) {
                Some(b'b') if b.get(i + 2) == Some(&b'{') => {
                    (true, pat[i + 3..].find('}').map_or(b.len(), |r| i + 4 + r))
                }
                Some(b'b' | b'B' | b'A' | b'z' | b'Z') => (true, skip_esc(pat, i)),
                Some(b'p' | b'P' | b'x' | b'u' | b'U') if b.get(i + 2) == Some(&b'{') => {
                    (false, pat[i + 3..].find('}').map_or(b.len(), |r| i + 4 + r))
                }
                _ => (false, skip_esc(pat, i)),
            },
            b'^' | b'$' => (true, i + 1),
            b'[' => {
                let mut j = i + 1;
                if b.get(j) == Some(&b'^') {
                    j += 1;
                }
                if b.get(j) == Some(&b']') {
                    j += 1;
                }
                while j < b.len() && b[j] != b']' {
                    j = if b[j] == b'\\' {
                        skip_esc(pat, j)
                    } else {
                        next_ch(pat, j)
                    };
                }
                (false, (j + 1).min(b.len()))
            }
            b'(' => {
                let (mut d, mut j, mut cls) = (1usize, i + 1, false);
                while j < b.len() && d > 0 {
                    if b[j] == b'\\' {
                        j = skip_esc(pat, j);
                        continue;
                    }
                    match b[j] {
                        b']' if cls => cls = false,
                        b'[' if !cls => {
                            cls = true;
                            j += 1;
                            if b.get(j) == Some(&b'^') {
                                j += 1;
                            }
                            if b.get(j) == Some(&b']') {
                                j += 1;
                            }
                            continue;
                        }
                        b'(' if !cls => d += 1,
                        b')' if !cls => d -= 1,
                        _ => {}
                    }
                    j = next_ch(pat, j);
                }
                let s = &pat[i + 1..j - usize::from(d == 0)];
                let body = if let Some(rest) = s.strip_prefix('?') {
                    if let Some(after) = rest.strip_prefix(':') {
                        after
                    } else if let Some(after) = rest.strip_prefix("P<") {
                        after.split_once('>').map_or("", |p| p.1)
                    } else if rest.starts_with("<=")
                        || rest.starts_with("<!")
                        || rest.starts_with('=')
                        || rest.starts_with('!')
                    {
                        ""
                    } else if let Some(after) = rest.strip_prefix('<') {
                        after.split_once('>').map_or("", |p| p.1)
                    } else if let Some((_, after)) = rest.split_once(':') {
                        after
                    } else {
                        ""
                    }
                } else {
                    s
                };
                (regex_may_be_empty(body, depth + 1), j)
            }
            _ => (false, next_ch(pat, i)),
        };
        let qn = match b.get(q) {
            Some(b'*' | b'?') => {
                q += 1;
                true
            }
            Some(b'+') => {
                q += 1;
                false
            }
            Some(b'{') => pat[q + 1..].find('}').is_some_and(|r| {
                let first = pat[q + 1..q + 1 + r].split(',').next().unwrap_or("");
                if !first.is_empty() && first.bytes().all(|c| c.is_ascii_digit()) {
                    let z = first.bytes().all(|c| c == b'0');
                    q += 2 + r;
                    z
                } else {
                    false
                }
            }),
            _ => false,
        };
        q += usize::from(b.get(q) == Some(&b'?'));
        empty &= ae || qn;
        i = q;
    }
    empty
}

fn collect_leading(n: &AstNode, lex: bool, skip_rule: Option<u16>, out: &mut Vec<(u16, usize)>) {
    match &n.kind {
        AstKind::Call(_, id) => out.push((*id, n.offset)),
        AstKind::Capture(c) => collect_leading(c, true, skip_rule, out),
        AstKind::Seq(v) => {
            let mut seen = false;
            for t in v {
                let meta = matches!(t.kind, AstKind::ConstField(..) | AstKind::Cut);
                if seen
                    && !lex
                    && !meta
                    && let Some(sr) = skip_rule
                {
                    out.push((sr, t.offset));
                }
                collect_leading(t, lex, skip_rule, out);
                seen |= !meta;
                if !t.first.nullable {
                    break;
                }
            }
        }
        AstKind::Repeat(c, _, max) => {
            collect_leading(c, lex, skip_rule, out);
            if !lex
                && let Some(sr) = skip_rule
                && !matches!(max, Some(0 | 1))
                && !matches!(c.kind, AstKind::Class(_) | AstKind::Any)
                && c.first.nullable
            {
                out.push((sr, n.offset));
            }
        }
        _ => for_each_child(n, &mut |c| collect_leading(c, lex, skip_rule, out)),
    }
}

fn dfs_left_rec(
    u: usize,
    edges: &[Vec<(u16, usize)>],
    color: &mut [u8],
) -> Result<(), CompileError> {
    color[u] = 1;
    for &(v, off) in &edges[u] {
        if color[v as usize] == 1 {
            return Err(sem(off, "left-recursive PEG rule is forbidden"));
        }
        if color[v as usize] == 0 {
            dfs_left_rec(v as usize, edges, color)?;
        }
    }
    color[u] = 2;
    Ok(())
}

fn check_empty_loops(n: &AstNode) -> Result<(), CompileError> {
    if let AstKind::Repeat(c, _, None) = &n.kind
        && c.first.nullable
    {
        return Err(sem(n.offset, "nullable repetition body is forbidden"));
    }
    let mut err = None;
    for_each_child(n, &mut |c| {
        if err.is_none() {
            err = check_empty_loops(c).err();
        }
    });
    err.map_or(Ok(()), Err)
}

fn node_emits_caps(n: &AstNode, re: &[bool]) -> bool {
    match &n.kind {
        AstKind::Field(..)
        | AstKind::ConstField(..)
        | AstKind::Obj(_)
        | AstKind::Arr(_)
        | AstKind::Coerce(..) => true,
        AstKind::Call(_, id) => re[*id as usize],
        AstKind::And(_) | AstKind::Not(_) => false,
        _ => {
            let mut hit = false;
            for_each_child(n, &mut |c| hit |= node_emits_caps(c, re));
            hit
        }
    }
}

fn assign_selective_memo(g: &AstGrammar) -> (Vec<Option<u8>>, u8) {
    let (n, mut tot, mut ich) = (
        g.rules.len(),
        vec![0u32; g.rules.len()],
        vec![0u32; g.rules.len()],
    );
    fn walk(n: &AstNode, ch: bool, tot: &mut [u32], ich: &mut [u32]) {
        if let AstKind::Call(_, id) = n.kind {
            tot[id as usize] += 1;
            ich[id as usize] += u32::from(ch);
        }
        let nc = ch || matches!(n.kind, AstKind::Choice(_));
        for_each_child(n, &mut |c| walk(c, nc, tot, ich));
    }
    g.rules
        .iter()
        .for_each(|r| walk(&r.body, false, &mut tot, &mut ich));
    let mut cands: Vec<(usize, u32)> = (0..n)
        .filter(|&i| g.skip_rule != Some(i as u16) && (ich[i] >= 2 || (ich[i] >= 1 && tot[i] >= 2)))
        .map(|i| (i, ich[i] * 4 + tot[i]))
        .collect();
    cands.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let (mut slots, mut cnt) = (vec![None; n], 0u8);
    for (i, _) in cands.into_iter().take(MAX_MEMO_SLOTS) {
        (slots[i], cnt) = (Some(cnt), cnt + 1);
    }
    (slots, cnt)
}

#[derive(Default)]
struct Emitter {
    insts: Vec<PegInstr>,
    bytes: Vec<u8>,
    classes: Vec<CharClass>,
    regexes: Vec<RegexSpec>,
    fields: Vec<CapField>,
    consts: Vec<ConstVal>,
    skip_rule: Option<u16>,
    in_lexical: bool,
    in_arr: bool,
    rule_emits_caps: Vec<bool>,
    rule_coerce: Vec<CoerceKind>,
    auto_ll1_cuts: bool,
    auto_cuts: u32,
}

impl Emitter {
    fn emit(&mut self, inst: PegInstr, off: usize) -> Result<u32, CompileError> {
        if self.insts.len() >= MAX_INSTS {
            return Err(sem(off, "instruction limit exceeded"));
        }
        self.insts.push(inst);
        Ok((self.insts.len() - 1) as u32)
    }
    fn push(&mut self, inst: PegInstr, off: usize) -> Result<(), CompileError> {
        self.emit(inst, off).map(|_| ())
    }
    fn patch(&mut self, pc: u32, target: u32) {
        match &mut self.insts[pc as usize] {
            PegInstr::Choice(t, _)
            | PegInstr::TestChar(_, t)
            | PegInstr::TestCharset(_, t)
            | PegInstr::Jump(t)
            | PegInstr::Commit(t)
            | PegInstr::PartialCommit(t)
            | PegInstr::BackCommit(t) => *t = target,
            _ => {}
        }
    }
    fn intern_field(&mut self, name: &str, coerce: CoerceKind) -> u16 {
        if let Some(p) = self.fields.iter().position(|f| f.name == name) {
            if self.fields[p].coerce == CoerceKind::None && coerce != CoerceKind::None {
                (self.fields[p].coerce, self.fields[p].ty) = (coerce, coerce.logical_type());
            }
            return p as u16;
        }
        self.fields.push(CapField {
            name: String::from(name),
            ty: coerce.logical_type(),
            coerce,
        });
        (self.fields.len() - 1) as u16
    }
    fn emit_skip_call(&mut self, off: usize) -> Result<(), CompileError> {
        let Some(sr) = self.skip_rule else {
            return Ok(());
        };
        let ch = self.emit(PegInstr::Choice(0, 1), off)?;
        let lp = self.insts.len() as u32;
        self.push(PegInstr::Call(sr), off)?;
        self.push(PegInstr::PartialCommit(lp), off)?;
        self.patch(ch, self.insts.len() as u32);
        Ok(())
    }
    fn wrap(
        &mut self,
        open: PegInstr,
        close: PegInstr,
        c: &AstNode,
        off: usize,
        arr: Option<bool>,
    ) -> Result<(), CompileError> {
        let saved = self.in_arr;
        if let Some(v) = arr {
            self.in_arr = v;
        }
        self.push(open, off)?;
        let r = self.emit_node(c);
        self.in_arr = saved;
        r?;
        self.push(close, off)
    }

    fn emit_node(&mut self, n: &AstNode) -> Result<(), CompileError> {
        let o = n.offset;
        let uc = PegInstr::OpenCap(UNNAMED_FIELD, CoerceKind::None);
        match &n.kind {
            AstKind::Lit(s) => match s.as_bytes() {
                [] => Ok(()),
                &[b] => self.push(PegInstr::Char(b), o),
                raw => {
                    let lo = self.bytes.len() as u32;
                    self.bytes.extend_from_slice(raw);
                    self.push(PegInstr::Literal(lo, raw.len() as u32), o)
                }
            },
            AstKind::Class(id) => self.push(PegInstr::Charset(*id), o),
            AstKind::Any => self.push(PegInstr::Any, o),
            AstKind::Cut => self.push(PegInstr::Cut, o),
            AstKind::Regex(spec) => {
                let id = self
                    .regexes
                    .iter()
                    .position(|r| r == spec)
                    .unwrap_or_else(|| {
                        self.regexes.push(spec.clone());
                        self.regexes.len() - 1
                    }) as u32;
                self.push(PegInstr::RegexMatch(id), o)
            }
            AstKind::Call(_, id) => {
                let w = self.in_arr && !self.rule_emits_caps[*id as usize];
                if w {
                    self.push(uc, o)?;
                }
                self.push(PegInstr::Call(*id), o)?;
                if w {
                    self.push(PegInstr::CloseCap, o)?;
                }
                Ok(())
            }
            AstKind::And(c) => {
                let ch = self.emit(PegInstr::Choice(0, 1), o)?;
                self.emit_node(c)?;
                let bc = self.emit(PegInstr::BackCommit(0), o)?;
                let fail = self.emit(PegInstr::Fail, o)?;
                self.patch(ch, fail);
                self.patch(bc, self.insts.len() as u32);
                Ok(())
            }
            AstKind::Not(c) => {
                let ch = self.emit(PegInstr::Choice(0, 2), o)?;
                self.emit_node(c)?;
                self.push(PegInstr::FailTwice, o)?;
                self.patch(ch, self.insts.len() as u32);
                Ok(())
            }
            AstKind::Seq(t) => self.emit_seq(t, false),
            AstKind::Choice(a) => self.emit_choice(a, o),
            AstKind::Repeat(c, min, max) => self.emit_repeat(c, *min, *max, o),
            AstKind::Obj(c) => self.wrap(
                PegInstr::OpenObj,
                PegInstr::CloseContainer,
                c,
                o,
                Some(false),
            ),
            AstKind::Arr(c) => {
                let w = !node_emits_caps(c, &self.rule_emits_caps) && !node_has_call(c);
                let s = core::mem::replace(&mut self.in_arr, true);
                self.push(PegInstr::OpenArr, o)?;
                let r = if w {
                    self.wrap(uc, PegInstr::CloseCap, c, c.offset, None)
                } else {
                    self.emit_node(c)
                };
                self.in_arr = s;
                r?;
                self.push(PegInstr::CloseContainer, o)
            }
            AstKind::Capture(c) => {
                let s = core::mem::replace(&mut self.in_lexical, true);
                let r = self.emit_node(c);
                self.in_lexical = s;
                r
            }
            AstKind::Field(name, c, k) => {
                let eff = match (*k, &c.kind) {
                    (CoerceKind::None, AstKind::Call(_, id)) => self.rule_coerce[*id as usize],
                    (k, _) => k,
                };
                let fi = self.intern_field(name, eff);
                self.wrap(
                    PegInstr::OpenCap(fi, eff),
                    PegInstr::CloseCap,
                    c,
                    o,
                    Some(false),
                )
            }
            AstKind::Coerce(c, k) => self.wrap(
                PegInstr::OpenCap(UNNAMED_FIELD, *k),
                PegInstr::CloseCap,
                c,
                o,
                None,
            ),
            AstKind::ConstField(name, val) => {
                let k = match val {
                    ConstVal::Null => CoerceKind::Null,
                    ConstVal::Bool(_) => CoerceKind::Bool,
                    ConstVal::Int(_) => CoerceKind::Int,
                    ConstVal::Float(_) => CoerceKind::Float,
                    ConstVal::Str(_) => CoerceKind::Str,
                };
                let fi = self.intern_field(name, k);
                self.consts.push(val.clone());
                self.push(PegInstr::EmitConst(fi, (self.consts.len() - 1) as u32), o)
            }
        }
    }

    fn emit_seq(&mut self, terms: &[AstNode], cut_first: bool) -> Result<(), CompileError> {
        let (mut seen, mut cut) = (false, false);
        for t in terms {
            let meta = matches!(t.kind, AstKind::ConstField(..) | AstKind::Cut);
            if seen && !self.in_lexical && self.skip_rule.is_some() && !meta {
                self.emit_skip_call(t.offset)?;
            }
            self.emit_node(t)?;
            if !meta {
                seen = true;
                if cut_first && !cut {
                    self.push(PegInstr::Cut, t.offset)?;
                    self.auto_cuts += 1;
                    cut = true;
                }
            }
        }
        Ok(())
    }

    fn emit_choice(&mut self, alts: &[AstNode], off: usize) -> Result<(), CompileError> {
        let (mut jumps, last) = (Vec::with_capacity(alts.len()), alts.len() - 1);
        for (i, alt) in alts.iter().enumerate() {
            if i == last {
                self.emit_node(alt)?;
                break;
            }
            let mut rest = FirstSet::EMPTY;
            for l in &alts[i + 1..] {
                rest.union_bits(l.first);
                rest.nullable |= l.first.nullable;
            }
            let ll1 = self.auto_ll1_cuts
                && !alt.first.nullable
                && !rest.nullable
                && !alt.first.is_empty_bits()
                && alt.first.is_disjoint(rest);
            let guard = ll1
                .then(|| {
                    alt.first
                        .single_byte()
                        .map(|b| PegInstr::TestChar(b, 0))
                        .or_else(|| leading_class_id(alt).map(|c| PegInstr::TestCharset(c, 0)))
                })
                .flatten();
            let (entry, exit) = if ll1 && can_cut_after_first(alt) {
                let ch = self.emit(PegInstr::Choice(0, 0), alt.offset)?;
                self.emit_cut_alt(alt)?;
                (ch, PegInstr::Commit(0))
            } else if let Some(g) = guard
                && !node_contains_cut(alt)
            {
                let tc = self.emit(g, alt.offset)?;
                self.auto_cuts += 1;
                self.emit_node(alt)?;
                (tc, PegInstr::Jump(0))
            } else {
                let ch = self.emit(PegInstr::Choice(0, 0), alt.offset)?;
                self.emit_node(alt)?;
                (ch, PegInstr::Commit(0))
            };
            jumps.push(self.emit(exit, off)?);
            self.patch(entry, self.insts.len() as u32);
        }
        let end = self.insts.len() as u32;
        jumps.into_iter().for_each(|j| self.patch(j, end));
        Ok(())
    }

    fn emit_cut_alt(&mut self, alt: &AstNode) -> Result<(), CompileError> {
        match &alt.kind {
            AstKind::Seq(t) => self.emit_seq(t, true),
            AstKind::Obj(inner) => {
                self.push(PegInstr::OpenObj, alt.offset)?;
                self.emit_cut_alt(inner)?;
                self.push(PegInstr::CloseContainer, alt.offset)
            }
            _ => {
                self.emit_node(alt)?;
                self.push(PegInstr::Cut, alt.offset)?;
                self.auto_cuts += 1;
                Ok(())
            }
        }
    }

    fn emit_repeat(
        &mut self,
        c: &AstNode,
        min: u32,
        max: Option<u32>,
        off: usize,
    ) -> Result<(), CompileError> {
        if let AstKind::Class(id) = c.kind
            && max.is_none()
            && min <= 1
        {
            let i = if self.classes[id as usize].is_ascii_only() {
                PegInstr::SimdSpan(id, min as u8)
            } else {
                PegInstr::Span(id, min as u8)
            };
            return self.push(i, off);
        }
        let skip = !self.in_lexical
            && self.skip_rule.is_some()
            && !matches!(max, Some(0 | 1))
            && !matches!(c.kind, AstKind::Class(_) | AstKind::Any);
        for i in 0..min {
            if i > 0 && skip {
                self.emit_skip_call(off)?;
            }
            self.emit_node(c)?;
        }
        match max {
            Some(hi) if hi == min => {}
            Some(hi) => {
                let mut exits = Vec::with_capacity((hi - min) as usize);
                for i in 0..(hi - min) {
                    let ch = self.emit(PegInstr::Choice(0, 0), off)?;
                    if (min > 0 || i > 0) && skip {
                        self.emit_skip_call(off)?;
                    }
                    self.emit_node(c)?;
                    let cm = self.emit(PegInstr::Commit(0), off)?;
                    self.patch(cm, self.insts.len() as u32);
                    exits.push(ch);
                }
                let end = self.insts.len() as u32;
                exits.into_iter().for_each(|ch| self.patch(ch, end));
            }
            None => {
                let ch = self.emit(PegInstr::Choice(0, 0), off)?;
                if min == 0 && skip {
                    self.emit_node(c)?;
                    let p0 = self.emit(PegInstr::PartialCommit(0), off)?;
                    self.patch(p0, self.insts.len() as u32);
                }
                let lp = self.insts.len() as u32;
                if skip {
                    self.emit_skip_call(off)?;
                }
                self.emit_node(c)?;
                self.push(PegInstr::PartialCommit(lp), off)?;
                self.patch(ch, self.insts.len() as u32);
            }
        }
        Ok(())
    }
}

fn node_has_call(n: &AstNode) -> bool {
    let mut hit = matches!(n.kind, AstKind::Call(..));
    if !hit {
        for_each_child(n, &mut |c| hit |= node_has_call(c));
    }
    hit
}

fn leading_class_id(alt: &AstNode) -> Option<u32> {
    match &alt.kind {
        AstKind::Class(id) => Some(*id),
        AstKind::Repeat(c, min, _) if *min >= 1 => leading_class_id(c),
        AstKind::Field(_, c, _) | AstKind::Coerce(c, _) | AstKind::Capture(c) => {
            leading_class_id(c)
        }
        _ => None,
    }
}

fn node_contains_cut(n: &AstNode) -> bool {
    match &n.kind {
        AstKind::Cut => true,
        AstKind::Choice(_) | AstKind::And(_) | AstKind::Not(_) => false,
        _ => {
            let mut hit = false;
            for_each_child(n, &mut |c| hit |= node_contains_cut(c));
            hit
        }
    }
}

fn can_cut_after_first(alt: &AstNode) -> bool {
    match &alt.kind {
        AstKind::Seq(t) => {
            let mut it = t
                .iter()
                .filter(|x| !matches!(x.kind, AstKind::ConstField(..) | AstKind::Cut));
            it.next().is_some_and(|f| !f.first.nullable) && it.next().is_some()
        }
        AstKind::Obj(inner) => can_cut_after_first(inner),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lang::peg::compile;

    #[test]
    fn regex_may_be_empty_handles_negated_leading_bracket() {
        assert!(regex_may_be_empty("[^]]*", 0));
        assert!(regex_may_be_empty("([^]]*)", 0));
        assert!(!regex_may_be_empty("[^]]+", 0));
        assert!(compile("entry <- /[^]]*/+").is_err());
    }

    #[test]
    fn ll1_choice_does_not_elide_choice_frame_around_explicit_cut() {
        let prog = compile("entry <- (('a' ^) / 'b') 'x' / 'a' 'y'").unwrap();
        // The inner choice over `'a' ^` must retain a Choice frame rather than TestChar.
        assert!(
            prog.insts
                .iter()
                .filter(|i| matches!(i, PegInstr::Choice(..)))
                .count()
                >= 2
        );
    }
}
