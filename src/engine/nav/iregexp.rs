//! Compact, zero-dependency, linear-time bounded Thompson NFA for RFC 9485 I-Regexp.
//!
//! Enforces strict RFC 9485 syntax (`.` excludes `\r`/`\n`, `^`/`$` are literal characters,
//! single-char escapes, character classes, `\p{...}`/`\P{...}` Unicode general categories) with
//! bounded NFA states for guaranteed O(|pattern| * |input|) execution and zero ReDoS.

#![forbid(unsafe_code)]

use alloc::vec;
use alloc::vec::Vec;

use super::unicat::{lookup_unicat, match_unicat};

const MAX_NFA_STATES: usize = 4096;
const MAX_GROUP_DEPTH: usize = 64;

#[derive(Debug, Clone)]
enum ClassItem {
    Range(char, char),
    Cat(u8, bool),
}

#[derive(Debug, Clone)]
struct CharClass {
    negated: bool,
    items: Vec<ClassItem>,
}

impl CharClass {
    fn matches(&self, c: char) -> bool {
        self.items.iter().any(|it| match *it {
            ClassItem::Range(lo, hi) => c >= lo && c <= hi,
            ClassItem::Cat(id, neg) => match_unicat(id, c) != neg,
        }) != self.negated
    }
}

#[derive(Debug, Clone)]
enum Atom {
    Char(char),
    Dot,
    Cat(u8, bool),
    Class(CharClass),
    Group(Vec<Vec<Piece>>),
}

#[derive(Debug, Clone)]
struct Piece {
    atom: Atom,
    min: u32,
    max: Option<u32>,
}

struct Parser<'a> {
    src: &'a str,
    pos: usize,
    depth: usize,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<char> {
        self.src[self.pos..].chars().next()
    }

    fn next_ch(&mut self) -> Option<char> {
        let c = self.peek()?;
        self.pos += c.len_utf8();
        Some(c)
    }

    fn parse_regexp(&mut self) -> Option<Vec<Vec<Piece>>> {
        let mut out = vec![self.parse_branch()?];
        while self.peek() == Some('|') {
            self.next_ch();
            out.push(self.parse_branch()?);
        }
        Some(out)
    }

    fn parse_branch(&mut self) -> Option<Vec<Piece>> {
        let mut out = Vec::new();
        while self.peek().is_some_and(|c| c != '|' && c != ')') {
            let atom = self.parse_atom()?;
            let (min, max) = match self.peek() {
                Some('?') => {
                    self.next_ch();
                    (0, Some(1))
                }
                Some('*') => {
                    self.next_ch();
                    (0, None)
                }
                Some('+') => {
                    self.next_ch();
                    (1, None)
                }
                Some('{') => self.parse_range_quant()?,
                _ => (1, Some(1)),
            };
            out.push(Piece { atom, min, max });
        }
        Some(out)
    }

    fn parse_range_quant(&mut self) -> Option<(u32, Option<u32>)> {
        self.next_ch();
        let min = self.parse_uint()?;
        let max = match self.next_ch()? {
            '}' => Some(min),
            ',' if self.peek() == Some('}') => {
                self.next_ch();
                None
            }
            ',' => {
                let hi = self.parse_uint()?;
                Some((self.next_ch() == Some('}') && hi >= min).then_some(hi)?)
            }
            _ => return None,
        };
        Some((min, max))
    }

    fn parse_uint(&mut self) -> Option<u32> {
        let (s, mut v) = (self.pos, 0u32);
        while let Some(c) = self.peek().filter(char::is_ascii_digit) {
            self.next_ch();
            v = v.checked_mul(10)?.checked_add(c as u32 - '0' as u32)?;
        }
        (self.pos > s).then_some(v)
    }

    fn parse_atom(&mut self) -> Option<Atom> {
        match self.peek()? {
            '.' => {
                self.next_ch();
                Some(Atom::Dot)
            }
            '(' => {
                if self.depth >= MAX_GROUP_DEPTH {
                    return None;
                }
                self.next_ch();
                self.depth += 1;
                let inner = self.parse_regexp()?;
                self.depth -= 1;
                (self.next_ch() == Some(')')).then_some(Atom::Group(inner))
            }
            '[' => self.parse_class().map(Atom::Class),
            '\\' => {
                self.next_ch();
                if matches!(self.peek(), Some('p' | 'P')) {
                    let neg = self.next_ch() == Some('P');
                    Some(Atom::Cat(self.parse_cat_esc()?, neg))
                } else {
                    self.parse_single_esc().map(Atom::Char)
                }
            }
            '?' | '*' | '+' | '{' | '}' | ')' | '|' | ']' => None,
            c => {
                self.next_ch();
                Some(Atom::Char(c))
            }
        }
    }

    fn parse_single_esc(&mut self) -> Option<char> {
        Some(match self.next_ch()? {
            'n' => '\n',
            'r' => '\r',
            't' => '\t',
            c if "\\|.-^?*+{}()[]".contains(c) => c,
            _ => return None,
        })
    }

    fn parse_cat_esc(&mut self) -> Option<u8> {
        if self.next_ch() != Some('{') {
            return None;
        }
        let start = self.pos;
        while self.peek().is_some_and(|c| c != '}') {
            self.next_ch();
        }
        let name = &self.src[start..self.pos];
        (self.next_ch() == Some('}')).then(|| lookup_unicat(name))?
    }

    fn parse_class(&mut self) -> Option<CharClass> {
        self.next_ch();
        let negated = self.peek() == Some('^');
        if negated {
            self.next_ch();
        }
        let mut items = Vec::new();
        if self.peek() == Some('-') {
            self.next_ch();
            if self.peek() == Some('-') {
                return None;
            }
            items.push(ClassItem::Range('-', '-'));
        }
        while let Some(c) = self.peek() {
            match c {
                ']' => {
                    self.next_ch();
                    return (!items.is_empty()).then_some(CharClass { negated, items });
                }
                '[' => return None,
                '-' => {
                    self.next_ch();
                    if self.peek() != Some(']') {
                        return None;
                    }
                    items.push(ClassItem::Range('-', '-'));
                }
                '\\' => {
                    self.next_ch();
                    if matches!(self.peek(), Some('p' | 'P')) {
                        let neg = self.next_ch() == Some('P');
                        items.push(ClassItem::Cat(self.parse_cat_esc()?, neg));
                    } else {
                        let ch = self.parse_single_esc()?;
                        items.push(self.finish_range(ch)?);
                    }
                }
                _ => {
                    self.next_ch();
                    items.push(self.finish_range(c)?);
                }
            }
        }
        None
    }

    fn finish_range(&mut self, start: char) -> Option<ClassItem> {
        if self.peek() != Some('-') {
            return Some(ClassItem::Range(start, start));
        }
        let saved = self.pos;
        self.next_ch();
        let end = match self.peek()? {
            ']' => {
                self.pos = saved;
                return Some(ClassItem::Range(start, start));
            }
            '-' | '[' => return None,
            '\\' => {
                self.next_ch();
                if matches!(self.peek(), Some('p' | 'P')) {
                    return None;
                }
                self.parse_single_esc()?
            }
            c => {
                self.next_ch();
                c
            }
        };
        (start <= end).then_some(ClassItem::Range(start, end))
    }
}

#[derive(Debug, Clone)]
enum NfaState {
    Match,
    Split(usize, usize),
    Char(char, usize),
    Dot(usize),
    Cat(u8, bool, usize),
    Class(usize, usize),
}

/// Compiled linear-time Thompson NFA for an RFC 9485 I-Regexp pattern.
#[derive(Debug, Clone)]
pub struct IRegexp {
    states: Vec<NfaState>,
    classes: Vec<CharClass>,
    start: usize,
}

impl IRegexp {
    /// Parses and compiles an RFC 9485 I-Regexp pattern into a bounded Thompson NFA.
    #[must_use]
    pub fn compile(pattern: &str) -> Option<Self> {
        let mut p = Parser {
            src: pattern,
            pos: 0,
            depth: 0,
        };
        let branches = p.parse_regexp()?;
        if p.pos != pattern.len() {
            return None;
        }
        let mut re = Self {
            states: Vec::with_capacity(pattern.len().min(256) + 8),
            classes: Vec::new(),
            start: 0,
        };
        let accept = re.push_state(NfaState::Match)?;
        re.start = re.compile_branches(&branches, accept)?;
        Some(re)
    }

    fn push_state(&mut self, s: NfaState) -> Option<usize> {
        if self.states.len() >= MAX_NFA_STATES {
            return None;
        }
        self.states.push(s);
        Some(self.states.len() - 1)
    }

    fn compile_branches(&mut self, branches: &[Vec<Piece>], after: usize) -> Option<usize> {
        let mut cur = self.compile_seq(branches.last()?, after)?;
        for b in branches[..branches.len() - 1].iter().rev() {
            let lhs = self.compile_seq(b, after)?;
            cur = self.push_state(NfaState::Split(lhs, cur))?;
        }
        Some(cur)
    }

    fn compile_seq(&mut self, seq: &[Piece], mut after: usize) -> Option<usize> {
        for p in seq.iter().rev() {
            let mut tail = after;
            match p.max {
                None => {
                    let sp = self.push_state(NfaState::Split(0, after))?;
                    let body = self.compile_atom(&p.atom, sp)?;
                    if body == sp {
                        tail = after;
                    } else {
                        self.states[sp] = NfaState::Split(body, after);
                        tail = sp;
                    }
                }
                Some(max) => {
                    let opt = max - p.min;
                    if opt > 0 {
                        let before = self.states.len();
                        let body = self.compile_atom(&p.atom, tail)?;
                        if !(self.states.len() == before && body == tail) {
                            tail = self.push_state(NfaState::Split(body, tail))?;
                            for _ in 1..opt {
                                let body = self.compile_atom(&p.atom, tail)?;
                                tail = self.push_state(NfaState::Split(body, tail))?;
                            }
                        }
                    }
                }
            }
            if p.min > 0 {
                let before = self.states.len();
                let first = self.compile_atom(&p.atom, tail)?;
                if !(self.states.len() == before && first == tail) {
                    tail = first;
                    for _ in 1..p.min {
                        tail = self.compile_atom(&p.atom, tail)?;
                    }
                }
            }
            after = tail;
        }
        Some(after)
    }

    fn compile_atom(&mut self, atom: &Atom, after: usize) -> Option<usize> {
        match atom {
            Atom::Char(c) => self.push_state(NfaState::Char(*c, after)),
            Atom::Dot => self.push_state(NfaState::Dot(after)),
            Atom::Cat(id, neg) => self.push_state(NfaState::Cat(*id, *neg, after)),
            Atom::Class(cc) => {
                self.classes.push(cc.clone());
                self.push_state(NfaState::Class(self.classes.len() - 1, after))
            }
            Atom::Group(b) => self.compile_branches(b, after),
        }
    }

    fn add_eps(
        &self,
        state: usize,
        epoch: u32,
        seen: &mut [u32],
        stack: &mut Vec<usize>,
        out: &mut Vec<usize>,
    ) {
        stack.clear();
        stack.push(state);
        while let Some(s) = stack.pop() {
            if seen[s] == epoch {
                continue;
            }
            seen[s] = epoch;
            if let NfaState::Split(a, b) = self.states[s] {
                stack.push(b);
                stack.push(a);
            } else {
                out.push(s);
            }
        }
    }

    fn run(&self, input: &str, anchored: bool) -> bool {
        let mut seen = vec![0u32; self.states.len()];
        let (mut cur, mut next, mut stack, mut epoch) = (
            Vec::with_capacity(32),
            Vec::with_capacity(32),
            Vec::with_capacity(32),
            1u32,
        );
        let has_match = |s: &[usize]| {
            s.iter()
                .any(|&id| matches!(self.states[id], NfaState::Match))
        };
        self.add_eps(self.start, epoch, &mut seen, &mut stack, &mut cur);
        if !anchored && has_match(&cur) {
            return true;
        }
        for c in input.chars() {
            if anchored && cur.is_empty() {
                return false;
            }
            epoch = epoch.wrapping_add(1);
            if epoch == 0 {
                seen.fill(0);
                epoch = 1;
            }
            next.clear();
            for &s in &cur {
                let dst = match self.states[s] {
                    NfaState::Char(ch, n) if ch == c => Some(n),
                    NfaState::Dot(n) if c != '\r' && c != '\n' => Some(n),
                    NfaState::Cat(id, neg, n) if match_unicat(id, c) != neg => Some(n),
                    NfaState::Class(cid, n) if self.classes[cid].matches(c) => Some(n),
                    _ => None,
                };
                if let Some(t) = dst {
                    self.add_eps(t, epoch, &mut seen, &mut stack, &mut next);
                }
            }
            if !anchored {
                self.add_eps(self.start, epoch, &mut seen, &mut stack, &mut next);
                if has_match(&next) {
                    return true;
                }
            }
            core::mem::swap(&mut cur, &mut next);
        }
        anchored && has_match(&cur)
    }

    /// Evaluates full-string matching (RFC 9535 `match()`).
    #[inline]
    #[must_use]
    pub fn is_full_match(&self, input: &str) -> bool {
        self.run(input, true)
    }

    /// Evaluates unanchored substring matching (RFC 9535 `search()`).
    #[inline]
    #[must_use]
    pub fn is_search_match(&self, input: &str) -> bool {
        self.run(input, false)
    }
}

/// Returns `true` if `pattern` is a valid RFC 9485 I-Regexp within NFA compilation bounds.
#[inline]
#[must_use]
pub fn is_valid_iregexp(pattern: &str) -> bool {
    IRegexp::compile(pattern).is_some()
}
