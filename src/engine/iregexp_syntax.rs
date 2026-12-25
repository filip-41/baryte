//! Shared RFC 9485 I-Regexp ABNF validator and `regex-automata` translator used by both
//! `engine::auto::regex` and `engine::nav::iregexp`.

#![forbid(unsafe_code)]

use alloc::string::String;
use core::fmt::Write as _;

const MAX_QUANT_EXPAND: u128 = 4096;
const MAX_GROUP_DEPTH: usize = 64;
const CATS: &str = "L Lu Ll Lt Lm Lo M Mn Mc Me N Nd Nl No P Pc Pd Ps Pe Pi Pf Po Z Zs Zl Zp S Sm Sc Sk So C Cc Cf Co Cn";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IRegexpSyntaxError {
    Invalid(usize, &'static str),
    QuantLimit,
}

pub(crate) fn parse_iregexp(
    pattern: &str,
    enforce_quant_cap: bool,
) -> Result<String, IRegexpSyntaxError> {
    let mut p = Parser {
        src: pattern,
        pos: 0,
        depth: 0,
        enforce_quant_cap,
        out: String::with_capacity(pattern.len() + 16),
    };
    p.parse_regexp()?;
    if p.pos != p.src.len() {
        return Err(p.err("trailing char"));
    }
    Ok(p.out)
}

struct Parser<'a> {
    src: &'a str,
    pos: usize,
    depth: usize,
    enforce_quant_cap: bool,
    out: String,
}

impl Parser<'_> {
    fn peek(&self) -> Option<char> {
        self.src[self.pos..].chars().next()
    }
    fn next_ch(&mut self) -> Option<char> {
        let c = self.peek()?;
        self.pos += c.len_utf8();
        Some(c)
    }
    fn err(&self, m: &'static str) -> IRegexpSyntaxError {
        IRegexpSyntaxError::Invalid(self.pos, m)
    }
    fn esc(&mut self, c: char) {
        self.out.push('\\');
        self.out.push(c);
    }

    fn parse_regexp(&mut self) -> Result<bool, IRegexpSyntaxError> {
        let mut all_empty = self.parse_branch()?;
        while self.peek() == Some('|') {
            self.next_ch();
            self.out.push('|');
            all_empty &= self.parse_branch()?;
        }
        Ok(all_empty)
    }

    fn parse_branch(&mut self) -> Result<bool, IRegexpSyntaxError> {
        let mut all_empty = true;
        while self.peek().is_some_and(|c| c != '|' && c != ')') {
            let atom_empty = self.parse_atom()?;
            all_empty &= atom_empty;
            match self.peek() {
                Some(q @ ('*' | '+' | '?')) => {
                    self.next_ch();
                    if !atom_empty {
                        self.out.push(q);
                    }
                }
                Some('{') => {
                    self.next_ch();
                    let lo = self.parse_uint()?;
                    let hi = match self.next_ch() {
                        Some('}') => Some(lo),
                        Some(',') if self.peek() == Some('}') => {
                            self.next_ch();
                            None
                        }
                        Some(',') => {
                            let h = self.parse_uint()?;
                            if self.next_ch() != Some('}') || h < lo {
                                return Err(self.err("invalid range"));
                            }
                            Some(h)
                        }
                        _ => return Err(self.err("invalid range")),
                    };
                    if !atom_empty {
                        if self.enforce_quant_cap
                            && (lo > MAX_QUANT_EXPAND || hi.is_some_and(|h| h > MAX_QUANT_EXPAND))
                        {
                            return Err(IRegexpSyntaxError::QuantLimit);
                        }
                        match hi {
                            Some(h) if h == lo => drop(write!(self.out, "{{{lo}}}")),
                            Some(h) => drop(write!(self.out, "{{{lo},{h}}}")),
                            None => drop(write!(self.out, "{{{lo},}}")),
                        }
                    }
                }
                _ => continue,
            }
            if self.peek() == Some('?') {
                return Err(self.err("lazy quantifier forbidden"));
            }
        }
        Ok(all_empty)
    }

    fn parse_uint(&mut self) -> Result<u128, IRegexpSyntaxError> {
        let (s, mut v) = (self.pos, 0u128);
        while let Some(c) = self.peek().filter(char::is_ascii_digit) {
            self.next_ch();
            v = v
                .checked_mul(10)
                .and_then(|x| x.checked_add(u128::from(c as u32 - '0' as u32)))
                .ok_or_else(|| self.err("quantifier overflow"))?;
        }
        (self.pos > s)
            .then_some(v)
            .ok_or_else(|| self.err("expected uint"))
    }

    fn parse_atom(&mut self) -> Result<bool, IRegexpSyntaxError> {
        match self.peek() {
            Some('.') => {
                self.next_ch();
                self.out.push_str(r"[^\r\n]");
                Ok(false)
            }
            Some('(') => {
                if self.depth >= MAX_GROUP_DEPTH {
                    return Err(self.err("depth exceeded"));
                }
                self.next_ch();
                if self.peek() == Some('?') {
                    return Err(self.err("(?...) forbidden"));
                }
                self.depth += 1;
                self.out.push_str("(?:");
                let inner_empty = self.parse_regexp()?;
                self.depth -= 1;
                if self.next_ch() != Some(')') {
                    return Err(self.err("unclosed '('"));
                }
                self.out.push(')');
                Ok(inner_empty)
            }
            Some('[') => {
                self.parse_char_class()?;
                Ok(false)
            }
            Some('\\') => {
                self.parse_escape()?;
                Ok(false)
            }
            Some(c @ ('^' | '$')) => {
                self.next_ch();
                self.esc(c);
                Ok(false)
            }
            Some('?' | '*' | '+' | '{' | '}' | ')' | '|' | ']') | None => {
                Err(self.err("unexpected metachar"))
            }
            Some(c) => {
                self.next_ch();
                self.out.push(c);
                Ok(false)
            }
        }
    }

    fn parse_cc_char(&mut self) -> Result<char, IRegexpSyntaxError> {
        match self.peek() {
            Some('\\') => self.parse_single_char_esc(),
            Some('[' | ']' | '-') | None => Err(self.err("invalid char in class")),
            Some(c) => {
                self.next_ch();
                Ok(c)
            }
        }
    }

    fn emit_cc_char(&mut self, c: char) {
        match c {
            '\n' => self.out.push_str(r"\n"),
            '\r' => self.out.push_str(r"\r"),
            '\t' => self.out.push_str(r"\t"),
            '\\' | '[' | ']' | '-' | '^' | '&' | '~' => self.esc(c),
            _ => self.out.push(c),
        }
    }

    fn parse_char_class(&mut self) -> Result<(), IRegexpSyntaxError> {
        self.next_ch();
        self.out.push('[');
        if self.peek() == Some('^') {
            self.next_ch();
            self.out.push('^');
        }
        let mut n = 0usize;
        if self.peek() == Some('-') {
            self.next_ch();
            self.esc('-');
            n += 1;
        }
        while let Some(c) = self.peek() {
            match c {
                ']' if n > 0 => {
                    self.next_ch();
                    self.out.push(']');
                    return Ok(());
                }
                ']' => return Err(self.err("empty class")),
                '-' => {
                    self.next_ch();
                    if self.peek() == Some(']') {
                        self.esc('-');
                        self.next_ch();
                        self.out.push(']');
                        return Ok(());
                    }
                    return Err(self.err("invalid '-'"));
                }
                '[' => return Err(self.err("unescaped '['")),
                '\\' if matches!(self.src[self.pos + 1..].chars().next(), Some('p' | 'P')) => {
                    self.parse_escape()?;
                    n += 1;
                }
                _ => {
                    let lo = self.parse_cc_char()?;
                    self.emit_cc_char(lo);
                    if self.peek() == Some('-') {
                        if self.src[self.pos + 1..].starts_with(']') {
                            self.next_ch();
                            self.esc('-');
                            self.next_ch();
                            self.out.push(']');
                            return Ok(());
                        }
                        self.next_ch();
                        if self.peek() == Some('\\')
                            && matches!(self.src[self.pos + 1..].chars().next(), Some('p' | 'P'))
                        {
                            return Err(self.err("category escape in range"));
                        }
                        let hi = self.parse_cc_char()?;
                        if lo > hi {
                            return Err(self.err("reversed char range"));
                        }
                        self.out.push('-');
                        self.emit_cc_char(hi);
                    }
                    n += 1;
                }
            }
        }
        Err(self.err("unclosed '['"))
    }

    fn parse_single_char_esc(&mut self) -> Result<char, IRegexpSyntaxError> {
        self.next_ch();
        match self.next_ch() {
            Some('n') => Ok('\n'),
            Some('r') => Ok('\r'),
            Some('t') => Ok('\t'),
            Some(c) if r"\|.-^?*+{}()[]".contains(c) => Ok(c),
            _ => Err(self.err("invalid escape")),
        }
    }

    fn parse_escape(&mut self) -> Result<(), IRegexpSyntaxError> {
        if matches!(self.src[self.pos + 1..].chars().next(), Some('p' | 'P')) {
            self.next_ch();
            let p = self.next_ch().unwrap();
            if self.next_ch() != Some('{') {
                return Err(self.err("expected '{'"));
            }
            let s = self.pos;
            while self.peek().is_some_and(|c| c != '}') {
                self.next_ch();
            }
            let cat = &self.src[s..self.pos];
            if self.next_ch() != Some('}') || !CATS.split(' ').any(|x| x == cat) {
                return Err(self.err("invalid Unicode category"));
            }
            let _ = write!(self.out, "\\{p}{{{cat}}}");
            return Ok(());
        }
        let c = self.parse_single_char_esc()?;
        match c {
            '\n' => self.out.push_str(r"\n"),
            '\r' => self.out.push_str(r"\r"),
            '\t' => self.out.push_str(r"\t"),
            _ => self.esc(c),
        }
        Ok(())
    }
}
