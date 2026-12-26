//! Minimal zero-dependency `proc_macro::TokenStream` parser for structs, enums, generics, and
//! `#[stury(...)]` attributes.

use proc_macro::{Delimiter, Span, TokenStream, TokenTree};

#[derive(Debug)]
pub(crate) struct Error {
    pub(crate) span: Span,
    pub(crate) msg: String,
}
impl Error {
    pub(crate) fn new(span: Span, msg: impl Into<String>) -> Self {
        Self {
            span,
            msg: msg.into(),
        }
    }
}
macro_rules! bail {
    ($sp:expr, $($a:tt)*) => { return Err(Error::new($sp, format!($($a)*))) };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RenameRule {
    Camel,
    Snake,
    Kebab,
    Pascal,
    ScreamingSnake,
}

impl RenameRule {
    fn parse(s: &str, sp: Span) -> Result<Self, Error> {
        match s {
            "camelCase" => Ok(Self::Camel),
            "snake_case" => Ok(Self::Snake),
            "kebab-case" => Ok(Self::Kebab),
            "PascalCase" => Ok(Self::Pascal),
            "SCREAMING_SNAKE_CASE" => Ok(Self::ScreamingSnake),
            _ => Err(Error::new(sp, format!("unsupported rename_all `{s}`"))),
        }
    }

    fn apply(self, raw: &str) -> String {
        let mut words = Vec::new();
        for seg in raw.split('_').filter(|s| !s.is_empty()) {
            let cs: Vec<(usize, char)> = seg.char_indices().collect();
            let mut st = 0;
            for i in 1..cs.len() {
                let (p, c, n) = (cs[i - 1].1, cs[i].1, cs.get(i + 1).map(|x| x.1));
                let brk = p.is_lowercase()
                    || p.is_ascii_digit()
                    || (p.is_uppercase() && n.is_some_and(char::is_lowercase));
                if c.is_uppercase() && brk {
                    words.push(&seg[st..cs[i].0]);
                    st = cs[i].0;
                }
            }
            words.push(&seg[st..]);
        }
        if words.is_empty() {
            return raw.to_owned();
        }
        let mut out = String::with_capacity(raw.len() + 4);
        for (i, w) in words.iter().enumerate() {
            match self {
                Self::Snake | Self::Kebab => {
                    if i > 0 {
                        out.push(if self == Self::Snake { '_' } else { '-' });
                    }
                    w.chars().for_each(|c| out.extend(c.to_lowercase()));
                }
                Self::ScreamingSnake => {
                    if i > 0 {
                        out.push('_');
                    }
                    w.chars().for_each(|c| out.extend(c.to_uppercase()));
                }
                Self::Camel if i == 0 => w.chars().for_each(|c| out.extend(c.to_lowercase())),
                Self::Pascal | Self::Camel => {
                    let mut it = w.chars();
                    if let Some(f) = it.next() {
                        out.extend(f.to_uppercase());
                        it.for_each(|c| out.extend(c.to_lowercase()));
                    }
                }
            }
        }
        out
    }
}

fn wire_name(ident: &str, rename: Option<&str>, rule: Option<RenameRule>) -> String {
    if let Some(r) = rename {
        return r.to_owned();
    }
    let base = ident.strip_prefix("r#").unwrap_or(ident);
    rule.map_or_else(|| base.to_owned(), |r| r.apply(base))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum EnumTagging {
    External,
    Internal { tag: String },
    Adjacent { tag: String, content: String },
    Untagged,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum DefaultSpec {
    None,
    Default,
    FnPath(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ParamKind {
    Lifetime,
    Type,
    Const,
}

#[derive(Debug, Clone)]
pub(crate) struct GenericParam {
    pub(crate) kind: ParamKind,
    pub(crate) name: String,
    pub(crate) decl: String,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct Generics {
    pub(crate) params: Vec<GenericParam>,
    pub(crate) where_preds: Vec<String>,
}

#[derive(Debug, Clone)]
pub(crate) struct Field {
    pub(crate) ident: Option<String>,
    pub(crate) wire_name: String,
    pub(crate) default: DefaultSpec,
    pub(crate) skip: bool,
    pub(crate) skip_if: Option<String>,
    pub(crate) flatten: bool,
}

#[derive(Debug, Clone)]
pub(crate) enum Fields {
    Unit,
    Tuple(Vec<Field>),
    Named(Vec<Field>),
}

#[derive(Debug, Clone)]
pub(crate) struct Variant {
    pub(crate) ident: String,
    pub(crate) wire_name: String,
    pub(crate) skip: bool,
    pub(crate) fields: Fields,
}

#[derive(Debug, Clone)]
pub(crate) enum ItemBody {
    Struct(Fields),
    Enum(Vec<Variant>),
}

#[derive(Debug, Clone)]
pub(crate) struct DeriveItem {
    pub(crate) ident: String,
    pub(crate) deny_unknown: bool,
    pub(crate) container_default: bool,
    pub(crate) tagging: EnumTagging,
    pub(crate) generics: Generics,
    pub(crate) body: ItemBody,
}

macro_rules! cur_peek {
    ($($name:ident (&$s:ident $(, $a:ident : $t:ty)*) -> $r:ty => $b:expr;)*) => {$(
        fn $name(&$s $(, $a: $t)*) -> $r { $b }
    )*};
}
struct Cursor {
    toks: Vec<TokenTree>,
    pos: usize,
}
impl Cursor {
    fn new(ts: TokenStream) -> Self {
        Self {
            toks: ts.into_iter().collect(),
            pos: 0,
        }
    }
    cur_peek! {
        peek(&self) -> Option<&TokenTree> => self.toks.get(self.pos);
        span(&self) -> Span => self.peek().or_else(|| self.toks.last()).map_or_else(Span::call_site, TokenTree::span);
        is_ident(&self, kw: &str) -> bool => matches!(self.peek(), Some(TokenTree::Ident(id)) if id.to_string() == kw);
    }
    fn next(&mut self) -> Option<TokenTree> {
        let t = self.toks.get(self.pos)?.clone();
        self.pos += 1;
        Some(t)
    }
    fn eat_punct(&mut self, ch: char) -> bool {
        let ok = matches!(self.peek(), Some(TokenTree::Punct(p)) if p.as_char() == ch);
        if ok {
            self.pos += 1;
        }
        ok
    }
    fn next_ident(&mut self, want: &str) -> Result<(String, Span), Error> {
        let Some(t) = self.next() else {
            bail!(self.span(), "expected {want}");
        };
        let sp = t.span();
        match t {
            TokenTree::Ident(id) => Ok((id.to_string(), sp)),
            _ => bail!(sp, "expected {want}"),
        }
    }
    fn next_group(&mut self, d: Delimiter, want: &str) -> Result<(TokenStream, Span), Error> {
        let Some(t) = self.next() else {
            bail!(self.span(), "expected {want}");
        };
        let sp = t.span();
        match t {
            TokenTree::Group(g) if g.delimiter() == d => Ok((g.stream(), sp)),
            _ => bail!(sp, "expected {want}"),
        }
    }
    fn skip_vis(&mut self) {
        if self.is_ident("pub") {
            self.next();
            if matches!(self.peek(), Some(TokenTree::Group(g)) if g.delimiter() == Delimiter::Parenthesis)
            {
                self.next();
            }
        }
    }
}

/// Parses a `struct` or `enum` derive input into a validated [`DeriveItem`].
pub(crate) fn parse_item(input: TokenStream) -> Result<DeriveItem, Error> {
    let mut cur = Cursor::new(input);
    let raw_attrs = parse_stury_attrs(&mut cur)?;
    cur.skip_vis();
    let (kw, sp) = cur.next_ident("`struct` or `enum`")?;
    if kw == "union" {
        bail!(sp, "SturyDecode/SturyEncode cannot be derived for unions");
    }
    if kw != "struct" && kw != "enum" {
        bail!(sp, "expected `struct` or `enum`, found `{kw}`");
    }
    let is_enum = kw == "enum";
    let (rename_all, deny_unknown, container_default, tagging) =
        parse_container_attrs(&raw_attrs, is_enum)?;
    let (ident, _) = cur.next_ident("item identifier")?;
    let mut generics = if cur.eat_punct('<') {
        parse_generics(&mut cur, sp)?
    } else {
        Generics::default()
    };
    if cur.is_ident("where") {
        generics.where_preds = parse_where(&mut cur, false);
    }
    let body = if is_enum {
        let (ts, _) = cur.next_group(Delimiter::Brace, "enum body")?;
        ItemBody::Enum(parse_variants(ts, rename_all, &tagging)?)
    } else {
        match cur.peek() {
            Some(TokenTree::Group(g)) if g.delimiter() == Delimiter::Brace => {
                let (ts, _) = cur.next_group(Delimiter::Brace, "struct body")?;
                ItemBody::Struct(Fields::Named(parse_fields(ts, true, rename_all)?))
            }
            Some(TokenTree::Group(g)) if g.delimiter() == Delimiter::Parenthesis => {
                let (ts, gsp) = cur.next_group(Delimiter::Parenthesis, "tuple body")?;
                if cur.is_ident("where") {
                    generics.where_preds = parse_where(&mut cur, true);
                }
                if deny_unknown {
                    bail!(gsp, "`deny_unknown_fields` invalid on tuple structs");
                }
                ItemBody::Struct(Fields::Tuple(parse_fields(ts, false, None)?))
            }
            Some(TokenTree::Punct(p)) if p.as_char() == ';' => {
                cur.next();
                ItemBody::Struct(Fields::Unit)
            }
            _ => bail!(
                cur.span(),
                "expected struct body `{{ ... }}`, `( ... )`, or `;`"
            ),
        }
    };
    Ok(DeriveItem {
        ident,
        deny_unknown,
        container_default,
        tagging,
        generics,
        body,
    })
}

struct Meta {
    key: String,
    sp: Span,
    val: Option<(String, Span)>,
}

fn parse_stury_attrs(cur: &mut Cursor) -> Result<Vec<Meta>, Error> {
    let mut out = Vec::new();
    while cur.eat_punct('#') {
        cur.eat_punct('!');
        let (ts, sp) = cur.next_group(Delimiter::Bracket, "`[...]` attribute")?;
        let mut ic = Cursor::new(ts);
        if !ic.is_ident("stury") {
            continue;
        }
        ic.next();
        let (args, asp) = ic.next_group(Delimiter::Parenthesis, "`#[stury(...)]`")?;
        if ic.peek().is_some() {
            bail!(asp, "unexpected tokens in `#[stury(...)]`");
        }
        let mut ac = Cursor::new(args);
        while ac.peek().is_some() {
            let (key, ksp) = ac.next_ident("attribute key")?;
            let val = if ac.eat_punct('=') {
                let Some(t) = ac.next() else {
                    bail!(ksp, "expected string after `{key}=`");
                };
                let vsp = t.span();
                let TokenTree::Literal(lit) = t else {
                    bail!(vsp, "expected string literal for `{key}`");
                };
                Some((parse_str_lit(&lit.to_string(), vsp)?, vsp))
            } else {
                None
            };
            out.push(Meta { key, sp: ksp, val });
            if ac.peek().is_some() && !ac.eat_punct(',') {
                bail!(sp, "expected `,` between `#[stury(...)]` items");
            }
        }
    }
    Ok(out)
}

fn parse_str_lit(raw: &str, sp: Span) -> Result<String, Error> {
    if let Some(rest) = raw.strip_prefix('r') {
        let n = rest.bytes().take_while(|&b| b == b'#').count();
        return rest[n..]
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix(&format!("\"{}", "#".repeat(n))))
            .map(str::to_owned)
            .ok_or_else(|| Error::new(sp, "expected string literal"));
    }
    let inner = raw
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .ok_or_else(|| Error::new(sp, "expected string literal"))?;
    let (mut out, mut it) = (String::with_capacity(inner.len()), inner.chars());
    while let Some(c) = it.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match it.next() {
            Some('"') => out.push('"'),
            Some('\'') => out.push('\''),
            Some('\\') => out.push('\\'),
            Some('n') => out.push('\n'),
            Some('r') => out.push('\r'),
            Some('t') => out.push('\t'),
            Some('0') => out.push('\0'),
            Some('u') if it.next() == Some('{') => {
                let hex: String = it
                    .by_ref()
                    .take_while(|&x| x != '}')
                    .filter(|&x| x != '_')
                    .collect();
                let Some(cp) = u32::from_str_radix(&hex, 16).ok().and_then(char::from_u32) else {
                    bail!(sp, "invalid \\u{{...}} escape");
                };
                out.push(cp);
            }
            _ => bail!(sp, "unsupported escape in string literal"),
        }
    }
    Ok(out)
}

fn req_str(m: &Meta) -> Result<(&str, Span), Error> {
    m.val
        .as_ref()
        .map(|(s, sp)| (s.as_str(), *sp))
        .ok_or_else(|| Error::new(m.sp, format!("`#[stury({})]` requires `= \"...\"`", m.key)))
}
fn req_flag(m: &Meta) -> Result<(), Error> {
    if let Some((_, sp)) = &m.val {
        bail!(*sp, "`#[stury({})]` takes no value", m.key);
    }
    Ok(())
}
fn check_path(p: &str, sp: Span) -> Result<(), Error> {
    if p.trim().is_empty() || p.parse::<TokenStream>().is_err() {
        bail!(sp, "invalid Rust path `{p}`");
    }
    Ok(())
}

type CAttrs = (Option<RenameRule>, bool, bool, EnumTagging);

fn parse_container_attrs(items: &[Meta], is_enum: bool) -> Result<CAttrs, Error> {
    let (mut ra, mut deny, mut def, mut tag, mut content, mut untag) =
        (None, false, false, None, None, None);
    for m in items {
        match m.key.as_str() {
            "rename" => {
                let _ = req_str(m)?;
            }
            "rename_all" => {
                let (v, sp) = req_str(m)?;
                ra = Some(RenameRule::parse(v, sp)?);
            }
            "deny_unknown_fields" => {
                req_flag(m)?;
                deny = true;
            }
            "default" => {
                req_flag(m)?;
                def = true;
            }
            "tag" => {
                let (v, sp) = req_str(m)?;
                tag = Some((v.to_owned(), sp));
            }
            "content" => {
                let (v, sp) = req_str(m)?;
                content = Some((v.to_owned(), sp));
            }
            "untagged" => {
                req_flag(m)?;
                untag = Some(m.sp);
            }
            o => bail!(m.sp, "unknown container attribute `{o}`"),
        }
    }
    if !is_enum {
        if let Some((_, sp)) = tag.as_ref().or(content.as_ref()) {
            bail!(*sp, "`tag`/`content` only valid on enums");
        }
        if let Some(sp) = untag {
            bail!(sp, "`untagged` only valid on enums");
        }
    }
    let tagging = match (tag, content, untag) {
        (None, None, None) => EnumTagging::External,
        (None, None, Some(_)) => EnumTagging::Untagged,
        (Some((t, _)), None, None) => EnumTagging::Internal { tag: t },
        (Some((t, _)), Some((c, _)), None) => EnumTagging::Adjacent { tag: t, content: c },
        (None, Some((_, sp)), _) => bail!(sp, "`content` requires `tag`"),
        (_, _, Some(sp)) => bail!(sp, "`untagged` conflicts with `tag`/`content`"),
    };
    Ok((ra, deny, def, tagging))
}

fn step_angle(tok: &TokenTree, angle: &mut usize, dash: &mut bool) {
    match tok {
        TokenTree::Punct(p) if p.as_char() == '<' => {
            *angle += 1;
            *dash = false;
        }
        TokenTree::Punct(p) if p.as_char() == '>' && !*dash => {
            *angle = angle.saturating_sub(1);
            *dash = false;
        }
        TokenTree::Punct(p) => *dash = p.as_char() == '-',
        _ => *dash = false,
    }
}

fn split_commas(toks: &[TokenTree]) -> Vec<&[TokenTree]> {
    let (mut out, mut st, mut a, mut d) = (Vec::new(), 0, 0, false);
    for (i, t) in toks.iter().enumerate() {
        if a == 0 && matches!(t, TokenTree::Punct(p) if p.as_char() == ',') {
            out.push(&toks[st..i]);
            st = i + 1;
            d = false;
        } else {
            step_angle(t, &mut a, &mut d);
        }
    }
    if st < toks.len() {
        out.push(&toks[st..]);
    }
    out
}

fn toks_str(toks: &[TokenTree]) -> String {
    let mut ts = TokenStream::new();
    ts.extend(toks.iter().cloned());
    ts.to_string()
}

fn parse_generics(cur: &mut Cursor, sp: Span) -> Result<Generics, Error> {
    let (mut depth, mut dash, mut inner) = (1usize, false, Vec::new());
    while let Some(t) = cur.next() {
        step_angle(&t, &mut depth, &mut dash);
        if depth == 0 {
            break;
        }
        inner.push(t);
    }
    if depth != 0 {
        bail!(sp, "unclosed `<` in generics");
    }
    let mut params = Vec::new();
    for chunk in split_commas(&inner) {
        let mut i = 0;
        while i + 1 < chunk.len() && matches!(&chunk[i], TokenTree::Punct(p) if p.as_char() == '#')
        {
            i += 2;
        }
        let s = &chunk[i..];
        if s.is_empty() {
            continue;
        }
        let (mut a, mut d, mut eq) = (0, false, s.len());
        for (j, t) in s.iter().enumerate() {
            if a == 0 && matches!(t, TokenTree::Punct(p) if p.as_char() == '=') {
                eq = j;
                break;
            }
            step_angle(t, &mut a, &mut d);
        }
        let decl = toks_str(&s[..eq]);
        let (kind, name) = match &s[0] {
            TokenTree::Punct(p) if p.as_char() == '\'' => match s.get(1) {
                Some(TokenTree::Ident(id)) => (ParamKind::Lifetime, format!("'{id}")),
                _ => bail!(s[0].span(), "expected lifetime name"),
            },
            TokenTree::Ident(id) if id.to_string() == "const" => match s.get(1) {
                Some(TokenTree::Ident(cid)) => (ParamKind::Const, cid.to_string()),
                _ => bail!(s[0].span(), "expected const generic name"),
            },
            TokenTree::Ident(id) => (ParamKind::Type, id.to_string()),
            other => bail!(other.span(), "unexpected generic parameter"),
        };
        params.push(GenericParam { kind, name, decl });
    }
    Ok(Generics {
        params,
        where_preds: Vec::new(),
    })
}

fn parse_where(cur: &mut Cursor, semi_only: bool) -> Vec<String> {
    cur.next();
    let mut toks = Vec::new();
    while let Some(t) = cur.peek() {
        match t {
            TokenTree::Punct(p) if p.as_char() == ';' => break,
            TokenTree::Group(g) if !semi_only && g.delimiter() == Delimiter::Brace => break,
            _ => toks.push(cur.next().unwrap()),
        }
    }
    split_commas(&toks)
        .into_iter()
        .map(toks_str)
        .filter(|s| !s.trim().is_empty())
        .collect()
}

fn skip_until_comma(cur: &mut Cursor) {
    let (mut a, mut d) = (0, false);
    while let Some(t) = cur.next() {
        if a == 0 && matches!(&t, TokenTree::Punct(p) if p.as_char() == ',') {
            break;
        }
        step_angle(&t, &mut a, &mut d);
    }
}

fn parse_fields(
    ts: TokenStream,
    named: bool,
    rule: Option<RenameRule>,
) -> Result<Vec<Field>, Error> {
    let (mut cur, mut out) = (Cursor::new(ts), Vec::new());
    while cur.peek().is_some() {
        let raw = parse_stury_attrs(&mut cur)?;
        if cur.peek().is_none() {
            break;
        }
        cur.skip_vis();
        let ident = if named {
            let (id, _) = cur.next_ident("field name")?;
            if !cur.eat_punct(':') {
                bail!(cur.span(), "expected `:`");
            }
            Some(id)
        } else {
            None
        };
        skip_until_comma(&mut cur);
        let (mut rename, mut default, mut skip, mut skip_if, mut flatten, mut fsp) =
            (None, DefaultSpec::None, false, None, false, None);
        for m in &raw {
            match m.key.as_str() {
                "rename" => rename = Some(req_str(m)?.0.to_owned()),
                "default" => match &m.val {
                    None => default = DefaultSpec::Default,
                    Some((v, sp)) => {
                        check_path(v, *sp)?;
                        default = DefaultSpec::FnPath(v.clone());
                    }
                },
                "skip" => {
                    req_flag(m)?;
                    skip = true;
                }
                "skip_serializing_if" => {
                    let (v, sp) = req_str(m)?;
                    check_path(v, sp)?;
                    skip_if = Some(v.to_owned());
                }
                "flatten" => {
                    req_flag(m)?;
                    if !named {
                        bail!(m.sp, "`flatten` only valid on named fields");
                    }
                    flatten = true;
                    fsp = Some(m.sp);
                }
                "borrow" => {
                    if let Some((v, sp)) = &m.val
                        && !v.trim().starts_with('\'')
                    {
                        bail!(*sp, "`borrow` lifetime must start with `'`");
                    }
                }
                o => bail!(m.sp, "unknown field attribute `{o}`"),
            }
        }
        if flatten && rename.is_some() {
            bail!(
                fsp.unwrap_or_else(Span::call_site),
                "`flatten` conflicts with `rename`"
            );
        }
        let wn = ident
            .as_deref()
            .map_or_else(String::new, |id| wire_name(id, rename.as_deref(), rule));
        out.push(Field {
            ident,
            wire_name: wn,
            default,
            skip,
            skip_if,
            flatten,
        });
    }
    Ok(out)
}

fn parse_variants(
    ts: TokenStream,
    rule: Option<RenameRule>,
    tagging: &EnumTagging,
) -> Result<Vec<Variant>, Error> {
    let (mut cur, mut out) = (Cursor::new(ts), Vec::new());
    while cur.peek().is_some() {
        let raw = parse_stury_attrs(&mut cur)?;
        if cur.peek().is_none() {
            break;
        }
        let (ident, sp) = cur.next_ident("enum variant")?;
        let (mut rename, mut ra, mut skip) = (None, None, false);
        for m in &raw {
            match m.key.as_str() {
                "rename" => rename = Some(req_str(m)?.0.to_owned()),
                "rename_all" => {
                    let (v, vsp) = req_str(m)?;
                    ra = Some(RenameRule::parse(v, vsp)?);
                }
                "skip" => {
                    req_flag(m)?;
                    skip = true;
                }
                o => bail!(m.sp, "unknown variant attribute `{o}`"),
            }
        }
        let fields = match cur.peek() {
            Some(TokenTree::Group(g)) if g.delimiter() == Delimiter::Brace => {
                let (bts, _) = cur.next_group(Delimiter::Brace, "struct variant")?;
                Fields::Named(parse_fields(bts, true, ra)?)
            }
            Some(TokenTree::Group(g)) if g.delimiter() == Delimiter::Parenthesis => {
                let (pts, _) = cur.next_group(Delimiter::Parenthesis, "tuple variant")?;
                let tf = parse_fields(pts, false, None)?;
                if matches!(tagging, EnumTagging::Internal { .. })
                    && tf.iter().filter(|f| !f.skip).count() != 1
                {
                    bail!(
                        sp,
                        "internally tagged enums do not support multi-field tuple variants"
                    );
                }
                Fields::Tuple(tf)
            }
            _ => Fields::Unit,
        };
        if cur.eat_punct('=') {
            skip_until_comma(&mut cur);
        } else {
            cur.eat_punct(',');
        }
        let wn = wire_name(&ident, rename.as_deref(), rule);
        out.push(Variant {
            ident,
            wire_name: wn,
            skip,
            fields,
        });
    }
    Ok(out)
}
