//! SQL DDL (`CREATE TABLE` / folded `ALTER TABLE`) and native `.sty` columnar metadata loaders
//! (`#![no_std] + alloc`, `#![forbid(unsafe_code)]`, zero dependency on `query-core`).

#![forbid(unsafe_code)]

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

#[cfg(feature = "fmt-sty")]
use super::ir::ArraySpec;
use super::ir::{
    BinSpec, BinaryEncoding, Decimal128, NodeKind, NodeMeta, NumSpec, ObjectSpec, POW10_U128,
    PropEntry, RegexDialect, SchemaDoc, SchemaLiteral, SchemaNode, SchemaNodeId, SchemaType,
    StrSpec, StringFormat, WhiteSpaceMode, node_flags, normalize_pattern,
};
use super::{SchemaDialect, SchemaError, SchemaLoadOptions};

const MAX_CHECK_DEPTH: usize = 128;

fn ddl_syn(offset: usize, msg: impl Into<String>) -> SchemaError {
    SchemaError::Syntax {
        dialect: SchemaDialect::SqlDdl,
        offset,
        message: msg.into(),
    }
}
fn read_quoted(
    sql: &str,
    i: &mut usize,
    end_b: u8,
    start: usize,
    err_msg: &'static str,
) -> Result<String, SchemaError> {
    let bytes = sql.as_bytes();
    *i += 1;
    let mut out = String::new();
    while *i < bytes.len() {
        if bytes[*i] == end_b && bytes.get(*i + 1) == Some(&end_b) {
            out.push(end_b as char);
            *i += 2;
        } else if bytes[*i] == end_b {
            *i += 1;
            return Ok(out);
        } else {
            let ch = sql[*i..].chars().next().unwrap();
            out.push(ch);
            *i += ch.len_utf8();
        }
    }
    Err(ddl_syn(start, err_msg))
}
#[derive(Clone, PartialEq, Eq, Debug)]
enum Tok {
    Ident(String),
    Str(String),
    Num(String),
    LParen,
    RParen,
    Comma,
    Semi,
    Dot,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Plus,
    Minus,
    Other(char),
}
#[derive(Clone, Debug)]
struct SpannedTok {
    tok: Tok,
    offset: usize,
}
fn tokenize_sql(sql: &str) -> Result<Vec<SpannedTok>, SchemaError> {
    let (bytes, mut i, mut out) = (sql.as_bytes(), 0usize, Vec::new());
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'-' && bytes.get(i + 1) == Some(&b'-') {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'/' && bytes.get(i + 1) == Some(&b'*') {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        let start = i;
        let tok = if b == b'\'' {
            Tok::Str(read_quoted(
                sql,
                &mut i,
                b'\'',
                start,
                "unterminated SQL string literal",
            )?)
        } else if matches!(b, b'"' | b'`' | b'[') {
            let end_b = if b == b'[' { b']' } else { b };
            Tok::Ident(read_quoted(
                sql,
                &mut i,
                end_b,
                start,
                "unterminated quoted SQL identifier",
            )?)
        } else if b.is_ascii_digit() {
            let skip_digs = |idx: &mut usize| {
                while bytes.get(*idx).is_some_and(u8::is_ascii_digit) {
                    *idx += 1;
                }
            };
            skip_digs(&mut i);
            if bytes.get(i) == Some(&b'.') && bytes.get(i + 1).is_some_and(u8::is_ascii_digit) {
                i += 1;
                skip_digs(&mut i);
            }
            if matches!(bytes.get(i), Some(b'e' | b'E')) {
                let save = i;
                i += 1 + usize::from(matches!(bytes.get(i + 1), Some(b'+' | b'-')));
                if bytes.get(i).is_some_and(u8::is_ascii_digit) {
                    skip_digs(&mut i);
                } else {
                    i = save;
                }
            }
            Tok::Num(String::from(&sql[start..i]))
        } else if b.is_ascii_alphabetic() || b == b'_' {
            while bytes
                .get(i)
                .is_some_and(|c| c.is_ascii_alphanumeric() || *c == b'_')
            {
                i += 1;
            }
            Tok::Ident(String::from(&sql[start..i]))
        } else {
            let (t, adv) = match (b, bytes.get(i + 1).copied()) {
                (b'(', _) => (Tok::LParen, 1),
                (b')', _) => (Tok::RParen, 1),
                (b',', _) => (Tok::Comma, 1),
                (b';', _) => (Tok::Semi, 1),
                (b'.', _) => (Tok::Dot, 1),
                (b'+', _) => (Tok::Plus, 1),
                (b'-', _) => (Tok::Minus, 1),
                (b'=', _) => (Tok::Eq, 1),
                (b'!', Some(b'=')) | (b'<', Some(b'>')) => (Tok::Ne, 2),
                (b'<', Some(b'=')) => (Tok::Le, 2),
                (b'<', _) => (Tok::Lt, 1),
                (b'>', Some(b'=')) => (Tok::Ge, 2),
                (b'>', _) => (Tok::Gt, 1),
                _ => {
                    let ch = sql[i..].chars().next().unwrap();
                    (Tok::Other(ch), ch.len_utf8())
                }
            };
            i += adv;
            t
        };
        out.push(SpannedTok { tok, offset: start });
    }
    Ok(out)
}
#[derive(Clone, Debug)]
enum SqlType {
    Bool,
    TinyInt,
    SmallInt,
    Int,
    BigInt,
    Float,
    Numeric(Option<u8>, Option<u8>),
    Char(Option<u32>),
    Text,
    Binary(Option<u32>),
    Date,
    Time,
    Timestamp,
    Uuid,
    Json,
}
#[derive(Clone, Debug)]
struct ColDef {
    name: String,
    sql_type: SqlType,
    not_null: bool,
    primary_key: bool,
    unique: bool,
    has_default: bool,
    checks: Vec<(String, Vec<SpannedTok>)>,
}
#[derive(Clone, Debug)]
struct TableDef {
    name: String,
    columns: Vec<ColDef>,
    table_checks: Vec<(String, Vec<SpannedTok>)>,
}
struct TokCursor<'a> {
    toks: &'a [SpannedTok],
    pos: usize,
}
impl<'a> TokCursor<'a> {
    fn new(toks: &'a [SpannedTok]) -> Self {
        Self { toks, pos: 0 }
    }
    fn peek(&self) -> Option<&'a Tok> {
        self.toks.get(self.pos).map(|t| &t.tok)
    }
    fn is_kw(&self, kw: &str) -> bool {
        matches!(self.peek(), Some(Tok::Ident(s)) if s.eq_ignore_ascii_case(kw))
    }
    fn eat_kw(&mut self, kw: &str) -> bool {
        self.eat_kws(&[kw])
    }
    fn eat_kws(&mut self, kws: &[&str]) -> bool {
        let ok = kws.iter().enumerate().all(|(i, kw)| {
            matches!(self.toks.get(self.pos + i), Some(SpannedTok { tok: Tok::Ident(s), .. }) if s.eq_ignore_ascii_case(kw))
        });
        if ok {
            self.pos += kws.len();
        }
        ok
    }
}
struct DdlParser<'a> {
    sql: &'a str,
    cur: TokCursor<'a>,
}

impl DdlParser<'_> {
    fn peek(&self) -> Option<&Tok> {
        self.cur.peek()
    }
    fn off(&self) -> usize {
        self.cur
            .toks
            .get(self.cur.pos)
            .map_or(self.sql.len(), |t| t.offset)
    }
    fn is_kw(&self, kw: &str) -> bool {
        self.cur.is_kw(kw)
    }
    fn eat_kw(&mut self, kw: &str) -> bool {
        self.cur.eat_kw(kw)
    }
    fn eat_kws(&mut self, kws: &[&str]) -> bool {
        self.cur.eat_kws(kws)
    }
    fn expect_ident(&mut self) -> Result<String, SchemaError> {
        match self.cur.toks.get(self.cur.pos) {
            Some(SpannedTok {
                tok: Tok::Ident(s), ..
            }) => {
                let r = s.clone();
                self.cur.pos += 1;
                Ok(r)
            }
            _ => Err(ddl_syn(self.off(), "expected SQL identifier")),
        }
    }
    fn parse_table_name(&mut self) -> Result<String, SchemaError> {
        let mut name = self.expect_ident()?;
        while self.peek() == Some(&Tok::Dot) {
            self.cur.pos += 1;
            name = self.expect_ident()?;
        }
        Ok(name)
    }
    fn parse_paren_tokens(&mut self) -> Result<(String, Vec<SpannedTok>), SchemaError> {
        if self.peek() != Some(&Tok::LParen) {
            return Err(ddl_syn(self.off(), "expected '('"));
        }
        let open_off = self.off();
        self.cur.pos += 1;
        let (mut depth, mut inner) = (1usize, Vec::new());
        while self.cur.pos < self.cur.toks.len() {
            let t = &self.cur.toks[self.cur.pos];
            if t.tok == Tok::LParen {
                depth += 1;
            } else if t.tok == Tok::RParen {
                depth -= 1;
                if depth == 0 {
                    let close_off = t.offset;
                    self.cur.pos += 1;
                    return Ok((
                        String::from(self.sql.get(open_off + 1..close_off).unwrap_or("").trim()),
                        inner,
                    ));
                }
            }
            inner.push(t.clone());
            self.cur.pos += 1;
        }
        Err(ddl_syn(open_off, "unclosed '(' in SQL DDL"))
    }
    fn parse_opt_type_args(&mut self) -> Result<Option<Vec<SpannedTok>>, SchemaError> {
        if self.peek() != Some(&Tok::LParen) {
            return Ok(None);
        }
        Ok(Some(self.parse_paren_tokens()?.1))
    }
    fn parse_sql_type(&mut self) -> Result<SqlType, SchemaError> {
        let up = self.expect_ident()?.to_ascii_uppercase();
        if up == "DOUBLE" {
            let _ = self.eat_kw("PRECISION");
            return Ok(SqlType::Float);
        }
        if up == "CHARACTER" {
            let _ = self.eat_kw("VARYING");
            let len = self
                .parse_opt_type_args()?
                .and_then(|v| parse_u32_tok(v.first()));
            return Ok(SqlType::Char(len));
        }
        let args = self.parse_opt_type_args()?;
        let (a, b) = match args.as_deref() {
            None => (None, None),
            Some(v) => (
                parse_u32_tok(v.first()),
                v.get(1)
                    .is_some_and(|t| t.tok == Tok::Comma)
                    .then(|| parse_u32_tok(v.get(2)))
                    .flatten(),
            ),
        };
        if matches!(
            up.as_str(),
            "TIME" | "TIMESTAMP" | "TIMESTAMPTZ" | "DATETIME"
        ) && (self.eat_kw("WITH") || self.eat_kw("WITHOUT"))
        {
            let _ = self.eat_kws(&["TIME", "ZONE"]);
        }
        Ok(match up.as_str() {
            "BOOL" | "BOOLEAN" => SqlType::Bool,
            "TINYINT" | "INT1" => SqlType::TinyInt,
            "SMALLINT" | "INT2" => SqlType::SmallInt,
            "INT" | "INTEGER" | "INT4" | "SERIAL" => SqlType::Int,
            "BIGINT" | "INT8" | "BIGSERIAL" => SqlType::BigInt,
            "REAL" | "FLOAT" | "FLOAT4" | "FLOAT8" => SqlType::Float,
            "NUMERIC" | "DECIMAL" | "DEC" => {
                if let Some(ref raw_args) = args {
                    let valid_len = raw_args.len() == 1
                        || (raw_args.len() == 3 && raw_args[1].tok == Tok::Comma);
                    if !valid_len || a.is_none() || (raw_args.len() == 3 && b.is_none()) {
                        return Err(SchemaError::InvalidSchema {
                            path: up,
                            message: String::from(
                                "NUMERIC/DECIMAL requires non-negative integer precision and scale",
                            ),
                        });
                    }
                    let p = a.unwrap();
                    if p == 0 || p > 38 {
                        return Err(SchemaError::InvalidSchema {
                            path: up,
                            message: format!(
                                "NUMERIC precision `{p}` out of supported range 1..=38"
                            ),
                        });
                    }
                    if let Some(s) = b
                        && s > p
                    {
                        return Err(SchemaError::InvalidSchema {
                            path: up,
                            message: format!("NUMERIC scale `{s}` exceeds precision `{p}`"),
                        });
                    }
                    SqlType::Numeric(Some(p as u8), b.map(|v| v as u8))
                } else {
                    SqlType::Numeric(None, None)
                }
            }
            "CHAR" | "NCHAR" | "VARCHAR" | "NVARCHAR" => SqlType::Char(a),
            "BYTEA" | "BLOB" | "BINARY" | "VARBINARY" => SqlType::Binary(a),
            "DATE" => SqlType::Date,
            "TIME" => SqlType::Time,
            "TIMESTAMP" | "TIMESTAMPTZ" | "DATETIME" => SqlType::Timestamp,
            "UUID" => SqlType::Uuid,
            "JSON" | "JSONB" => SqlType::Json,
            _ => SqlType::Text,
        })
    }
    fn parse_col_def(&mut self) -> Result<ColDef, SchemaError> {
        let mut col = ColDef {
            name: self.expect_ident()?,
            sql_type: self.parse_sql_type()?,
            not_null: false,
            primary_key: false,
            unique: false,
            has_default: false,
            checks: Vec::new(),
        };
        while self
            .peek()
            .is_some_and(|t| !matches!(t, Tok::Comma | Tok::RParen | Tok::Semi))
        {
            if self.eat_kw("CONSTRAINT") {
                let _ = self.expect_ident()?;
            } else if self.eat_kws(&["NOT", "NULL"]) {
                col.not_null = true;
            } else if self.eat_kw("NULL") {
                col.not_null = false;
            } else if self.eat_kws(&["PRIMARY", "KEY"]) {
                col.primary_key = true;
                col.not_null = true;
            } else if self.eat_kw("UNIQUE") {
                col.unique = true;
            } else if self.eat_kw("DEFAULT") {
                col.has_default = true;
                self.skip_default_expr()?;
            } else if self.eat_kw("CHECK") {
                col.checks.push(self.parse_paren_tokens()?);
            } else if self.eat_kw("REFERENCES") {
                let _ = self.parse_table_name()?;
                if self.peek() == Some(&Tok::LParen) {
                    let _ = self.parse_paren_tokens()?;
                }
                while self.eat_kw("ON") {
                    let _ = self.expect_ident();
                    let _ = self.expect_ident();
                    if self.is_kw("NULL") || self.is_kw("DEFAULT") || self.is_kw("ACTION") {
                        self.cur.pos += 1;
                    }
                }
            } else {
                self.cur.pos += 1;
                if self.peek() == Some(&Tok::LParen) {
                    let _ = self.parse_paren_tokens()?;
                }
            }
        }
        Ok(col)
    }
    fn skip_default_expr(&mut self) -> Result<(), SchemaError> {
        if self.peek() == Some(&Tok::LParen) {
            let _ = self.parse_paren_tokens()?;
            return Ok(());
        }
        if matches!(self.peek(), Some(Tok::Plus | Tok::Minus)) {
            self.cur.pos += 1;
        }
        if self.cur.pos < self.cur.toks.len() {
            self.cur.pos += 1;
            if self.peek() == Some(&Tok::LParen) {
                let _ = self.parse_paren_tokens()?;
            }
        }
        Ok(())
    }
    fn parse_all_tables(&mut self) -> Result<Vec<TableDef>, SchemaError> {
        let (mut tables, mut by_name): (Vec<TableDef>, BTreeMap<String, usize>) =
            (Vec::new(), BTreeMap::new());
        while self.cur.pos < self.cur.toks.len() {
            if self.peek() == Some(&Tok::Semi) {
                self.cur.pos += 1;
                continue;
            }
            if self.eat_kw("CREATE") {
                let _ = self.eat_kw("TEMPORARY") || self.eat_kw("TEMP");
                if !self.eat_kw("TABLE") {
                    self.skip_to_semi();
                    continue;
                }
                let _ = self.eat_kws(&["IF", "NOT", "EXISTS"]);
                let name = self.parse_table_name()?;
                if self.peek() != Some(&Tok::LParen) {
                    return Err(ddl_syn(self.off(), "expected '(' after CREATE TABLE name"));
                }
                let open_off = self.off();
                self.cur.pos += 1;
                let mut table = TableDef {
                    name: name.clone(),
                    columns: Vec::new(),
                    table_checks: Vec::new(),
                };
                let mut closed = false;
                while let Some(tok) = self.peek() {
                    if *tok == Tok::RParen {
                        self.cur.pos += 1;
                        closed = true;
                        break;
                    }
                    self.parse_table_item(&mut table)?;
                    if self.peek() == Some(&Tok::Comma) {
                        self.cur.pos += 1;
                    }
                }
                if !closed {
                    return Err(ddl_syn(open_off, "unclosed '(' in CREATE TABLE"));
                }
                self.skip_to_semi();
                by_name.insert(name.to_ascii_lowercase(), tables.len());
                tables.push(table);
            } else if self.eat_kws(&["ALTER", "TABLE"]) {
                let _ = self.eat_kws(&["IF", "EXISTS"]);
                let name = self.parse_table_name()?;
                let Some(&ti) = by_name.get(&name.to_ascii_lowercase()) else {
                    return Err(SchemaError::UnresolvedRef { uri: name });
                };
                loop {
                    self.parse_alter_action(&mut tables[ti])?;
                    if self.peek() == Some(&Tok::Comma) {
                        self.cur.pos += 1;
                    } else {
                        break;
                    }
                }
                self.skip_to_semi();
            } else {
                self.skip_to_semi();
            }
        }
        Ok(tables)
    }
    fn apply_pk(&mut self, table: &mut TableDef) -> Result<(), SchemaError> {
        for t in self.parse_paren_tokens()?.1 {
            if let Tok::Ident(cn) = t.tok
                && let Some(c) = table
                    .columns
                    .iter_mut()
                    .find(|c| c.name.eq_ignore_ascii_case(&cn))
            {
                c.primary_key = true;
                c.not_null = true;
            }
        }
        Ok(())
    }
    fn apply_unique(&mut self, table: &mut TableDef) -> Result<(), SchemaError> {
        if self.peek() == Some(&Tok::LParen) {
            let ids: Vec<_> = self
                .parse_paren_tokens()?
                .1
                .into_iter()
                .filter_map(|t| match t.tok {
                    Tok::Ident(s) => Some(s),
                    _ => None,
                })
                .collect();
            if ids.len() == 1
                && let Some(c) = table
                    .columns
                    .iter_mut()
                    .find(|c| c.name.eq_ignore_ascii_case(&ids[0]))
            {
                c.unique = true;
            }
        }
        Ok(())
    }
    fn skip_fk_tail(&mut self, stop_rparen: bool) -> Result<(), SchemaError> {
        if self.peek() == Some(&Tok::LParen) {
            let _ = self.parse_paren_tokens()?;
        }
        while self.peek().is_some_and(|t| {
            !(matches!(t, Tok::Comma | Tok::Semi) || stop_rparen && *t == Tok::RParen)
        }) {
            if self.peek() == Some(&Tok::LParen) {
                let _ = self.parse_paren_tokens()?;
            } else {
                self.cur.pos += 1;
            }
        }
        Ok(())
    }
    fn parse_table_item(&mut self, table: &mut TableDef) -> Result<(), SchemaError> {
        let save = self.cur.pos;
        if self.eat_kw("CONSTRAINT") {
            let _ = self.expect_ident()?;
        }
        if self.eat_kws(&["PRIMARY", "KEY"]) {
            return self.apply_pk(table);
        }
        if self.eat_kw("UNIQUE") {
            return self.apply_unique(table);
        }
        if self.eat_kw("CHECK") {
            table.table_checks.push(self.parse_paren_tokens()?);
            return Ok(());
        }
        if self.eat_kws(&["FOREIGN", "KEY"]) {
            return self.skip_fk_tail(true);
        }
        self.cur.pos = save;
        table.columns.push(self.parse_col_def()?);
        Ok(())
    }
    fn parse_alter_action(&mut self, table: &mut TableDef) -> Result<(), SchemaError> {
        if self.eat_kw("ADD") {
            if self.eat_kw("CONSTRAINT") {
                let _ = self.expect_ident()?;
            }
            if self.eat_kw("CHECK") {
                table.table_checks.push(self.parse_paren_tokens()?);
                return Ok(());
            }
            if self.eat_kws(&["PRIMARY", "KEY"]) {
                return self.apply_pk(table);
            }
            if self.eat_kw("UNIQUE") {
                return self.apply_unique(table);
            }
            if self.eat_kws(&["FOREIGN", "KEY"]) {
                return self.skip_fk_tail(false);
            }
            let _ = self.eat_kw("COLUMN");
            let if_not_exists = self.eat_kws(&["IF", "NOT", "EXISTS"]);
            let col = self.parse_col_def()?;
            if !(if_not_exists
                && table
                    .columns
                    .iter()
                    .any(|c| c.name.eq_ignore_ascii_case(&col.name)))
            {
                table.columns.push(col);
            }
        } else if self.eat_kw("DROP") {
            if self.eat_kw("COLUMN") || !self.is_kw("CONSTRAINT") {
                let _ = self.eat_kws(&["IF", "EXISTS"]);
                let cn = self.expect_ident()?;
                table.columns.retain(|c| !c.name.eq_ignore_ascii_case(&cn));
            } else {
                self.cur.pos += 1;
                let _ = self.expect_ident();
            }
        } else if self.eat_kw("ALTER") || self.eat_kw("MODIFY") {
            let _ = self.eat_kw("COLUMN");
            let cn = self.expect_ident()?;
            if let Some(col) = table
                .columns
                .iter_mut()
                .find(|c| c.name.eq_ignore_ascii_case(&cn))
            {
                if self.eat_kw("SET") {
                    if self.eat_kws(&["NOT", "NULL"]) {
                        col.not_null = true;
                    } else if self.eat_kw("DEFAULT") {
                        col.has_default = true;
                        self.skip_default_expr()?;
                    } else if self.eat_kws(&["DATA", "TYPE"]) {
                        col.sql_type = self.parse_sql_type()?;
                    }
                } else if self.eat_kw("DROP") {
                    if self.eat_kws(&["NOT", "NULL"]) {
                        col.not_null = false;
                    } else if self.eat_kw("DEFAULT") {
                        col.has_default = false;
                    }
                } else if self.eat_kw("TYPE") {
                    col.sql_type = self.parse_sql_type()?;
                }
            }
        } else {
            while self
                .peek()
                .is_some_and(|t| !matches!(t, Tok::Comma | Tok::Semi))
            {
                self.cur.pos += 1;
            }
        }
        Ok(())
    }
    fn skip_to_semi(&mut self) {
        while let Some(tok) = self.peek() {
            let semi = *tok == Tok::Semi;
            self.cur.pos += 1;
            if semi {
                break;
            }
        }
    }
}
fn parse_u32_tok(tok: Option<&SpannedTok>) -> Option<u32> {
    match &tok?.tok {
        Tok::Num(n) => n.parse::<u32>().ok(),
        _ => None,
    }
}
/// Parses SQL DDL (`CREATE TABLE` + folded `ALTER TABLE` statements) and returns a compiled [`SchemaDoc`].
pub fn parse_ddl_schema(sql: &str) -> Result<SchemaDoc, SchemaError> {
    parse_ddl_schema_with_options(sql, &SchemaLoadOptions::default())
}
/// Parses SQL DDL with explicit [`SchemaLoadOptions`] (recursion depth & node caps).
pub fn parse_ddl_schema_with_options(
    sql: &str,
    opts: &SchemaLoadOptions,
) -> Result<SchemaDoc, SchemaError> {
    parse_ddl_tables_with_options(sql, opts)?
        .into_iter()
        .next()
        .map(|(_, d)| d)
        .ok_or_else(|| ddl_syn(0, "no CREATE TABLE statement found in SQL DDL"))
}
/// Parses all tables from SQL DDL (folding `ALTER TABLE` statements) into `(table_name, SchemaDoc)` pairs.
pub fn parse_ddl_tables(sql: &str) -> Result<Vec<(String, SchemaDoc)>, SchemaError> {
    parse_ddl_tables_with_options(sql, &SchemaLoadOptions::default())
}
/// Parses all tables from SQL DDL with explicit [`SchemaLoadOptions`].
pub fn parse_ddl_tables_with_options(
    sql: &str,
    opts: &SchemaLoadOptions,
) -> Result<Vec<(String, SchemaDoc)>, SchemaError> {
    let toks = tokenize_sql(sql)?;
    let mut parser = DdlParser {
        sql,
        cur: TokCursor::new(&toks),
    };
    parser
        .parse_all_tables()?
        .into_iter()
        .map(|t| Ok((t.name.clone(), lower_table_to_schema(&t, opts)?)))
        .collect()
}
fn lower_table_to_schema(
    table: &TableDef,
    opts: &SchemaLoadOptions,
) -> Result<SchemaDoc, SchemaError> {
    let max_depth = opts.max_depth.min(MAX_CHECK_DEPTH);
    let (mut doc, mut obj, mut opaque) = (
        SchemaDoc::new(SchemaDialect::SqlDdl),
        ObjectSpec::default(),
        Vec::new(),
    );
    let mut col_extra: BTreeMap<String, (Vec<SchemaNodeId>, bool)> = BTreeMap::new();
    for (raw, toks) in &table.table_checks {
        match try_lower_check(&mut doc, toks, None, &table.columns, max_depth)? {
            CheckLower::Column(cn, nid, rejects_null) => {
                let e = col_extra.entry(cn.to_ascii_lowercase()).or_default();
                e.0.push(nid);
                e.1 |= rejects_null;
            }
            CheckLower::Opaque => opaque.push(push_opaque_check(&mut doc, raw)?),
        }
    }
    for col in &table.columns {
        if doc.nodes.len() >= opts.max_nodes {
            return Err(SchemaError::LimitExceeded {
                limit: "max_nodes exceeded",
            });
        }
        let mut cs = vec![lower_sql_type(&mut doc, &col.sql_type)?];
        let mut rejects_null = col.not_null;
        for (raw, toks) in &col.checks {
            match try_lower_check(&mut doc, toks, Some(&col.name), &table.columns, max_depth)? {
                CheckLower::Column(_, nid, rn) => {
                    cs.push(nid);
                    rejects_null |= rn;
                }
                CheckLower::Opaque => opaque.push(push_opaque_check(&mut doc, raw)?),
            }
        }
        if let Some((extra, rn)) = col_extra.remove(&col.name.to_ascii_lowercase()) {
            cs.extend(extra);
            rejects_null |= rn;
        }
        let core_ty = if rejects_null {
            SchemaType::ANY_JSON.without(SchemaType::NULL)
        } else {
            SchemaType::ANY_JSON
        };
        let core_id = if cs.len() == 1 {
            cs[0]
        } else {
            doc.push_list_node(NodeKind::AllOf, core_ty, &cs)?
        };
        let col_id = if rejects_null {
            core_id
        } else {
            let nl = doc.push_type(SchemaType::NULL)?;
            doc.push_list_node(NodeKind::AnyOf, SchemaType::ANY_JSON, &[nl, core_id])?
        };
        let fl = if col.primary_key {
            node_flags::PRIMARY_KEY
        } else {
            0
        } | if col.unique {
            node_flags::UNIQUE_COLUMN
        } else {
            0
        };
        doc.nodes[col_id.0 as usize].flags |= fl;
        let sym = doc.intern(&col.name);
        obj.props.push(PropEntry {
            name: sym,
            schema: col_id,
            bit_slot: 0,
        });
        if col.not_null && !col.has_default {
            obj.required.push(sym);
        }
    }
    obj.additional_props = Some(doc.push_false()?);
    let obj_node = doc.push_obj(SchemaType::OBJECT, obj)?;
    let root = if opaque.is_empty() {
        obj_node
    } else {
        opaque.insert(0, obj_node);
        doc.push_list_node(NodeKind::AllOf, SchemaType::OBJECT, &opaque)?
    };
    let t_sym = doc.intern(&table.name);
    doc.meta.insert(
        root,
        NodeMeta {
            name_hint: Some(t_sym),
            ..NodeMeta::default()
        },
    );
    doc.root = root;
    doc.compile()?;
    Ok(doc)
}
fn push_opaque_check(doc: &mut SchemaDoc, raw: &str) -> Result<SchemaNodeId, SchemaError> {
    let sym = doc.intern(raw);
    doc.push_node(SchemaNode::new(
        NodeKind::OpaqueCheck,
        SchemaType::OBJECT,
        sym.0,
        0,
    ))
}
fn push_int_range(
    doc: &mut SchemaDoc,
    ty: SchemaType,
    lo: i128,
    hi: i128,
) -> Result<SchemaNodeId, SchemaError> {
    doc.push_num(
        ty,
        NumSpec {
            min: Some(Decimal128::from_i128(lo)),
            max: Some(Decimal128::from_i128(hi)),
            ..NumSpec::default()
        },
    )
}
fn push_fmt(
    doc: &mut SchemaDoc,
    ty: SchemaType,
    f: StringFormat,
) -> Result<SchemaNodeId, SchemaError> {
    doc.push_str(
        ty,
        StrSpec {
            format: Some(f as u16),
            assert_format: true,
            whitespace: WhiteSpaceMode::Preserve,
            ..StrSpec::default()
        },
    )
}
fn lower_sql_type(doc: &mut SchemaDoc, ty: &SqlType) -> Result<SchemaNodeId, SchemaError> {
    let (s, i) = (SchemaType::STRING, SchemaType::SEMANTIC_INT);
    match *ty {
        SqlType::Bool => doc.push_type(SchemaType::BOOL),
        SqlType::TinyInt => push_int_range(doc, i, i128::from(i8::MIN), i128::from(i8::MAX)),
        SqlType::SmallInt => push_int_range(doc, i, i128::from(i16::MIN), i128::from(i16::MAX)),
        SqlType::Int => push_int_range(doc, i, i128::from(i32::MIN), i128::from(i32::MAX)),
        SqlType::BigInt => push_int_range(doc, i, i128::from(i64::MIN), i128::from(i64::MAX)),
        SqlType::Float => doc.push_type(SchemaType::JSON_NUM),
        SqlType::Numeric(None, None) => doc.push_type(SchemaType::JSON_NUM),
        SqlType::Numeric(p, sc) => {
            doc.push_num(SchemaType::JSON_NUM, numeric_spec(p, sc.unwrap_or(0)))
        }
        SqlType::Char(Some(n)) => doc.push_str(
            s,
            StrSpec {
                max_len_chars: Some(n),
                ..StrSpec::default()
            },
        ),
        SqlType::Char(None) | SqlType::Text => doc.push_type(s),
        SqlType::Binary(max_bytes) => doc.push_bin(
            SchemaType::BINARY,
            BinSpec {
                min_bytes: 0,
                max_bytes,
                encoding: BinaryEncoding::Raw,
            },
        ),
        SqlType::Date => push_fmt(doc, s, StringFormat::Date),
        SqlType::Time => push_fmt(doc, s, StringFormat::Time),
        SqlType::Timestamp => push_fmt(doc, s, StringFormat::DateTime),
        SqlType::Uuid => push_fmt(doc, s, StringFormat::Uuid),
        SqlType::Json => doc.push_true(),
    }
}
fn numeric_spec(precision: Option<u8>, s: u8) -> NumSpec {
    let mut spec = NumSpec {
        multiple_of: Decimal128::new(1, s),
        max_total_digits: precision,
        max_fraction_digits: Some(s),
        ..NumSpec::default()
    };
    if let Some(p) = precision
        && (1..=38).contains(&p)
    {
        let lim = (POW10_U128[usize::from(p)] - 1) as i128;
        spec.min = Decimal128::new(-lim, s);
        spec.max = Decimal128::new(lim, s);
    }
    spec
}
#[derive(Copy, Clone, PartialEq, Eq)]
enum NullEval {
    True,
    False,
    Unknown,
}
impl NullEval {
    const fn not(self) -> Self {
        match self {
            Self::True => Self::False,
            Self::False => Self::True,
            Self::Unknown => Self::Unknown,
        }
    }
    const fn combine(self, other: Self, is_or: bool) -> Self {
        let dom = if is_or { Self::True } else { Self::False };
        let id = if is_or { Self::False } else { Self::True };
        match (self, other) {
            (a, b) if a as u8 == dom as u8 || b as u8 == dom as u8 => dom,
            (a, b) if a as u8 == id as u8 && b as u8 == id as u8 => id,
            _ => Self::Unknown,
        }
    }
}
enum CheckLower {
    Column(String, SchemaNodeId, bool),
    Opaque,
}
struct CheckExprParser<'a> {
    cur: TokCursor<'a>,
    known_cols: &'a [ColDef],
    target_col: Option<String>,
    opaque: bool,
    depth: usize,
    max_depth: usize,
}
type CheckExprResult = Result<Option<(SchemaNodeId, NullEval)>, SchemaError>;

impl CheckExprParser<'_> {
    fn fail(&mut self) -> CheckExprResult {
        self.opaque = true;
        Ok(None)
    }
    fn bind_col(&mut self, name: &str) -> bool {
        let Some(col) = self
            .known_cols
            .iter()
            .find(|c| c.name.eq_ignore_ascii_case(name))
        else {
            self.opaque = true;
            return false;
        };
        match &self.target_col {
            None => {
                self.target_col = Some(col.name.clone());
                true
            }
            Some(prev) if prev.eq_ignore_ascii_case(&col.name) => true,
            Some(_) => {
                self.opaque = true;
                false
            }
        }
    }
    fn parse_binop(
        &mut self,
        doc: &mut SchemaDoc,
        kw: &str,
        kind: NodeKind,
        is_or: bool,
        next: fn(&mut Self, &mut SchemaDoc) -> CheckExprResult,
    ) -> CheckExprResult {
        let Some((first, mut ne)) = next(self, doc)? else {
            return Ok(None);
        };
        let mut items = vec![first];
        while self.cur.eat_kw(kw) {
            let Some((n, rne)) = next(self, doc)? else {
                return Ok(None);
            };
            ne = ne.combine(rne, is_or);
            items.push(n);
        }
        let nid = if items.len() == 1 {
            items[0]
        } else {
            doc.push_list_node(kind, SchemaType::ANY_JSON, &items)?
        };
        Ok(Some((nid, ne)))
    }
    fn parse_or(&mut self, doc: &mut SchemaDoc) -> CheckExprResult {
        self.parse_binop(doc, "OR", NodeKind::AnyOf, true, Self::parse_and)
    }
    fn parse_and(&mut self, doc: &mut SchemaDoc) -> CheckExprResult {
        self.parse_binop(doc, "AND", NodeKind::AllOf, false, Self::parse_not)
    }
    fn parse_not(&mut self, doc: &mut SchemaDoc) -> CheckExprResult {
        if self.depth >= self.max_depth {
            return Err(SchemaError::LimitExceeded {
                limit: "SQL CHECK expression nesting depth",
            });
        }
        if self.cur.eat_kw("NOT") {
            self.depth += 1;
            let res = self.parse_not(doc);
            self.depth -= 1;
            return match res? {
                Some((i, ne)) => Ok(Some((wrap_neg(doc, i, true)?, ne.not()))),
                None => Ok(None),
            };
        }
        if self.cur.peek() == Some(&Tok::LParen) {
            self.cur.pos += 1;
            self.depth += 1;
            let inner = self.parse_or(doc);
            self.depth -= 1;
            let inner = inner?;
            if self.cur.peek() != Some(&Tok::RParen) {
                return self.fail();
            }
            self.cur.pos += 1;
            return Ok(inner);
        }
        self.parse_atom(doc)
    }
    fn parse_lit(&mut self) -> Option<SchemaLiteral> {
        let lit = match self.cur.peek()? {
            Tok::Str(s) => SchemaLiteral::String(s.clone()),
            Tok::Num(n) => SchemaLiteral::Number(Decimal128::from_str_exact(n)?),
            Tok::Minus | Tok::Plus => {
                let neg = self.cur.peek() == Some(&Tok::Minus);
                self.cur.pos += 1;
                let Some(Tok::Num(n)) = self.cur.peek() else {
                    return None;
                };
                let s = if neg { format!("-{n}") } else { n.clone() };
                SchemaLiteral::Number(Decimal128::from_str_exact(&s)?)
            }
            Tok::Ident(s) if s.eq_ignore_ascii_case("TRUE") => SchemaLiteral::Bool(true),
            Tok::Ident(s) if s.eq_ignore_ascii_case("FALSE") => SchemaLiteral::Bool(false),
            Tok::Ident(s) if s.eq_ignore_ascii_case("NULL") => SchemaLiteral::Null,
            _ => return None,
        };
        self.cur.pos += 1;
        Some(lit)
    }
    fn parse_atom(&mut self, doc: &mut SchemaDoc) -> CheckExprResult {
        let Some(Tok::Ident(ident)) = self.cur.peek().cloned() else {
            return self.fail();
        };
        if (ident.eq_ignore_ascii_case("LENGTH") || ident.eq_ignore_ascii_case("CHAR_LENGTH"))
            && self
                .cur
                .toks
                .get(self.cur.pos + 1)
                .is_some_and(|t| t.tok == Tok::LParen)
        {
            self.cur.pos += 2;
            let Some(Tok::Ident(cn)) = self.cur.peek().cloned() else {
                return self.fail();
            };
            self.cur.pos += 1;
            if self.cur.peek() != Some(&Tok::RParen) || !self.bind_col(&cn) {
                return self.fail();
            }
            let op = self.cur.toks.get(self.cur.pos + 1).map(|t| t.tok.clone());
            self.cur.pos += 2;
            let Some(SchemaLiteral::Number(d)) = self.parse_lit().map(|l| match l {
                SchemaLiteral::Number(d) => SchemaLiteral::Number(d.normalize()),
                o => o,
            }) else {
                return self.fail();
            };
            let Ok(n) = u32::try_from(d.mantissa) else {
                return self.fail();
            };
            if d.scale != 0 {
                return self.fail();
            }
            let mut spec = StrSpec::default();
            match op {
                Some(Tok::Ge) => spec.min_len_chars = n,
                Some(Tok::Gt) => spec.min_len_chars = n.saturating_add(1),
                Some(Tok::Le) => spec.max_len_chars = Some(n),
                Some(Tok::Lt) => {
                    if n == 0 {
                        return Ok(Some((doc.push_false()?, NullEval::Unknown)));
                    }
                    spec.max_len_chars = Some(n - 1);
                }
                Some(Tok::Eq) => {
                    spec.min_len_chars = n;
                    spec.max_len_chars = Some(n);
                }
                _ => return self.fail(),
            }
            return Ok(Some((
                doc.push_str(SchemaType::STRING, spec)?,
                NullEval::Unknown,
            )));
        }
        self.cur.pos += 1;
        if !self.bind_col(&ident) {
            return Ok(None);
        }
        if self.cur.eat_kw("IS") {
            let neg = self.cur.eat_kw("NOT");
            if !self.cur.eat_kw("NULL") {
                return self.fail();
            }
            let (ty, ne) = if neg {
                (
                    SchemaType::ANY_JSON.without(SchemaType::NULL),
                    NullEval::False,
                )
            } else {
                (SchemaType::NULL, NullEval::True)
            };
            return Ok(Some((doc.push_type(ty)?, ne)));
        }
        let negated = self.cur.eat_kw("NOT");
        if self.cur.eat_kw("BETWEEN") {
            let (Some(SchemaLiteral::Number(lo)), true, Some(SchemaLiteral::Number(hi))) =
                (self.parse_lit(), self.cur.eat_kw("AND"), self.parse_lit())
            else {
                return self.fail();
            };
            let inner = doc.push_num(
                SchemaType::JSON_NUM,
                NumSpec {
                    min: Some(lo),
                    max: Some(hi),
                    ..NumSpec::default()
                },
            )?;
            return Ok(Some((wrap_neg(doc, inner, negated)?, NullEval::Unknown)));
        }
        if self.cur.eat_kw("IN") {
            if self.cur.peek() != Some(&Tok::LParen) {
                return self.fail();
            }
            self.cur.pos += 1;
            let mut lits = Vec::new();
            while self.cur.peek() != Some(&Tok::RParen) {
                let Some(lit) = self.parse_lit() else {
                    return self.fail();
                };
                lits.push(lit);
                if self.cur.peek() == Some(&Tok::Comma) {
                    self.cur.pos += 1;
                } else {
                    break;
                }
            }
            if self.cur.peek() != Some(&Tok::RParen) {
                return self.fail();
            }
            self.cur.pos += 1;
            let inner = doc.push_enum(SchemaType::ANY_JSON, lits)?;
            return Ok(Some((wrap_neg(doc, inner, negated)?, NullEval::Unknown)));
        }
        let like_rd = if self.cur.eat_kw("LIKE") {
            Some(RegexDialect::SqlLike)
        } else if self.cur.eat_kw("ILIKE") {
            Some(RegexDialect::SqlILike)
        } else if self.cur.eat_kws(&["SIMILAR", "TO"]) {
            Some(RegexDialect::SqlSimilarTo)
        } else {
            None
        };
        if let Some(rd) = like_rd {
            let Some(SchemaLiteral::String(pat_raw)) = self.parse_lit() else {
                return self.fail();
            };
            let esc = if self.cur.eat_kw("ESCAPE") {
                match self.parse_lit() {
                    Some(SchemaLiteral::String(s)) if s.chars().count() == 1 => s.chars().next(),
                    _ => return self.fail(),
                }
            } else {
                None
            };
            let rid = doc.push_regex(normalize_pattern(&pat_raw, rd, esc)?)?;
            let inner = doc.push_str(
                SchemaType::STRING,
                StrSpec {
                    regex_id: Some(rid),
                    ..StrSpec::default()
                },
            )?;
            return Ok(Some((wrap_neg(doc, inner, negated)?, NullEval::Unknown)));
        }
        if negated {
            return self.fail();
        }
        let Some(op @ (Tok::Eq | Tok::Ne | Tok::Lt | Tok::Le | Tok::Gt | Tok::Ge)) =
            self.cur.peek().cloned()
        else {
            return self.fail();
        };
        self.cur.pos += 1;
        let Some(lit) = self.parse_lit() else {
            return self.fail();
        };
        match (&op, lit) {
            (Tok::Eq | Tok::Ne, lit) => {
                let c = doc.push_const(SchemaType::ANY_JSON, lit)?;
                Ok(Some((wrap_neg(doc, c, op == Tok::Ne)?, NullEval::Unknown)))
            }
            (Tok::Lt | Tok::Le | Tok::Gt | Tok::Ge, SchemaLiteral::Number(d)) => {
                let mut spec = NumSpec::default();
                if matches!(op, Tok::Gt | Tok::Ge) {
                    spec.min = Some(d);
                    spec.min_exclusive = op == Tok::Gt;
                } else {
                    spec.max = Some(d);
                    spec.max_exclusive = op == Tok::Lt;
                }
                Ok(Some((
                    doc.push_num(SchemaType::JSON_NUM, spec)?,
                    NullEval::Unknown,
                )))
            }
            _ => self.fail(),
        }
    }
}
fn wrap_neg(
    doc: &mut SchemaDoc,
    inner: SchemaNodeId,
    negated: bool,
) -> Result<SchemaNodeId, SchemaError> {
    if negated {
        doc.push_not(inner)
    } else {
        Ok(inner)
    }
}
fn try_lower_check(
    doc: &mut SchemaDoc,
    toks: &[SpannedTok],
    hint: Option<&str>,
    cols: &[ColDef],
    max_depth: usize,
) -> Result<CheckLower, SchemaError> {
    let snap = (
        doc.nodes.len(),
        doc.node_lists.len(),
        doc.literals.len(),
        doc.literal_sets.len(),
        doc.num_specs.len(),
        doc.str_specs.len(),
        doc.bin_specs.len(),
        doc.regex_specs.len(),
    );
    let mut p = CheckExprParser {
        cur: TokCursor::new(toks),
        known_cols: cols,
        target_col: hint.map(String::from),
        opaque: false,
        depth: 0,
        max_depth,
    };
    let res = p.parse_or(doc)?;
    if !p.opaque
        && p.cur.pos == toks.len()
        && let (Some(col), Some((nid, ne))) = (p.target_col, res)
    {
        return Ok(CheckLower::Column(col, nid, ne == NullEval::False));
    }
    doc.nodes.truncate(snap.0);
    doc.node_lists.truncate(snap.1);
    doc.literals.truncate(snap.2);
    doc.literal_sets.truncate(snap.3);
    doc.num_specs.truncate(snap.4);
    doc.str_specs.truncate(snap.5);
    doc.bin_specs.truncate(snap.6);
    doc.regex_specs.truncate(snap.7);
    Ok(CheckLower::Opaque)
}
/// Converts a `.sty` container's [`StyFileMeta`](crate::formats::sty::StyFileMeta) schema directly into a compiled [`SchemaDoc`].
#[cfg(feature = "fmt-sty")]
pub fn from_sty_meta(meta: &crate::formats::sty::StyFileMeta) -> Result<SchemaDoc, SchemaError> {
    let (names, types) = (meta.column_names(), meta.logical_types());
    let cols: Vec<(&str, crate::model::columnar::LogicalType)> =
        names.iter().map(String::as_str).zip(types).collect();
    from_logical_columns(&cols)
}
/// Converts a list of `(column_name, LogicalType)` pairs into a compiled [`SchemaDoc`].
#[cfg(feature = "fmt-sty")]
pub fn from_logical_columns(
    cols: &[(&str, crate::model::columnar::LogicalType)],
) -> Result<SchemaDoc, SchemaError> {
    let (mut doc, mut obj) = (
        SchemaDoc::new(SchemaDialect::StyMeta),
        ObjectSpec::default(),
    );
    for (name, ty) in cols {
        let sid = lower_logical_type(&mut doc, ty)?;
        let sym = doc.intern(name);
        obj.props.push(PropEntry {
            name: sym,
            schema: sid,
            bit_slot: 0,
        });
    }
    obj.additional_props = Some(doc.push_false()?);
    doc.root = doc.push_obj(SchemaType::OBJECT, obj)?;
    doc.compile()?;
    Ok(doc)
}
#[cfg(feature = "fmt-sty")]
fn lower_logical_type(
    doc: &mut SchemaDoc,
    ty: &crate::model::columnar::LogicalType,
) -> Result<SchemaNodeId, SchemaError> {
    use crate::model::columnar::LogicalType;
    let opt = |t: SchemaType| t.union(SchemaType::NULL);
    let si = opt(SchemaType::SEMANTIC_INT);
    match ty.unwrap_dict() {
        LogicalType::Null => doc.push_type(SchemaType::NULL),
        LogicalType::Bool => doc.push_type(opt(SchemaType::BOOL)),
        LogicalType::Int32 => push_int_range(doc, si, i128::from(i32::MIN), i128::from(i32::MAX)),
        LogicalType::Int64 => push_int_range(doc, si, i128::from(i64::MIN), i128::from(i64::MAX)),
        LogicalType::UInt64 => push_int_range(doc, si, 0, i128::from(u64::MAX)),
        LogicalType::Float64 => doc.push_type(opt(SchemaType::JSON_NUM)),
        LogicalType::Decimal { precision, scale } => {
            let s = u8::try_from((*scale).max(0)).unwrap_or(0).min(38);
            doc.push_num(opt(SchemaType::JSON_NUM), numeric_spec(Some(*precision), s))
        }
        LogicalType::Date32 => push_fmt(doc, opt(SchemaType::STRING), StringFormat::Date),
        LogicalType::Timestamp64 { .. } => {
            push_fmt(doc, opt(SchemaType::STRING), StringFormat::DateTime)
        }
        LogicalType::Utf8 => doc.push_type(opt(SchemaType::STRING)),
        LogicalType::Binary => doc.push_type(opt(SchemaType::BINARY)),
        LogicalType::List(elem) => {
            let elem_id = lower_logical_type(doc, elem)?;
            doc.push_arr(
                opt(SchemaType::ARRAY),
                ArraySpec {
                    items: Some(elem_id),
                    ..ArraySpec::default()
                },
                0,
            )
        }
        LogicalType::Struct(fields) => {
            let mut obj = ObjectSpec::default();
            for (fname, fty) in fields.iter() {
                let schema = lower_logical_type(doc, fty)?;
                let name = doc.intern(fname);
                obj.props.push(PropEntry {
                    name,
                    schema,
                    bit_slot: 0,
                });
            }
            obj.additional_props = Some(doc.push_false()?);
            doc.push_obj(opt(SchemaType::OBJECT), obj)
        }
        _ => doc.push_true(),
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::schema::{Constraint, ExecTier};

    #[test]
    fn sql_ddl_create_alter_numeric_and_checks() {
        let sql = r#"
            CREATE TABLE orders (
                id BIGINT PRIMARY KEY,
                amount NUMERIC(10, 2) NOT NULL CHECK (amount >= 0 AND amount <= 999999.99),
                status VARCHAR(16) NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'paid', 'void')),
                code VARCHAR(32) CHECK (code LIKE 'ORD_%' AND LENGTH(code) >= 5),
                score INT CHECK (score BETWEEN 1 AND 100),
                obsolete TEXT,
                start_day INT NOT NULL,
                end_day INT NOT NULL,
                CHECK (end_day >= start_day)
            );
            ALTER TABLE orders ADD COLUMN email VARCHAR(128) NOT NULL UNIQUE;
            ALTER TABLE orders ALTER COLUMN code SET NOT NULL;
            ALTER TABLE orders DROP COLUMN obsolete;
        "#;
        let doc = parse_ddl_schema(sql).unwrap();
        assert_eq!(doc.dialect, SchemaDialect::SqlDdl);
        let Constraint::AllOf(parts) = doc.constraint(doc.root) else {
            panic!("expected AllOf");
        };
        assert_eq!(parts.len(), 2);
        assert!(matches!(
            doc.constraint(parts[1]),
            Constraint::OpaqueCheck { .. }
        ));
        let Constraint::Object(obj) = doc.constraint(parts[0]) else {
            panic!("expected Object");
        };
        assert!(doc.symbols.lookup("obsolete").is_none());
        assert_eq!(obj.required.len(), 6);
        assert!(
            !obj.required
                .contains(&doc.symbols.lookup("status").unwrap())
        );
        let amount_id = obj
            .find_prop(doc.symbols.lookup("amount").unwrap())
            .unwrap()
            .schema;
        assert_eq!(doc.node_tier(amount_id), ExecTier::Tier1Stream);
        let Constraint::Numeric(ns) = doc.constraint(amount_id) else {
            panic!("expected Numeric");
        };
        assert_eq!(ns.min, Some(Decimal128::ZERO));
        assert_eq!(ns.max_total_digits, Some(10));
        assert_eq!(ns.max_fraction_digits, Some(2));
        assert_eq!(ns.multiple_of, Decimal128::new(1, 2));
    }

    #[test]
    fn deep_check_expression_hits_depth_limit_without_overflow_p0_2() {
        let deep_not = format!(
            "CREATE TABLE t (x INT CHECK ({}x > 0));",
            "NOT ".repeat(300)
        );
        assert!(matches!(
            parse_ddl_schema(&deep_not),
            Err(SchemaError::LimitExceeded { .. })
        ));
        let deep_paren = format!(
            "CREATE TABLE t (x INT CHECK ({}x > 0{}));",
            "(".repeat(300),
            ")".repeat(300)
        );
        assert!(matches!(
            parse_ddl_schema(&deep_paren),
            Err(SchemaError::LimitExceeded { .. })
        ));
    }

    #[test]
    fn check_is_not_null_bare_numeric_and_invalid_precision_p1_15_p1_16() {
        let sql = r#"
            CREATE TABLE t (
                a INT CHECK (a IS NOT NULL),
                b INT CHECK (NOT (b IS NULL)),
                c INT CHECK (c > 0),
                d NUMERIC NOT NULL,
                e DECIMAL NOT NULL
            );
        "#;
        let doc = parse_ddl_schema(sql).unwrap();
        let Constraint::Object(obj) = doc.constraint(doc.root) else {
            panic!("expected Object");
        };
        let node_for = |k: &str| {
            let id = obj
                .find_prop(doc.symbols.lookup(k).unwrap())
                .unwrap()
                .schema;
            doc.node(id).unwrap()
        };
        assert!(!node_for("a").types.contains(SchemaType::NULL));
        assert!(!node_for("b").types.contains(SchemaType::NULL));
        assert!(node_for("c").types.contains(SchemaType::NULL));
        assert_eq!(node_for("d").kind, NodeKind::TypeGuard);
        assert_eq!(node_for("d").types, SchemaType::JSON_NUM);
        assert_eq!(node_for("e").kind, NodeKind::TypeGuard);

        for bad in [
            "CREATE TABLE t (x NUMERIC(39, 2));",
            "CREATE TABLE t (x NUMERIC(5, 6));",
            "CREATE TABLE t (x NUMERIC(0));",
            "CREATE TABLE t (x INT",
        ] {
            assert!(parse_ddl_schema(bad).is_err(), "expected error for `{bad}`");
        }
    }

    #[test]
    fn quoted_ident_escapes_and_alter_table_add_clauses_p1_17() {
        let sql = r#"
            CREATE TABLE "my""tbl" (
                "col""1" INT,
                `col``2` TEXT,
                [col]]3] BOOL
            );
            ALTER TABLE "my""tbl" ADD CONSTRAINT uq_1 UNIQUE ("col""1");
            ALTER TABLE "my""tbl" ADD FOREIGN KEY ("col""1") REFERENCES other(id);
            ALTER TABLE "my""tbl" ADD COLUMN IF NOT EXISTS extra TEXT;
            ALTER TABLE "my""tbl" ADD COLUMN IF NOT EXISTS extra TEXT;
        "#;
        let doc = parse_ddl_schema(sql).unwrap();
        let Constraint::Object(obj) = doc.constraint(doc.root) else {
            panic!("expected Object");
        };
        assert_eq!(obj.props.len(), 4);
        assert!(doc.symbols.lookup("col\"1").is_some());
        assert!(doc.symbols.lookup("col`2").is_some());
        assert!(doc.symbols.lookup("col]3").is_some());
        assert!(doc.symbols.lookup("extra").is_some());
        assert!(doc.symbols.lookup("UNIQUE").is_none());
        assert!(doc.symbols.lookup("FOREIGN").is_none());
        assert!(doc.symbols.lookup("IF").is_none());
        let c1 = obj
            .find_prop(doc.symbols.lookup("col\"1").unwrap())
            .unwrap()
            .schema;
        assert_ne!(doc.node(c1).unwrap().flags & node_flags::UNIQUE_COLUMN, 0);
    }

    #[cfg(feature = "fmt-sty")]
    #[test]
    fn sty_meta_and_nested_logical_types_convert_to_schema_doc() {
        use crate::formats::sty::{StyWriteOptions, validate_sty, write_sty_batches};
        use crate::host::{InlineExecutor, NeverCancel, OwnedReadAt, ReadAt};
        use crate::model::columnar::{ColumnData, ColumnVector, LogicalType, VectorBatch};
        use alloc::boxed::Box;
        use alloc::sync::Arc;

        let batch = VectorBatch::dense(
            vec![
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![1, 2])),
                ColumnVector::new(
                    LogicalType::Decimal {
                        precision: 8,
                        scale: 2,
                    },
                    ColumnData::FlatI32(vec![100, 250]),
                ),
            ],
            2,
            0,
        );
        let bytes = write_sty_batches(
            &["id", "price"],
            &[
                LogicalType::Int64,
                LogicalType::Decimal {
                    precision: 8,
                    scale: 2,
                },
            ],
            core::slice::from_ref(&batch),
            StyWriteOptions::default().with_uncompressed(),
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        let ra: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::from_vec(bytes));
        let meta = validate_sty(ra, &InlineExecutor, &NeverCancel).unwrap();
        let doc = from_sty_meta(&meta).unwrap();
        assert_eq!(doc.dialect, SchemaDialect::StyMeta);
        assert_eq!(doc.node_tier(doc.root), ExecTier::Tier1Stream);

        let nested = from_logical_columns(&[
            (
                "tags",
                LogicalType::List(Box::new(LogicalType::Dict {
                    key_bits: 16,
                    value_type: Box::new(LogicalType::Utf8),
                })),
            ),
            (
                "meta",
                LogicalType::Struct(Arc::from([("ok".into(), LogicalType::Bool)])),
            ),
        ])
        .unwrap();
        let Constraint::Object(obj) = nested.constraint(nested.root) else {
            panic!("expected Object");
        };
        assert_eq!(obj.props.len(), 2);
    }
}
