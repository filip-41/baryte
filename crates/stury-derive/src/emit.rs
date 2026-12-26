//! Thin code generator for `SturyDecode` and `SturyEncode` calling stury's non-generic
//! `JsonCursor` and `JsonEncoder` methods.

use std::fmt::Write as _;

use proc_macro::{Span, TokenStream};

use crate::parse::{
    DefaultSpec, DeriveItem, EnumTagging, Error, Field, Fields, ItemBody, ParamKind, Variant,
};

const CUR: &str = "::stury::formats::json::cursor";
const MOD: &str = "::stury::model";
const DEC_USE: &str = "use ::core::option::Option::{None as __N,Some as __S};\
    use ::core::result::Result::{Err as __Er,Ok as __Ok};\
    use ::stury::formats::json::cursor::{FlatObject as __Fl,SturyDecode as __D};\
    use ::stury::model::{ParseError as __E,ParseErrorKind as __K};";
const ENC_USE: &str = "use ::stury::formats::json::cursor::SturyEncode as __S;";

fn q(s: &str) -> String {
    format!("{s:?}")
}
fn err(pos: &str) -> String {
    format!("__Er(__E::new({pos},__K::UnexpectedByte))")
}
fn ln(o: &mut String, a: core::fmt::Arguments<'_>) {
    let _ = o.write_fmt(a);
    o.push('\n');
}
macro_rules! w { ($o:expr, $($t:tt)*) => { ln($o, format_args!($($t)*)) }; }
fn sdef(d: &DefaultSpec) -> String {
    match d {
        DefaultSpec::FnPath(p) => format!("({p})()"),
        _ => "::core::default::Default::default()".to_owned(),
    }
}

fn impl_header(item: &DeriveItem, decode: bool) -> (String, String, String) {
    let g = &item.generics;
    let mut decls = Vec::new();
    if decode {
        let lts: Vec<&str> = g
            .params
            .iter()
            .filter(|p| p.kind == ParamKind::Lifetime)
            .map(|p| p.name.as_str())
            .collect();
        decls.push(if lts.is_empty() {
            "'__de".into()
        } else {
            format!("'__de:{}", lts.join("+"))
        });
    }
    decls.extend(g.params.iter().map(|p| p.decl.clone()));
    let params = if decls.is_empty() {
        String::new()
    } else {
        format!("<{}>", decls.join(","))
    };
    let tr = if decode {
        format!("{CUR}::SturyDecode<'__de>")
    } else {
        format!("{CUR}::SturyEncode")
    };
    let mut preds = g.where_preds.clone();
    preds.extend(
        g.params
            .iter()
            .filter(|p| p.kind == ParamKind::Type)
            .map(|p| format!("{}: {tr}", p.name)),
    );
    let wc = if preds.is_empty() {
        String::new()
    } else {
        format!(" where {}", preds.join(","))
    };
    let ty = if g.params.is_empty() {
        item.ident.clone()
    } else {
        let args: Vec<&str> = g.params.iter().map(|p| p.name.as_str()).collect();
        format!("{}<{}>", item.ident, args.join(","))
    };
    (params, ty, wc)
}

fn finish_ts(code: String) -> Result<TokenStream, Error> {
    code.parse::<TokenStream>()
        .map_err(|e| Error::new(Span::call_site(), format!("codegen error: {e}")))
}

/// Emits the `SturyEncode` implementation for `item`.
pub(crate) fn emit_encode(item: &DeriveItem) -> Result<TokenStream, Error> {
    let (p, ty, wc) = impl_header(item, false);
    let mut buf = format!("impl{p} {CUR}::SturyEncode for {ty}{wc}{{\n");
    let o = &mut buf;
    let esig = format!("(&self,e:&mut {CUR}::JsonEncoder)");
    let fsig = format!("(&self,e:&mut {CUR}::JsonEncoder,__f:&mut bool)");
    match &item.body {
        ItemBody::Struct(Fields::Unit) => w!(o, "fn encode_json{esig}{{e.write_null();}}"),
        ItemBody::Struct(Fields::Tuple(fs)) => {
            let act: Vec<usize> = fs
                .iter()
                .enumerate()
                .filter(|(_, f)| !f.skip)
                .map(|(i, _)| i)
                .collect();
            if act.len() == 1 {
                let i = act[0];
                w!(
                    o,
                    "fn encode_json{esig}{{{ENC_USE}__S::encode_json(&self.{i},e);}}"
                );
                w!(
                    o,
                    "fn encode_json_fields{fsig}{{{ENC_USE}__S::encode_json_fields(&self.{i},e,__f);}}"
                );
            } else {
                w!(
                    o,
                    "#[allow(unused_mut,unused_variables)] fn encode_json{esig}{{{ENC_USE}"
                );
                emit_tuple_enc(o, fs, |i| format!("&self.{i}"));
                o.push_str("}\n");
            }
        }
        ItemBody::Struct(Fields::Named(fs)) => {
            w!(
                o,
                "fn encode_json{esig}{{e.begin_object();let mut f=true;self.encode_json_fields(e,&mut f);e.end_object();}}"
            );
            w!(
                o,
                "#[allow(unused_variables)] fn encode_json_fields{fsig}{{{ENC_USE}"
            );
            emit_named_enc(o, fs, "__f", |_, f| {
                format!("&self.{}", f.ident.as_deref().unwrap())
            });
            o.push_str("}\n");
        }
        ItemBody::Enum(vs) => {
            w!(
                o,
                "#[allow(unused_mut,unused_variables)] fn encode_json{esig}{{{ENC_USE}match self{{"
            );
            for v in vs {
                emit_var_enc(o, v, &item.tagging);
            }
            o.push_str("}}\n");
        }
    }
    buf.push('}');
    finish_ts(buf)
}

fn emit_named_enc(
    o: &mut String,
    fs: &[Field],
    first: &str,
    acc: impl Fn(usize, &Field) -> String,
) {
    for (i, f) in fs.iter().enumerate() {
        if f.skip {
            continue;
        }
        let v = acc(i, f);
        let b = if f.flatten {
            format!("__S::encode_json_fields({v},e,{first});")
        } else {
            format!(
                "e.object_key({},{first});__S::encode_json({v},e);",
                q(&f.wire_name)
            )
        };
        if let Some(p) = &f.skip_if {
            w!(o, "if !({p})({v}){{{b}}}");
        } else {
            w!(o, "{b}");
        }
    }
}

fn emit_tuple_enc(o: &mut String, fs: &[Field], acc: impl Fn(usize) -> String) {
    let act: Vec<(usize, &Field)> = fs.iter().enumerate().filter(|(_, f)| !f.skip).collect();
    if act.len() == 1 {
        w!(o, "__S::encode_json({},e);", acc(act[0].0));
        return;
    }
    o.push_str("e.begin_array();let mut __a=true;\n");
    for (i, f) in act {
        let v = acc(i);
        let s = format!("e.array_sep(&mut __a);__S::encode_json({v},e);");
        if let Some(p) = &f.skip_if {
            w!(o, "if !({p})({v}){{{s}}}");
        } else {
            w!(o, "{s}");
        }
    }
    o.push_str("e.end_array();\n");
}

fn emit_var_enc(o: &mut String, v: &Variant, tagging: &EnumTagging) {
    let pat = match &v.fields {
        Fields::Unit => format!("Self::{}", v.ident),
        Fields::Tuple(f) => format!(
            "Self::{}({})",
            v.ident,
            (0..f.len())
                .map(|i| format!("__f{i}"))
                .collect::<Vec<_>>()
                .join(",")
        ),
        Fields::Named(f) => format!(
            "Self::{}{{{}}}",
            v.ident,
            f.iter()
                .enumerate()
                .map(|(i, x)| format!("{}:__f{i}", x.ident.as_deref().unwrap()))
                .collect::<Vec<_>>()
                .join(",")
        ),
    };
    let _ = write!(o, "{pat}=>{{");
    if v.skip {
        o.push_str("e.write_null();}\n");
        return;
    }
    let wn = q(&v.wire_name);
    let nf =
        |o: &mut String, f: &[Field]| emit_named_enc(o, f, "&mut __f", |i, _| format!("__f{i}"));
    match tagging {
        EnumTagging::External => match &v.fields {
            Fields::Unit => w!(o, "e.write_str({wn});}}"),
            Fields::Tuple(f) => {
                w!(
                    o,
                    "e.begin_object();let mut __f=true;e.object_key({wn},&mut __f);"
                );
                emit_tuple_enc(o, f, |i| format!("__f{i}"));
                o.push_str("e.end_object();}\n");
            }
            Fields::Named(f) => {
                w!(
                    o,
                    "e.begin_object();let mut __o=true;e.object_key({wn},&mut __o);"
                );
                o.push_str("e.begin_object();let mut __f=true;\n");
                nf(o, f);
                o.push_str("e.end_object();e.end_object();}\n");
            }
        },
        EnumTagging::Internal { tag } => {
            w!(
                o,
                "e.begin_object();let mut __f=true;e.object_key({},&mut __f);e.write_str({wn});",
                q(tag)
            );
            match &v.fields {
                Fields::Unit => {}
                Fields::Tuple(f) => {
                    let i = f.iter().position(|x| !x.skip).unwrap();
                    w!(o, "__S::encode_json_fields(__f{i},e,&mut __f);");
                }
                Fields::Named(f) => nf(o, f),
            }
            o.push_str("e.end_object();}\n");
        }
        EnumTagging::Adjacent { tag, content } => {
            w!(
                o,
                "e.begin_object();let mut __o=true;e.object_key({},&mut __o);e.write_str({wn});",
                q(tag)
            );
            match &v.fields {
                Fields::Unit => {}
                Fields::Tuple(f) => {
                    w!(o, "e.object_key({},&mut __o);", q(content));
                    emit_tuple_enc(o, f, |i| format!("__f{i}"));
                }
                Fields::Named(f) => {
                    w!(
                        o,
                        "e.object_key({},&mut __o);e.begin_object();let mut __f=true;",
                        q(content)
                    );
                    nf(o, f);
                    o.push_str("e.end_object();\n");
                }
            }
            o.push_str("e.end_object();}\n");
        }
        EnumTagging::Untagged => match &v.fields {
            Fields::Unit => o.push_str("e.write_null();}\n"),
            Fields::Tuple(f) => {
                emit_tuple_enc(o, f, |i| format!("__f{i}"));
                o.push_str("}\n");
            }
            Fields::Named(f) => {
                o.push_str("e.begin_object();let mut __f=true;\n");
                nf(o, f);
                o.push_str("e.end_object();}\n");
            }
        },
    }
}

/// Emits the `SturyDecode` implementation for `item`.
pub(crate) fn emit_decode(item: &DeriveItem) -> Result<TokenStream, Error> {
    let (p, ty, wc) = impl_header(item, true);
    let sig = format!(
        "(cur:&mut {CUR}::JsonCursor<'__de>)->::core::result::Result<Self,{MOD}::ParseError>"
    );
    let fsig = format!(
        "(flat:&mut {CUR}::FlatObject<'__de>)->::core::result::Result<Self,{MOD}::ParseError>"
    );
    let mut buf = format!("impl{p} {CUR}::SturyDecode<'__de> for {ty}{wc}{{\n");
    let o = &mut buf;
    let aw = "#[allow(unused_mut,unused_variables,unused_imports)]";
    match &item.body {
        ItemBody::Struct(Fields::Unit) => w!(
            o,
            "fn decode_json{sig}{{{DEC_USE}cur.next_null()?;__Ok(Self)}}"
        ),
        ItemBody::Struct(Fields::Tuple(fs)) => {
            if fs.len() == 1 && !fs[0].skip {
                w!(
                    o,
                    "fn decode_json{sig}{{{DEC_USE}__Ok(Self(__D::decode_json(cur)?))}}"
                );
                w!(
                    o,
                    "fn decode_json_flat{fsig}{{{DEC_USE}__Ok(Self(__D::decode_json_flat(flat)?))}}"
                );
            } else {
                w!(o, "{aw} fn decode_json{sig}{{{DEC_USE}");
                emit_tuple_dec(o, "Self", fs, "cur");
                o.push_str("}\n");
            }
        }
        ItemBody::Struct(Fields::Named(fs)) => {
            if fs.iter().any(|f| f.flatten) {
                w!(
                    o,
                    "#[allow(unused_imports)] fn decode_json{sig}{{{DEC_USE}let mut __fl=__Fl::collect(cur)?;let __v=Self::decode_json_flat(&mut __fl)?;"
                );
                if item.deny_unknown {
                    o.push_str("__fl.check_all_consumed()?;\n");
                }
                o.push_str("__Ok(__v)}\n");
            } else {
                w!(o, "{aw} fn decode_json{sig}{{{DEC_USE}");
                emit_named_direct(
                    o,
                    "Self",
                    fs,
                    "cur",
                    item.deny_unknown,
                    item.container_default,
                    None,
                );
                o.push_str("}\n");
            }
            w!(o, "{aw} fn decode_json_flat{fsig}{{{DEC_USE}");
            emit_named_flat(o, "Self", fs, "flat", item.container_default);
            o.push_str("}\n");
        }
        ItemBody::Enum(vs) => {
            w!(o, "{aw} fn decode_json{sig}{{{DEC_USE}");
            emit_enum_dec(o, vs, &item.tagging, item.deny_unknown);
            o.push_str("}\n");
        }
    }
    buf.push('}');
    finish_ts(buf)
}

fn tuple_args(fs: &[Field]) -> String {
    fs.iter()
        .enumerate()
        .map(|(i, f)| {
            if f.skip {
                sdef(&f.default)
            } else {
                format!("__f{i}")
            }
        })
        .collect::<Vec<_>>()
        .join(",")
}

fn emit_tuple_dec(o: &mut String, ctor: &str, fs: &[Field], cur: &str) {
    let act: Vec<usize> = fs
        .iter()
        .enumerate()
        .filter(|(_, f)| !f.skip)
        .map(|(i, _)| i)
        .collect();
    if act.len() == 1 {
        w!(o, "let __f{}=__D::decode_json({cur})?;", act[0]);
    } else {
        let e = err(&format!("{cur}.pos()"));
        w!(o, "{cur}.begin_array()?;let mut __f=true;");
        for &i in &act {
            match &fs[i].default {
                DefaultSpec::Default => w!(
                    o,
                    "let __f{i}=if {cur}.has_next(&mut __f)?{{__D::decode_json({cur})?}}else{{::core::default::Default::default()}};"
                ),
                DefaultSpec::FnPath(p) => w!(
                    o,
                    "let __f{i}=if {cur}.has_next(&mut __f)?{{__D::decode_json({cur})?}}else{{({p})()}};"
                ),
                DefaultSpec::None => w!(
                    o,
                    "if !{cur}.has_next(&mut __f)?{{return {e};}}let __f{i}=__D::decode_json({cur})?;"
                ),
            }
        }
        w!(
            o,
            "if {cur}.has_next(&mut __f)?{{return {e};}}{cur}.end_array()?;"
        );
    }
    w!(o, "__Ok({ctor}({}))", tuple_args(fs));
}

fn emit_named_direct(
    o: &mut String,
    ctor: &str,
    fs: &[Field],
    cur: &str,
    deny: bool,
    cdef: bool,
    ign: Option<&str>,
) {
    w!(o, "{cur}.begin_object()?;");
    for (i, f) in fs.iter().enumerate() {
        if !f.skip && !f.flatten {
            w!(o, "let mut __f{i}=__N;");
        }
    }
    w!(
        o,
        "let mut __f=true;while let __S(__k)={cur}.next_key(&mut __f)?{{match __k.as_ref(){{"
    );
    for (i, f) in fs.iter().enumerate() {
        if !f.skip && !f.flatten {
            w!(
                o,
                "{}=>{{__f{i}=__S(__D::decode_json({cur})?);}}",
                q(&f.wire_name)
            );
        }
    }
    if let Some(tk) = ign {
        w!(o, "{}=>{{{cur}.skip_value()?;}}", q(tk));
    }
    if deny {
        w!(o, "_=>return {},", err(&format!("{cur}.pos()")));
    } else {
        w!(o, "_=>{{{cur}.skip_value()?;}}");
    }
    w!(o, "}}}}{cur}.end_object()?;let __cl={cur}.pos();");
    emit_named_ctor(o, ctor, fs, cdef);
}

fn emit_named_flat(o: &mut String, ctor: &str, fs: &[Field], flat: &str, cdef: bool) {
    w!(o, "let __cl={flat}.close_offset();");
    for (i, f) in fs.iter().enumerate() {
        if !f.skip && !f.flatten {
            w!(
                o,
                "let __f{i}=match {flat}.take_last({}){{__S(mut __c)=>__S(__D::decode_json(&mut __c)?),__N=>__N}};",
                q(&f.wire_name)
            );
        }
    }
    for (i, f) in fs.iter().enumerate() {
        if f.flatten && !f.skip {
            w!(o, "let __f{i}=__D::decode_json_flat({flat})?;");
        }
    }
    emit_named_ctor(o, ctor, fs, cdef);
}

fn emit_named_ctor(o: &mut String, ctor: &str, fs: &[Field], cdef: bool) {
    if cdef {
        o.push_str("let __def:Self=::core::default::Default::default();\n");
    }
    w!(o, "__Ok({ctor}{{");
    let me = err("__cl");
    for (i, f) in fs.iter().enumerate() {
        let name = f.ident.as_deref().unwrap();
        let ex = if f.skip {
            sdef(&f.default)
        } else if f.flatten {
            format!("__f{i}")
        } else {
            match &f.default {
                DefaultSpec::Default => {
                    format!("__f{i}.unwrap_or_else(::core::default::Default::default)")
                }
                DefaultSpec::FnPath(p) => format!("__f{i}.unwrap_or_else({p})"),
                DefaultSpec::None if cdef => format!("__f{i}.unwrap_or(__def.{name})"),
                DefaultSpec::None => format!(
                    "match __f{i}{{__S(__v)=>__v,__N=>match __D::missing_field(){{__S(__v)=>__v,__N=>return {me}}}}}"
                ),
            }
        };
        w!(o, "{name}: {ex},");
    }
    o.push_str("})\n");
}

fn emit_flat_wrap(
    o: &mut String,
    ctor: &str,
    fs: &[Field],
    cur: &str,
    deny: bool,
    tag: Option<&str>,
) {
    w!(o, "let mut __fl=__Fl::collect({cur})?;");
    if let Some(tk) = tag {
        w!(o, "__fl.mark_consumed({});", q(tk));
    }
    o.push_str("let __fr=&mut __fl;let __v:Result<Self,__E>=(||{\n");
    emit_named_flat(o, ctor, fs, "__fr", false);
    o.push_str("})();let __v=__v?;\n");
    if deny {
        o.push_str("__fl.check_all_consumed()?;\n");
    }
    o.push_str("__Ok(__v)\n");
}

fn emit_var_payload(o: &mut String, ctor: &str, fs: &Fields, cur: &str, deny: bool) {
    match fs {
        Fields::Unit => w!(o, "{cur}.next_null()?;__Ok({ctor})"),
        Fields::Tuple(f) => emit_tuple_dec(o, ctor, f, cur),
        Fields::Named(f) if f.iter().any(|x| x.flatten) => {
            emit_flat_wrap(o, ctor, f, cur, deny, None)
        }
        Fields::Named(f) => emit_named_direct(o, ctor, f, cur, deny, false, None),
    }
}

fn emit_enum_dec(o: &mut String, vs: &[Variant], tagging: &EnumTagging, deny: bool) {
    let ce = err("cur.pos()");
    match tagging {
        EnumTagging::External => {
            let has_u = vs
                .iter()
                .any(|v| !v.skip && matches!(v.fields, Fields::Unit));
            let has_p = vs
                .iter()
                .any(|v| !v.skip && !matches!(v.fields, Fields::Unit));
            o.push_str("match cur.peek_byte()?{\n");
            if has_u {
                o.push_str("b'\"'=>{let __t=cur.next_str()?;match __t.as_ref(){\n");
                for v in vs
                    .iter()
                    .filter(|v| !v.skip && matches!(v.fields, Fields::Unit))
                {
                    w!(o, "{}=>__Ok(Self::{}),", q(&v.wire_name), v.ident);
                }
                w!(o, "_=>{ce},}}}}");
            }
            if has_p {
                w!(
                    o,
                    "b'{{'=>{{cur.begin_object()?;let mut __f=true;let __S(__t)=cur.next_key(&mut __f)? else{{return {ce};}};let __v=match __t.as_ref(){{"
                );
                for v in vs
                    .iter()
                    .filter(|v| !v.skip && !matches!(v.fields, Fields::Unit))
                {
                    w!(o, "{}=>{{", q(&v.wire_name));
                    emit_var_payload(o, &format!("Self::{}", v.ident), &v.fields, "cur", deny);
                    o.push_str("}\n");
                }
                w!(
                    o,
                    "_=>return {ce},}}?;if cur.next_key(&mut __f)?.is_some(){{return {ce};}}cur.end_object()?;__Ok(__v)}}"
                );
            }
            w!(o, "_=>{ce},}}");
        }
        EnumTagging::Internal { tag } => {
            let tq = q(tag);
            w!(o, "let __t=cur.find_tag({tq})?;match __t.as_ref(){{");
            for v in vs.iter().filter(|v| !v.skip) {
                let ctor = format!("Self::{}", v.ident);
                w!(o, "{}=>{{", q(&v.wire_name));
                match &v.fields {
                    Fields::Unit => {
                        if deny {
                            w!(
                                o,
                                "cur.begin_object()?;let mut __f=true;while let __S(__k)=cur.next_key(&mut __f)?{{if __k.as_ref()=={tq}{{cur.skip_value()?;}}else{{return {ce};}}}}cur.end_object()?;"
                            );
                        } else {
                            o.push_str("cur.skip_value()?;\n");
                        }
                        w!(o, "__Ok({ctor})");
                    }
                    Fields::Tuple(f) => {
                        let ai = f.iter().position(|x| !x.skip).unwrap();
                        w!(
                            o,
                            "let mut __fl=__Fl::collect(cur)?;__fl.mark_consumed({tq});let __f{ai}=__D::decode_json_flat(&mut __fl)?;"
                        );
                        if deny {
                            o.push_str("__fl.check_all_consumed()?;\n");
                        }
                        w!(o, "__Ok({ctor}({}))", tuple_args(f));
                    }
                    Fields::Named(f) if f.iter().any(|x| x.flatten) => {
                        emit_flat_wrap(o, &ctor, f, "cur", deny, Some(tag))
                    }
                    Fields::Named(f) => {
                        emit_named_direct(o, &ctor, f, "cur", deny, false, Some(tag))
                    }
                }
                o.push_str("}\n");
            }
            w!(o, "_=>{ce},}}");
        }
        EnumTagging::Adjacent { tag, content } => {
            let cle = err("__cl");
            w!(
                o,
                "let(__t,__c,__cl)=cur.scan_adjacent_tag({},{},{deny})?;match __t.as_ref(){{",
                q(tag),
                q(content)
            );
            for v in vs.iter().filter(|v| !v.skip) {
                let ctor = format!("Self::{}", v.ident);
                w!(o, "{}=>{{", q(&v.wire_name));
                if matches!(v.fields, Fields::Unit) {
                    w!(
                        o,
                        "if let __S(mut __cc)=__c{{__cc.next_null()?;}}__Ok({ctor})"
                    );
                } else {
                    w!(
                        o,
                        "let __S(mut __cc)=__c else{{return {cle};}};let __cr=&mut __cc;"
                    );
                    emit_var_payload(o, &ctor, &v.fields, "__cr", deny);
                }
                o.push_str("}\n");
            }
            w!(o, "_=>{cle},}}");
        }
        EnumTagging::Untagged => {
            for v in vs.iter().filter(|v| !v.skip) {
                let ctor = format!("Self::{}", v.ident);
                o.push_str(
                    "{let mut __tr=cur.clone();let __r:Result<Self,__E>=(||{let __c=&mut __tr;\n",
                );
                emit_var_payload(o, &ctor, &v.fields, "__c", deny);
                o.push_str("})();if let __Ok(__v)=__r{*cur=__tr;return __Ok(__v);}}\n");
            }
            w!(o, "{ce}");
        }
    }
}
