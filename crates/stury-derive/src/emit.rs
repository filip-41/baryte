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
    use ::stury::formats::json::cursor::{AdjacentContent as __Ac,FlatObject as __Fl,JsonKind as __Jk,SturyDecode as __D};\
    use ::stury::model::{ParseError as __E,ParseErrorKind as __K};";
const ENC_USE: &str = "use ::stury::formats::json::cursor::SturyEncode as __S;";
const AW: &str = "#[allow(unused_mut,unused_variables,unused_imports)]";
const RS: &str = "::core::result::Result<Self,__E>";

macro_rules! w { ($o:expr, $($t:tt)*) => {{ let _ = writeln!($o, $($t)*); }}; }
fn q(s: &str) -> String {
    format!("{s:?}")
}
fn err(pos: &str) -> String {
    format!("__Er(__E::new({pos},__K::UnexpectedByte))")
}
fn sdef(d: &DefaultSpec) -> String {
    match d {
        DefaultSpec::FnPath(p) => format!("({p})()"),
        _ => "::core::default::Default::default()".into(),
    }
}
fn active(fs: &[Field]) -> Vec<usize> {
    fs.iter()
        .enumerate()
        .filter(|(_, f)| !f.skip)
        .map(|(i, _)| i)
        .collect()
}
fn has_flat(fs: &[Field]) -> bool {
    fs.iter().any(|f| f.flatten && !f.skip)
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
fn finish_ts(mut code: String) -> Result<TokenStream, Error> {
    code.push('}');
    code.parse()
        .map_err(|e| Error::new(Span::call_site(), format!("codegen error: {e}")))
}
fn impl_open(item: &DeriveItem, dec: bool) -> String {
    let g = &item.generics;
    let mut decls: Vec<String> = if dec {
        vec![if item.borrowed_lifetimes.is_empty() {
            "'__de".into()
        } else {
            format!("'__de:{}", item.borrowed_lifetimes.join("+"))
        }]
    } else {
        Vec::new()
    };
    decls.extend(g.params.iter().map(|p| p.decl.clone()));
    let tr = if dec {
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
    let p = if decls.is_empty() {
        String::new()
    } else {
        format!("<{}>", decls.join(","))
    };
    let args: Vec<_> = g.params.iter().map(|x| x.name.as_str()).collect();
    let ty = if args.is_empty() {
        item.ident.clone()
    } else {
        format!("{}<{}>", item.ident, args.join(","))
    };
    let wc = if preds.is_empty() {
        String::new()
    } else {
        format!(" where {}", preds.join(","))
    };
    format!("#[automatically_derived]\nimpl{p} {tr} for {ty}{wc}{{\n")
}

/// Emits the `SturyEncode` implementation for `item`.
pub(crate) fn emit_encode(item: &DeriveItem) -> Result<TokenStream, Error> {
    let (mut buf, es, fsig) = (
        impl_open(item, false),
        format!("(&self,__e:&mut {CUR}::JsonEncoder)"),
        format!("(&self,__e:&mut {CUR}::JsonEncoder,__f:&mut bool)"),
    );
    let o = &mut buf;
    match &item.body {
        ItemBody::Struct(Fields::Unit) => w!(o, "fn encode_json{es}{{__e.write_null();}}"),
        ItemBody::Struct(Fields::Tuple(fs)) => {
            let act = active(fs);
            if act.len() == 1 {
                let i = act[0];
                w!(
                    o,
                    "fn encode_json{es}{{{ENC_USE}__S::encode_json(&self.{i},__e);}}"
                );
                w!(
                    o,
                    "fn encode_json_fields{fsig}{{{ENC_USE}__S::encode_json_fields(&self.{i},__e,__f);}}"
                );
            } else {
                w!(o, "fn encode_json{es}{{{ENC_USE}");
                emit_tuple_enc(o, fs, |i| format!("&self.{i}"));
                o.push_str("}\n");
            }
        }
        ItemBody::Struct(Fields::Named(fs)) => {
            w!(
                o,
                "fn encode_json{es}{{__e.begin_object();let mut __f=true;<Self as {CUR}::SturyEncode>::encode_json_fields(self,__e,&mut __f);__e.end_object();}}"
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
                "#[allow(unused_variables)] fn encode_json{es}{{{ENC_USE}match *self{{"
            );
            for v in vs {
                emit_var_enc(o, v, &item.tagging);
            }
            o.push_str("}}\n");
        }
    }
    finish_ts(buf)
}

fn emit_named_enc(
    o: &mut String,
    fs: &[Field],
    first: &str,
    acc: impl Fn(usize, &Field) -> String,
) {
    for (i, f) in fs.iter().enumerate().filter(|(_, f)| !f.skip) {
        let v = acc(i, f);
        let b = if f.flatten {
            format!("__S::encode_json_fields({v},__e,{first});")
        } else {
            format!(
                "__e.object_key({},{first});__S::encode_json({v},__e);",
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
    let act = active(fs);
    if act.len() == 1 {
        w!(o, "__S::encode_json({},__e);", acc(act[0]));
        return;
    }
    o.push_str("__e.begin_array();let mut __a=true;\n");
    for i in act {
        let v = acc(i);
        let s = format!("__e.array_sep(&mut __a);__S::encode_json({v},__e);");
        if let Some(p) = &fs[i].skip_if {
            w!(o, "if !({p})({v}){{{s}}}");
        } else {
            w!(o, "{s}");
        }
    }
    o.push_str("__e.end_array();\n");
}

fn emit_var_enc(o: &mut String, v: &Variant, tagging: &EnumTagging) {
    let pat = match &v.fields {
        Fields::Unit => format!("Self::{}", v.ident),
        Fields::Tuple(f) => {
            let b: Vec<_> = f
                .iter()
                .enumerate()
                .map(|(i, x)| {
                    if x.skip || v.skip {
                        "_".into()
                    } else {
                        format!("ref __f{i}")
                    }
                })
                .collect();
            format!("Self::{}({})", v.ident, b.join(","))
        }
        Fields::Named(f) => {
            let mut b: Vec<_> = f
                .iter()
                .enumerate()
                .filter(|(_, x)| !x.skip && !v.skip)
                .map(|(i, x)| format!("{}:ref __f{i}", x.ident.as_deref().unwrap()))
                .collect();
            if v.skip || f.iter().any(|x| x.skip) {
                b.push("..".into());
            }
            format!("Self::{}{{{}}}", v.ident, b.join(","))
        }
    };
    let _ = write!(o, "{pat}=>{{");
    if v.skip {
        o.push_str("__e.write_null();}\n");
        return;
    }
    let wn = q(&v.wire_name);
    let obj_fs = |o: &mut String, f: &[Field], wrap: bool| {
        if wrap {
            o.push_str("__e.begin_object();let mut __f=true;\n");
        }
        emit_named_enc(o, f, "&mut __f", |i, _| format!("__f{i}"));
        if wrap {
            o.push_str("__e.end_object();\n");
        }
    };
    let open = |o: &mut String, k: &str, fl: &str| {
        w!(
            o,
            "__e.begin_object();let mut {fl}=true;__e.object_key({k},&mut {fl});"
        )
    };
    match tagging {
        EnumTagging::External => match &v.fields {
            Fields::Unit => w!(o, "__e.write_str({wn});}}"),
            Fields::Tuple(f) => {
                open(o, &wn, "__f");
                emit_tuple_enc(o, f, |i| format!("__f{i}"));
                o.push_str("__e.end_object();}\n");
            }
            Fields::Named(f) => {
                open(o, &wn, "__o");
                obj_fs(o, f, true);
                o.push_str("__e.end_object();}\n");
            }
        },
        EnumTagging::Internal { tag } => {
            open(o, &q(tag), "__f");
            w!(o, "__e.write_str({wn});");
            match &v.fields {
                Fields::Unit => {}
                Fields::Tuple(f) => w!(
                    o,
                    "__S::encode_json_fields(__f{},__e,&mut __f);",
                    active(f)[0]
                ),
                Fields::Named(f) => obj_fs(o, f, false),
            }
            o.push_str("__e.end_object();}\n");
        }
        EnumTagging::Adjacent { tag, content } => {
            open(o, &q(tag), "__o");
            w!(o, "__e.write_str({wn});");
            if !matches!(v.fields, Fields::Unit) {
                w!(o, "__e.object_key({},&mut __o);", q(content));
            }
            match &v.fields {
                Fields::Unit => {}
                Fields::Tuple(f) => emit_tuple_enc(o, f, |i| format!("__f{i}")),
                Fields::Named(f) => obj_fs(o, f, true),
            }
            o.push_str("__e.end_object();}\n");
        }
        EnumTagging::Untagged => match &v.fields {
            Fields::Unit => o.push_str("__e.write_null();}\n"),
            Fields::Tuple(f) => {
                emit_tuple_enc(o, f, |i| format!("__f{i}"));
                o.push_str("}\n");
            }
            Fields::Named(f) => {
                obj_fs(o, f, true);
                o.push_str("}\n");
            }
        },
    }
}

/// Emits the `SturyDecode` implementation for `item`.
pub(crate) fn emit_decode(item: &DeriveItem) -> Result<TokenStream, Error> {
    let mut buf = impl_open(item, true);
    let o = &mut buf;
    let sig = format!(
        "(__cur:&mut {CUR}::JsonCursor<'__de>)->::core::result::Result<Self,{MOD}::ParseError>"
    );
    let fsig = format!(
        "(__flat:&mut {CUR}::FlatObject<'__de>)->::core::result::Result<Self,{MOD}::ParseError>"
    );
    let osig = format!(
        "(__cur:&mut {CUR}::JsonCursor<'__de>,__first:&mut bool,__deny:bool)->::core::result::Result<::core::option::Option<Self>,{MOD}::ParseError>"
    );
    let ak =
        |o: &mut String, ex: &str| w!(o, "fn accepts_kind(__k: {CUR}::JsonKind)->bool{{{ex}}}");
    match &item.body {
        ItemBody::Struct(Fields::Unit) => {
            w!(
                o,
                "fn decode_json{sig}{{{DEC_USE}__cur.next_null()?;__Ok(Self)}}"
            );
            ak(o, &format!("__k=={CUR}::JsonKind::Null"));
        }
        ItemBody::Struct(Fields::Tuple(fs)) => {
            let act = active(fs);
            w!(o, "{AW} fn decode_json{sig}{{{DEC_USE}");
            emit_tuple_dec(o, "Self", fs, "__cur");
            o.push_str("}\n");
            if act.len() == 1 {
                let i = act[0];
                w!(
                    o,
                    "{AW} fn decode_json_flat{fsig}{{{DEC_USE}let __f{i}=__D::decode_json_flat(__flat)?;__Ok(Self({}))}}",
                    tuple_args(fs)
                );
                ak(
                    o,
                    &format!(
                        "<{} as {CUR}::SturyDecode<'__de>>::accepts_kind(__k)",
                        fs[i].ty
                    ),
                );
            } else {
                ak(o, &format!("__k=={CUR}::JsonKind::Array"));
            }
        }
        ItemBody::Struct(Fields::Named(fs)) => {
            ak(o, &format!("__k=={CUR}::JsonKind::Object"));
            if has_flat(fs) {
                let chk = if item.deny_unknown {
                    "__fl.check_all_consumed()?;"
                } else {
                    ""
                };
                w!(
                    o,
                    "{AW} fn decode_json{sig}{{{DEC_USE}let mut __fl=__Fl::collect(__cur)?;let __v=<Self as {CUR}::SturyDecode<'__de>>::decode_json_flat(&mut __fl)?;{chk}__Ok(__v)}}"
                );
            } else {
                w!(o, "{AW} fn decode_json_open_object{osig}{{{DEC_USE}");
                emit_named_open(
                    o,
                    "Self",
                    fs,
                    "__cur",
                    "__first",
                    item.deny_unknown,
                    true,
                    item.container_default,
                    None,
                );
                o.push_str("}\n");
                w!(
                    o,
                    "{AW} fn decode_json{sig}{{{DEC_USE}__cur.begin_object()?;let mut __f=true;match <Self as {CUR}::SturyDecode<'__de>>::decode_json_open_object(__cur,&mut __f,false)?{{__S(__v)=>__Ok(__v),__N=>::core::unreachable!()}}}}"
                );
            }
            w!(o, "{AW} fn decode_json_flat{fsig}{{{DEC_USE}");
            emit_named_flat(o, "Self", fs, "__flat", item.container_default);
            o.push_str("}\n");
        }
        ItemBody::Enum(vs) => {
            w!(o, "{AW} fn decode_json{sig}{{{DEC_USE}");
            emit_enum_dec(o, vs, &item.tagging, item.deny_unknown);
            o.push_str("}\n");
            w!(o, "{AW} fn decode_json_flat{fsig}{{{DEC_USE}");
            emit_enum_flat(o, vs, &item.tagging, item.deny_unknown);
            o.push_str("}\n");
        }
    }
    finish_ts(buf)
}

fn emit_tuple_dec(o: &mut String, ctor: &str, fs: &[Field], cur: &str) {
    let act = active(fs);
    if act.len() == 1 {
        w!(o, "let __f{}=__D::decode_json({cur})?;", act[0]);
    } else {
        let e = err(&format!("{cur}.pos()"));
        w!(o, "{cur}.begin_array()?;let mut __f=true;");
        for &i in &act {
            match &fs[i].default {
                DefaultSpec::None => w!(
                    o,
                    "if !{cur}.has_next(&mut __f)?{{return {e};}}let __f{i}=__D::decode_json({cur})?;"
                ),
                d => w!(
                    o,
                    "let __f{i}=if {cur}.has_next(&mut __f)?{{__D::decode_json({cur})?}}else{{{}}};",
                    sdef(d)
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

#[allow(clippy::too_many_arguments)]
fn emit_named_open(
    o: &mut String,
    ctor: &str,
    fs: &[Field],
    cur: &str,
    first: &str,
    deny: bool,
    dyn_deny: bool,
    cdef: bool,
    ign: Option<&str>,
) {
    for (i, _) in fs.iter().enumerate().filter(|(_, f)| !f.skip && !f.flatten) {
        w!(o, "let mut __f{i}=__N;");
    }
    w!(
        o,
        "while let __S(__k)={cur}.next_key({first})?{{match &*__k{{"
    );
    for (i, f) in fs.iter().enumerate().filter(|(_, f)| !f.skip && !f.flatten) {
        w!(
            o,
            "{}=>{{__f{i}=__S(__D::decode_json({cur})?);}}",
            q(&f.wire_name)
        );
    }
    if let Some(tk) = ign {
        w!(o, "{}=>{{{cur}.skip_value()?;}}", q(tk));
    }
    let ue = err(&format!("{cur}.pos()"));
    if deny {
        w!(o, "_=>return {ue},");
    } else if dyn_deny {
        w!(o, "_=>{{if __deny{{return {ue};}}{cur}.skip_value()?;}}");
    } else {
        w!(o, "_=>{{{cur}.skip_value()?;}}");
    }
    w!(o, "}}}}{cur}.end_object()?;let __cl={cur}.pos();");
    emit_named_ctor(o, ctor, fs, cdef, dyn_deny);
}

fn emit_named_flat(o: &mut String, ctor: &str, fs: &[Field], flat: &str, cdef: bool) {
    w!(o, "let __cl={flat}.close_offset();");
    for (i, f) in fs.iter().enumerate().filter(|(_, f)| !f.skip && !f.flatten) {
        let mk = if cdef && f.default == DefaultSpec::None {
            "mut "
        } else {
            ""
        };
        w!(
            o,
            "let {mk}__f{i}=match {flat}.take_last({}){{__S(mut __c)=>__S(__D::decode_json(&mut __c)?),__N=>__N}};",
            q(&f.wire_name)
        );
    }
    for (i, _) in fs.iter().enumerate().filter(|(_, f)| f.flatten && !f.skip) {
        w!(o, "let __f{i}=__D::decode_json_flat({flat})?;");
    }
    emit_named_ctor(o, ctor, fs, cdef, false);
}

fn emit_named_ctor(o: &mut String, ctor: &str, fs: &[Field], cdef: bool, wrap_some: bool) {
    if cdef {
        let need: Vec<_> = fs
            .iter()
            .enumerate()
            .filter(|(_, f)| !f.skip && !f.flatten && f.default == DefaultSpec::None)
            .map(|(i, f)| (i, f.ident.as_deref().unwrap()))
            .collect();
        if !need.is_empty() {
            let cond = need
                .iter()
                .map(|(i, _)| format!("__f{i}.is_none()"))
                .collect::<Vec<_>>()
                .join("||");
            w!(
                o,
                "if {cond}{{let __def:Self=::core::default::Default::default();"
            );
            for (i, n) in &need {
                w!(o, "if __f{i}.is_none(){{__f{i}=__S(__def.{n});}}");
            }
            o.push_str("}\n");
        }
    }
    w!(
        o,
        "{}{ctor}{{",
        if wrap_some { "__Ok(__S(" } else { "__Ok(" }
    );
    let me = err("__cl");
    for (i, f) in fs.iter().enumerate() {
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
                DefaultSpec::None if cdef => {
                    format!("match __f{i}{{__S(__v)=>__v,__N=>::core::unreachable!()}}")
                }
                DefaultSpec::None => format!(
                    "match __f{i}{{__S(__v)=>__v,__N=>match __D::missing_field(){{__S(__v)=>__v,__N=>return {me}}}}}"
                ),
            }
        };
        w!(o, "{}: {ex},", f.ident.as_deref().unwrap());
    }
    o.push_str(if wrap_some { "}))\n" } else { "})\n" });
}

fn emit_flat_wrap(
    o: &mut String,
    ctor: &str,
    fs: &[Field],
    cur: &str,
    deny: bool,
    tag: Option<&str>,
    is_tup: bool,
) {
    w!(o, "let mut __fl=__Fl::collect({cur})?;");
    if let Some(tk) = tag {
        w!(o, "__fl.mark_consumed({});", q(tk));
    }
    w!(o, "let __fr=&mut __fl;let __v: {RS}=(||{{");
    if is_tup {
        w!(
            o,
            "let __f{}=__D::decode_json_flat(__fr)?;__Ok({ctor}({}))",
            active(fs)[0],
            tuple_args(fs)
        );
    } else {
        emit_named_flat(o, ctor, fs, "__fr", false);
    }
    let chk = if deny {
        "__fl.check_all_consumed()?;"
    } else {
        ""
    };
    w!(o, "}})();let __v=__v?;{chk}__Ok(__v)");
}

fn emit_var_payload(o: &mut String, ctor: &str, fs: &Fields, cur: &str, deny: bool) {
    match fs {
        Fields::Unit => w!(o, "{cur}.next_null()?;__Ok({ctor})"),
        Fields::Tuple(f) => emit_tuple_dec(o, ctor, f, cur),
        Fields::Named(f) if has_flat(f) => emit_flat_wrap(o, ctor, f, cur, deny, None, false),
        Fields::Named(f) => {
            w!(o, "{cur}.begin_object()?;let mut __f=true;");
            emit_named_open(o, ctor, f, cur, "&mut __f", deny, false, false, None);
        }
    }
}

fn emit_enum_dec(o: &mut String, vs: &[Variant], tagging: &EnumTagging, deny: bool) {
    let ce = err("__cur.pos()");
    match tagging {
        EnumTagging::External => {
            o.push_str("match __cur.peek_byte()?{\n");
            if vs
                .iter()
                .any(|v| !v.skip && matches!(v.fields, Fields::Unit))
            {
                o.push_str("b'\"'=>{let __t=__cur.next_str()?;match &*__t{\n");
                for v in vs
                    .iter()
                    .filter(|v| !v.skip && matches!(v.fields, Fields::Unit))
                {
                    w!(o, "{}=>__Ok(Self::{}),", q(&v.wire_name), v.ident);
                }
                w!(o, "_=>{ce},}}}}");
            }
            if vs
                .iter()
                .any(|v| !v.skip && !matches!(v.fields, Fields::Unit))
            {
                w!(
                    o,
                    "b'{{'=>{{__cur.begin_object()?;let mut __f=true;let __S(__t)=__cur.next_key(&mut __f)? else{{return {ce};}};let __v=match &*__t{{"
                );
                for v in vs
                    .iter()
                    .filter(|v| !v.skip && !matches!(v.fields, Fields::Unit))
                {
                    w!(o, "{}=>{{", q(&v.wire_name));
                    emit_var_payload(o, &format!("Self::{}", v.ident), &v.fields, "__cur", deny);
                    o.push_str("}\n");
                }
                w!(
                    o,
                    "_=>return {ce},}}?;if __cur.next_key(&mut __f)?.is_some(){{return {ce};}}__cur.end_object()?;__Ok(__v)}}"
                );
            }
            w!(o, "_=>{ce},}}");
        }
        EnumTagging::Internal { tag } => {
            let tq = q(tag);
            let use_fl = vs.iter().any(|v| {
                !v.skip
                    && match &v.fields {
                        Fields::Tuple(_) => true,
                        Fields::Named(f) => has_flat(f),
                        Fields::Unit => false,
                    }
            });
            let fallback = if use_fl {
                let chk = if deny {
                    "__fl.check_all_consumed()?;"
                } else {
                    ""
                };
                format!(
                    "let mut __fl=__Fl::collect(__cur)?;let __v=<Self as {CUR}::SturyDecode<'__de>>::decode_json_flat(&mut __fl)?;{chk}return __Ok(__v);"
                )
            } else {
                format!("let(__t,__e)=__cur.find_tag({tq})?;(__t,false,__e)")
            };
            w!(
                o,
                "let __save=::core::clone::Clone::clone(__cur);let(__t,__open,__end)=match __cur.try_first_tag({tq})?{{__S(__t)=>(__t,true,0usize),__N=>{{{fallback}}}}};match &*__t{{"
            );
            for v in vs.iter().filter(|v| !v.skip) {
                let ctor = format!("Self::{}", v.ident);
                w!(o, "{}=>{{", q(&v.wire_name));
                match &v.fields {
                    Fields::Unit => w!(
                        o,
                        "if __open{{__cur.finish_adjacent_tag({deny})?;}}else if {deny}{{__cur.begin_object()?;let mut __f=true;while let __S(__k)=__cur.next_key(&mut __f)?{{if &*__k=={tq}{{__cur.skip_value()?;}}else{{return {ce};}}}}__cur.end_object()?;}}else{{__cur.seek(__end);}}__Ok({ctor})"
                    ),
                    Fields::Tuple(f) => {
                        w!(
                            o,
                            "let mut __f=false;if let __S(__f{})=__D::decode_json_open_object(__cur,&mut __f,{deny})?{{return __Ok({ctor}({}));}}*__cur=__save;",
                            active(f)[0],
                            tuple_args(f)
                        );
                        emit_flat_wrap(o, &ctor, f, "__cur", deny, Some(tag), true);
                    }
                    Fields::Named(f) if has_flat(f) => {
                        o.push_str("*__cur=__save;\n");
                        emit_flat_wrap(o, &ctor, f, "__cur", deny, Some(tag), false);
                    }
                    Fields::Named(f) => {
                        w!(
                            o,
                            "if !__open{{__cur.begin_object()?;}}let mut __f=!__open;"
                        );
                        emit_named_open(
                            o,
                            &ctor,
                            f,
                            "__cur",
                            "&mut __f",
                            deny,
                            false,
                            false,
                            Some(tag),
                        );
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
                "let(__t,__c,__cl)=__cur.begin_adjacent_tag({},{},{deny})?;match &*__t{{",
                q(tag),
                q(content)
            );
            for v in vs.iter().filter(|v| !v.skip) {
                let ctor = format!("Self::{}", v.ident);
                w!(o, "{}=>{{", q(&v.wire_name));
                if matches!(v.fields, Fields::Unit) {
                    w!(
                        o,
                        "match __c{{__Ac::None=>{{}},__Ac::Inline=>{{__cur.next_null()?;__cur.finish_adjacent_tag({deny})?;}},__Ac::Deferred(mut __cc)=>{{__cc.next_null()?;}}}}__Ok({ctor})"
                    );
                } else {
                    w!(
                        o,
                        "let(mut __co,__in)=match __c{{__Ac::Inline=>(__N,true),__Ac::Deferred(__cc)=>(__S(__cc),false),__Ac::None=>return {cle}}};let __cr=match &mut __co{{__S(__cc)=>__cc,__N=>__cur}};let __v: {RS}=(||{{"
                    );
                    emit_var_payload(o, &ctor, &v.fields, "__cr", deny);
                    w!(
                        o,
                        "}})();let __v=__v?;if __in{{__cur.finish_adjacent_tag({deny})?;}}__Ok(__v)"
                    );
                }
                o.push_str("}\n");
            }
            w!(o, "_=>{cle},}}");
        }
        EnumTagging::Untagged => {
            if vs.iter().any(|v| !v.skip) {
                o.push_str("let __pk=__cur.peek_kind()?;\n");
            }
            for v in vs.iter().filter(|v| !v.skip) {
                let g = match &v.fields {
                    Fields::Unit => "__pk==__Jk::Null".into(),
                    Fields::Named(_) => "__pk==__Jk::Object".into(),
                    Fields::Tuple(f) => {
                        let a = active(f);
                        if a.len() == 1 {
                            format!("<{} as __D>::accepts_kind(__pk)", f[a[0]].ty)
                        } else {
                            "__pk==__Jk::Array".into()
                        }
                    }
                };
                w!(
                    o,
                    "if {g}{{let mut __tr=::core::clone::Clone::clone(__cur);let __r: {RS}=(||{{let __c=&mut __tr;"
                );
                emit_var_payload(o, &format!("Self::{}", v.ident), &v.fields, "__c", deny);
                o.push_str("})();if let __Ok(__v)=__r{*__cur=__tr;return __Ok(__v);}}\n");
            }
            w!(o, "{ce}");
        }
    }
}

fn emit_enum_flat(o: &mut String, vs: &[Variant], tagging: &EnumTagging, deny: bool) {
    let fe = err("__flat.start_offset()");
    match tagging {
        EnumTagging::Internal { tag } | EnumTagging::Adjacent { tag, .. } => {
            let adj = match tagging {
                EnumTagging::Adjacent { content, .. } => Some(content.as_str()),
                _ => None,
            };
            w!(
                o,
                "let __S(mut __tc)=__flat.take_last({})else{{return {fe};}};let __t=__tc.next_str()?;",
                q(tag)
            );
            if let Some(ck) = adj {
                w!(o, "let __c=__flat.take_last({});", q(ck));
            }
            o.push_str("match &*__t{\n");
            for v in vs.iter().filter(|v| !v.skip) {
                let ctor = format!("Self::{}", v.ident);
                w!(o, "{}=>{{", q(&v.wire_name));
                if adj.is_some() {
                    if matches!(v.fields, Fields::Unit) {
                        w!(
                            o,
                            "if let __S(mut __cc)=__c{{__cc.next_null()?;}}__Ok({ctor})"
                        );
                    } else {
                        w!(
                            o,
                            "let __S(mut __cc)=__c else{{return {fe};}};let __cr=&mut __cc;"
                        );
                        emit_var_payload(o, &ctor, &v.fields, "__cr", deny);
                    }
                } else {
                    match &v.fields {
                        Fields::Unit => w!(o, "__Ok({ctor})"),
                        Fields::Tuple(f) => w!(
                            o,
                            "let __f{}=__D::decode_json_flat(__flat)?;__Ok({ctor}({}))",
                            active(f)[0],
                            tuple_args(f)
                        ),
                        Fields::Named(f) => emit_named_flat(o, &ctor, f, "__flat", false),
                    }
                }
                o.push_str("}\n");
            }
            w!(o, "_=>{fe},}}");
        }
        EnumTagging::External => {
            for v in vs
                .iter()
                .filter(|v| !v.skip && !matches!(v.fields, Fields::Unit))
            {
                w!(
                    o,
                    "if let __S(mut __vc)=__flat.take_last({}){{return (||{{let __c=&mut __vc;",
                    q(&v.wire_name)
                );
                emit_var_payload(o, &format!("Self::{}", v.ident), &v.fields, "__c", deny);
                o.push_str("})();}\n");
            }
            w!(o, "{fe}");
        }
        EnumTagging::Untagged => {
            for v in vs.iter().filter(|v| !v.skip) {
                let ctor = format!("Self::{}", v.ident);
                match &v.fields {
                    Fields::Named(f) => {
                        w!(o, "let __sn=__flat.snapshot_used();let __r: {RS}=(||{{");
                        emit_named_flat(o, &ctor, f, "__flat", false);
                        o.push_str("})();if let __Ok(__v)=__r{return __Ok(__v);}__flat.restore_used(&__sn);\n");
                    }
                    Fields::Tuple(f) if active(f).len() == 1 => {
                        w!(
                            o,
                            "let __sn=__flat.snapshot_used();if let __Ok(__f{}) = __D::decode_json_flat(__flat){{return __Ok({ctor}({}));}}__flat.restore_used(&__sn);",
                            active(f)[0],
                            tuple_args(f)
                        );
                    }
                    _ => {}
                }
            }
            w!(o, "{fe}");
        }
    }
}
