//! Zero-dependency `SturyDecode` and `SturyEncode` derive macros for `stury`.

extern crate proc_macro;

mod emit;
mod parse;

use proc_macro::{Delimiter, Group, Literal, Punct, Spacing, Span, TokenStream, TokenTree};

/// Derives `stury::formats::json::cursor::SturyDecode<'de>` for structs and enums.
#[proc_macro_derive(SturyDecode, attributes(stury))]
pub fn derive_stury_decode(input: TokenStream) -> TokenStream {
    match parse::parse_item(input).and_then(|i| emit::emit_decode(&i)) {
        Ok(ts) => ts,
        Err(e) => compile_error(e.span, &e.msg),
    }
}

/// Derives `stury::formats::json::cursor::SturyEncode` for structs and enums.
#[proc_macro_derive(SturyEncode, attributes(stury))]
pub fn derive_stury_encode(input: TokenStream) -> TokenStream {
    match parse::parse_item(input).and_then(|i| emit::emit_encode(&i)) {
        Ok(ts) => ts,
        Err(e) => compile_error(e.span, &e.msg),
    }
}

fn compile_error(span: Span, msg: &str) -> TokenStream {
    let mut lit = Literal::string(msg);
    lit.set_span(span);
    let mut g = Group::new(Delimiter::Parenthesis, TokenTree::Literal(lit).into());
    g.set_span(span);
    let mut semi = Punct::new(';', Spacing::Alone);
    semi.set_span(span);
    "::core::compile_error!"
        .parse::<TokenStream>()
        .unwrap()
        .into_iter()
        .map(|mut t| {
            t.set_span(span);
            t
        })
        .chain([TokenTree::Group(g), TokenTree::Punct(semi)])
        .collect()
}
