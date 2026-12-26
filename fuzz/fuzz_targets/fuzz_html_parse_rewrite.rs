#![no_main]

use libfuzzer_sys::fuzz_target;
use stury::formats::html::{
    HtmlParseOptions, SpecMode, parse_html_fragment, parse_html_with_options, write_html,
};
use stury::model::write::WriteOptions;

const MAX_FUZZ_INPUT: usize = 16_384;

const CONTEXT_TAGS: &[&str] = &[
    "body", "div", "p", "table", "tbody", "tr", "td", "select", "template", "svg", "math",
    "script", "style", "textarea", "title", "frameset", "head",
];

fuzz_target!(|data: &[u8]| {
    if data.len() < 3 || data.len() > MAX_FUZZ_INPUT {
        return;
    }

    let b0 = data[0];
    let b1 = data[1];
    let html = &data[3..];

    let parse_opts = HtmlParseOptions {
        max_depth: usize::from(b0 & 0x3F).clamp(8, 64),
        max_nodes: 4_096,
        strict_depth: (b0 & 0x40) != 0,
        spec_mode: if (b0 & 0x80) == 0 {
            SpecMode::Living2026
        } else {
            SpecMode::Html5LibLegacy
        },
        scripting: (b1 & 1) != 0,
    };

    let write_opts = WriteOptions {
        indent: (b1 >> 1) & 3,
        compact: (b1 & 8) != 0,
        ..WriteOptions::default()
    };

    // 1. Document parse + write_html + re-parse round-trip.
    if let Ok(doc) = parse_html_with_options(html, &parse_opts)
        && let Ok(serialized) = write_html(&doc.tape, doc.facts.as_ref(), &write_opts)
    {
        let reparse_opts = HtmlParseOptions {
            strict_depth: false,
            max_nodes: 8_192,
            ..parse_opts
        };
        if let Ok(doc2) = parse_html_with_options(&serialized, &reparse_opts) {
            let _ = write_html(&doc2.tape, doc2.facts.as_ref(), &write_opts);
        }
    }

    // 2. Fragment parse + write_html.
    let ctx_tag = CONTEXT_TAGS[usize::from(b1 >> 4) % CONTEXT_TAGS.len()];
    if let Ok(frag) = parse_html_fragment(html, ctx_tag, &parse_opts) {
        let _ = write_html(&frag.tape, frag.facts.as_ref(), &write_opts);
    }
});
