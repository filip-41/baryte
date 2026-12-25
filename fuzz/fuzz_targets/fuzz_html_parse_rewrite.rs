#![no_main]

use libfuzzer_sys::fuzz_target;
use stury::formats::html::{
    ContentType, HtmlParseOptions, HtmlRewriter, RewriterConfig, RewriterError, SpecMode,
    parse_html_fragment, parse_html_with_options, write_html,
};
use stury::model::write::WriteOptions;

const MAX_FUZZ_INPUT: usize = 16_384;

const CONTEXT_TAGS: &[&str] = &[
    "body", "div", "p", "table", "tbody", "tr", "td", "select", "template", "svg", "math",
    "script", "style", "textarea", "title", "frameset", "head",
];

fn run_rewriter(
    html: &[u8],
    chunk_size: usize,
    mode: u8,
    config: RewriterConfig,
) -> Result<Vec<u8>, RewriterError> {
    let mut rw = HtmlRewriter::new(config, Vec::with_capacity(html.len()));
    let content_type = if (mode & 1) == 0 {
        ContentType::Text
    } else {
        ContentType::Html
    };
    let action = (mode >> 1) & 7;

    rw.on_element("a[href], div > p, .x, #id", move |el| {
        let _ = el.tag_name();
        let _ = el.is_void();
        let _ = el.is_self_closing();
        let _ = el.has_attribute("href");
        let _ = el.attributes().len();
        match action {
            0 => {
                el.set_attribute("data-fuzzed", "1&<2>\"");
                el.remove_attribute("onclick");
            }
            1 => {
                el.before("[before]", content_type);
                el.after("[after]", content_type);
            }
            2 => {
                el.prepend("[pre]", content_type);
                el.append("[app]", content_type);
            }
            3 => {
                el.set_inner_content("inner<&>", content_type);
            }
            4 => {
                el.replace("<span>rep</span>", content_type);
            }
            5 => {
                el.remove();
            }
            6 => {
                el.remove_and_keep_content();
            }
            _ => {
                el.set_tag_name("section");
                el.set_attribute("class", "rewritten");
            }
        }
        Ok(())
    })?;

    rw.on_element("span, img", move |el| {
        if (mode & 16) != 0 {
            el.set_attribute("alt", "fuzz");
        } else {
            el.after("!", ContentType::Text);
        }
        Ok(())
    })?;

    if chunk_size == 0 || chunk_size >= html.len() {
        rw.write(html)?;
    } else {
        for chunk in html.chunks(chunk_size) {
            rw.write(chunk)?;
        }
    }
    rw.end()
}

fuzz_target!(|data: &[u8]| {
    if data.len() < 3 || data.len() > MAX_FUZZ_INPUT {
        return;
    }

    let b0 = data[0];
    let b1 = data[1];
    let b2 = data[2];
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
    if let Ok(doc) = parse_html_with_options(html, &parse_opts) {
        if let Ok(serialized) = write_html(&doc.tape, doc.facts.as_ref(), &write_opts) {
            let reparse_opts = HtmlParseOptions {
                strict_depth: false,
                max_nodes: 8_192,
                ..parse_opts
            };
            if let Ok(doc2) = parse_html_with_options(&serialized, &reparse_opts) {
                let _ = write_html(&doc2.tape, doc2.facts.as_ref(), &write_opts);
            }
        }
    }

    // 2. Fragment parse + write_html.
    let ctx_tag = CONTEXT_TAGS[usize::from(b1 >> 4) % CONTEXT_TAGS.len()];
    if let Ok(frag) = parse_html_fragment(html, ctx_tag, &parse_opts) {
        let _ = write_html(&frag.tape, frag.facts.as_ref(), &write_opts);
    }

    // 3. HtmlRewriter chunk-size 1..=7 equivalence vs whole-buffer rewrite.
    //    Keep `max_buffer_bytes` comfortably above `html.len()` so chunk boundaries cannot
    //    differently trigger `BufferExceeded`.
    let equiv_cfg = RewriterConfig {
        max_depth: 64,
        max_buffer_bytes: html.len().saturating_mul(2).saturating_add(1024),
    };
    let chunk_size = usize::from(b2 % 7) + 1;
    let whole = run_rewriter(html, 0, b2, equiv_cfg);
    let chunked = run_rewriter(html, chunk_size, b2, equiv_cfg);
    assert_eq!(
        whole, chunked,
        "HtmlRewriter chunk_size={chunk_size} diverged from whole-buffer rewrite"
    );
    if html.len() <= 512 && chunk_size != 1 {
        let byte_by_byte = run_rewriter(html, 1, b2, equiv_cfg);
        assert_eq!(
            whole, byte_by_byte,
            "HtmlRewriter chunk_size=1 diverged from whole-buffer rewrite"
        );
    }

    // 4. Fuzz arbitrary selector parser and tight `max_buffer_bytes` error path.
    if let Ok(sel_str) = core::str::from_utf8(&html[..html.len().min(64)]) {
        let mut rw = HtmlRewriter::new(
            RewriterConfig {
                max_depth: 16,
                max_buffer_bytes: 64,
            },
            Vec::new(),
        );
        if rw.on_element(sel_str, |_| Ok(())).is_ok() {
            let _ = rw.write(html);
            let _ = rw.end();
        }
    }
});
