#![no_main]

use libfuzzer_sys::fuzz_target;
use stury::formats::dotenv::{
    self, DotenvCstAdapter, DotenvOptions, DotenvWriter, parse_dotenv_cst_with_options,
    project_dotenv_tape_with_options,
};
use stury::formats::hcl::{
    self, HclAlignmentPolicy, HclCstAdapter, HclLimits, parse_hcl_cst_with_limits,
    project_hcl_tape, write_hcl,
};
use stury::formats::ini::{
    self, IniCstAdapter, IniOptions, IniWriter, parse_ini_cst_with_options,
    project_ini_tape_with_options,
};
use stury::formats::lua::{
    self, LuaCstAdapter, LuaOptions, LuaWriter, parse_lua_cst_with_options,
    project_lua_tape_with_options,
};
use stury::formats::properties::{
    self, PropertiesCstAdapter, PropertiesOptions, PropertiesWriter,
    parse_properties_cst_with_options, project_properties_tape_with_options,
};
use stury::formats::toml::{
    self, TomlCstAdapter, TomlLimits, TomlSpec, parse_toml_cst_with_limits, project_toml_tape,
    write_toml,
};
use stury::model::cst::{ChildId, CommentPolicy, CstTree, NodeId, SourceBuf};
use stury::model::format::Duplicates;
use stury::model::write::{FormatWriter, WriteOptions};
use stury::model::{NodeKind, TreeTape};
use stury::ops::edit::{EditStep, FactEdit, FactSelector, InsertSpec, Position, ValueSpec};

const MAX_FUZZ_INPUT: usize = 16_384;
const MAX_CONFIG_DEPTH: usize = 48;
const MAX_CONFIG_NODES: usize = 2_048;

fn duplicates_for_byte(b: u8) -> Duplicates {
    match b % 4 {
        0 => Duplicates::Last,
        1 => Duplicates::First,
        2 => Duplicates::All,
        _ => Duplicates::Refuse,
    }
}

fn value_spec_for_byte(b: u8) -> ValueSpec {
    match b % 7 {
        0 => ValueSpec::Null,
        1 => ValueSpec::Bool((b & 8) != 0),
        2 => ValueSpec::Int(i64::from(b as i8)),
        3 => ValueSpec::Float(f64::from(b) * 0.5),
        4 => ValueSpec::String(String::from("fuzz_val")),
        5 => ValueSpec::Array(vec![
            ValueSpec::Int(1),
            ValueSpec::String(String::from("x")),
        ]),
        _ => ValueSpec::Object(vec![(String::from("k"), ValueSpec::Bool(true))]),
    }
}

fn comment_policy_for_byte(b: u8) -> CommentPolicy {
    if (b & 1) == 0 {
        CommentPolicy::DeleteAttached
    } else {
        CommentPolicy::PreserveDetached
    }
}

fn position_for_byte(b: u8) -> Position {
    match b % 3 {
        0 => Position::First,
        1 => Position::Last,
        _ => Position::At(0),
    }
}

fn first_object_key(tape: &TreeTape<'_>) -> Option<String> {
    let root = *tape.nodes().first()?;
    if root.kind() != Some(NodeKind::Object) || tape.container_len(0)? == 0 {
        return None;
    }
    let key_node = *tape.nodes().get(1)?;
    let mut buf = Vec::new();
    match key_node.kind() {
        Some(NodeKind::String) => {
            if matches!(tape.decode_string(key_node, &mut buf), Some(Ok(()))) {
                String::from_utf8(buf).ok()
            } else {
                None
            }
        }
        _ => tape
            .raw_bytes(key_node)
            .and_then(|b| core::str::from_utf8(b).ok())
            .map(String::from),
    }
}

fn collect_cst_nodes(tree: &CstTree, max_nodes: usize) -> Vec<NodeId> {
    let mut out = Vec::with_capacity(max_nodes.min(32));
    let mut stack = vec![tree.root()];
    while let Some(nid) = stack.pop() {
        out.push(nid);
        if out.len() >= max_nodes {
            break;
        }
        for &child in tree.children_of(nid).iter().rev() {
            if let Some(cn) = child.as_node() {
                stack.push(cn);
            }
        }
    }
    out
}

fn fuzz_toml(input: Vec<u8>, spec: TomlSpec, write_opts: WriteOptions, b1: u8) {
    let _ = toml::validate_with_spec(&input, spec);
    let Ok(src) = SourceBuf::from_utf8(input.clone()) else {
        return;
    };
    let limits = TomlLimits {
        max_depth: MAX_CONFIG_DEPTH,
        max_nodes: MAX_CONFIG_NODES,
    };
    let Ok(mut tree) = parse_toml_cst_with_limits(src, spec, limits) else {
        return;
    };
    assert_eq!(
        tree.render(),
        input,
        "TOML ({spec:?}) lossless CST render() != input"
    );

    let key = if let Ok((tape, facts, _)) = project_toml_tape(&tree) {
        let mut out = Vec::new();
        let _ = write_toml(&tape, facts.as_ref(), write_opts, &mut out);
        first_object_key(&tape)
    } else {
        None
    };

    let adapter = TomlCstAdapter::new(spec);
    let val = value_spec_for_byte(b1);
    if let Some(ref k) = key {
        let path = [EditStep::Key(k.as_str())];
        match b1 % 5 {
            0 => {
                let _ = adapter.set_path(&mut tree, &path, val);
            }
            1 => {
                let _ = adapter.delete_path(&mut tree, &path, comment_policy_for_byte(b1));
            }
            2 => {
                let _ = adapter.rename_path(&mut tree, &path, "renamed_key");
            }
            3 => {
                let _ = adapter.append_at(&mut tree, &path, val);
            }
            _ => {
                let _ = adapter.insert_at(
                    &mut tree,
                    &[],
                    position_for_byte(b1),
                    InsertSpec::Member {
                        key: String::from("added_key"),
                        value: val,
                    },
                );
            }
        }
    } else {
        let _ = adapter.insert_at(
            &mut tree,
            &[],
            position_for_byte(b1),
            InsertSpec::Member {
                key: String::from("added_key"),
                value: val,
            },
        );
    }
    let rendered = tree.render();
    let _ = toml::validate_with_spec(&rendered, spec);
}

fn fuzz_hcl(input: Vec<u8>, write_opts: WriteOptions, b1: u8) {
    let _ = hcl::validate(&input);
    let Ok(src) = SourceBuf::from_utf8(input.clone()) else {
        return;
    };
    let limits = HclLimits {
        max_depth: MAX_CONFIG_DEPTH,
        max_nodes: MAX_CONFIG_NODES,
    };
    let Ok(mut tree) = parse_hcl_cst_with_limits(src, limits) else {
        return;
    };
    assert_eq!(tree.render(), input, "HCL2 lossless CST render() != input");

    let key = if let Ok((tape, facts, _)) = project_hcl_tape(&tree) {
        let mut out = Vec::new();
        let _ = write_hcl(&tape, facts.as_ref(), write_opts, &mut out);
        first_object_key(&tape)
    } else {
        None
    };

    let policy = if (b1 & 32) == 0 {
        HclAlignmentPolicy::MinimalDiff
    } else {
        HclAlignmentPolicy::CanonicalGroupFmt
    };
    let adapter = HclCstAdapter::new(policy);
    let val = value_spec_for_byte(b1);
    if let Some(ref k) = key {
        let path = [EditStep::Key(k.as_str())];
        match b1 % 6 {
            0 => {
                let _ = adapter.set_path(&mut tree, &path, val);
            }
            1 => {
                let _ = adapter.delete_path(&mut tree, &path, comment_policy_for_byte(b1));
            }
            2 => {
                let _ = adapter.rename_path(&mut tree, &path, "renamed_attr");
            }
            3 => {
                let _ = adapter.set_fact_at(
                    &mut tree,
                    &path,
                    FactEdit::HeadComment(String::from("fuzz comment")),
                );
            }
            4 => {
                let _ = adapter.delete_fact_at(&mut tree, &path, FactSelector::HeadComment);
            }
            _ => {
                let _ = adapter.insert_at(
                    &mut tree,
                    &[],
                    position_for_byte(b1),
                    InsertSpec::Member {
                        key: String::from("added_attr"),
                        value: val,
                    },
                );
            }
        }
    } else {
        let _ = adapter.insert_at(
            &mut tree,
            &[],
            position_for_byte(b1),
            InsertSpec::Member {
                key: String::from("added_attr"),
                value: val,
            },
        );
    }
    let rendered = tree.render();
    let _ = hcl::validate(&rendered);
}

fn fuzz_ini(input: Vec<u8>, dups: Duplicates, write_opts: WriteOptions, b1: u8) {
    let opts = IniOptions {
        duplicates: dups,
        max_nodes: MAX_CONFIG_NODES,
    };
    let _ = ini::validate_with_options(&input, opts);
    let Ok(src) = SourceBuf::from_utf8(input.clone()) else {
        return;
    };
    let Ok(mut tree) = parse_ini_cst_with_options(src, opts) else {
        return;
    };
    assert_eq!(tree.render(), input, "INI lossless CST render() != input");

    if let Ok((tape, facts, _)) = project_ini_tape_with_options(&tree, opts)
        && let Ok(mut w) = IniWriter::new(write_opts)
    {
        let mut out = Vec::new();
        let _ = w.write_tree(&tape, facts.as_ref(), &mut out);
        let _ = w.finish(&mut out);
    }

    let adapter = IniCstAdapter::new(opts);
    let nodes = collect_cst_nodes(&tree, 32);
    if let Some(&nid) = nodes.get(usize::from(b1) % nodes.len())
        && let Ok(cid) = ChildId::node(nid)
    {
        let val = value_spec_for_byte(b1);
        match b1 % 6 {
            0 => {
                let _ = adapter.set(&mut tree, cid, val);
            }
            1 => {
                let _ = adapter.insert(
                    &mut tree,
                    cid,
                    position_for_byte(b1),
                    InsertSpec::Member {
                        key: String::from("new_key"),
                        value: val,
                    },
                );
            }
            2 => {
                let _ = adapter.delete(&mut tree, cid, comment_policy_for_byte(b1));
            }
            3 => {
                let _ = adapter.rename(&mut tree, cid, "renamed");
            }
            4 => {
                let _ = adapter.set_fact(
                    &mut tree,
                    cid,
                    FactEdit::HeadComment(String::from("ini comment")),
                );
            }
            _ => {
                let _ = adapter.replace_raw(&mut tree, cid, "raw_val");
            }
        }
    }
    let rendered = tree.render();
    let _ = ini::validate_with_options(&rendered, opts);
}

fn fuzz_dotenv(input: Vec<u8>, expand: bool, dups: Duplicates, write_opts: WriteOptions, b1: u8) {
    let opts = DotenvOptions {
        duplicates: dups,
        expand,
        max_nodes: MAX_CONFIG_NODES,
    };
    let _ = dotenv::validate_with_options(&input, opts);
    let Ok(src) = SourceBuf::from_utf8(input.clone()) else {
        return;
    };
    let Ok(mut tree) = parse_dotenv_cst_with_options(src, opts) else {
        return;
    };
    assert_eq!(
        tree.render(),
        input,
        "Dotenv (expand={expand}) lossless CST render() != input"
    );

    if let Ok((tape, facts, _)) = project_dotenv_tape_with_options(&tree, opts)
        && let Ok(mut w) = DotenvWriter::new(write_opts)
    {
        let mut out = Vec::new();
        let _ = w.write_tree(&tape, facts.as_ref(), &mut out);
        let _ = w.finish(&mut out);
    }

    let adapter = DotenvCstAdapter::new(opts);
    let nodes = collect_cst_nodes(&tree, 32);
    if let Some(&nid) = nodes.get(usize::from(b1) % nodes.len())
        && let Ok(cid) = ChildId::node(nid)
    {
        let val = value_spec_for_byte(b1);
        match b1 % 6 {
            0 => {
                let _ = adapter.set(&mut tree, cid, val);
            }
            1 => {
                let _ = adapter.insert(
                    &mut tree,
                    cid,
                    position_for_byte(b1),
                    InsertSpec::Member {
                        key: String::from("NEW_VAR"),
                        value: val,
                    },
                );
            }
            2 => {
                let _ = adapter.delete(&mut tree, cid, comment_policy_for_byte(b1));
            }
            3 => {
                let _ = adapter.rename(&mut tree, cid, "RENAMED_VAR");
            }
            4 => {
                let _ = adapter.set_fact(
                    &mut tree,
                    cid,
                    FactEdit::InlineComment(String::from("env note")),
                );
            }
            _ => {
                let _ = adapter.delete_fact(&mut tree, cid, FactSelector::HeadComment);
            }
        }
    }
    let rendered = tree.render();
    let _ = dotenv::validate_with_options(&rendered, opts);
}

fn fuzz_properties(input: Vec<u8>, dups: Duplicates, write_opts: WriteOptions, b1: u8) {
    let opts = PropertiesOptions {
        duplicates: dups,
        max_nodes: MAX_CONFIG_NODES,
    };
    let _ = properties::validate_with_options(&input, opts);
    let Ok(src) = SourceBuf::from_utf8(input.clone()) else {
        return;
    };
    let Ok(mut tree) = parse_properties_cst_with_options(src, opts) else {
        return;
    };
    assert_eq!(
        tree.render(),
        input,
        "Java .properties lossless CST render() != input"
    );

    if let Ok((tape, facts, _)) = project_properties_tape_with_options(&tree, opts)
        && let Ok(mut w) = PropertiesWriter::new(write_opts)
    {
        let mut out = Vec::new();
        let _ = w.write_tree(&tape, facts.as_ref(), &mut out);
        let _ = w.finish(&mut out);
    }

    let adapter = PropertiesCstAdapter::new(opts);
    let nodes = collect_cst_nodes(&tree, 32);
    if let Some(&nid) = nodes.get(usize::from(b1) % nodes.len())
        && let Ok(cid) = ChildId::node(nid)
    {
        let val = value_spec_for_byte(b1);
        match b1 % 6 {
            0 => {
                let _ = adapter.set(&mut tree, cid, val);
            }
            1 => {
                let _ = adapter.insert(
                    &mut tree,
                    cid,
                    position_for_byte(b1),
                    InsertSpec::Member {
                        key: String::from("prop.new"),
                        value: val,
                    },
                );
            }
            2 => {
                let _ = adapter.delete(&mut tree, cid, comment_policy_for_byte(b1));
            }
            3 => {
                let _ = adapter.rename(&mut tree, cid, "prop.renamed");
            }
            4 => {
                let _ = adapter.set_fact(
                    &mut tree,
                    cid,
                    FactEdit::HeadComment(String::from("prop comment")),
                );
            }
            _ => {
                let _ = adapter.replace_raw(&mut tree, cid, "escaped\\=val");
            }
        }
    }
    let rendered = tree.render();
    let _ = properties::validate_with_options(&rendered, opts);
}

fn fuzz_lua(input: Vec<u8>, dups: Duplicates, write_opts: WriteOptions, b1: u8) {
    let opts = LuaOptions {
        duplicates: dups,
        max_depth: MAX_CONFIG_DEPTH,
        max_nodes: MAX_CONFIG_NODES,
    };
    let _ = lua::validate_with_options(&input, opts);
    let Ok(src) = SourceBuf::from_utf8(input.clone()) else {
        return;
    };
    let Ok(mut tree) = parse_lua_cst_with_options(src, opts) else {
        return;
    };
    assert_eq!(tree.render(), input, "Lua lossless CST render() != input");

    if let Ok((tape, facts, _)) = project_lua_tape_with_options(&tree, opts)
        && let Ok(mut w) = LuaWriter::new(write_opts)
    {
        let mut out = Vec::new();
        let _ = w.write_tree(&tape, facts.as_ref(), &mut out);
        let _ = w.finish(&mut out);
    }

    let adapter = LuaCstAdapter::new(opts);
    let nodes = collect_cst_nodes(&tree, 32);
    if let Some(&nid) = nodes.get(usize::from(b1) % nodes.len())
        && let Ok(cid) = ChildId::node(nid)
    {
        let val = value_spec_for_byte(b1);
        match b1 % 6 {
            0 => {
                let _ = adapter.set(&mut tree, cid, val);
            }
            1 => {
                let spec = if (b1 & 16) == 0 {
                    InsertSpec::Member {
                        key: String::from("lua_key"),
                        value: val,
                    }
                } else {
                    InsertSpec::Item(val)
                };
                let _ = adapter.insert(&mut tree, cid, position_for_byte(b1), spec);
            }
            2 => {
                let _ = adapter.delete(&mut tree, cid, comment_policy_for_byte(b1));
            }
            3 => {
                let _ = adapter.rename(&mut tree, cid, "lua_renamed");
            }
            4 => {
                let _ = adapter.set_fact(
                    &mut tree,
                    cid,
                    FactEdit::HeadComment(String::from("lua comment")),
                );
            }
            _ => {
                let _ = adapter.replace_raw(&mut tree, cid, "123");
            }
        }
    }
    let rendered = tree.render();
    let _ = lua::validate_with_options(&rendered, opts);
}

fuzz_target!(|data: &[u8]| {
    if data.len() < 3 || data.len() > MAX_FUZZ_INPUT {
        return;
    }

    let b0 = data[0];
    let b1 = data[1];
    let payload = &data[2..];

    let dups = duplicates_for_byte(b0 >> 3);
    let write_opts = WriteOptions {
        indent: (b0 >> 5) & 3,
        compact: (b0 & 0x80) != 0,
        sort_keys: (b1 & 64) != 0,
        ascii: (b1 & 128) != 0,
        ..WriteOptions::default()
    };

    // Exercise raw UTF-8 (or lossy UTF-8 fallback so every fuzz input reaches the parser & CST).
    let utf8_bytes = if core::str::from_utf8(payload).is_ok() {
        payload.to_vec()
    } else {
        // Also ensure invalid-UTF-8 rejection paths don't panic.
        let _ = toml::validate(payload);
        let _ = hcl::validate(payload);
        let _ = ini::validate(payload);
        let _ = dotenv::validate(payload);
        let _ = properties::validate(payload);
        let _ = lua::validate(payload);
        String::from_utf8_lossy(payload).into_owned().into_bytes()
    };

    match b0 % 8 {
        0 => fuzz_toml(utf8_bytes, TomlSpec::V1_0, write_opts, b1),
        1 => fuzz_toml(utf8_bytes, TomlSpec::V1_1, write_opts, b1),
        2 => fuzz_hcl(utf8_bytes, write_opts, b1),
        3 => fuzz_ini(utf8_bytes, dups, write_opts, b1),
        4 => fuzz_dotenv(utf8_bytes, false, dups, write_opts, b1),
        5 => fuzz_dotenv(utf8_bytes, true, dups, write_opts, b1),
        6 => fuzz_properties(utf8_bytes, dups, write_opts, b1),
        _ => fuzz_lua(utf8_bytes, dups, write_opts, b1),
    }
});
