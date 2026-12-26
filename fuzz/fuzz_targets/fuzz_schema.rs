#![no_main]

use libfuzzer_sys::fuzz_target;
use stury::ops::schema::codegen::{self, CodegenOptions, CodegenTarget, PythonStyle};
use stury::ops::schema::{
    CompatMode, EmptyResolver, InferOptions, SchemaLoadOptions, SubsumptionOptions,
    SubsumptionVerdict, ValidateOptions, ValidateScratch, analyze_impact, infer_json,
    infer_json_two_pass, infer_ndjson_two_pass, is_subschema, parse_ddl_schema_with_options,
    parse_json_schema, parse_xsd_schema, plan_migration, validate_json_bytes, validate_xml_bytes,
};

const MAX_FUZZ_INPUT: usize = 8 * 1024;

fuzz_target!(|data: &[u8]| {
    if data.len() < 2 || data.len() > MAX_FUZZ_INPUT {
        return;
    }
    let selector = data[0];
    let body = &data[1..];
    let split = (usize::from(selector) * body.len()) / 256;
    let (left, right) = body.split_at(split);

    let load_opts = SchemaLoadOptions {
        max_depth: 32,
        max_nodes: 2_048,
        ..SchemaLoadOptions::default()
    };

    let mut val_opts = ValidateOptions::default();
    val_opts.max_errors = 8;
    val_opts.max_steps = 50_000;
    val_opts.max_depth = 32;

    let mut sub_opts = SubsumptionOptions::default();
    sub_opts.max_dnf_branches = 16;
    sub_opts.max_depth = 16;
    sub_opts.max_fuel = 2_000;
    sub_opts.max_memo = 1_024;
    sub_opts.max_dfa_product_states = 2_048;
    let mut scratch = ValidateScratch::new();

    match selector & 3 {
        0 => {
            if let Ok(doc) = parse_json_schema(left, &load_opts, &EmptyResolver) {
                let _ = validate_json_bytes(&doc, right, &val_opts, &mut scratch);
                let _ = is_subschema(&doc, &doc, &sub_opts);
                let mut cg = CodegenOptions::default();
                for target in [
                    CodegenTarget::Rust,
                    CodegenTarget::TypeScript,
                    CodegenTarget::Python,
                    CodegenTarget::SqlDdl,
                    CodegenTarget::JsonSchema202012,
                ] {
                    cg.python_style = if (selector & 4) != 0 {
                        PythonStyle::TypedDict
                    } else {
                        PythonStyle::Dataclass
                    };
                    let _ = codegen::emit(&doc, target, &cg);
                }
                if let Ok(doc2) = parse_json_schema(right, &load_opts, &EmptyResolver)
                    && let SubsumptionVerdict::No(ce) = is_subschema(&doc, &doc2, &sub_opts)
                {
                    let w = ce.witness_json.as_bytes();
                    let r1 = validate_json_bytes(&doc, w, &val_opts, &mut scratch);
                    let r2 = validate_json_bytes(&doc2, w, &val_opts, &mut scratch);
                    if !r1.truncated && !r2.truncated {
                        assert!(r1.valid && !r2.valid, "0%-FP witness mismatch: {ce:?}");
                    }
                }
            }
        }
        1 => {
            if let Ok(sql) = core::str::from_utf8(left)
                && let Ok(doc) = parse_ddl_schema_with_options(sql, &load_opts)
            {
                let _ = validate_json_bytes(&doc, right, &val_opts, &mut scratch);
                let _ = codegen::emit(&doc, CodegenTarget::Rust, &CodegenOptions::default());
                let _ = codegen::emit(
                    &doc,
                    CodegenTarget::JsonSchema202012,
                    &CodegenOptions::default(),
                );
                if let Ok(sql2) = core::str::from_utf8(right)
                    && let Ok(doc2) = parse_ddl_schema_with_options(sql2, &load_opts)
                {
                    let mode = match (selector >> 2) & 3 {
                        0 => CompatMode::Backward,
                        1 => CompatMode::Forward,
                        _ => CompatMode::Full,
                    };
                    let rep = analyze_impact(&doc, &doc2, mode, &sub_opts);
                    let _ = plan_migration(&doc, &doc2, &rep);
                }
            }
        }
        2 => {
            if let Ok(doc) = parse_xsd_schema(left, &load_opts, &EmptyResolver) {
                let _ = validate_xml_bytes(&doc, right, &val_opts, &mut scratch);
                let _ = is_subschema(&doc, &doc, &sub_opts);
                let _ = codegen::emit(&doc, CodegenTarget::TypeScript, &CodegenOptions::default());
                if let Ok(doc2) = parse_xsd_schema(right, &load_opts, &EmptyResolver)
                    && let SubsumptionVerdict::No(ce) = is_subschema(&doc, &doc2, &sub_opts)
                {
                    let w = ce.witness_json.as_bytes();
                    let r1 = validate_xml_bytes(&doc, w, &val_opts, &mut scratch);
                    let r2 = validate_xml_bytes(&doc2, w, &val_opts, &mut scratch);
                    if !r1.truncated && !r2.truncated {
                        assert!(r1.valid && !r2.valid, "0%-FP XSD witness mismatch: {ce:?}");
                    }
                }
            }
        }
        _ => {
            let mut inf_opts = InferOptions::default();
            inf_opts.max_active_paths = 128;
            inf_opts.max_bytes = 256 * 1024;
            inf_opts.max_enum_values = 16;
            inf_opts.max_shape_clusters = 8;
            if let Ok(doc) = infer_json(body, inf_opts.clone()) {
                let _ = validate_json_bytes(&doc, body, &val_opts, &mut scratch);
                let _ = codegen::emit(
                    &doc,
                    CodegenTarget::JsonSchema202012,
                    &CodegenOptions::default(),
                );
            }
            if let Ok(doc2) = infer_json_two_pass(body, inf_opts.clone(), &val_opts) {
                let rep = validate_json_bytes(&doc2, body, &val_opts, &mut scratch);
                if !rep.truncated {
                    assert!(rep.valid, "two-pass inferred schema rejected input");
                }
            }
            if let Ok(doc3) = infer_ndjson_two_pass(body, inf_opts, &val_opts) {
                for line in body
                    .split(|&b| b == b'\n')
                    .map(<[u8]>::trim_ascii)
                    .filter(|t| !t.is_empty())
                {
                    let rep = validate_json_bytes(&doc3, line, &val_opts, &mut scratch);
                    if !rep.truncated {
                        assert!(rep.valid, "two-pass inferred NDJSON schema rejected line");
                    }
                }
            }
        }
    }
});
