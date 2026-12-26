//! Zero-scan `stury inspect [FILE...]` subcommand reporting O(1) container metadata,
//! schema, compression, encoding, and sniffer diagnostics across all formats.

#![forbid(unsafe_code)]

use std::io::{self, IsTerminal};
use std::sync::Arc;

use stury::formats::arrow::{ArrowFileSource, ArrowReadOptions, ArrowSchema, ArrowStreamReader};
use stury::formats::csv::{CsvOptions, sniff_csv_read_at};
use stury::formats::detect::{SniffConfidence, TextEncoding};
use stury::formats::parquet::ParquetSource;
use stury::formats::sheet::SheetReader;
use stury::formats::sty::{StyReadOptions, StyReader};
use stury::host::ReadAtByteRead;
use stury::model::columnar::{LogicalType, ScalarValue};
use stury::model::format::FormatId as F;

use super::args::CliOptions;
use super::cancel;
use super::config::{ProjectConfig, resolve_opt_for_file};
use super::diag::CliError as E;
use super::input::{Res, emit_scalar_report, input_files, into_ra, sf, ss, su};
use super::io::{compression_name, open_input_bounded};

fn enc_name(e: TextEncoding) -> &'static str {
    match e {
        TextEncoding::Utf8 => "utf-8",
        TextEncoding::Utf8Bom => "utf-8-bom",
        TextEncoding::Utf16Le => "utf-16le",
        TextEncoding::Utf16Be => "utf-16be",
        TextEncoding::Utf32Le => "utf-32le",
        TextEncoding::Utf32Be => "utf-32be",
        TextEncoding::Binary => "binary",
    }
}

fn conf_name(c: SniffConfidence) -> &'static str {
    match c {
        SniffConfidence::Unknown => "unknown",
        SniffConfidence::Low => "low",
        SniffConfidence::Medium => "medium",
        SniffConfidence::High => "high",
        SniffConfidence::Definite => "definite",
    }
}

pub(crate) fn logical_type_str(t: &LogicalType) -> String {
    match t {
        LogicalType::Null => "null".into(),
        LogicalType::Bool => "bool".into(),
        LogicalType::Int32 => "int32".into(),
        LogicalType::Int64 => "int64".into(),
        LogicalType::UInt64 => "uint64".into(),
        LogicalType::Float64 => "float64".into(),
        LogicalType::Decimal { precision, scale } => format!("decimal({precision},{scale})"),
        LogicalType::Utf8 => "utf8".into(),
        LogicalType::Binary => "binary".into(),
        LogicalType::Date32 => "date32".into(),
        LogicalType::Timestamp64 { .. } => "timestamp64".into(),
        LogicalType::Dict { value_type, .. } => format!("dict({})", logical_type_str(value_type)),
        LogicalType::List(inner) => format!("list({})", logical_type_str(inner)),
        LogicalType::Struct(fs) => format!("struct({} fields)", fs.len()),
        LogicalType::Variant => "variant".into(),
        _ => "unknown".into(),
    }
}

pub(crate) fn col_meta_scalar(
    name: impl Into<String>,
    ty: &LogicalType,
    nullable: Option<bool>,
) -> ScalarValue {
    let mut fs = vec![ss("name", name), ss("type", logical_type_str(ty))];
    if let Some(n) = nullable {
        fs.push(sf("nullable", ScalarValue::Bool(n)));
    }
    ScalarValue::Struct(fs)
}

fn arrow_schema_cols(schema: &ArrowSchema) -> ScalarValue {
    ScalarValue::List(
        schema
            .fields
            .iter()
            .map(|f| col_meta_scalar(&f.name, &f.logical_type(), Some(f.nullable)))
            .collect(),
    )
}

fn pq_codec_name(c: stury::formats::parquet::CompressionCodec) -> &'static str {
    use stury::formats::parquet::CompressionCodec as CC;
    match c {
        CC::Uncompressed => "uncompressed",
        CC::Snappy => "snappy",
        CC::Gzip => "gzip",
        CC::Lzo => "lzo",
        CC::Brotli => "brotli",
        CC::Lz4 => "lz4",
        CC::Zstd => "zstd",
        CC::Lz4Raw => "lz4_raw",
    }
}

fn inspect_one(fp: Option<&str>, o: &CliOptions) -> Result<ScalarValue, E> {
    cancel::check_cancelled()?;
    if let Some(path) = fp
        && super::db::is_dbsty_dir(path)
    {
        return super::db::inspect_dbsty(path);
    }
    let mut src = open_input_bounded(fp, o.max_memory, o.from)?;
    let name = src.name().to_owned();
    let byte_len = src.byte_len();
    let comp = src.compression();
    let fmt = src.detect_format(o.from, fp);
    let sniff = src.sniff_info().cloned();

    let mut fields = vec![
        ss("file", &name),
        ss("format", fmt.name()),
        ss("compression", compression_name(comp)),
    ];
    if let Some(len) = byte_len {
        fields.push(su("bytes", len));
    }
    if let Some(ref sn) = sniff {
        fields.extend([
            ss("encoding", enc_name(sn.encoding)),
            ss("confidence", conf_name(sn.confidence)),
            sf("score", ScalarValue::Int64(i64::from(sn.score))),
        ]);
        if !sn.alternatives.is_empty() {
            let alts = sn
                .alternatives
                .iter()
                .map(|(af, sc)| {
                    ScalarValue::Struct(vec![
                        ss("format", af.name()),
                        sf("score", ScalarValue::Int64(i64::from(*sc))),
                    ])
                })
                .collect();
            fields.push(sf("alternatives", ScalarValue::List(alts)));
        }
    }

    match fmt {
        F::Parquet => {
            let ra = into_ra(src, o.max_memory)?;
            let pq =
                ParquetSource::new(ra, None, Vec::new(), None).map_err(|e| E::rt_at(&name, e))?;
            fields.extend([
                su("rows", pq.num_rows()),
                su("row_groups", pq.num_row_groups() as u64),
            ]);
            let cols = pq
                .file_schema()
                .iter()
                .map(|c| col_meta_scalar(&c.name, &c.logical_type, Some(c.max_def_level > 0)))
                .collect();
            fields.push(sf("columns", ScalarValue::List(cols)));
            let rgs = pq
                .row_groups_meta()
                .into_iter()
                .map(|rg| {
                    let chunks = rg
                        .columns
                        .into_iter()
                        .map(|ch| {
                            let mut cf = vec![
                                ss("name", ch.name),
                                ss("codec", pq_codec_name(ch.codec)),
                                su("compressed_bytes", ch.compressed_size),
                            ];
                            if let Some(st) = ch.stats {
                                if let Some(nc) = st.null_count {
                                    cf.push(su("null_count", nc));
                                }
                                if let Some(min) = st.min {
                                    cf.push(sf("min", min));
                                }
                                if let Some(max) = st.max {
                                    cf.push(sf("max", max));
                                }
                            }
                            ScalarValue::Struct(cf)
                        })
                        .collect();
                    ScalarValue::Struct(vec![
                        su("index", rg.index as u64),
                        su("rows", rg.num_rows),
                        su("compressed_bytes", rg.total_compressed_size),
                        sf("columns", ScalarValue::List(chunks)),
                    ])
                })
                .collect();
            fields.push(sf("row_group_details", ScalarValue::List(rgs)));
        }
        F::ArrowIpc => {
            let ra = into_ra(src, o.max_memory)?;
            let mut head = [0u8; 6];
            let is_file =
                ra.len() >= 6 && ra.read_exact_at(0, &mut head).is_ok() && &head == b"ARROW1";
            if is_file {
                let arrow = ArrowFileSource::new(ra, ArrowReadOptions::default())
                    .map_err(|e| E::rt_at(&name, e))?;
                fields.extend([
                    ss("arrow_framing", "file"),
                    su("batches", arrow.num_batches() as u64),
                    sf("columns", arrow_schema_cols(arrow.arrow_schema())),
                ]);
            } else {
                let stream = ArrowStreamReader::try_new(
                    ReadAtByteRead::new(ra),
                    ArrowReadOptions::default(),
                )
                .map_err(|e| E::rt_at(&name, e))?;
                fields.extend([
                    ss("arrow_framing", "stream"),
                    sf("columns", arrow_schema_cols(stream.schema())),
                ]);
            }
        }
        F::Sty => {
            let ra = into_ra(src, o.max_memory)?;
            let sty =
                StyReader::open(ra, &StyReadOptions::default()).map_err(|e| E::rt_at(&name, e))?;
            let m = sty.meta();
            fields.extend([
                su("rows", m.row_count()),
                su("stripes", m.stripe_count() as u64),
                su("raw_bytes", m.table_raw_bytes()),
                su("stored_bytes", m.table_stored_bytes()),
            ]);
            let cols = m
                .column_names()
                .into_iter()
                .zip(m.logical_types())
                .map(|(n, ty)| col_meta_scalar(n, &ty, None))
                .collect();
            fields.push(sf("columns", ScalarValue::List(cols)));
        }
        F::Xlsx | F::Ods => {
            let raw = src.read_all_bounded(o.max_memory)?;
            let r = SheetReader::open(&raw).map_err(|e| E::rt_at(&name, e))?;
            fields.push(sf("date_1904", ScalarValue::Bool(r.date_1904())));
            let sheets: Vec<ScalarValue> = r
                .sheets()
                .iter()
                .map(|sh| {
                    ScalarValue::Struct(vec![
                        su("index", sh.index as u64),
                        ss("name", &sh.name),
                        sf("hidden", ScalarValue::Bool(sh.hidden)),
                    ])
                })
                .collect();
            fields.extend([
                su("sheet_count", sheets.len() as u64),
                sf("sheets", ScalarValue::List(sheets)),
            ]);
        }
        F::Csv | F::Tsv => {
            let ra = into_ra(src, o.max_memory)?;
            let co = CsvOptions {
                delimiter: o.delimiter.or((fmt == F::Tsv).then_some(b'\t')),
                quote: o.quote.unwrap_or(b'"'),
                has_header: o.header.or(o.no_header.then_some(false)),
                all_strings: o.all_strings,
                comment: o.comment,
                ..Default::default()
            };
            let sh = sniff_csv_read_at(Arc::as_ref(&ra), &co).map_err(|e| E::rt_at(&name, e))?;
            fields.extend([
                ss(
                    "delimiter",
                    if sh.delimiter == b'\t' {
                        "\\t".to_owned()
                    } else {
                        String::from(sh.delimiter as char)
                    },
                ),
                ss("quote", String::from(sh.quote as char)),
                sf("has_header", ScalarValue::Bool(sh.has_header)),
                sf(
                    "columns",
                    ScalarValue::List(
                        sh.columns
                            .into_iter()
                            .map(|c| col_meta_scalar(c.name, &c.logical_type, None))
                            .collect(),
                    ),
                ),
            ]);
        }
        _ => {}
    }

    Ok(ScalarValue::Struct(fields))
}

pub(crate) fn run_inspect(o: &CliOptions, cfg: Option<&ProjectConfig>) -> Res {
    if o.walked && o.files.is_empty() {
        return Err(E::usage("stury: no supported files found in directory"));
    }
    if o.files.is_empty() && io::stdin().is_terminal() {
        return Err(E::usage(
            "stury: inspect requires input file(s) or piped stdin",
        ));
    }
    let vals: Vec<ScalarValue> = input_files(o)
        .into_iter()
        .map(|fp| {
            let eff = resolve_opt_for_file(o, cfg, fp);
            inspect_one(fp, &eff)
        })
        .collect::<Result<_, _>>()?;
    emit_scalar_report(o, &vals)
}
