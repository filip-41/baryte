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

use super::args::{CliOptions, OutputFormat};
use super::diag::CliError as E;
use super::input::{Res, finish_out, input_files, into_ra, map_write_err};
use super::io::{compression_name, open_input_bounded};
use super::out::{OutWriter, check_binary_stdout_tty};
use super::render::SqValueSink;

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

fn arrow_schema_cols(schema: &ArrowSchema) -> ScalarValue {
    ScalarValue::List(
        schema
            .fields
            .iter()
            .map(|f| {
                ScalarValue::Struct(vec![
                    sfield("name", sstr(&f.name)),
                    sfield("type", sstr(logical_type_str(&f.logical_type()))),
                    sfield("nullable", ScalarValue::Bool(f.nullable)),
                ])
            })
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

fn sfield(k: &str, v: ScalarValue) -> (Box<str>, ScalarValue) {
    (Box::from(k), v)
}

fn sstr(s: impl Into<String>) -> ScalarValue {
    ScalarValue::Utf8(s.into())
}

fn inspect_one(fp: Option<&str>, o: &CliOptions) -> Result<ScalarValue, E> {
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
        sfield("file", sstr(&name)),
        sfield("format", sstr(fmt.name())),
        sfield("compression", sstr(compression_name(comp))),
    ];
    if let Some(len) = byte_len {
        fields.push(sfield("bytes", ScalarValue::UInt64(len)));
    }
    if let Some(ref sn) = sniff {
        fields.push(sfield("encoding", sstr(enc_name(sn.encoding))));
        fields.push(sfield("confidence", sstr(conf_name(sn.confidence))));
        fields.push(sfield("score", ScalarValue::Int64(i64::from(sn.score))));
        if !sn.alternatives.is_empty() {
            let alts = sn
                .alternatives
                .iter()
                .map(|(af, sc)| {
                    ScalarValue::Struct(vec![
                        sfield("format", sstr(af.name())),
                        sfield("score", ScalarValue::Int64(i64::from(*sc))),
                    ])
                })
                .collect();
            fields.push(sfield("alternatives", ScalarValue::List(alts)));
        }
    }

    match fmt {
        F::Parquet => {
            let ra = into_ra(src, o.max_memory)?;
            let pq =
                ParquetSource::new(ra, None, Vec::new(), None).map_err(|e| E::rt_at(&name, e))?;
            fields.push(sfield("rows", ScalarValue::UInt64(pq.num_rows())));
            fields.push(sfield(
                "row_groups",
                ScalarValue::UInt64(pq.num_row_groups() as u64),
            ));
            let cols: Vec<ScalarValue> = pq
                .file_schema()
                .iter()
                .map(|c| {
                    ScalarValue::Struct(vec![
                        sfield("name", sstr(&c.name)),
                        sfield("type", sstr(logical_type_str(&c.logical_type))),
                        sfield("nullable", ScalarValue::Bool(c.max_def_level > 0)),
                    ])
                })
                .collect();
            fields.push(sfield("columns", ScalarValue::List(cols)));
            let rgs: Vec<ScalarValue> = pq
                .row_groups_meta()
                .into_iter()
                .map(|rg| {
                    let chunks: Vec<ScalarValue> = rg
                        .columns
                        .into_iter()
                        .map(|ch| {
                            let mut cf = vec![
                                sfield("name", sstr(&ch.name)),
                                sfield("codec", sstr(pq_codec_name(ch.codec))),
                                sfield("compressed_bytes", ScalarValue::UInt64(ch.compressed_size)),
                            ];
                            if let Some(st) = ch.stats {
                                if let Some(nc) = st.null_count {
                                    cf.push(sfield("null_count", ScalarValue::UInt64(nc)));
                                }
                                if let Some(min) = st.min {
                                    cf.push(sfield("min", min));
                                }
                                if let Some(max) = st.max {
                                    cf.push(sfield("max", max));
                                }
                            }
                            ScalarValue::Struct(cf)
                        })
                        .collect();
                    ScalarValue::Struct(vec![
                        sfield("index", ScalarValue::UInt64(rg.index as u64)),
                        sfield("rows", ScalarValue::UInt64(rg.num_rows)),
                        sfield(
                            "compressed_bytes",
                            ScalarValue::UInt64(rg.total_compressed_size),
                        ),
                        sfield("columns", ScalarValue::List(chunks)),
                    ])
                })
                .collect();
            fields.push(sfield("row_group_details", ScalarValue::List(rgs)));
        }
        F::ArrowIpc => {
            let ra = into_ra(src, o.max_memory)?;
            let mut head = [0u8; 6];
            let is_file =
                ra.len() >= 6 && ra.read_exact_at(0, &mut head).is_ok() && &head == b"ARROW1";
            if is_file {
                let arrow = ArrowFileSource::new(ra, ArrowReadOptions::default())
                    .map_err(|e| E::rt_at(&name, e))?;
                fields.push(sfield("arrow_framing", sstr("file")));
                fields.push(sfield(
                    "batches",
                    ScalarValue::UInt64(arrow.num_batches() as u64),
                ));
                fields.push(sfield("columns", arrow_schema_cols(arrow.arrow_schema())));
            } else {
                let stream = ArrowStreamReader::try_new(
                    ReadAtByteRead::new(ra),
                    ArrowReadOptions::default(),
                )
                .map_err(|e| E::rt_at(&name, e))?;
                fields.push(sfield("arrow_framing", sstr("stream")));
                fields.push(sfield("columns", arrow_schema_cols(stream.schema())));
            }
        }
        F::Sty => {
            let ra = into_ra(src, o.max_memory)?;
            let sty =
                StyReader::open(ra, &StyReadOptions::default()).map_err(|e| E::rt_at(&name, e))?;
            let m = sty.meta();
            fields.push(sfield("rows", ScalarValue::UInt64(m.row_count())));
            fields.push(sfield(
                "stripes",
                ScalarValue::UInt64(m.stripe_count() as u64),
            ));
            fields.push(sfield(
                "raw_bytes",
                ScalarValue::UInt64(m.table_raw_bytes()),
            ));
            fields.push(sfield(
                "stored_bytes",
                ScalarValue::UInt64(m.table_stored_bytes()),
            ));
            let cols = m
                .column_names()
                .into_iter()
                .zip(m.logical_types())
                .map(|(n, ty)| {
                    ScalarValue::Struct(vec![
                        sfield("name", sstr(n)),
                        sfield("type", sstr(logical_type_str(&ty))),
                    ])
                })
                .collect();
            fields.push(sfield("columns", ScalarValue::List(cols)));
        }
        F::Xlsx | F::Ods => {
            let raw = src.read_all_bounded(o.max_memory)?;
            let r = SheetReader::open(&raw).map_err(|e| E::rt_at(&name, e))?;
            fields.push(sfield("date_1904", ScalarValue::Bool(r.date_1904())));
            let sheets: Vec<ScalarValue> = r
                .sheets()
                .iter()
                .map(|sh| {
                    ScalarValue::Struct(vec![
                        sfield("index", ScalarValue::UInt64(sh.index as u64)),
                        sfield("name", sstr(&sh.name)),
                        sfield("hidden", ScalarValue::Bool(sh.hidden)),
                    ])
                })
                .collect();
            fields.push(sfield(
                "sheet_count",
                ScalarValue::UInt64(sheets.len() as u64),
            ));
            fields.push(sfield("sheets", ScalarValue::List(sheets)));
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
            fields.push(sfield(
                "delimiter",
                sstr(if sh.delimiter == b'\t' {
                    "\\t".to_owned()
                } else {
                    String::from(sh.delimiter as char)
                }),
            ));
            fields.push(sfield("quote", sstr(String::from(sh.quote as char))));
            fields.push(sfield("has_header", ScalarValue::Bool(sh.has_header)));
            let cols = sh
                .columns
                .into_iter()
                .map(|c| {
                    ScalarValue::Struct(vec![
                        sfield("name", sstr(c.name)),
                        sfield("type", sstr(logical_type_str(&c.logical_type))),
                    ])
                })
                .collect();
            fields.push(sfield("columns", ScalarValue::List(cols)));
        }
        _ => {}
    }

    Ok(ScalarValue::Struct(fields))
}

pub(crate) fn run_inspect(o: &CliOptions) -> Res {
    if o.files.is_empty() && io::stdin().is_terminal() {
        return Err(E::usage(
            "stury: inspect requires input file(s) or piped stdin",
        ));
    }
    if let Some(OutputFormat::Format(out_f)) = o.to {
        check_binary_stdout_tty(o, out_f)?;
    }
    let mut out = OutWriter::for_options(o)?;
    let mut sink = SqValueSink::for_cli(o).map_err(E::use_err)?;
    let (mut em, mut tr) = (0u64, None);
    for fp in input_files(o) {
        let meta = inspect_one(fp, o)?;
        if let Err(e) = sink.emit_values(&[meta], &mut out, &mut em, &mut tr) {
            return map_write_err(e);
        }
    }
    if let Err(e) = sink.finish(&mut out) {
        return map_write_err(e);
    }
    finish_out(&mut out, o.exit_status, em, tr)
}
