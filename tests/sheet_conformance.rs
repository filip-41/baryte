//! Comprehensive conformance tests for `.xlsx`/`.xlsm` and `.ods` streaming reader,
//! ZIP/ZIP64 security, formula engine + DAG recalculation, Arrow `VectorBatch` + `TreeTape`
//! projection, and surgical OOXML/ODS writeback.

#![cfg(feature = "fmt-sheet")]

use std::collections::BTreeMap;
use std::error::Error as StdError;

use stury::formats::sheet::dates::{civil_from_days, days_from_civil, excel_serial_to_date32};
use stury::formats::sheet::formula::{eval_expr, parse_formula, recalculate_workbook};
use stury::formats::sheet::zip::{METHOD_STORE, ZipArchive, ZipWriter, crc32_ieee};
use stury::formats::sheet::{
    CellCoord, CellData, CellEdit, CellValue, PatchOptions, SheetData, SheetError, SheetFormat,
    SheetLimits, SheetReadOptions, SheetReader, SheetSelector, SheetTarget, WorkbookData,
    format_a1, parse_a1, patch_ods, patch_workbook, patch_xlsx, write_ods_batches,
    write_ods_workbook, write_xlsx_batches, write_xlsx_workbook,
};
use stury::host::{IoError, NeverCancel};
use stury::model::columnar::{
    ColumnData, DynMorselSource, LogicalType, MorselSource, ScalarValue, TimeUnit, VectorBatch,
};
use stury::model::{NodeKind, ParseError, ParseErrorKind};

fn sample_workbook(format: SheetFormat, date_1904: bool) -> WorkbookData {
    let mut s1 = SheetData::new("Sales");
    s1.set(0, 0, CellData::value(CellValue::Str("item".into())));
    s1.set(0, 1, CellData::value(CellValue::Str("qty".into())));
    s1.set(0, 2, CellData::value(CellValue::Str("price".into())));
    s1.set(0, 3, CellData::value(CellValue::Str("active".into())));
    s1.set(0, 4, CellData::value(CellValue::Str("sold_on".into())));
    s1.set(0, 5, CellData::value(CellValue::Str("ts".into())));

    let d1 = days_from_civil(2025, 7, 4) as i32;
    let d2 = days_from_civil(2026, 1, 15) as i32;
    let ts1 = i64::from(d1) * 86_400_000_000 + (12 * 3600 + 30 * 60) * 1_000_000;
    let ts2 = i64::from(d2) * 86_400_000_000 + (8 * 3600 + 15 * 60 + 45) * 1_000_000;

    s1.set(
        1,
        0,
        CellData::value(CellValue::Str("Widget Alpha Long Name".into())),
    );
    s1.set(1, 1, CellData::value(CellValue::Int(10)));
    s1.set(1, 2, CellData::value(CellValue::Float(19.5)));
    s1.set(1, 3, CellData::value(CellValue::Bool(true)));
    s1.set(1, 4, CellData::value(CellValue::Date(d1)));
    s1.set(1, 5, CellData::value(CellValue::Timestamp(ts1)));

    s1.set(2, 0, CellData::value(CellValue::Str("Gadget".into())));
    s1.set(2, 1, CellData::value(CellValue::Int(25)));
    s1.set(2, 2, CellData::value(CellValue::Float(4.25)));
    s1.set(2, 3, CellData::value(CellValue::Bool(false)));
    s1.set(2, 4, CellData::value(CellValue::Date(d2)));
    s1.set(2, 5, CellData::value(CellValue::Timestamp(ts2)));

    let mut s2 = SheetData::new("Summary");
    s2.set(0, 0, CellData::value(CellValue::Str("metric".into())));
    s2.set(0, 1, CellData::value(CellValue::Str("total".into())));
    s2.set(1, 0, CellData::value(CellValue::Str("units".into())));
    s2.set(
        1,
        1,
        CellData::formula("SUM(Sales!B2:B3)", CellValue::Int(35)),
    );

    WorkbookData {
        format,
        date_1904,
        sheets: vec![s1, s2],
    }
}

#[test]
fn xlsx_roundtrip_batches_morsel_source_and_tree_tape() {
    let wb = sample_workbook(SheetFormat::Xlsx, false);
    let bytes = write_xlsx_workbook(&wb).expect("write xlsx");

    let reader = SheetReader::open(&bytes).expect("open xlsx");
    assert_eq!(reader.format(), SheetFormat::Xlsx);
    assert!(!reader.date_1904());
    assert_eq!(reader.sheet_names(), vec!["Sales", "Summary"]);

    let opts = SheetReadOptions::default();
    let table_src = reader.to_table_source(&opts).expect("to_table_source");
    assert_eq!(table_src.row_count(), 2);
    let sch = table_src.sheet_schema();
    assert_eq!(sch.columns.len(), 6);
    assert_eq!(sch.columns[0].name, "item");
    assert_eq!(sch.columns[0].logical_type, LogicalType::Utf8);
    assert_eq!(sch.columns[1].logical_type, LogicalType::Int64);
    assert_eq!(sch.columns[2].logical_type, LogicalType::Float64);
    assert_eq!(sch.columns[3].logical_type, LogicalType::Bool);
    assert_eq!(sch.columns[4].logical_type, LogicalType::Date32);
    assert_eq!(
        sch.columns[5].logical_type,
        LogicalType::Timestamp64 {
            unit: TimeUnit::Microsecond,
            tz_id: 0
        }
    );

    // Stream through DynMorselSource cursor!
    let dyn_src: &dyn DynMorselSource<'static> = &table_src;
    let mut cursor = dyn_src.new_cursor();
    let mut out = VectorBatch::new_with_schema(dyn_src.schema(), 16);
    assert!(cursor.next_batch(&mut out, &NeverCancel).expect("batch 0"));
    assert_eq!(out.len(), 2);
    match &out.columns[1].data {
        ColumnData::FlatI64(v) => assert_eq!(v, &[10, 25]),
        other => panic!("expected FlatI64, got {other:?}"),
    }
    match &out.columns[4].data {
        ColumnData::FlatI32(v) => assert_eq!(
            v,
            &[
                days_from_civil(2025, 7, 4) as i32,
                days_from_civil(2026, 1, 15) as i32
            ]
        ),
        other => panic!("expected FlatI32 Date32, got {other:?}"),
    }
    assert!(!cursor.next_batch(&mut out, &NeverCancel).expect("eof"));

    // Round-trip batches -> write_xlsx_batches -> read_batches!
    let re_bytes =
        write_xlsx_batches("SalesCopy", sch, table_src.batches()).expect("write_xlsx_batches");
    let re_reader = SheetReader::open(&re_bytes).expect("reopen xlsx");
    let (re_sch, re_batches) = re_reader.read_batches(&opts).expect("re-read batches");
    assert_eq!(re_sch.sheet_name, "SalesCopy");
    assert_eq!(re_sch.columns, sch.columns);
    assert_eq!(re_batches.iter().map(VectorBatch::len).sum::<usize>(), 2);

    // TreeTape projection (both header-object and array modes).
    let tape = reader.to_tree_tape(&opts).expect("to_tree_tape");
    assert_eq!(tape.nodes()[0].kind(), Some(NodeKind::Object));
    assert_eq!(tape.container_len(0), Some(2));
    let has_date32 = tape
        .nodes()
        .iter()
        .any(|n| n.kind() == Some(NodeKind::Date32));
    let has_ts64 = tape
        .nodes()
        .iter()
        .any(|n| n.kind() == Some(NodeKind::Timestamp64));
    assert!(has_date32, "expected native Date32 node in TreeTape");
    assert!(has_ts64, "expected native Timestamp64 node in TreeTape");

    let scalar = tape.to_scalar(0);
    if let ScalarValue::Struct(sheets) = scalar {
        assert_eq!(sheets.len(), 2);
        assert_eq!(&*sheets[0].0, "Sales");
        assert_eq!(&*sheets[1].0, "Summary");
    } else {
        panic!("expected Struct root from TreeTape");
    }

    let arr_tape = reader
        .to_tree_tape(&SheetReadOptions {
            has_header: false,
            ..Default::default()
        })
        .expect("array tape");
    assert_eq!(arr_tape.container_len(0), Some(2));
}

#[test]
fn ods_roundtrip_all_value_types_and_mimetype_first() {
    let wb = sample_workbook(SheetFormat::Ods, false);
    let bytes = write_ods_workbook(&wb).expect("write ods");

    // Verify ODF 1.2 §3.3: `mimetype` is entry 0 and STORED uncompressed.
    let zip = ZipArchive::open(&bytes, &SheetLimits::default()).expect("open ods zip");
    assert_eq!(zip.entries()[0].name, "mimetype");
    assert_eq!(zip.entries()[0].method, METHOD_STORE);
    assert_eq!(
        zip.read_entry(&zip.entries()[0]).unwrap(),
        b"application/vnd.oasis.opendocument.spreadsheet"
    );

    let reader = SheetReader::open(&bytes).expect("open ods");
    assert_eq!(reader.format(), SheetFormat::Ods);
    assert_eq!(reader.sheet_names(), vec!["Sales", "Summary"]);

    let (sch, batches) = reader
        .read_batches(&SheetReadOptions::default())
        .expect("read ods batches");
    assert_eq!(sch.columns.len(), 6);
    assert_eq!(sch.columns[1].logical_type, LogicalType::Int64);
    assert_eq!(sch.columns[4].logical_type, LogicalType::Date32);
    assert_eq!(batches[0].len(), 2);

    // Round-trip batches -> write_ods_batches -> read_batches!
    let re_bytes = write_ods_batches("OdsCopy", &sch, &batches).expect("write_ods_batches");
    let re_reader = SheetReader::open(&re_bytes).expect("reopen ods");
    let (re_sch, re_batches) = re_reader
        .read_batches(&SheetReadOptions::default())
        .expect("re-read ods");
    assert_eq!(re_sch.sheet_name, "OdsCopy");
    assert_eq!(re_sch.columns, sch.columns);
    assert_eq!(re_batches[0].len(), 2);

    // Verify ODS percentage, currency, time duration, spaces/tabs/annotations.
    let custom_content = br#"<?xml version="1.0" encoding="UTF-8"?>
<office:document-content
  xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
  xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0"
  xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"
  office:version="1.2">
<office:body><office:spreadsheet>
<table:table table:name="Types">
  <table:table-row>
    <table:table-cell office:value-type="percentage" office:value="0.25"><text:p>25%</text:p></table:table-cell>
    <table:table-cell office:value-type="currency" office:currency="USD" office:value="99.95"><text:p>$99.95</text:p></table:table-cell>
    <table:table-cell office:value-type="time" office:time-value="PT12H0M0S"><text:p>12:00:00</text:p></table:table-cell>
    <table:table-cell office:value-type="string">
      <office:annotation><text:p>ignore note</text:p></office:annotation>
      <text:p>a<text:s text:c="2"/>b<text:tab/>c</text:p>
      <text:p>line2</text:p>
    </table:table-cell>
    <table:table-cell office:value-type="float" office:value="0" table:formula="of:=SUM([.A1:.B1])"><text:p>0</text:p></table:table-cell>
  </table:table-row>
</table:table>
</office:spreadsheet></office:body></office:document-content>"#;
    let mut zw = ZipWriter::new();
    zw.add_stored(
        "mimetype",
        b"application/vnd.oasis.opendocument.spreadsheet",
    )
    .unwrap();
    zw.add_deflated("content.xml", custom_content).unwrap();
    let ods_bytes = zw.finish().unwrap();

    let r = SheetReader::open(&ods_bytes).unwrap();
    let wb_eval = r
        .read_workbook(&SheetReadOptions {
            evaluate_formulas: true,
            ..Default::default()
        })
        .unwrap();
    let sh = &wb_eval.sheets[0];
    assert_eq!(sh.value_at(0, 0), &CellValue::Float(0.25));
    assert_eq!(sh.value_at(0, 1), &CellValue::Float(99.95));
    assert_eq!(sh.value_at(0, 2), &CellValue::Float(0.5));
    assert_eq!(sh.value_at(0, 3), &CellValue::Str("a  b\tc\nline2".into()));
    assert_eq!(sh.value_at(0, 4), &CellValue::Float(100.2));
}

#[test]
fn xlsx_1900_and_1904_epoch_dates_and_custom_styles() {
    // 1900 epoch Lotus 1-2-3 leap-day verification:
    assert_eq!(
        civil_from_days(i64::from(excel_serial_to_date32(1.0, false).unwrap())),
        (1900, 1, 1)
    );
    assert_eq!(
        civil_from_days(i64::from(excel_serial_to_date32(59.0, false).unwrap())),
        (1900, 2, 28)
    );
    assert_eq!(
        civil_from_days(i64::from(excel_serial_to_date32(61.0, false).unwrap())),
        (1900, 3, 1)
    );
    // 1904 epoch: serial 0 = 1904-01-01.
    assert_eq!(
        civil_from_days(i64::from(excel_serial_to_date32(0.0, true).unwrap())),
        (1904, 1, 1)
    );

    // Round-trip a 1904-epoch workbook!
    let wb1904 = sample_workbook(SheetFormat::Xlsx, true);
    let bytes1904 = write_xlsx_workbook(&wb1904).expect("write 1904 xlsx");
    let r1904 = SheetReader::open(&bytes1904).expect("open 1904 xlsx");
    assert!(r1904.date_1904());
    let read_back = r1904
        .read_workbook(&SheetReadOptions::default())
        .expect("read 1904 wb");
    assert_eq!(
        read_back.sheets[0].value_at(1, 4),
        &CellValue::Date(days_from_civil(2025, 7, 4) as i32)
    );
    assert_eq!(
        read_back.sheets[0].value_at(1, 5),
        wb1904.sheets[0].value_at(1, 5)
    );

    // Verify custom formatCode & cellStyleXfs inheritance in styles.xml + rich sharedStrings + inlineStr!
    let mut zw = ZipWriter::new();
    zw.add_deflated(
        "xl/workbook.xml",
        br#"<?xml version="1.0" encoding="UTF-8"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
<sheets><sheet name="Dates" sheetId="1" r:id="rId1"/></sheets></workbook>"#,
    )
    .unwrap();
    zw.add_deflated(
        "xl/_rels/workbook.xml.rels",
        br#"<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
</Relationships>"#,
    )
    .unwrap();
    zw.add_deflated(
        "xl/styles.xml",
        br#"<?xml version="1.0" encoding="UTF-8"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
<numFmts count="1"><numFmt numFmtId="164" formatCode="yyyy-mm-dd hh:mm:ss"/></numFmts>
<cellStyleXfs count="2"><xf numFmtId="0"/><xf numFmtId="164"/></cellStyleXfs>
<cellXfs count="3">
  <xf numFmtId="0" xfId="0"/>
  <xf numFmtId="164" xfId="0" applyNumberFormat="1"/>
  <xf numFmtId="0" xfId="1" applyNumberFormat="0"/>
</cellXfs></styleSheet>"#,
    )
    .unwrap();
    zw.add_deflated(
        "xl/sharedStrings.xml",
        br#"<?xml version="1.0" encoding="UTF-8"?>
<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="1" uniqueCount="1">
  <si><r><t>Hello</t></r><r><t>_x0020_World</t></r><rPh sb="0" eb="5"><t>ignored</t></rPh></si>
</sst>"#,
    )
    .unwrap();
    zw.add_deflated(
        "xl/worksheets/sheet1.xml",
        br#"<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>
<row r="1">
  <c r="A1" t="s"><v>0</v></c>
  <c r="B1" t="inlineStr"><is><t>InlineText</t></is></c>
  <c r="C1" s="1"><v>45842.5</v></c>
  <c r="D1" s="2"><v>45842.25</v></c>
  <c r="E1" t="e"><v>#DIV/0!</v></c>
</row>
<row r="2">
  <c r="A2"><v>10</v></c>
  <c r="B2"><v>5</v></c>
  <c r="C2"><f t="shared" si="0" ref="C2:C3">A2+B2</f><v>0</v></c>
</row>
<row r="3">
  <c r="A3"><v>20</v></c>
  <c r="B3"><v>7</v></c>
  <c r="C3"><f t="shared" si="0"/><v>0</v></c>
</row>
</sheetData></worksheet>"#,
    )
    .unwrap();
    let custom_xlsx = zw.finish().unwrap();

    let r = SheetReader::open(&custom_xlsx).unwrap();
    let wb = r
        .read_workbook(&SheetReadOptions {
            evaluate_formulas: true,
            ..Default::default()
        })
        .unwrap();
    let sh = &wb.sheets[0];
    assert_eq!(sh.value_at(0, 0), &CellValue::Str("Hello World".into()));
    assert_eq!(sh.value_at(0, 1), &CellValue::Str("InlineText".into()));
    let expected_noon = days_from_civil(2025, 7, 4) * 86_400_000_000 + 12 * 3600 * 1_000_000;
    let expected_6am = days_from_civil(2025, 7, 4) * 86_400_000_000 + 6 * 3600 * 1_000_000;
    assert_eq!(sh.value_at(0, 2), &CellValue::Timestamp(expected_noon));
    assert_eq!(sh.value_at(0, 3), &CellValue::Timestamp(expected_6am));
    assert_eq!(sh.value_at(0, 4), &CellValue::Error("#DIV/0!".into()));
    // Shared formula evaluated properly on both master C2 and shifted follower C3!
    assert_eq!(sh.value_at(1, 2), &CellValue::Int(15));
    assert_eq!(sh.value_at(2, 2), &CellValue::Int(27));
}

#[test]
fn ods_repeated_cell_expansion_cap_dos_protection() {
    // 1. Legitimate LibreOffice-style trailing 1,048,576 empty rows & 16,384 empty cols: O(1) RAM!
    let empty_repeat_xml = br#"<?xml version="1.0" encoding="UTF-8"?>
<office:document-content
  xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
  xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0"
  xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">
<office:body><office:spreadsheet>
<table:table table:name="Sparse">
  <table:table-row>
    <table:table-cell office:value-type="float" office:value="42"><text:p>42</text:p></table:table-cell>
    <table:table-cell table:number-columns-repeated="16383"/>
  </table:table-row>
  <table:table-row table:number-rows-repeated="1048575">
    <table:table-cell table:number-columns-repeated="16384"/>
  </table:table-row>
</table:table>
</office:spreadsheet></office:body></office:document-content>"#;
    let mut zw = ZipWriter::new();
    zw.add_stored(
        "mimetype",
        b"application/vnd.oasis.opendocument.spreadsheet",
    )
    .unwrap();
    zw.add_deflated("content.xml", empty_repeat_xml).unwrap();
    let safe_ods = zw.finish().unwrap();

    let r = SheetReader::open(&safe_ods).expect("open sparse ods");
    let wb = r
        .read_workbook(&SheetReadOptions::default())
        .expect("parse sparse ods");
    assert_eq!(wb.sheets[0].cells.len(), 1);
    assert_eq!(wb.sheets[0].value_at(0, 0), &CellValue::Int(42));

    // 2. Malicious DoS: non-empty cell repeated 1,048,576 times -> rejected immediately!
    let bomb_col_xml = br#"<?xml version="1.0" encoding="UTF-8"?>
<office:document-content
  xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
  xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0"
  xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">
<office:body><office:spreadsheet>
<table:table table:name="Bomb">
  <table:table-row>
    <table:table-cell office:value-type="float" office:value="1" table:number-columns-repeated="1048576"><text:p>1</text:p></table:table-cell>
  </table:table-row>
</table:table>
</office:spreadsheet></office:body></office:document-content>"#;
    let mut zw2 = ZipWriter::new();
    zw2.add_stored(
        "mimetype",
        b"application/vnd.oasis.opendocument.spreadsheet",
    )
    .unwrap();
    zw2.add_deflated("content.xml", bomb_col_xml).unwrap();
    let bomb_ods = zw2.finish().unwrap();

    let r2 = SheetReader::open(&bomb_ods).unwrap();
    let err = r2.read_workbook(&SheetReadOptions::default()).unwrap_err();
    assert!(matches!(err, SheetError::LimitExceeded(_)), "got {err:?}");

    // 3. Malicious DoS: non-empty row repeated beyond max_repeat_cells -> rejected!
    let bomb_row_xml = br#"<?xml version="1.0" encoding="UTF-8"?>
<office:document-content
  xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
  xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0"
  xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">
<office:body><office:spreadsheet>
<table:table table:name="BombRow">
  <table:table-row table:number-rows-repeated="5000">
    <table:table-cell office:value-type="float" office:value="1"><text:p>1</text:p></table:table-cell>
  </table:table-row>
</table:table>
</office:spreadsheet></office:body></office:document-content>"#;
    let mut zw3 = ZipWriter::new();
    zw3.add_stored(
        "mimetype",
        b"application/vnd.oasis.opendocument.spreadsheet",
    )
    .unwrap();
    zw3.add_deflated("content.xml", bomb_row_xml).unwrap();
    let bomb_row_ods = zw3.finish().unwrap();
    let r3 = SheetReader::open(&bomb_row_ods).unwrap();
    let err3 = r3
        .read_workbook(&SheetReadOptions {
            limits: SheetLimits {
                max_repeat_cells: 100,
                ..Default::default()
            },
            ..Default::default()
        })
        .unwrap_err();
    assert!(matches!(err3, SheetError::LimitExceeded(_)), "got {err3:?}");
}

#[test]
fn zip_bomb_zip_slip_crc_and_security_rejections() {
    // 1. Cumulative decompression-bomb budget (2 entries x 40 KiB > 64 KiB budget).
    let payload = vec![b'A'; 40 * 1024];
    let mut zw = ZipWriter::new();
    zw.add_deflated("a.txt", &payload).unwrap();
    zw.add_deflated("b.txt", &payload).unwrap();
    let zbytes = zw.finish().unwrap();

    let tight_limits = SheetLimits {
        max_uncompressed_bytes: 64 * 1024,
        ..Default::default()
    };
    let archive = ZipArchive::open(&zbytes, &tight_limits).unwrap();
    assert_eq!(
        archive.read_entry(&archive.entries()[0]).unwrap().len(),
        40 * 1024
    );
    let err = archive.read_entry(&archive.entries()[1]).unwrap_err();
    assert!(matches!(err, SheetError::LimitExceeded(_)), "got {err:?}");

    // 2. max_entries cap.
    let err_entries = ZipArchive::open(
        &zbytes,
        &SheetLimits {
            max_entries: 1,
            ..Default::default()
        },
    )
    .err()
    .unwrap();
    assert!(matches!(err_entries, SheetError::LimitExceeded(_)));

    // 3. Zip-slip path rejection on both writer and raw forged archive!
    let mut bad_zw = ZipWriter::new();
    assert!(matches!(
        bad_zw.add_stored("../escape.xml", b"x"),
        Err(SheetError::InvalidZip(_))
    ));
    assert!(matches!(
        bad_zw.add_stored("/etc/passwd", b"x"),
        Err(SheetError::InvalidZip(_))
    ));
    assert!(matches!(
        bad_zw.add_stored("C:\\evil.xml", b"x"),
        Err(SheetError::InvalidZip(_))
    ));

    // Forge a valid ZIP containing `a/../b.xml` by mutating a clean 10-byte entry name in place.
    let mut forged = {
        let mut w = ZipWriter::new();
        w.add_stored("aa/bb/c.xm", b"hi").unwrap();
        w.finish().unwrap()
    };
    for idx in 0..forged.len().saturating_sub(10) {
        if &forged[idx..idx + 10] == b"aa/bb/c.xm" {
            forged[idx..idx + 10].copy_from_slice(b"aa/../c.xm");
        }
    }
    let err_slip = ZipArchive::open(&forged, &SheetLimits::default())
        .err()
        .unwrap();
    assert!(
        matches!(err_slip, SheetError::InvalidZip(_)),
        "got {err_slip:?}"
    );

    // 4. CRC-32 mismatch rejection.
    let mut bad_crc = {
        let mut w = ZipWriter::new();
        w.add_stored("ok.txt", b"hello world").unwrap();
        w.finish().unwrap()
    };
    let pos = bad_crc
        .windows(11)
        .position(|w| w == b"hello world")
        .unwrap();
    bad_crc[pos] ^= 0xFF;
    let bad_arc = ZipArchive::open(&bad_crc, &SheetLimits::default()).unwrap();
    let err_crc = bad_arc.read_entry(&bad_arc.entries()[0]).unwrap_err();
    assert!(
        matches!(err_crc, SheetError::InvalidZip(_)),
        "got {err_crc:?}"
    );

    // 5. Legacy OLE2 `.xls` / encrypted OOXML header rejection.
    let ole2 = [0xD0u8, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1, 0, 0, 0, 0];
    let err_ole = SheetReader::open(&ole2).err().unwrap();
    assert!(matches!(err_ole, SheetError::Unsupported(_)));

    // 6. XML DOCTYPE billion-laughs DTD bomb rejection.
    let dtd_xml =
        br#"<?xml version="1.0"?><!DOCTYPE lol [<!ENTITY lol "lol">]><office:document-content/>"#;
    let mut dtd_zw = ZipWriter::new();
    dtd_zw.add_deflated("content.xml", dtd_xml).unwrap();
    let dtd_zip = dtd_zw.finish().unwrap();
    let err_dtd = SheetReader::open(&dtd_zip).err().unwrap();
    assert!(
        matches!(err_dtd, SheetError::InvalidXml(_)),
        "got {err_dtd:?}"
    );
}

#[test]
fn zip64_eocd64_locator_and_cd_extra_parsing() {
    // Hand-craft a minimal valid ZIP64 archive using 0xFFFF / 0xFFFFFFFF sentinels + ZIP64 extra.
    let name = b"hello.txt";
    let payload = b"zip64 works!";
    let crc = crc32_ieee(payload);

    let mut buf = Vec::new();
    // LFH with ZIP64 extra (uncomp + comp)
    buf.extend_from_slice(&0x0403_4B50u32.to_le_bytes());
    buf.extend_from_slice(&45u16.to_le_bytes()); // ver needed
    buf.extend_from_slice(&0u16.to_le_bytes()); // flags
    buf.extend_from_slice(&0u16.to_le_bytes()); // STORED
    buf.extend_from_slice(&0u16.to_le_bytes()); // time
    buf.extend_from_slice(&0u16.to_le_bytes()); // date
    buf.extend_from_slice(&crc.to_le_bytes());
    buf.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    buf.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    buf.extend_from_slice(&(name.len() as u16).to_le_bytes());
    buf.extend_from_slice(&20u16.to_le_bytes()); // extra len
    buf.extend_from_slice(name);
    buf.extend_from_slice(&0x0001u16.to_le_bytes());
    buf.extend_from_slice(&16u16.to_le_bytes());
    buf.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    buf.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    buf.extend_from_slice(payload);

    let cd_off = buf.len() as u64;
    // CDFH with ZIP64 sentinels for uncomp, comp, offset
    buf.extend_from_slice(&0x0201_4B50u32.to_le_bytes());
    buf.extend_from_slice(&45u16.to_le_bytes());
    buf.extend_from_slice(&45u16.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&crc.to_le_bytes());
    buf.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    buf.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    buf.extend_from_slice(&(name.len() as u16).to_le_bytes());
    buf.extend_from_slice(&28u16.to_le_bytes()); // 4 + 24
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    buf.extend_from_slice(name);
    buf.extend_from_slice(&0x0001u16.to_le_bytes());
    buf.extend_from_slice(&24u16.to_le_bytes());
    buf.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    buf.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    buf.extend_from_slice(&0u64.to_le_bytes());
    let cd_size = (buf.len() as u64) - cd_off;

    // ZIP64 EOCD
    let eocd64_off = buf.len() as u64;
    buf.extend_from_slice(&0x0606_4B50u32.to_le_bytes());
    buf.extend_from_slice(&44u64.to_le_bytes());
    buf.extend_from_slice(&45u16.to_le_bytes());
    buf.extend_from_slice(&45u16.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&1u64.to_le_bytes());
    buf.extend_from_slice(&1u64.to_le_bytes());
    buf.extend_from_slice(&cd_size.to_le_bytes());
    buf.extend_from_slice(&cd_off.to_le_bytes());

    // ZIP64 EOCD Locator
    buf.extend_from_slice(&0x0706_4B50u32.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&eocd64_off.to_le_bytes());
    buf.extend_from_slice(&1u32.to_le_bytes());

    // Classic EOCD with sentinels
    buf.extend_from_slice(&0x0605_4B50u32.to_le_bytes());
    buf.extend_from_slice(&0xFFFFu16.to_le_bytes());
    buf.extend_from_slice(&0xFFFFu16.to_le_bytes());
    buf.extend_from_slice(&0xFFFFu16.to_le_bytes());
    buf.extend_from_slice(&0xFFFFu16.to_le_bytes());
    buf.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    buf.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());

    let arc = ZipArchive::open(&buf, &SheetLimits::default()).expect("open zip64");
    assert_eq!(arc.entries().len(), 1);
    assert_eq!(arc.entries()[0].name, "hello.txt");
    assert_eq!(arc.read_entry(&arc.entries()[0]).unwrap(), payload);
}

#[test]
fn formula_engine_core_functions_dag_recalc_and_cycle_detection() {
    let mut wb = WorkbookData::new(SheetFormat::Xlsx);
    let mut s1 = SheetData::new("Data");
    // Column A: keys, Column B: values, Column C: categories
    s1.set(0, 0, CellData::value(CellValue::Str("apple".into())));
    s1.set(0, 1, CellData::value(CellValue::Int(10)));
    s1.set(0, 2, CellData::value(CellValue::Str("fruit".into())));

    s1.set(1, 0, CellData::value(CellValue::Str("carrot".into())));
    s1.set(1, 1, CellData::value(CellValue::Int(20)));
    s1.set(1, 2, CellData::value(CellValue::Str("veg".into())));

    s1.set(2, 0, CellData::value(CellValue::Str("banana".into())));
    s1.set(2, 1, CellData::value(CellValue::Int(30)));
    s1.set(2, 2, CellData::value(CellValue::Str("fruit".into())));

    s1.set(
        3,
        0,
        CellData::value(CellValue::Str("  hello   world  ".into())),
    );
    s1.set(3, 1, CellData::value(CellValue::Float(12.345)));

    let mut s2 = SheetData::new("My Sheet");
    s2.set(0, 0, CellData::value(CellValue::Int(100)));

    wb.sheets.push(s1);
    wb.sheets.push(s2);

    let eval = |f: &str| {
        let ast = parse_formula(f, 64).unwrap_or_else(|e| panic!("parse `{f}` failed: {e}"));
        eval_expr(&ast, &wb, 0)
    };

    // Arithmetic, precedence, unary, percent, concat, comparisons, cross-sheet refs
    assert_eq!(eval("=2 + 3 * 4 ^ 2"), CellValue::Int(50));
    assert_eq!(eval("=-5 + 50% * 10"), CellValue::Int(0));
    assert_eq!(eval(r#"="Hi " & A1"#), CellValue::Str("Hi apple".into()));
    assert_eq!(eval("='My Sheet'!$A$1 + $B$1"), CellValue::Int(110));
    assert_eq!(eval("=B1 < B2"), CellValue::Bool(true));
    assert_eq!(eval("=B1 <> B2"), CellValue::Bool(true));

    // Aggregation functions
    assert_eq!(eval("=SUM(B1:B3)"), CellValue::Int(60));
    assert_eq!(eval("=AVERAGE(B1:B3)"), CellValue::Int(20));
    assert_eq!(eval("=AVG(B1:B3)"), CellValue::Int(20));
    assert_eq!(eval("=MIN(B1:B3)"), CellValue::Int(10));
    assert_eq!(eval("=MAX(B1:B3)"), CellValue::Int(30));
    assert_eq!(eval("=COUNT(A1:B3)"), CellValue::Int(3));
    assert_eq!(eval("=COUNTA(A1:B3)"), CellValue::Int(6));
    assert_eq!(eval(r#"=SUMIF(C1:C3, "fruit", B1:B3)"#), CellValue::Int(40));
    assert_eq!(eval(r#"=COUNTIF(B1:B3, ">=20")"#), CellValue::Int(2));

    // Logic functions
    assert_eq!(
        eval("=IF(B1=10, \"yes\", \"no\")"),
        CellValue::Str("yes".into())
    );
    assert_eq!(eval("=IFS(B1>50, 1, B2=20, 2, TRUE, 3)"), CellValue::Int(2));
    assert_eq!(eval("=IFERROR(1/0, 99)"), CellValue::Int(99));
    assert_eq!(eval("=AND(TRUE, B1=10, B2=20)"), CellValue::Bool(true));
    assert_eq!(eval("=OR(FALSE, B1=99, B3=30)"), CellValue::Bool(true));
    assert_eq!(eval("=NOT(FALSE)"), CellValue::Bool(true));

    // Math functions
    assert_eq!(eval("=ROUND(B4, 2)"), CellValue::Float(12.35));
    assert_eq!(eval("=ABS(-42.5)"), CellValue::Float(42.5));
    assert_eq!(eval("=FLOOR(17, 5)"), CellValue::Int(15));
    assert_eq!(eval("=CEILING(17, 5)"), CellValue::Int(20));

    // Text functions
    assert_eq!(eval("=LEN(A1)"), CellValue::Int(5));
    assert_eq!(eval("=LEFT(A1, 3)"), CellValue::Str("app".into()));
    assert_eq!(eval("=RIGHT(A1, 2)"), CellValue::Str("le".into()));
    assert_eq!(eval("=MID(A1, 2, 3)"), CellValue::Str("ppl".into()));
    assert_eq!(eval("=UPPER(A1)"), CellValue::Str("APPLE".into()));
    assert_eq!(eval("=LOWER(\"ABC\")"), CellValue::Str("abc".into()));
    assert_eq!(eval("=TRIM(A4)"), CellValue::Str("hello world".into()));
    assert_eq!(
        eval("=CONCAT(A1, \"-\", B1)"),
        CellValue::Str("apple-10".into())
    );
    assert_eq!(
        eval("=CONCATENATE(A1, \":\", A2)"),
        CellValue::Str("apple:carrot".into())
    );

    // Lookup functions
    assert_eq!(
        eval("=VLOOKUP(\"carrot\", A1:B3, 2, FALSE)"),
        CellValue::Int(20)
    );
    assert_eq!(eval("=INDEX(A1:C3, 3, 1)"), CellValue::Str("banana".into()));
    assert_eq!(eval("=MATCH(\"banana\", A1:A3, 0)"), CellValue::Int(3));
    assert_eq!(eval("=MATCH(25, B1:B3, 1)"), CellValue::Int(2));

    // Dependency DAG topological dirty-cell recalculation across sheets!
    let mut dag_wb = WorkbookData::new(SheetFormat::Xlsx);
    let mut sh0 = SheetData::new("Inputs");
    sh0.set(0, 0, CellData::value(CellValue::Int(5))); // A1 = 5
    sh0.set(0, 1, CellData::formula("A1 * 2", CellValue::Int(0))); // B1 = 10
    sh0.set(0, 2, CellData::formula("B1 + 7", CellValue::Int(0))); // C1 = 17
    // Mutual cycle: D1 = E1 + 1, E1 = D1 + 1, F1 = D1 * 2
    sh0.set(0, 3, CellData::formula("E1 + 1", CellValue::Int(0)));
    sh0.set(0, 4, CellData::formula("D1 + 1", CellValue::Int(0)));
    sh0.set(0, 5, CellData::formula("D1 * 2", CellValue::Int(0)));
    let mut sh1 = SheetData::new("Out");
    sh1.set(0, 0, CellData::formula("Inputs!C1 * 10", CellValue::Int(0))); // 170
    dag_wb.sheets.push(sh0);
    dag_wb.sheets.push(sh1);

    let report = recalculate_workbook(&mut dag_wb, None, &SheetLimits::default()).unwrap();
    assert_eq!(dag_wb.sheets[0].value_at(0, 1), &CellValue::Int(10));
    assert_eq!(dag_wb.sheets[0].value_at(0, 2), &CellValue::Int(17));
    assert_eq!(dag_wb.sheets[1].value_at(0, 0), &CellValue::Int(170));
    assert_eq!(
        dag_wb.sheets[0].value_at(0, 3),
        &CellValue::Error("#CYCLE!".into())
    );
    assert_eq!(
        dag_wb.sheets[0].value_at(0, 4),
        &CellValue::Error("#CYCLE!".into())
    );
    assert_eq!(
        dag_wb.sheets[0].value_at(0, 5),
        &CellValue::Error("#CYCLE!".into())
    );
    assert_eq!(report.cycles.len(), 3);

    // Dirty-only recalculation: mutate Inputs!A1 = 12, only dependents B1, C1, Out!A1 recalc!
    dag_wb.sheets[0].set(0, 0, CellData::value(CellValue::Int(12)));
    let dirty_rep = recalculate_workbook(
        &mut dag_wb,
        Some(&[(0, CellCoord::new(0, 0))]),
        &SheetLimits::default(),
    )
    .unwrap();
    assert_eq!(dag_wb.sheets[0].value_at(0, 1), &CellValue::Int(24));
    assert_eq!(dag_wb.sheets[0].value_at(0, 2), &CellValue::Int(31));
    assert_eq!(dag_wb.sheets[1].value_at(0, 0), &CellValue::Int(310));
    assert!(dirty_rep.cycles.is_empty());
    assert_eq!(dirty_rep.updated.len(), 3);
}

#[test]
fn surgical_ooxml_writeback_preserves_untouched_entries_and_sanitizes_calc_chain() {
    // Construct a realistic macro-enabled `.xlsm` archive with styles, custom chart drawing,
    // binary VBA macro project, calcChain.xml, sharedStrings (plain + rich text), and 2 sheets.
    let styles_xml = br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?><styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><fonts count="1"><font><name val="Calibri"/></font></fonts><fills count="1"><fill><patternFill patternType="none"/></fill></fills><borders count="1"><border/></borders><cellXfs count="2"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/><xf numFmtId="14" fontId="0" fillId="0" borderId="0" applyNumberFormat="1"/></cellXfs></styleSheet>"#;
    let chart_xml = br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?><c:chartSpace xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart"><c:chart><c:title>Quarterly Revenue</c:title></c:chart></c:chartSpace>"#;
    let vba_bin: Vec<u8> = (0..512u32).map(|i| ((i * 37 + 13) & 0xFF) as u8).collect();
    let calc_chain_xml = br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?><calcChain xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><c r="C2" i="1"/><c r="C3" i="1"/></calcChain>"#;

    let content_types = br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Default Extension="bin" ContentType="application/vnd.ms-office.vbaProject"/>
  <Override PartName="/xl/workbook.xml" ContentType="application/vnd.ms-excel.sheet.macroEnabled.main+xml"/>
  <Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
  <Override PartName="/xl/worksheets/sheet2.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
  <Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>
  <Override PartName="/xl/sharedStrings.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"/>
  <Override PartName="/xl/calcChain.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.calcChain+xml"/>
  <Override PartName="/xl/drawings/chart1.xml" ContentType="application/vnd.openxmlformats-officedocument.drawingml.chart+xml"/>
</Types>"#;

    let wb_xml = br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheets>
    <sheet name="Model" sheetId="1" r:id="rId1"/>
    <sheet name="Notes" sheetId="2" r:id="rId2"/>
  </sheets>
  <calcPr calcId="191029"/>
</workbook>"#;

    let wb_rels = br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet2.xml"/>
  <Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
  <Relationship Id="rId4" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/sharedStrings" Target="sharedStrings.xml"/>
  <Relationship Id="rId5" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/calcChain" Target="calcChain.xml"/>
  <Relationship Id="rId6" Type="http://schemas.microsoft.com/office/2006/relationships/vbaProject" Target="vbaProject.bin"/>
</Relationships>"#;

    let sst_xml = br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="2" uniqueCount="2">
  <si><t>Qty</t></si>
  <si><r><t>RichTitle</t></r></si>
</sst>"#;

    let sheet1_xml = br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheetViews><sheetView workbookViewId="0"/></sheetViews>
  <sheetData>
    <row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row>
    <row r="2"><c r="A2"><v>4</v></c><c r="B2"><v>10</v></c><c r="C2"><f>A2*B2</f><v>40</v></c></row>
    <row r="3"><c r="A3"><v>5</v></c><c r="C3"><f>C2+A3</f><v>45</v></c></row>
    <row r="4"><c r="A4"><v>999</v></c></row>
  </sheetData>
  <mergeCells count="1"><mergeCell ref="D1:E1"/></mergeCells>
  <drawing r:id="rIdChart"/>
</worksheet>"#;

    let sheet2_xml = br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <sheetData><row r="1"><c r="A1" t="s"><v>1</v></c></row></sheetData>
</worksheet>"#;

    let mut zw = ZipWriter::new();
    zw.add_deflated("[Content_Types].xml", content_types)
        .unwrap();
    zw.add_deflated("xl/workbook.xml", wb_xml).unwrap();
    zw.add_deflated("xl/_rels/workbook.xml.rels", wb_rels)
        .unwrap();
    zw.add_deflated("xl/styles.xml", styles_xml).unwrap();
    zw.add_deflated("xl/sharedStrings.xml", sst_xml).unwrap();
    zw.add_deflated("xl/calcChain.xml", calc_chain_xml).unwrap();
    zw.add_deflated("xl/drawings/chart1.xml", chart_xml)
        .unwrap();
    zw.add_deflated("xl/vbaProject.bin", &vba_bin).unwrap();
    zw.add_deflated("xl/worksheets/sheet1.xml", sheet1_xml)
        .unwrap();
    zw.add_deflated("xl/worksheets/sheet2.xml", sheet2_xml)
        .unwrap();
    let orig_bytes = zw.finish().unwrap();

    let orig_arc = ZipArchive::open(&orig_bytes, &SheetLimits::default()).unwrap();
    let orig_styles_raw = orig_arc
        .raw_entry_bytes(orig_arc.find_entry("xl/styles.xml").unwrap())
        .to_vec();
    let orig_chart_raw = orig_arc
        .raw_entry_bytes(orig_arc.find_entry("xl/drawings/chart1.xml").unwrap())
        .to_vec();
    let orig_vba_raw = orig_arc
        .raw_entry_bytes(orig_arc.find_entry("xl/vbaProject.bin").unwrap())
        .to_vec();
    let orig_sheet2_raw = orig_arc
        .raw_entry_bytes(orig_arc.find_entry("xl/worksheets/sheet2.xml").unwrap())
        .to_vec();

    // Perform surgical edits:
    // - Update A2 from 4 -> 7 (must cascade recalculation to C2=70 and C3=75!)
    // - Add a brand-new string in B3 ("UpdatedNote") -> appends to sharedStrings.xml without re-indexing!
    // - Add a new formula in D2 = "C3 * 2" -> cached value 150!
    // - Clear A4 (999)
    let edits = vec![
        CellEdit::SetValue {
            sheet: SheetTarget::Name("Model".into()),
            coord: parse_a1("A2").unwrap(),
            value: CellValue::Int(7),
        },
        CellEdit::SetValue {
            sheet: SheetTarget::Name("Model".into()),
            coord: parse_a1("B3").unwrap(),
            value: CellValue::Str("UpdatedNote".into()),
        },
        CellEdit::SetFormula {
            sheet: SheetTarget::Name("Model".into()),
            coord: parse_a1("D2").unwrap(),
            formula: "C3 * 2".into(),
        },
        CellEdit::ClearCell {
            sheet: SheetTarget::Index(0),
            coord: parse_a1("A4").unwrap(),
        },
    ];

    let patched_bytes = patch_xlsx(&orig_bytes, &edits, &PatchOptions::default()).unwrap();
    let patched_arc = ZipArchive::open(&patched_bytes, &SheetLimits::default()).unwrap();

    // 1. Untouched ZIP entries survive 100% byte-for-byte (raw compressed bytes + CRC-32)!
    assert_eq!(
        patched_arc.raw_entry_bytes(patched_arc.find_entry("xl/styles.xml").unwrap()),
        orig_styles_raw.as_slice()
    );
    assert_eq!(
        patched_arc.raw_entry_bytes(patched_arc.find_entry("xl/drawings/chart1.xml").unwrap()),
        orig_chart_raw.as_slice()
    );
    assert_eq!(
        patched_arc.raw_entry_bytes(patched_arc.find_entry("xl/vbaProject.bin").unwrap()),
        orig_vba_raw.as_slice()
    );
    assert_eq!(
        patched_arc.raw_entry_bytes(patched_arc.find_entry("xl/worksheets/sheet2.xml").unwrap()),
        orig_sheet2_raw.as_slice()
    );
    assert_eq!(
        patched_arc.find_entry("xl/vbaProject.bin").unwrap().crc32,
        crc32_ieee(&vba_bin)
    );

    // 2. Stale `xl/calcChain.xml` is completely sanitized!
    assert!(patched_arc.find_entry("xl/calcChain.xml").is_none());
    let patched_ct = String::from_utf8(
        patched_arc
            .read_entry_by_name("[Content_Types].xml")
            .unwrap()
            .unwrap(),
    )
    .unwrap();
    assert!(!patched_ct.contains("calcChain"));
    let patched_rels = String::from_utf8(
        patched_arc
            .read_entry_by_name("xl/_rels/workbook.xml.rels")
            .unwrap()
            .unwrap(),
    )
    .unwrap();
    assert!(!patched_rels.contains("calcChain"));
    let patched_wb_xml = String::from_utf8(
        patched_arc
            .read_entry_by_name("xl/workbook.xml")
            .unwrap()
            .unwrap(),
    )
    .unwrap();
    assert!(patched_wb_xml.contains(r#"fullCalcOnLoad="1""#));

    // 3. Worksheet preserved `<mergeCells>` and `<drawing>` verbatim!
    let patched_s1_xml = String::from_utf8(
        patched_arc
            .read_entry_by_name("xl/worksheets/sheet1.xml")
            .unwrap()
            .unwrap(),
    )
    .unwrap();
    assert!(
        patched_s1_xml.contains(r#"<mergeCells count="1"><mergeCell ref="D1:E1"/></mergeCells>"#)
    );
    assert!(patched_s1_xml.contains(r#"<drawing r:id="rIdChart"/>"#));

    // 4. Re-read WITHOUT re-evaluating formulas: cached values in XML are already exact!
    let reader = SheetReader::open(&patched_bytes).unwrap();
    let read_wb = reader
        .read_workbook(&SheetReadOptions {
            evaluate_formulas: false,
            ..Default::default()
        })
        .unwrap();
    let m = &read_wb.sheets[0];
    assert_eq!(m.value_at(0, 0), &CellValue::Str("Qty".into()));
    assert_eq!(m.value_at(0, 1), &CellValue::Str("RichTitle".into()));
    assert_eq!(m.value_at(1, 0), &CellValue::Int(7));
    assert_eq!(m.value_at(1, 2), &CellValue::Int(70)); // recalculated cached C2!
    assert_eq!(m.value_at(2, 1), &CellValue::Str("UpdatedNote".into()));
    assert_eq!(m.value_at(2, 2), &CellValue::Int(75)); // recalculated cached C3!
    assert_eq!(m.value_at(1, 3), &CellValue::Int(150)); // new formula cached D2!
    assert_eq!(m.value_at(3, 0), &CellValue::Empty); // cleared A4!
    // Sheet 2 still resolves shared string index 1 -> "RichTitle"!
    assert_eq!(
        read_wb.sheets[1].value_at(0, 0),
        &CellValue::Str("RichTitle".into())
    );
}

#[test]
fn surgical_ods_writeback_preserves_untouched_entries_and_recalculates() {
    let custom_pic: Vec<u8> = vec![0x89, 0x50, 0x4E, 0x47, 1, 2, 3, 4, 5, 6, 7, 8];
    let wb = sample_workbook(SheetFormat::Ods, false);
    let base_ods = write_ods_workbook(&wb).unwrap();

    // Inject an extra untouched binary entry `Pictures/logo.png` into the ODS archive.
    let base_arc = ZipArchive::open(&base_ods, &SheetLimits::default()).unwrap();
    let mut zw = ZipWriter::new();
    for e in base_arc.entries() {
        zw.copy_raw_entry(&base_arc, e).unwrap();
    }
    zw.add_deflated("Pictures/logo.png", &custom_pic).unwrap();
    let with_pic = zw.finish().unwrap();

    let orig_arc = ZipArchive::open(&with_pic, &SheetLimits::default()).unwrap();
    let orig_pic_raw = orig_arc
        .raw_entry_bytes(orig_arc.find_entry("Pictures/logo.png").unwrap())
        .to_vec();

    // Surgically update Sales!B2 (qty 10 -> 100); Summary!B2 (=SUM(Sales!B2:B3)) must update 35 -> 125!
    let patched = patch_workbook(
        &with_pic,
        &[CellEdit::SetValue {
            sheet: SheetTarget::Name("Sales".into()),
            coord: CellCoord::new(1, 1),
            value: CellValue::Int(100),
        }],
        &PatchOptions::default(),
    )
    .unwrap();

    let p_arc = ZipArchive::open(&patched, &SheetLimits::default()).unwrap();
    assert_eq!(p_arc.entries()[0].name, "mimetype");
    assert_eq!(p_arc.entries()[0].method, METHOD_STORE);
    assert_eq!(
        p_arc.raw_entry_bytes(p_arc.find_entry("Pictures/logo.png").unwrap()),
        orig_pic_raw.as_slice()
    );

    let r = SheetReader::open(&patched).unwrap();
    let read_wb = r
        .read_workbook(&SheetReadOptions {
            evaluate_formulas: false,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(read_wb.sheets[0].value_at(1, 1), &CellValue::Int(100));
    assert_eq!(read_wb.sheets[1].value_at(1, 1), &CellValue::Int(125));

    // Also test explicit `patch_ods` directly.
    let patched2 = patch_ods(
        &patched,
        &[CellEdit::ClearCell {
            sheet: SheetTarget::Index(0),
            coord: CellCoord::new(2, 1),
        }],
        &PatchOptions::default(),
    )
    .unwrap();
    let r2 = SheetReader::open(&patched2).unwrap();
    let wb2 = r2.read_workbook(&SheetReadOptions::default()).unwrap();
    assert_eq!(wb2.sheets[1].value_at(1, 1), &CellValue::Int(100));
}

#[test]
fn a1_coordinates_and_error_source_delegation() {
    assert_eq!(parse_a1("A1"), Some(CellCoord::new(0, 0)));
    assert_eq!(parse_a1("$Z$10"), Some(CellCoord::new(9, 25)));
    assert_eq!(parse_a1("AA1"), Some(CellCoord::new(0, 26)));
    assert_eq!(
        parse_a1("XFD1048576"),
        Some(CellCoord::new(1_048_575, 16_383))
    );
    assert_eq!(format_a1(CellCoord::new(0, 0)), "A1");
    assert_eq!(format_a1(CellCoord::new(9, 26)), "AA10");
    assert_eq!(parse_a1("A0"), None);
    assert_eq!(parse_a1("123"), None);

    // Error::source() delegation checks.
    let io_err = SheetError::Io(IoError::UnexpectedEof);
    assert!(io_err.source().is_some());
    let parse_err = SheetError::Parse(ParseError::new(0, ParseErrorKind::OutOfMemory));
    assert!(parse_err.source().is_some());
    assert!(SheetError::InvalidZip("bad").source().is_none());

    // SheetTableSource projection + BTreeMap ordering check.
    let wb = sample_workbook(SheetFormat::Xlsx, false);
    let bytes = write_xlsx_workbook(&wb).unwrap();
    let reader = SheetReader::open(&bytes).unwrap();
    let ts = reader
        .to_table_source(&SheetReadOptions {
            sheet: SheetSelector::Name("Sales".into()),
            ..Default::default()
        })
        .unwrap();
    let proj = ts.project(&[0, 1]).unwrap();
    assert_eq!(MorselSource::schema(&proj).len(), 2);
    assert_eq!(proj.sheet_schema().columns[0].name, "item");
    assert_eq!(proj.sheet_schema().columns[1].name, "qty");
    let _ = BTreeMap::<CellCoord, CellData>::new();
}

#[cfg(feature = "ops-query")]
#[test]
fn sheet_table_source_integrates_with_sql_query_engine() {
    use std::sync::Arc;
    use stury::engine::EngineError;
    use stury::formats::sheet::SheetTableSource;
    use stury::host::{CancelToken, Executor};
    use stury::lang::sql::TableSchema;
    use stury::model::columnar::{BudgetAccount, DynamicFilterSlot, ScanPredicate};
    use stury::ops::query::{QueryEngine, TableSource};

    struct SheetSqlAdapter(SheetTableSource);
    impl TableSource for SheetSqlAdapter {
        fn table_schema(&self) -> TableSchema {
            TableSchema::from_pairs(
                self.0
                    .sheet_schema()
                    .columns
                    .iter()
                    .map(|c| (c.name.clone(), c.logical_type.clone())),
            )
        }
        fn open_source(
            &self,
            projection: Option<&[usize]>,
            predicates: &[ScanPredicate],
            _dynamic_filter: Option<Arc<DynamicFilterSlot>>,
            _budget: Option<Arc<dyn BudgetAccount>>,
            _exec: &dyn Executor,
            _cancel: &dyn CancelToken,
        ) -> Result<Box<dyn DynMorselSource<'static>>, EngineError> {
            let src = match projection {
                Some(cols) => self
                    .0
                    .project(cols)
                    .map_err(stury::model::SourceError::from)?,
                None => {
                    SheetTableSource::new(self.0.sheet_schema().clone(), self.0.batches().to_vec())
                }
            }
            .with_predicates(predicates.to_vec());
            Ok(Box::new(src))
        }
    }

    let wb = sample_workbook(SheetFormat::Xlsx, false);
    let bytes = write_xlsx_workbook(&wb).unwrap();
    let reader = SheetReader::open(&bytes).unwrap();
    let ts = reader
        .to_table_source(&SheetReadOptions::default())
        .unwrap();

    let res = QueryEngine::new()
        .with_primary(Arc::new(SheetSqlAdapter(ts)))
        .query_sql_serial("SELECT item, qty FROM input WHERE qty > 15")
        .expect("SQL query over XLSX sheet");
    assert_eq!(
        res.rows(),
        vec![vec![
            ScalarValue::Utf8("Gadget".into()),
            ScalarValue::Int64(25)
        ]]
    );
}
