//! Comprehensive conformance tests for `.xlsx`/`.xlsm` and `.ods` streaming reader,
//! ZIP/ZIP64 security, formula engine + DAG recalculation, Arrow `VectorBatch` + `TreeTape`
//! projection, and surgical OOXML/ODS writeback.

#![cfg(feature = "fmt-sheet")]

use std::collections::BTreeMap;
use std::error::Error as StdError;

use stury::formats::sheet::dates::{civil_from_days, days_from_civil, excel_serial_to_date32};
use stury::formats::sheet::formula::{
    CellRef, Expr, eval_expr, parse_formula, recalculate_workbook,
};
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

#[cfg(feature = "query-core")]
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

#[test]
fn zip64_overflowing_local_header_offset_rejected_safely() {
    for bad_offset in [u64::MAX - 29, usize::MAX as u64 - 29, u64::MAX] {
        let name = b"a.txt";
        let mut buf = Vec::new();
        let cd_off = 0u64;
        // CDFH with ZIP64 sentinel for local_offset pointing to overflowing value.
        buf.extend_from_slice(&0x0201_4B50u32.to_le_bytes());
        buf.extend_from_slice(&45u16.to_le_bytes());
        buf.extend_from_slice(&45u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&(name.len() as u16).to_le_bytes());
        buf.extend_from_slice(&12u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        buf.extend_from_slice(name);
        buf.extend_from_slice(&0x0001u16.to_le_bytes());
        buf.extend_from_slice(&8u16.to_le_bytes());
        buf.extend_from_slice(&bad_offset.to_le_bytes());
        let cd_size = buf.len() as u32;

        buf.extend_from_slice(&0x0605_4B50u32.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&cd_size.to_le_bytes());
        buf.extend_from_slice(&(cd_off as u32).to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());

        let err = ZipArchive::open(&buf, &SheetLimits::default())
            .err()
            .expect("overflowing local_offset must be rejected");
        assert!(matches!(err, SheetError::InvalidZip(_)), "got {err:?}");
    }
}

#[test]
fn formula_deep_nesting_and_long_chains_bounded_without_stack_overflow() {
    let wb = WorkbookData::new(SheetFormat::Xlsx);

    // Deep unary chain beyond max_depth -> rejected cleanly.
    let deep_unary = format!("={}1", "-".repeat(10_000));
    assert!(matches!(
        parse_formula(&deep_unary, 64),
        Err(SheetError::LimitExceeded(_))
    ));

    // Deep postfix percent chain beyond max_depth -> rejected cleanly.
    let deep_pct = format!("=1{}", "%".repeat(10_000));
    assert!(matches!(
        parse_formula(&deep_pct, 64),
        Err(SheetError::LimitExceeded(_))
    ));

    // Huge power chain -> rejected by node/token limit without stack overflow.
    let huge_pow = format!("=1{}", "^1".repeat(5_000));
    assert!(matches!(
        parse_formula(&huge_pow, 64),
        Err(SheetError::LimitExceeded(_))
    ));

    // Moderate chains within node cap parse, evaluate, and drop iteratively with zero overflow.
    let add_chain = format!("=1{}", "+1".repeat(1_500));
    let ast = parse_formula(&add_chain, 64).expect("1500-term sum parses");
    assert_eq!(eval_expr(&ast, &wb, 0), CellValue::Int(1_501));
    drop(ast);

    let pow_chain = format!("=2{}", "^1".repeat(1_000));
    let pow_ast = parse_formula(&pow_chain, 64).expect("1000-term pow parses");
    assert_eq!(eval_expr(&pow_ast, &wb, 0), CellValue::Int(2));
    drop(pow_ast);
}

#[test]
fn sparse_far_corner_cells_enforce_max_dense_cells_budget() {
    // 1. XLSX with a single cell at XFD1048576 (16384 * 1048576 = 17.1B dense cells).
    let mut wb = WorkbookData::new(SheetFormat::Xlsx);
    let mut sh = SheetData::new("Sparse");
    sh.set(1_048_575, 16_383, CellData::value(CellValue::Int(7)));
    wb.sheets.push(sh);
    let xlsx = write_xlsx_workbook(&wb).unwrap();

    let r = SheetReader::open(&xlsx).unwrap();
    // Sparse workbook read succeeds in O(1) memory.
    let read_wb = r.read_workbook(&SheetReadOptions::default()).unwrap();
    assert_eq!(
        read_wb.sheets[0].value_at(1_048_575, 16_383),
        &CellValue::Int(7)
    );
    // Dense batch and tree-tape projections fail fast with LimitExceeded.
    assert!(matches!(
        r.read_batches(&SheetReadOptions::default()),
        Err(SheetError::LimitExceeded(_))
    ));
    assert!(matches!(
        r.to_tree_tape(&SheetReadOptions::default()),
        Err(SheetError::LimitExceeded(_))
    ));

    // 2. ODS skipping 1,048,575 empty rows and 16,383 empty columns before one cell.
    let sparse_ods_xml = br#"<?xml version="1.0" encoding="UTF-8"?>
<office:document-content
  xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
  xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0"
  xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">
<office:body><office:spreadsheet>
<table:table table:name="FarCorner">
  <table:table-row table:number-rows-repeated="1048575"><table:table-cell/></table:table-row>
  <table:table-row>
    <table:table-cell table:number-columns-repeated="16383"/>
    <table:table-cell office:value-type="float" office:value="9"><text:p>9</text:p></table:table-cell>
  </table:table-row>
</table:table>
</office:spreadsheet></office:body></office:document-content>"#;
    let mut zw = ZipWriter::new();
    zw.add_stored(
        "mimetype",
        b"application/vnd.oasis.opendocument.spreadsheet",
    )
    .unwrap();
    zw.add_deflated("content.xml", sparse_ods_xml).unwrap();
    let ods = zw.finish().unwrap();

    let ro = SheetReader::open(&ods).unwrap();
    assert!(matches!(
        ro.read_batches(&SheetReadOptions::default()),
        Err(SheetError::LimitExceeded(_))
    ));
    assert!(matches!(
        ro.to_tree_tape(&SheetReadOptions::default()),
        Err(SheetError::LimitExceeded(_))
    ));
}

#[test]
fn ods_text_space_and_repeated_row_memory_expansion_bounded() {
    // 1. Repeated <text:s text:c="4096"/> inside one cell exceeds tight max_uncompressed_bytes.
    let spaces = "<text:s text:c=\"4096\"/>".repeat(16);
    let space_xml = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">
<office:body><office:spreadsheet><table:table table:name="S"><table:table-row>
<table:table-cell office:value-type="string"><text:p>{spaces}</text:p></table:table-cell>
</table:table-row></table:table></office:spreadsheet></office:body></office:document-content>"#
    );
    let mut zw = ZipWriter::new();
    zw.add_stored(
        "mimetype",
        b"application/vnd.oasis.opendocument.spreadsheet",
    )
    .unwrap();
    zw.add_deflated("content.xml", space_xml.as_bytes())
        .unwrap();
    let bytes = zw.finish().unwrap();

    let r = SheetReader::open(&bytes).unwrap();
    let err = r
        .read_workbook(&SheetReadOptions {
            limits: SheetLimits {
                max_uncompressed_bytes: 32 * 1024,
                ..Default::default()
            },
            ..Default::default()
        })
        .unwrap_err();
    assert!(matches!(err, SheetError::LimitExceeded(_)), "got {err:?}");

    // 2. One 16 KiB string cell cloned across 100 repeated rows (1.6 MiB) under 128 KiB budget.
    let big_str = "X".repeat(16 * 1024);
    let row_xml = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">
<office:body><office:spreadsheet><table:table table:name="R">
<table:table-row table:number-rows-repeated="100">
<table:table-cell office:value-type="string"><text:p>{big_str}</text:p></table:table-cell>
</table:table-row></table:table></office:spreadsheet></office:body></office:document-content>"#
    );
    let mut zw2 = ZipWriter::new();
    zw2.add_stored(
        "mimetype",
        b"application/vnd.oasis.opendocument.spreadsheet",
    )
    .unwrap();
    zw2.add_deflated("content.xml", row_xml.as_bytes()).unwrap();
    let bytes2 = zw2.finish().unwrap();

    let r2 = SheetReader::open(&bytes2).unwrap();
    let err2 = r2
        .read_workbook(&SheetReadOptions {
            limits: SheetLimits {
                max_uncompressed_bytes: 128 * 1024,
                ..Default::default()
            },
            ..Default::default()
        })
        .unwrap_err();
    assert!(matches!(err2, SheetError::LimitExceeded(_)), "got {err2:?}");
}

#[test]
fn zip_forged_large_deflate_header_fails_fast_without_prealloc_and_charges_budget() {
    // 1. Forge a tiny ZIP claiming 256 MiB uncompressed DEFLATE with 2 bytes of bogus payload.
    let name = b"fake.xml";
    let bogus = [0xFFu8, 0xFFu8];
    let claimed = 256u32 * 1024 * 1024;

    let mut buf = Vec::new();
    buf.extend_from_slice(&0x0403_4B50u32.to_le_bytes());
    buf.extend_from_slice(&20u16.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&8u16.to_le_bytes()); // DEFLATE
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes()); // crc
    buf.extend_from_slice(&(bogus.len() as u32).to_le_bytes());
    buf.extend_from_slice(&claimed.to_le_bytes());
    buf.extend_from_slice(&(name.len() as u16).to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(name);
    buf.extend_from_slice(&bogus);

    let cd_off = buf.len() as u32;
    buf.extend_from_slice(&0x0201_4B50u32.to_le_bytes());
    buf.extend_from_slice(&20u16.to_le_bytes());
    buf.extend_from_slice(&20u16.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&8u16.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&(bogus.len() as u32).to_le_bytes());
    buf.extend_from_slice(&claimed.to_le_bytes());
    buf.extend_from_slice(&(name.len() as u16).to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(name);
    let cd_size = (buf.len() as u32) - cd_off;

    buf.extend_from_slice(&0x0605_4B50u32.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&cd_size.to_le_bytes());
    buf.extend_from_slice(&cd_off.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());

    let arc = ZipArchive::open(&buf, &SheetLimits::default()).unwrap();
    let err = arc.read_entry(&arc.entries()[0]).unwrap_err();
    assert!(matches!(err, SheetError::InvalidZip(_)), "got {err:?}");

    // 2. Repeated reads of an entry whose actual DEFLATE output mismatches CRC still charge budget.
    let mut zw = ZipWriter::new();
    let payload = vec![b'Z'; 40 * 1024];
    zw.add_deflated("a.bin", &payload).unwrap();
    zw.add_deflated("b.bin", &payload).unwrap();
    let mut zbytes = zw.finish().unwrap();
    // Corrupt CRC of `a.bin` in Central Directory so read_entry fails AFTER inflating 40 KiB.
    let cd_pos = zbytes
        .windows(4)
        .position(|w| w == 0x0201_4B50u32.to_le_bytes())
        .unwrap();
    zbytes[cd_pos + 16] ^= 0xFF;
    let arc2 = ZipArchive::open(
        &zbytes,
        &SheetLimits {
            max_uncompressed_bytes: 60 * 1024,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(matches!(
        arc2.read_entry(&arc2.entries()[0]),
        Err(SheetError::InvalidZip(_))
    ));
    // Now only 20 KiB remains in budget -> reading 40 KiB `b.bin` must fail with LimitExceeded!
    assert!(matches!(
        arc2.read_entry(&arc2.entries()[1]),
        Err(SheetError::LimitExceeded(_))
    ));
}

#[test]
fn full_sheet_sparse_range_evaluation_and_interval_dag_recalculation() {
    let mut wb = WorkbookData::new(SheetFormat::Xlsx);
    let mut sh = SheetData::new("Big");
    sh.set(0, 0, CellData::value(CellValue::Int(10))); // A1
    sh.set(4, 0, CellData::value(CellValue::Int(25))); // A5
    sh.set(99_999, 0, CellData::value(CellValue::Int(5))); // A100000
    sh.set(4, 1, CellData::value(CellValue::Int(100))); // B5
    sh.set(
        0,
        2,
        CellData::formula("SUM(A1:A100000)", CellValue::Int(0)),
    ); // C1
    // Also add 200 formulas depending on A1:A65536 to verify interval DAG stays fast & O(1) RAM.
    for r in 1..201u32 {
        sh.set(r, 3, CellData::formula("SUM(A1:A65536)", CellValue::Int(0)));
    }
    wb.sheets.push(sh);

    // Full-sheet sparse aggregates execute in microseconds and O(1) memory.
    let full_sum = parse_formula("=SUM(A1:XFD1048576)", 64).unwrap();
    assert_eq!(eval_expr(&full_sum, &wb, 0), CellValue::Int(140));
    let full_cnt = parse_formula(r#"=COUNTIF(A1:XFD1048576, ">0")"#, 64).unwrap();
    assert_eq!(eval_expr(&full_cnt, &wb, 0), CellValue::Int(4));
    let full_sumif = parse_formula(r#"=SUMIF(A1:A1048576, ">10", B1:B1048576)"#, 64).unwrap();
    assert_eq!(eval_expr(&full_sumif, &wb, 0), CellValue::Int(100));

    let many_ranges = format!("=SUM({})", vec!["A1:A1048576"; 50].join(","));
    let many_ast = parse_formula(&many_ranges, 64).unwrap();
    assert_eq!(eval_expr(&many_ast, &wb, 0), CellValue::Int(2_000));

    // Full recalc evaluates C1 and all 200 D-column range formulas accurately.
    recalculate_workbook(&mut wb, None, &SheetLimits::default()).unwrap();
    assert_eq!(wb.sheets[0].value_at(0, 2), &CellValue::Int(40));
    assert_eq!(wb.sheets[0].value_at(200, 3), &CellValue::Int(35));

    // Dirty recalc when A5 changes from 25 -> 125 must find C1 and all D2:D201 via interval DAG!
    wb.sheets[0].set(4, 0, CellData::value(CellValue::Int(125)));
    let rep = recalculate_workbook(
        &mut wb,
        Some(&[(0, CellCoord::new(4, 0))]),
        &SheetLimits::default(),
    )
    .unwrap();
    assert_eq!(wb.sheets[0].value_at(0, 2), &CellValue::Int(140));
    assert_eq!(wb.sheets[0].value_at(1, 3), &CellValue::Int(135));
    assert_eq!(rep.updated.len(), 201);

    // Range depending on another formula cell inside the range respects topological ordering.
    let mut wb2 = WorkbookData::new(SheetFormat::Xlsx);
    let mut sh2 = SheetData::new("Order");
    sh2.set(0, 0, CellData::value(CellValue::Int(3))); // A1 = 3
    sh2.set(1, 0, CellData::formula("A1 * 10", CellValue::Int(0))); // A2 = 30
    sh2.set(0, 1, CellData::formula("SUM(A1:A50000)", CellValue::Int(0))); // B1 = 33
    wb2.sheets.push(sh2);
    recalculate_workbook(&mut wb2, None, &SheetLimits::default()).unwrap();
    assert_eq!(wb2.sheets[0].value_at(0, 1), &CellValue::Int(33));
}

#[test]
fn xlsx_patch_materializes_shared_formula_followers_when_master_touched() {
    let mut zw = ZipWriter::new();
    zw.add_deflated(
        "xl/workbook.xml",
        br#"<?xml version="1.0" encoding="UTF-8"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
<sheets><sheet name="S" sheetId="1" r:id="rId1"/></sheets></workbook>"#,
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
        "xl/worksheets/sheet1.xml",
        br#"<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>
<row r="1"><c r="A1"><v>10</v></c><c r="B1"><v>2</v></c><c r="C1"><f t="shared" si="0" ref="C1:C3">A1*B1</f><v>20</v></c></row>
<row r="2"><c r="A2"><v>5</v></c><c r="B2"><v>3</v></c><c r="C2"><f t="shared" si="0"/><v>15</v></c></row>
<row r="3"><c r="A3"><v>7</v></c><c r="B3"><v>4</v></c><c r="C3"><f t="shared" si="0"/><v>28</v></c></row>
</sheetData></worksheet>"#,
    )
    .unwrap();
    let base = zw.finish().unwrap();

    // Case 1: Touching A1 causes master C1 to be rewritten -> followers C2 and C3 must stay valid!
    let p1 = patch_xlsx(
        &base,
        &[CellEdit::SetValue {
            sheet: SheetTarget::Index(0),
            coord: parse_a1("A1").unwrap(),
            value: CellValue::Int(100),
        }],
        &PatchOptions::default(),
    )
    .unwrap();
    let wb1 = SheetReader::open(&p1)
        .unwrap()
        .read_workbook(&SheetReadOptions {
            evaluate_formulas: true,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(wb1.sheets[0].value_at(0, 2), &CellValue::Int(200));
    assert_eq!(
        wb1.sheets[0].get(1, 2).unwrap().formula.as_deref(),
        Some("A2*B2")
    );
    assert_eq!(wb1.sheets[0].value_at(1, 2), &CellValue::Int(15));
    assert_eq!(
        wb1.sheets[0].get(2, 2).unwrap().formula.as_deref(),
        Some("A3*B3")
    );
    assert_eq!(wb1.sheets[0].value_at(2, 2), &CellValue::Int(28));

    // Case 2: Clearing master C1 directly -> followers C2 and C3 still preserve their shifted formulas!
    let p2 = patch_xlsx(
        &base,
        &[CellEdit::ClearCell {
            sheet: SheetTarget::Index(0),
            coord: parse_a1("C1").unwrap(),
        }],
        &PatchOptions::default(),
    )
    .unwrap();
    let wb2 = SheetReader::open(&p2)
        .unwrap()
        .read_workbook(&SheetReadOptions {
            evaluate_formulas: true,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(wb2.sheets[0].value_at(0, 2), &CellValue::Empty);
    assert_eq!(
        wb2.sheets[0].get(1, 2).unwrap().formula.as_deref(),
        Some("A2*B2")
    );
    assert_eq!(wb2.sheets[0].value_at(1, 2), &CellValue::Int(15));
    assert_eq!(
        wb2.sheets[0].get(2, 2).unwrap().formula.as_deref(),
        Some("A3*B3")
    );
    assert_eq!(wb2.sheets[0].value_at(2, 2), &CellValue::Int(28));
}

#[test]
fn xlsx_patch_preserves_coordinates_of_unaddressed_cells_and_rows() {
    let mut zw = ZipWriter::new();
    zw.add_deflated(
        "xl/workbook.xml",
        br#"<?xml version="1.0" encoding="UTF-8"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
<sheets><sheet name="NoR" sheetId="1" r:id="rId1"/></sheets></workbook>"#,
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
    // Row 1 and Row 2 omit `r` on both <row> and <c>; Row 3 has explicit r="3", Row 4 omits `r`.
    zw.add_deflated(
        "xl/worksheets/sheet1.xml",
        br#"<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>
<row><c><v>10</v></c><c><v>20</v></c><c><v>30</v></c></row>
<row r="4"><c><v>40</v></c></row>
<row><c><v>50</v></c></row>
</sheetData></worksheet>"#,
    )
    .unwrap();
    let base = zw.finish().unwrap();

    // Clear A1 (shifts following unaddressed B1/C1 if `r` is not injected) AND insert new row 2
    // before unaddressed row 5!
    let patched = patch_xlsx(
        &base,
        &[
            CellEdit::ClearCell {
                sheet: SheetTarget::Index(0),
                coord: CellCoord::new(0, 0),
            },
            CellEdit::SetValue {
                sheet: SheetTarget::Index(0),
                coord: CellCoord::new(1, 0),
                value: CellValue::Int(99),
            },
        ],
        &PatchOptions::default(),
    )
    .unwrap();

    let wb = SheetReader::open(&patched)
        .unwrap()
        .read_workbook(&SheetReadOptions::default())
        .unwrap();
    let sh = &wb.sheets[0];
    assert_eq!(sh.value_at(0, 0), &CellValue::Empty);
    assert_eq!(sh.value_at(0, 1), &CellValue::Int(20)); // still B1, not shifted to A1!
    assert_eq!(sh.value_at(0, 2), &CellValue::Int(30)); // still C1!
    assert_eq!(sh.value_at(1, 0), &CellValue::Int(99)); // new A2!
    assert_eq!(sh.value_at(3, 0), &CellValue::Int(40)); // still A4!
    assert_eq!(sh.value_at(4, 0), &CellValue::Int(50)); // still A5!
}

#[test]
fn xlsx_patch_preserves_namespace_prefixes_across_worksheet_sst_and_workbook() {
    let mut zw = ZipWriter::new();
    zw.add_deflated(
        "xl/workbook.xml",
        br#"<?xml version="1.0" encoding="UTF-8"?>
<x:workbook xmlns:x="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
<x:sheets><x:sheet name="Prefixed" sheetId="1" r:id="rId1"/></x:sheets></x:workbook>"#,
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
        "xl/sharedStrings.xml",
        br#"<?xml version="1.0" encoding="UTF-8"?>
<x:sst xmlns:x="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="0" uniqueCount="0"/>"#,
    )
    .unwrap();
    zw.add_deflated(
        "xl/worksheets/sheet1.xml",
        br#"<?xml version="1.0" encoding="UTF-8"?>
<x:worksheet xmlns:x="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><x:sheetData/></x:worksheet>"#,
    )
    .unwrap();
    let base = zw.finish().unwrap();

    let patched = patch_xlsx(
        &base,
        &[
            CellEdit::SetValue {
                sheet: SheetTarget::Index(0),
                coord: CellCoord::new(0, 0),
                value: CellValue::Str("Hello".into()),
            },
            CellEdit::SetFormula {
                sheet: SheetTarget::Index(0),
                coord: CellCoord::new(0, 1),
                formula: "LEN(A1)".into(),
            },
        ],
        &PatchOptions::default(),
    )
    .unwrap();

    let arc = ZipArchive::open(&patched, &SheetLimits::default()).unwrap();
    let ws_xml = String::from_utf8(
        arc.read_entry_by_name("xl/worksheets/sheet1.xml")
            .unwrap()
            .unwrap(),
    )
    .unwrap();
    assert!(ws_xml.contains("<x:row"));
    assert!(ws_xml.contains("</x:sheetData>"));
    let sst_xml = String::from_utf8(
        arc.read_entry_by_name("xl/sharedStrings.xml")
            .unwrap()
            .unwrap(),
    )
    .unwrap();
    assert!(sst_xml.contains("<x:si><x:t>Hello</x:t></x:si></x:sst>"));
    let wb_xml =
        String::from_utf8(arc.read_entry_by_name("xl/workbook.xml").unwrap().unwrap()).unwrap();
    assert!(wb_xml.contains("<x:calcPr fullCalcOnLoad=\"1\"/>"));

    let wb = SheetReader::open(&patched)
        .unwrap()
        .read_workbook(&SheetReadOptions::default())
        .unwrap();
    assert_eq!(wb.sheets[0].value_at(0, 0), &CellValue::Str("Hello".into()));
    assert_eq!(wb.sheets[0].value_at(0, 1), &CellValue::Int(5));
}

#[test]
fn ods_formula_serialization_emits_valid_openformula_syntax() {
    let mut wb = WorkbookData::new(SheetFormat::Ods);
    let mut s1 = SheetData::new("Sales");
    s1.set(0, 0, CellData::value(CellValue::Int(10)));
    s1.set(1, 0, CellData::value(CellValue::Int(20)));
    s1.set(2, 0, CellData::formula("SUM(A1:A2, 5)", CellValue::Int(35)));
    let mut s2 = SheetData::new("Summary");
    s2.set(
        0,
        0,
        CellData::formula("SUM(Sales!A1:A2)", CellValue::Int(30)),
    );
    wb.sheets.push(s1);
    wb.sheets.push(s2);

    let ods = write_ods_workbook(&wb).unwrap();
    let arc = ZipArchive::open(&ods, &SheetLimits::default()).unwrap();
    let xml = String::from_utf8(arc.read_entry_by_name("content.xml").unwrap().unwrap()).unwrap();
    assert!(xml.contains("of:=SUM([.A1:.A2]; 5)"), "got {xml}");
    assert!(xml.contains("of:=SUM([Sales.A1:.A2])"), "got {xml}");

    // Round-trip evaluation confirms full OpenFormula compatibility.
    let re_wb = SheetReader::open(&ods)
        .unwrap()
        .read_workbook(&SheetReadOptions {
            evaluate_formulas: true,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(re_wb.sheets[0].value_at(2, 0), &CellValue::Int(35));
    assert_eq!(re_wb.sheets[1].value_at(0, 0), &CellValue::Int(30));
}

#[test]
fn formula_utf8_literals_and_quoted_sheet_names_survive_normalization_and_shifting() {
    let mut zw = ZipWriter::new();
    zw.add_deflated(
        "xl/workbook.xml",
        r#"<?xml version="1.0" encoding="UTF-8"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
<sheets><sheet name="Données" sheetId="1" r:id="rId1"/><sheet name="Calc" sheetId="2" r:id="rId2"/></sheets></workbook>"#.as_bytes(),
    )
    .unwrap();
    zw.add_deflated(
        "xl/_rels/workbook.xml.rels",
        br#"<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet2.xml"/>
</Relationships>"#,
    )
    .unwrap();
    zw.add_deflated(
        "xl/worksheets/sheet1.xml",
        br#"<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>
<row r="1"><c r="A1"><v>10</v></c></row>
<row r="2"><c r="A2"><v>20</v></c></row>
</sheetData></worksheet>"#,
    )
    .unwrap();
    zw.add_deflated(
        "xl/worksheets/sheet2.xml",
        r#"<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>
<row r="1"><c r="A1"><f t="shared" si="0" ref="A1:A2">"café:"&amp;'Données'!A1</f><v/></c></row>
<row r="2"><c r="A2"><f t="shared" si="0"/><v/></c></row>
</sheetData></worksheet>"#
            .as_bytes(),
    )
    .unwrap();
    let bytes = zw.finish().unwrap();

    let wb = SheetReader::open(&bytes)
        .unwrap()
        .read_workbook(&SheetReadOptions {
            evaluate_formulas: true,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(
        wb.sheets[1].value_at(0, 0),
        &CellValue::Str("café:10".into())
    );
    assert_eq!(
        wb.sheets[1].value_at(1, 0),
        &CellValue::Str("café:20".into())
    );

    // ODS normalize_formula with non-ASCII literal + bracket ref preserves UTF-8 cleanly.
    let ast = parse_formula(r#"of:=CONCAT("café"; "-"; ['Données'.A1])"#, 64).unwrap();
    assert_eq!(eval_expr(&ast, &wb, 1), CellValue::Str("café-10".into()));
}

#[test]
fn ods_semicolon_formulas_without_brackets_parse_and_evaluate() {
    let wb = WorkbookData::new(SheetFormat::Ods);
    let sum_ast = parse_formula("of:=SUM(1;2;3)", 64).unwrap();
    assert_eq!(eval_expr(&sum_ast, &wb, 0), CellValue::Int(6));
    let if_ast = parse_formula("of:=IF(1=1;10;20)", 64).unwrap();
    assert_eq!(eval_expr(&if_ast, &wb, 0), CellValue::Int(10));
}

#[test]
fn countif_and_sumif_strict_criteria_typing_wildcards_and_range_resizing() {
    let mut wb = WorkbookData::new(SheetFormat::Xlsx);
    let mut sh = SheetData::new("Criteria");
    // A1:A5 has mixed types: Int(20), Str("hello"), Bool(true), Empty(row 3), Int(5)
    sh.set(0, 0, CellData::value(CellValue::Int(20)));
    sh.set(1, 0, CellData::value(CellValue::Str("apple".into())));
    sh.set(2, 0, CellData::value(CellValue::Bool(true)));
    // (3, 0) intentionally Empty
    sh.set(4, 0, CellData::value(CellValue::Int(5)));
    sh.set(5, 0, CellData::value(CellValue::Str("a*b?".into())));

    // B1:B6 weights for SUMIF auto-resizing test
    for (r, v) in [(0, 100), (1, 200), (2, 300), (3, 400), (4, 500), (5, 600)] {
        sh.set(r, 1, CellData::value(CellValue::Int(v)));
    }
    wb.sheets.push(sh);

    let eval = |f: &str| eval_expr(&parse_formula(f, 64).unwrap(), &wb, 0);

    // Relational numeric criteria must NOT match Empty, Str, or Bool!
    assert_eq!(eval(r#"=COUNTIF(A1:A6, ">10")"#), CellValue::Int(1));
    assert_eq!(eval(r#"=COUNTIF(A1:A6, "<10")"#), CellValue::Int(1));
    assert_eq!(eval(r#"=SUMIF(A1:A6, "<10", B1:B6)"#), CellValue::Int(500));

    // Wildcards: *, ?, ~*, ~?
    assert_eq!(eval(r#"=COUNTIF(A1:A6, "app*")"#), CellValue::Int(1));
    assert_eq!(eval(r#"=COUNTIF(A1:A6, "a?ple")"#), CellValue::Int(1));
    assert_eq!(eval(r#"=COUNTIF(A1:A6, "a~*b~?")"#), CellValue::Int(1));
    assert_eq!(eval(r#"=COUNTIF(A1:A6, "a~*b?")"#), CellValue::Int(1));
    assert_eq!(eval(r#"=COUNTIF(A1:A6, "a~*c")"#), CellValue::Int(0));

    // SUMIF auto-resizes single-cell sum_range B1 to match A1:A6!
    assert_eq!(eval(r#"=SUMIF(A1:A6, ">0", B1)"#), CellValue::Int(600));
    // Empty-matching criteria ("") sums B4 (400) where A4 is Empty!
    assert_eq!(eval(r#"=SUMIF(A1:A6, "", B1:B6)"#), CellValue::Int(400));
}

#[test]
fn formula_power_exp_ln_handle_subnormal_and_extreme_exponents() {
    let wb = WorkbookData::new(SheetFormat::Xlsx);
    let eval = |f: &str| eval_expr(&parse_formula(f, 64).unwrap(), &wb, 0);

    // Subnormal powers must return positive finite floats (never negative / NaN / inf / 0).
    for f in ["=2^-1050.5", "=2^-1050", "=(2^-1050)^0.5"] {
        match eval(f) {
            CellValue::Float(v) => assert!(v.is_finite() && v > 0.0, "{f} gave {v}"),
            other => panic!("{f} expected positive subnormal Float, got {other:?}"),
        }
    }
    // Extreme ROUND digits never panic or return #NUM!
    assert_eq!(
        eval("=ROUND(1.5, -100000000000000000000)"),
        CellValue::Int(0)
    );
    assert_eq!(eval("=ROUND(1.5, 400)"), CellValue::Float(1.5));
    assert_eq!(eval("=ROUND(1e300, 100)"), CellValue::Float(1e300));
}

#[test]
fn ods_patch_handles_case_insensitive_entries_and_preserves_columns_and_rows() {
    let content = br#"<?xml version="1.0" encoding="UTF-8"?>
<office:document-content
  xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
  xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0"
  xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">
<office:body><office:spreadsheet>
<table:table table:name="Styled" table:style-name="ta1">
  <table:table-column table:style-name="co1" table:number-columns-repeated="3"/>
  <table:table-row table:style-name="ro_keep">
    <table:table-cell office:value-type="float" office:value="10"><text:p>10</text:p></table:table-cell>
    <table:covered-table-cell><text:p>hidden covered text</text:p></table:covered-table-cell>
  </table:table-row>
  <table:table-row table:style-name="ro_rep" table:number-rows-repeated="3">
    <table:table-cell office:value-type="float" office:value="1"><text:p>1</text:p></table:table-cell>
  </table:table-row>
</table:table>
</office:spreadsheet></office:body></office:document-content>"#;

    // Uppercase MIMETYPE and CONTENT.XML!
    let mut zw = ZipWriter::new();
    zw.add_stored(
        "MIMETYPE",
        b"application/vnd.oasis.opendocument.spreadsheet",
    )
    .unwrap();
    zw.add_deflated("CONTENT.XML", content).unwrap();
    let orig = zw.finish().unwrap();

    // Verify covered-table-cell hides its child <text:p> on read.
    let wb0 = SheetReader::open(&orig)
        .unwrap()
        .read_workbook(&SheetReadOptions::default())
        .unwrap();
    assert_eq!(wb0.sheets[0].value_at(0, 1), &CellValue::Empty);

    // Patch middle row (row index 2) of the 3-row repeated block -> splits cleanly and preserves
    // `<table:table-column>`, untouched row 0 (`ro_keep`), and untouched `ro_rep` rows!
    let patched = patch_ods(
        &orig,
        &[CellEdit::SetValue {
            sheet: SheetTarget::Index(0),
            coord: CellCoord::new(2, 0),
            value: CellValue::Int(99),
        }],
        &PatchOptions::default(),
    )
    .unwrap();

    let arc = ZipArchive::open(&patched, &SheetLimits::default()).unwrap();
    assert_eq!(arc.entries().len(), 2); // no duplicate mimetype!
    let xml = String::from_utf8(arc.read_entry_by_name("content.xml").unwrap().unwrap()).unwrap();
    assert!(xml.contains(r#"table:style-name="ta1""#));
    assert!(xml.contains(r#"<table:table-column table:style-name="co1""#));
    assert!(xml.contains(r#"table:style-name="ro_keep""#));
    assert!(xml.contains(r#"table:style-name="ro_rep""#));

    let wb1 = SheetReader::open(&patched)
        .unwrap()
        .read_workbook(&SheetReadOptions::default())
        .unwrap();
    assert_eq!(wb1.sheets[0].value_at(0, 0), &CellValue::Int(10));
    assert_eq!(wb1.sheets[0].value_at(1, 0), &CellValue::Int(1));
    assert_eq!(wb1.sheets[0].value_at(2, 0), &CellValue::Int(99));
    assert_eq!(wb1.sheets[0].value_at(3, 0), &CellValue::Int(1));
}

#[test]
fn zip_rejects_duplicate_case_colliding_overlapping_and_backslash_entries() {
    // 1. Backslash rejected on writer and reader.
    let mut bw = ZipWriter::new();
    assert!(matches!(
        bw.add_stored(r"xl\workbook.xml", b"x"),
        Err(SheetError::InvalidZip(_))
    ));

    // 2. Duplicate / case-colliding entries rejected.
    let mut dw = ZipWriter::new();
    dw.add_stored("xl/a.xml", b"1").unwrap();
    dw.add_stored("XL/A.XML", b"2").unwrap();
    let dup_zip = dw.finish().unwrap();
    assert!(matches!(
        ZipArchive::open(&dup_zip, &SheetLimits::default()),
        Err(SheetError::InvalidZip(_))
    ));

    // 3. Overlapping entry spans rejected (both CD entries point to local_offset 0).
    let mut ow = ZipWriter::new();
    ow.add_stored("a.txt", b"hello").unwrap();
    ow.add_stored("b.txt", b"world").unwrap();
    let mut ov_zip = ow.finish().unwrap();
    let cd_positions: Vec<usize> = ov_zip
        .windows(4)
        .enumerate()
        .filter(|&(_, w)| w == 0x0201_4B50u32.to_le_bytes())
        .map(|(i, _)| i)
        .collect();
    assert_eq!(cd_positions.len(), 2);
    // Point second CD entry's local_offset (offset + 42) to 0 (overlapping first entry).
    ov_zip[cd_positions[1] + 42..cd_positions[1] + 46].copy_from_slice(&0u32.to_le_bytes());
    assert!(matches!(
        ZipArchive::open(&ov_zip, &SheetLimits::default()),
        Err(SheetError::InvalidZip(_))
    ));
}

#[test]
fn archive_read_limits_single_pass_patch_xml_wellformedness_and_edge_cases() {
    // 1. SheetReader::read_workbook honors opts.limits.max_uncompressed_bytes AND patch_xlsx
    //    decompresses each entry once (fits tight budget that 2x decompression would exceed).
    let mut wb = WorkbookData::new(SheetFormat::Xlsx);
    let mut sh = SheetData::new("Tight");
    for r in 0..80u32 {
        sh.set(
            r,
            0,
            CellData::value(CellValue::Str(format!("row_{r:04}_payload"))),
        );
    }
    wb.sheets.push(sh);
    let xlsx = write_xlsx_workbook(&wb).unwrap();

    let arc = ZipArchive::open(&xlsx, &SheetLimits::default()).unwrap();
    let total_uncomp: usize = arc.entries().iter().map(|e| e.uncomp_size as usize).sum();
    // Budget smaller than uncompressed size fails read_workbook.
    let r = SheetReader::open(&xlsx).unwrap();
    assert!(matches!(
        r.read_workbook(&SheetReadOptions {
            limits: SheetLimits {
                max_uncompressed_bytes: total_uncomp / 2,
                ..Default::default()
            },
            ..Default::default()
        }),
        Err(SheetError::LimitExceeded(_))
    ));
    // Budget equal to 1x total_uncomp + 128 succeeds for single-pass patch_xlsx!
    let patched = patch_xlsx(
        &xlsx,
        &[CellEdit::SetValue {
            sheet: SheetTarget::Index(0),
            coord: CellCoord::new(0, 1),
            value: CellValue::Int(42),
        }],
        &PatchOptions {
            limits: SheetLimits {
                max_uncompressed_bytes: total_uncomp + 128,
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .expect("single-pass patch_xlsx must fit 1x uncompressed budget");
    assert_eq!(
        SheetReader::open(&patched)
            .unwrap()
            .read_workbook(&SheetReadOptions::default())
            .unwrap()
            .sheets[0]
            .value_at(0, 1),
        &CellValue::Int(42)
    );

    // 2. XML well-formedness: unterminated DOCTYPE, mismatched tags, and `&#+65;` rejected.
    for bad_xml in [
        b"<?xml version=\"1.0\"?><!DOCTYPE foo".as_slice(),
        b"<?xml version=\"1.0\"?><a></b>".as_slice(),
        b"<?xml version=\"1.0\"?><table:table table:name=\"&#+65;\"/>".as_slice(),
    ] {
        let mut zw = ZipWriter::new();
        zw.add_deflated("content.xml", bad_xml).unwrap();
        let z = zw.finish().unwrap();
        assert!(
            matches!(SheetReader::open(&z), Err(SheetError::InvalidXml(_))),
            "bad XML should be rejected"
        );
    }
    let bad_ent_ods = {
        let mut zw = ZipWriter::new();
        zw.add_deflated(
            "content.xml",
            br#"<?xml version="1.0"?><table:table table:name="S"><table:table-row><table:table-cell office:value-type="string"><text:p>&#+65;</text:p></table:table-cell></table:table-row></table:table>"#,
        )
        .unwrap();
        zw.finish().unwrap()
    };
    assert!(matches!(
        SheetReader::open(&bad_ent_ods)
            .unwrap()
            .read_workbook(&SheetReadOptions::default()),
        Err(SheetError::InvalidXml(_))
    ));

    // 3. OOXML surrogate pairs, control byte escaping, rejected `_x+041_`, follower-before-master,
    //    and shared formula upper-bound overflow -> `#REF!`.
    let mut zw = ZipWriter::new();
    zw.add_deflated(
        "xl/workbook.xml",
        br#"<?xml version="1.0" encoding="UTF-8"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
<sheets><sheet name="Edge" sheetId="1" r:id="rId1"/></sheets></workbook>"#,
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
        "xl/worksheets/sheet1.xml",
        br#"<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>
<row r="1">
  <c r="A1" t="inlineStr"><is><t>_xD83D__xDE00_ _x+041_</t></is></c>
  <c r="B1"><v>10</v></c>
  <c r="C1"><f t="shared" si="0"/><v>0</v></c>
</row>
<row r="2">
  <c r="B2"><v>20</v></c>
  <c r="C2"><f t="shared" si="0" ref="C1:C2">B2*2</f><v>0</v></c>
</row>
<row r="3">
  <c r="D3"><f t="shared" si="1" ref="D3:D4">XFD1</f><v>0</v></c>
  <c r="E3"><f t="shared" si="1"/><v>0</v></c>
</row>
</sheetData></worksheet>"#,
    )
    .unwrap();
    let edge_xlsx = zw.finish().unwrap();
    let edge_wb = SheetReader::open(&edge_xlsx)
        .unwrap()
        .read_workbook(&SheetReadOptions {
            evaluate_formulas: true,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(
        edge_wb.sheets[0].value_at(0, 0),
        &CellValue::Str("\u{1F600} _x+041_".into())
    );
    // Follower C1 appeared before master C2 -> resolved & shifted to B1*2 = 20!
    assert_eq!(edge_wb.sheets[0].value_at(0, 2), &CellValue::Int(20));
    // Shifted col past XFD (16384) -> #REF!
    assert_eq!(
        edge_wb.sheets[0].get(2, 4).unwrap().formula.as_deref(),
        Some("#REF!")
    );

    // Control byte round-trip through write_xlsx_workbook -> SheetReader.
    let mut ctrl_wb = WorkbookData::new(SheetFormat::Xlsx);
    let mut csh = SheetData::new("Ctrl");
    csh.set(0, 0, CellData::value(CellValue::Str("a\x00\x07b".into())));
    csh.set(0, 1, CellData::value(CellValue::Float(f64::NAN)));
    ctrl_wb.sheets.push(csh);
    let ctrl_bytes = write_xlsx_workbook(&ctrl_wb).unwrap();
    let ctrl_re = SheetReader::open(&ctrl_bytes)
        .unwrap()
        .read_workbook(&SheetReadOptions::default())
        .unwrap();
    assert_eq!(
        ctrl_re.sheets[0].value_at(0, 0),
        &CellValue::Str("a\x00\x07b".into())
    );
    assert_eq!(
        ctrl_re.sheets[0].value_at(0, 1),
        &CellValue::Error("#NUM!".into())
    );
    assert_eq!(format_a1(CellCoord::new(u32::MAX, 0)), "A4294967296");

    // 4. Formula semantics: left-associative `^`, approx MATCH/VLOOKUP skipping headers/blanks,
    //    COUNT with errors/scalars, MID with >u32::MAX start.
    let mut fwb = WorkbookData::new(SheetFormat::Xlsx);
    let mut fsh = SheetData::new("Sem");
    fsh.set(0, 0, CellData::value(CellValue::Str("Header".into())));
    fsh.set(0, 1, CellData::value(CellValue::Str("Label".into())));
    fsh.set(1, 0, CellData::value(CellValue::Int(10)));
    fsh.set(1, 1, CellData::value(CellValue::Str("ten".into())));
    // row 2 intentionally empty
    fsh.set(3, 0, CellData::value(CellValue::Int(30)));
    fsh.set(3, 1, CellData::value(CellValue::Str("thirty".into())));
    fwb.sheets.push(fsh);

    let ev = |f: &str| eval_expr(&parse_formula(f, 64).unwrap(), &fwb, 0);
    assert_eq!(ev("=2^3^2"), CellValue::Int(64));
    assert_eq!(
        ev("=VLOOKUP(25, A1:B4, 2, TRUE)"),
        CellValue::Str("ten".into())
    );
    assert_eq!(ev("=MATCH(25, A1:A4, 1)"), CellValue::Int(2));
    assert_eq!(ev(r#"=COUNT(1, #DIV/0!, "5", TRUE)"#), CellValue::Int(3));
    assert_eq!(
        ev(r#"=MID("abc", 4294967297, 2)"#),
        CellValue::Str(String::new())
    );
}

fn minimal_xlsx_with_parts(sheet_xml: &[u8], sst_xml: Option<&[u8]>) -> Vec<u8> {
    let mut zw = ZipWriter::new();
    zw.add_deflated(
        "xl/workbook.xml",
        br#"<?xml version="1.0" encoding="UTF-8"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
<sheets><sheet name="Sheet1" sheetId="1" r:id="rId1"/></sheets></workbook>"#,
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
    if let Some(sst) = sst_xml {
        zw.add_deflated("xl/sharedStrings.xml", sst).unwrap();
    }
    zw.add_deflated("xl/worksheets/sheet1.xml", sheet_xml)
        .unwrap();
    zw.finish().unwrap()
}

#[test]
fn non_finite_numeric_cells_and_nan_lookup_indices_return_errors_without_panicking() {
    // 1. XLSX XML with NaN / inf cells referenced by INDEX and VLOOKUP.
    let xlsx = minimal_xlsx_with_parts(
        br#"<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>
<row r="1">
  <c r="A1"><v>1</v></c>
  <c r="B1"><v>NaN</v></c>
  <c r="C1"><f>INDEX(A1:A2,B1)</f><v>0</v></c>
  <c r="D1"><f>VLOOKUP(1,A1:B2,B1)</f><v>0</v></c>
</row>
<row r="2">
  <c r="A2"><v>2</v></c>
  <c r="B2"><v>inf</v></c>
</row>
</sheetData></worksheet>"#,
        None,
    );
    let wb = SheetReader::open(&xlsx)
        .unwrap()
        .read_workbook(&SheetReadOptions {
            evaluate_formulas: true,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(
        wb.sheets[0].value_at(0, 1),
        &CellValue::Error("#NUM!".into())
    );
    assert_eq!(
        wb.sheets[0].value_at(1, 1),
        &CellValue::Error("#NUM!".into())
    );
    assert_eq!(
        wb.sheets[0].value_at(0, 2),
        &CellValue::Error("#NUM!".into())
    );
    assert_eq!(
        wb.sheets[0].value_at(0, 3),
        &CellValue::Error("#NUM!".into())
    );

    // 2. ODS XML with NaN / -inf floats decodes to #NUM!.
    let ods = {
        let mut zw = ZipWriter::new();
        zw.add_stored(
            "mimetype",
            b"application/vnd.oasis.opendocument.spreadsheet",
        )
        .unwrap();
        zw.add_deflated(
            "content.xml",
            br#"<?xml version="1.0" encoding="UTF-8"?>
<office:document-content
  xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
  xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0"
  xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">
<office:body><office:spreadsheet>
<table:table table:name="S">
  <table:table-row>
    <table:table-cell office:value-type="float" office:value="NaN"><text:p>NaN</text:p></table:table-cell>
    <table:table-cell office:value-type="float" office:value="-inf"><text:p>-inf</text:p></table:table-cell>
  </table:table-row>
</table:table>
</office:spreadsheet></office:body></office:document-content>"#,
        )
        .unwrap();
        zw.finish().unwrap()
    };
    let ods_wb = SheetReader::open(&ods)
        .unwrap()
        .read_workbook(&SheetReadOptions::default())
        .unwrap();
    assert_eq!(
        ods_wb.sheets[0].value_at(0, 0),
        &CellValue::Error("#NUM!".into())
    );
    assert_eq!(
        ods_wb.sheets[0].value_at(0, 1),
        &CellValue::Error("#NUM!".into())
    );

    // 3. Direct in-memory WorkbookData with non-finite floats must never panic in formulas.
    let mut mem_wb = WorkbookData::new(SheetFormat::Xlsx);
    let mut sh = SheetData::new("Mem");
    sh.set(0, 0, CellData::value(CellValue::Int(1)));
    sh.set(1, 0, CellData::value(CellValue::Int(2)));
    sh.set(0, 1, CellData::value(CellValue::Float(f64::NAN)));
    sh.set(1, 1, CellData::value(CellValue::Float(f64::INFINITY)));
    mem_wb.sheets.push(sh);

    let ev = |f: &str| eval_expr(&parse_formula(f, 64).unwrap(), &mem_wb, 0);
    assert_eq!(ev("=INDEX(A1:A2, B1)"), CellValue::Error("#VALUE!".into()));
    assert_eq!(ev("=INDEX(A1:A2, B2)"), CellValue::Error("#VALUE!".into()));
    assert_eq!(
        ev("=VLOOKUP(1, A1:B2, B1)"),
        CellValue::Error("#VALUE!".into())
    );
    assert_eq!(
        ev("=VLOOKUP(1, A1:B2, B2)"),
        CellValue::Error("#VALUE!".into())
    );
    assert_eq!(ev("=B1 + 1"), CellValue::Error("#VALUE!".into()));
    assert_eq!(ev("=AND(B1)"), CellValue::Error("#VALUE!".into()));
}

#[test]
fn sumif_and_cell_ref_parsing_guard_against_row_col_overflow() {
    // 1. parse_a1 enforces Excel grid bounds (1..=1_048_576 rows, A..=XFD cols).
    assert_eq!(
        parse_a1("XFD1048576"),
        Some(CellCoord::new(1_048_575, 16_383))
    );
    assert_eq!(parse_a1("A4294967295"), None);
    assert_eq!(parse_a1("A1048577"), None);
    assert_eq!(parse_a1("XFE1"), None);
    assert_eq!(parse_a1("A0"), None);

    // 2. Formula text with out-of-range sum_range evaluates cleanly without panic.
    let mut wb = WorkbookData::new(SheetFormat::Xlsx);
    let mut sh = SheetData::new("S");
    sh.set(0, 0, CellData::value(CellValue::Int(1)));
    sh.set(1, 0, CellData::value(CellValue::Int(1)));
    sh.set(2, 0, CellData::value(CellValue::Int(1)));
    wb.sheets.push(sh);

    let parsed = parse_formula(r#"=SUMIF(A1:A3, ">0", A4294967295)"#, 64).unwrap();
    assert_eq!(
        eval_expr(&parsed, &wb, 0),
        CellValue::Error("#VALUE!".into())
    );

    // 3. Direct AST with u32::MAX - 1 sum_range origin must neither panic nor wrap to row 0!
    let ast = Expr::Call {
        name: "SUMIF".into(),
        args: vec![
            Expr::Range {
                sheet: None,
                start: CellRef {
                    sheet: None,
                    row: 0,
                    col: 0,
                    abs_col: false,
                    abs_row: false,
                },
                end: CellRef {
                    sheet: None,
                    row: 2,
                    col: 0,
                    abs_col: false,
                    abs_row: false,
                },
            },
            Expr::Str(">0".into()),
            Expr::Cell(CellRef {
                sheet: None,
                row: u32::MAX - 1,
                col: 0,
                abs_col: false,
                abs_row: false,
            }),
        ],
    };
    assert_eq!(eval_expr(&ast, &wb, 0), CellValue::Int(0));
}

#[test]
fn formula_string_concatenation_enforces_output_length_cap() {
    // 1. Exponential `&` doubling chain across 31 cells must cap cleanly with #VALUE! (no OOM).
    let mut wb = WorkbookData::new(SheetFormat::Xlsx);
    let mut sh = SheetData::new("Bomb");
    sh.set(0, 0, CellData::value(CellValue::Str("0123456789".into())));
    for r in 1..31u32 {
        let prev = format_a1(CellCoord::new(r - 1, 0));
        sh.set(
            r,
            0,
            CellData::formula(format!("{prev}&{prev}"), CellValue::Empty),
        );
    }
    wb.sheets.push(sh);

    recalculate_workbook(&mut wb, None, &SheetLimits::default()).unwrap();
    // Row 12 = 10 * 2^12 = 40,960 bytes (under 65,536 cap).
    match wb.sheets[0].value_at(12, 0) {
        CellValue::Str(s) => assert_eq!(s.len(), 40_960),
        other => panic!("expected 40,960-byte string at A13, got {other:?}"),
    }
    // Row 13 = 81,920 bytes > 65,536 cap -> #VALUE!, propagated through A31!
    assert_eq!(
        wb.sheets[0].value_at(13, 0),
        &CellValue::Error("#VALUE!".into())
    );
    assert_eq!(
        wb.sheets[0].value_at(30, 0),
        &CellValue::Error("#VALUE!".into())
    );

    // 2. CONCAT and CONCATENATE enforce the same cap.
    let ev = |f: &str| eval_expr(&parse_formula(f, 64).unwrap(), &wb, 0);
    assert_eq!(ev("=CONCAT(A13, A13)"), CellValue::Error("#VALUE!".into()));
    assert_eq!(
        ev("=CONCATENATE(A13, A13)"),
        CellValue::Error("#VALUE!".into())
    );
    match ev("=CONCAT(A12, A12)") {
        CellValue::Str(s) => assert_eq!(s.len(), 40_960),
        other => panic!("expected 40,960-byte CONCAT result, got {other:?}"),
    }
}

#[test]
fn xlsx_shared_strings_cloning_respects_uncompressed_memory_budget() {
    // 1. One 16 KiB SST entry referenced by 64 cells => ~1 MiB materialized clones from ~20 KiB XML.
    let big_str = "X".repeat(16 * 1024);
    let sst_xml = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?><sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="1" uniqueCount="1"><si><t>{big_str}</t></si></sst>"#
    );
    let mut sheet_xml = String::from(
        r#"<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>"#,
    );
    for r in 1..=64u32 {
        sheet_xml.push_str(&format!(
            r#"<row r="{r}"><c r="A{r}" t="s"><v>0</v></c></row>"#
        ));
    }
    sheet_xml.push_str("</sheetData></worksheet>");

    let xlsx = minimal_xlsx_with_parts(sheet_xml.as_bytes(), Some(sst_xml.as_bytes()));
    let tight = SheetLimits {
        max_uncompressed_bytes: 128 * 1024,
        ..Default::default()
    };

    let err_read = SheetReader::open(&xlsx)
        .unwrap()
        .read_workbook(&SheetReadOptions {
            limits: tight,
            ..Default::default()
        })
        .unwrap_err();
    assert!(
        matches!(err_read, SheetError::LimitExceeded(_)),
        "expected LimitExceeded on SST bomb read, got {err_read:?}"
    );

    let err_patch = patch_xlsx(
        &xlsx,
        &[CellEdit::SetValue {
            sheet: SheetTarget::Index(0),
            coord: CellCoord::new(0, 1),
            value: CellValue::Int(1),
        }],
        &PatchOptions {
            limits: tight,
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(
        matches!(err_patch, SheetError::LimitExceeded(_)),
        "expected LimitExceeded on SST bomb patch, got {err_patch:?}"
    );

    // 2. Shared formula amplification is also bounded by max_uncompressed_bytes.
    let long_formula = format!("SUM(A1:A1)+{}", "1+".repeat(1024) + "0");
    let mut sf_xml = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="1"><c r="B1"><f t="shared" si="0" ref="B1:B80">{long_formula}</f><v>0</v></c></row>"#
    );
    for r in 2..=80u32 {
        sf_xml.push_str(&format!(
            r#"<row r="{r}"><c r="B{r}"><f t="shared" si="0"/><v>0</v></c></row>"#
        ));
    }
    sf_xml.push_str("</sheetData></worksheet>");
    let sf_xlsx = minimal_xlsx_with_parts(sf_xml.as_bytes(), None);
    let err_sf = SheetReader::open(&sf_xlsx)
        .unwrap()
        .read_workbook(&SheetReadOptions {
            limits: SheetLimits {
                max_uncompressed_bytes: 64 * 1024,
                ..Default::default()
            },
            ..Default::default()
        })
        .unwrap_err();
    assert!(
        matches!(err_sf, SheetError::LimitExceeded(_)),
        "expected LimitExceeded on shared-formula bomb, got {err_sf:?}"
    );
}

#[test]
fn ods_patch_preserves_header_rows_row_groups_and_trailing_elements() {
    let content = br#"<?xml version="1.0" encoding="UTF-8"?>
<office:document-content
  xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
  xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0"
  xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"
  office:version="1.2">
<office:body><office:spreadsheet>
<table:table table:name="Structured">
  <table:table-header-rows>
    <table:table-row>
      <table:table-cell office:value-type="string"><text:p>Header</text:p></table:table-cell>
    </table:table-row>
  </table:table-header-rows>
  <table:table-rows>
    <table:table-row>
      <table:table-cell office:value-type="float" office:value="1"><text:p>1</text:p></table:table-cell>
    </table:table-row>
  </table:table-rows>
  <table:table-row-group>
    <table:table-row>
      <table:table-cell office:value-type="float" office:value="2"><text:p>2</text:p></table:table-cell>
    </table:table-row>
  </table:table-row-group>
  <table:named-expressions>
    <table:named-range table:name="Top" table:cell-range-address="Structured.A1"/>
  </table:named-expressions>
</table:table>
</office:spreadsheet></office:body></office:document-content>"#;

    let mut zw = ZipWriter::new();
    zw.add_stored(
        "mimetype",
        b"application/vnd.oasis.opendocument.spreadsheet",
    )
    .unwrap();
    zw.add_deflated("content.xml", content).unwrap();
    let orig = zw.finish().unwrap();

    // Patch existing row inside <table:table-rows> AND append a new trailing row.
    let patched = patch_ods(
        &orig,
        &[
            CellEdit::SetValue {
                sheet: SheetTarget::Index(0),
                coord: CellCoord::new(1, 0),
                value: CellValue::Int(42),
            },
            CellEdit::SetValue {
                sheet: SheetTarget::Index(0),
                coord: CellCoord::new(4, 0),
                value: CellValue::Int(99),
            },
        ],
        &PatchOptions::default(),
    )
    .unwrap();

    let arc = ZipArchive::open(&patched, &SheetLimits::default()).unwrap();
    let xml = String::from_utf8(arc.read_entry_by_name("content.xml").unwrap().unwrap()).unwrap();
    assert!(xml.contains("</table:table-header-rows>"), "xml: {xml}");
    assert!(xml.contains("</table:table-rows>"), "xml: {xml}");
    assert!(xml.contains("</table:table-row-group>"), "xml: {xml}");
    assert!(xml.contains("<table:named-expressions>"), "xml: {xml}");
    assert!(xml.contains("</table:named-expressions>"), "xml: {xml}");

    // Must parse cleanly with zero mismatched-tag errors and retain every value!
    let wb = SheetReader::open(&patched)
        .unwrap()
        .read_workbook(&SheetReadOptions::default())
        .unwrap();
    let sh = &wb.sheets[0];
    assert_eq!(sh.value_at(0, 0), &CellValue::Str("Header".into()));
    assert_eq!(sh.value_at(1, 0), &CellValue::Int(42));
    assert_eq!(sh.value_at(2, 0), &CellValue::Int(2));
    assert_eq!(sh.value_at(4, 0), &CellValue::Int(99));
}

#[test]
fn scientific_notation_literals_preserved_in_ods_openformula_and_shared_formula_shifts() {
    // 1. ODS write + read with scientific notation literals next to cell refs.
    let mut wb = WorkbookData::new(SheetFormat::Ods);
    let mut sh = SheetData::new("Sci");
    sh.set(0, 0, CellData::value(CellValue::Int(3))); // A1 = 3
    sh.set(1, 4, CellData::value(CellValue::Int(7))); // E2 = 7
    sh.set(0, 1, CellData::formula("A1*1e5", CellValue::Empty));
    sh.set(0, 2, CellData::formula("A1+2.5E-5", CellValue::Empty));
    sh.set(0, 3, CellData::formula(".5e2+E2", CellValue::Empty));
    wb.sheets.push(sh);

    let ods_bytes = write_ods_workbook(&wb).unwrap();
    let arc = ZipArchive::open(&ods_bytes, &SheetLimits::default()).unwrap();
    let xml = String::from_utf8(arc.read_entry_by_name("content.xml").unwrap().unwrap()).unwrap();
    assert!(xml.contains("of:=[.A1]*1e5"), "xml: {xml}");
    assert!(xml.contains("of:=[.A1]+2.5E-5"), "xml: {xml}");
    assert!(xml.contains("of:=.5e2+[.E2]"), "xml: {xml}");
    assert!(!xml.contains("[.e5]") && !xml.contains("[.e2]"));

    let re_ods = SheetReader::open(&ods_bytes)
        .unwrap()
        .read_workbook(&SheetReadOptions {
            evaluate_formulas: true,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(re_ods.sheets[0].value_at(0, 1), &CellValue::Int(300_000));
    assert_eq!(
        re_ods.sheets[0].value_at(0, 2),
        &CellValue::Float(3.000_025)
    );
    assert_eq!(re_ods.sheets[0].value_at(0, 3), &CellValue::Int(57));

    // 2. XLSX shared formula shift must not corrupt `1e2` or `2.5E-5` as cell refs `E2`/`E5`.
    let xlsx = minimal_xlsx_with_parts(
        br#"<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>
<row r="1">
  <c r="A1"><v>4</v></c>
  <c r="B1"><f t="shared" si="0" ref="B1:C2">A1*1e2+2.5E-5</f><v>0</v></c>
  <c r="C1"><f t="shared" si="0"/><v>0</v></c>
</row>
<row r="2">
  <c r="A2"><v>6</v></c>
  <c r="B2"><f t="shared" si="0"/><v>0</v></c>
</row>
</sheetData></worksheet>"#,
        None,
    );
    let re_xlsx = SheetReader::open(&xlsx)
        .unwrap()
        .read_workbook(&SheetReadOptions {
            evaluate_formulas: true,
            ..Default::default()
        })
        .unwrap();
    let s = &re_xlsx.sheets[0];
    assert_eq!(
        s.get(1, 1).unwrap().formula.as_deref(),
        Some("A2*1e2+2.5E-5")
    );
    assert_eq!(
        s.get(0, 2).unwrap().formula.as_deref(),
        Some("B1*1e2+2.5E-5")
    );
    assert_eq!(s.value_at(0, 1), &CellValue::Float(400.000_025));
    assert_eq!(s.value_at(1, 1), &CellValue::Float(600.000_025));
    assert_eq!(s.value_at(0, 2), &CellValue::Float(40_000.002_525));
}

fn assert_col_eq(
    a: &stury::model::columnar::ColumnVector<'_>,
    b: &stury::model::columnar::ColumnVector<'_>,
    len: usize,
) {
    assert_eq!(a.logical_type, b.logical_type);
    for row in 0..len {
        assert_eq!(
            a.is_valid(row),
            b.is_valid(row),
            "validity mismatch at {row}"
        );
    }
    match (&a.data, &b.data) {
        (ColumnData::FlatI64(va), ColumnData::FlatI64(vb)) => assert_eq!(va, vb),
        (ColumnData::FlatF64(va), ColumnData::FlatF64(vb)) => {
            assert_eq!(va.len(), vb.len());
            for (x, y) in va.iter().zip(vb.iter()) {
                assert_eq!(x.to_bits(), y.to_bits());
            }
        }
        (
            ColumnData::StringView {
                views: va,
                buffers: ba,
            },
            ColumnData::StringView {
                views: vb,
                buffers: bb,
            },
        ) => {
            assert_eq!(va.len(), vb.len());
            for i in 0..va.len() {
                if a.is_valid(i) {
                    assert_eq!(va[i].as_bytes(ba.as_slice()), vb[i].as_bytes(bb.as_slice()));
                }
            }
        }
        (da, db) => assert_eq!(format!("{da:?}"), format!("{db:?}")),
    }
}

#[test]
fn xlsx_streaming_batches_multi_batch_inline_outline_and_headerless_parity() {
    let sst = br#"<?xml version="1.0" encoding="UTF-8"?>
<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="10" uniqueCount="10">
  <si><t>id</t></si>
  <si><t>region</t></si>
  <si><t>amount</t></si>
  <si><t>description</t></si>
  <si><t>north</t></si>
  <si><t>south</t></si>
  <si><t>east</t></si>
  <si><t>west</t></si>
  <si><t>long-outline-description-alpha-0123456789</t></si>
  <si><t>long-outline-description-beta-9876543210</t></si>
</sst>"#;

    let build_dense = |with_header: bool, n_rows: usize| -> Vec<u8> {
        let mut xml = String::from(
            r#"<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>"#,
        );
        let mut r = 1usize;
        if with_header {
            xml.push_str(r#"<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c><c r="C1" t="s"><v>2</v></c><c r="D1" t="s"><v>3</v></c></row>"#);
            r += 1;
        }
        for i in 0..n_rows {
            let reg = 4 + (i % 4);
            let desc = 8 + (i % 2);
            let amt = (i as f64) * 0.25 + 1.5;
            xml.push_str(&format!(
                r#"<row r="{r}"><c r="A{r}"><v>{i}</v></c><c r="B{r}" t="s"><v>{reg}</v></c><c r="C{r}"><v>{amt}</v></c><c r="D{r}" t="s"><v>{desc}</v></c></row>"#
            ));
            r += 1;
        }
        xml.push_str("</sheetData></worksheet>");
        minimal_xlsx_with_parts(xml.as_bytes(), Some(sst))
    };

    for has_header in [true, false] {
        let xlsx = build_dense(has_header, 2500);
        let reader = SheetReader::open(&xlsx).unwrap();
        let opts = SheetReadOptions {
            has_header,
            ..Default::default()
        };
        let (stream_schema, stream_batches) = reader.read_batches(&opts).unwrap();
        let ref_sheet = reader.read_sheet(&opts).unwrap();
        let (ref_schema, ref_batches) =
            stury::formats::sheet::sheet_to_batches(&ref_sheet, has_header, &opts.limits).unwrap();

        assert_eq!(stream_schema, ref_schema);
        assert_eq!(stream_batches.len(), 2);
        assert_eq!(stream_batches.len(), ref_batches.len());
        assert_eq!(stream_batches[0].len(), 2048);
        assert_eq!(stream_batches[1].len(), 452);

        for (sb, rb) in stream_batches.iter().zip(ref_batches.iter()) {
            assert_eq!(sb.len(), rb.len());
            assert_eq!(sb.columns.len(), rb.columns.len());
            for (sc, rc) in sb.columns.iter().zip(rb.columns.iter()) {
                assert_col_eq(sc, rc, sb.len());
            }
        }
    }
}

#[test]
fn xlsx_streaming_fallback_edges_and_xml_validation_parity() {
    let sst = br#"<?xml version="1.0" encoding="UTF-8"?>
<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="4" uniqueCount="4">
  <si><t>k</t></si>
  <si><t>v</t></si>
  <si><t>alpha</t></si>
  <si><t>beta</t></si>
</sst>"#;

    let cases: &[&[u8]] = &[
        // Sparse / missing cell -> falls back to ValidityBitmap null
        br#"<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row><row r="2"><c r="A2" t="s"><v>2</v></c></row><row r="3"><c r="A3" t="s"><v>3</v></c><c r="B3"><v>42</v></c></row></sheetData></worksheet>"#,
        // Int -> Float widening
        br#"<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row><row r="2"><c r="A2" t="s"><v>2</v></c><c r="B2"><v>10</v></c></row><row r="3"><c r="A3" t="s"><v>3</v></c><c r="B3"><v>12.5</v></c></row></sheetData></worksheet>"#,
        // Non-finite numeric cell -> #NUM! fallback
        br#"<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row><row r="2"><c r="A2" t="s"><v>2</v></c><c r="B2"><v>NaN</v></c></row></sheetData></worksheet>"#,
        // Valid trailing OOXML element after </sheetData>
        br#"<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row><row r="2"><c r="A2" t="s"><v>2</v></c><c r="B2"><v>7</v></c></row></sheetData><pageMargins left="0.7" right="0.7" top="0.75" bottom="0.75" header="0.3" footer="0.3"/></worksheet>"#,
    ];

    for ws in cases {
        let xlsx = minimal_xlsx_with_parts(ws, Some(sst));
        let reader = SheetReader::open(&xlsx).unwrap();
        let opts = SheetReadOptions::default();
        let (s_schema, s_batches) = reader.read_batches(&opts).unwrap();
        let ref_sheet = reader.read_sheet(&opts).unwrap();
        let (r_schema, r_batches) =
            stury::formats::sheet::sheet_to_batches(&ref_sheet, true, &opts.limits).unwrap();
        assert_eq!(s_schema, r_schema);
        assert_eq!(s_batches.len(), r_batches.len());
        for (sb, rb) in s_batches.iter().zip(r_batches.iter()) {
            for (sc, rc) in sb.columns.iter().zip(rb.columns.iter()) {
                assert_col_eq(sc, rc, sb.len());
            }
        }
    }

    // Malformed XML in preamble, trailer, and invalid UTF-8 must be rejected.
    let bad_cases: &[&[u8]] = &[
        br#"<?xml version="1.0" encoding="UTF-8"?><worksheet><mismatched></other><sheetData><row r="1"><c r="A1"><v>1</v></c></row></sheetData></worksheet>"#,
        br#"<?xml version="1.0" encoding="UTF-8"?><worksheet><sheetData><row r="1"><c r="A1"><v>1</v></c></row></sheetData><dangling></worksheet>"#,
        b"<?xml version=\"1.0\" encoding=\"UTF-8\"?><worksheet><sheetData><row r=\"1\"><c r=\"A1\"><v>1\xFF</v></c></row></sheetData></worksheet>",
    ];
    for bad in bad_cases {
        let xlsx = minimal_xlsx_with_parts(bad, None);
        let reader = SheetReader::open(&xlsx).unwrap();
        assert!(matches!(
            reader.read_batches(&SheetReadOptions::default()),
            Err(SheetError::InvalidXml(_))
        ));
    }
}

#[test]
fn xlsx_streaming_security_limits_and_crc_enforced() {
    // 1. Far-corner dense-cell DoS budget.
    let far_xlsx = minimal_xlsx_with_parts(
        br#"<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="1"><c r="A1"><v>1</v></c></row><row r="50000"><c r="Z50000"><v>2</v></c></row></sheetData></worksheet>"#,
        None,
    );
    let tight = SheetLimits {
        max_dense_cells: 10_000,
        ..Default::default()
    };
    let reader = SheetReader::open_with_limits(&far_xlsx, tight).unwrap();
    assert!(matches!(
        reader.read_batches(&SheetReadOptions {
            limits: tight,
            ..Default::default()
        }),
        Err(SheetError::LimitExceeded(_))
    ));

    // 2. SST amplification bomb enforces max_uncompressed_bytes in streaming mode.
    let big_str = "A".repeat(4096);
    let sst = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?><sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><si><t>h</t></si><si><t>{big_str}</t></si></sst>"#
    );
    let mut ws = String::from(
        r#"<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="1"><c r="A1" t="s"><v>0</v></c></row>"#,
    );
    for r in 2..=60 {
        ws.push_str(&format!(
            r#"<row r="{r}"><c r="A{r}" t="s"><v>1</v></c></row>"#
        ));
    }
    ws.push_str("</sheetData></worksheet>");
    let bomb_xlsx = minimal_xlsx_with_parts(ws.as_bytes(), Some(sst.as_bytes()));
    let mem_lim = SheetLimits {
        max_uncompressed_bytes: 64 * 1024,
        ..Default::default()
    };
    let reader = SheetReader::open_with_limits(&bomb_xlsx, mem_lim).unwrap();
    assert!(matches!(
        reader.read_batches(&SheetReadOptions {
            limits: mem_lim,
            ..Default::default()
        }),
        Err(SheetError::LimitExceeded(_))
    ));

    // 3. Corrupted ZIP CRC-32 on worksheet entry is rejected during streaming inflate.
    let mut good_xlsx = minimal_xlsx_with_parts(
        br#"<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="1"><c r="A1"><v>1</v></c></row><row r="2"><c r="A2"><v>2</v></c></row></sheetData></worksheet>"#,
        None,
    );
    let arc = ZipArchive::open(&good_xlsx, &SheetLimits::default()).unwrap();
    let ws_entry = arc.find_entry("xl/worksheets/sheet1.xml").unwrap();
    let crc_bytes = ws_entry.crc32.to_le_bytes();
    // Flip a byte inside the CDFH CRC-32 field for xl/worksheets/sheet1.xml.
    let needle = b"xl/worksheets/sheet1.xml";
    let cd_name_pos = good_xlsx
        .windows(needle.len())
        .rposition(|w| w == needle)
        .unwrap();
    let cd_crc_pos = cd_name_pos - 30;
    assert_eq!(&good_xlsx[cd_crc_pos..cd_crc_pos + 4], &crc_bytes);
    good_xlsx[cd_crc_pos] ^= 0xFF;

    let reader = SheetReader::open(&good_xlsx).unwrap();
    assert!(matches!(
        reader.read_batches(&SheetReadOptions::default()),
        Err(SheetError::InvalidZip(_))
    ));
}

fn minimal_xlsx_with_styles(
    sheet_xml: &[u8],
    sst_xml: Option<&[u8]>,
    styles_xml: Option<&[u8]>,
) -> Vec<u8> {
    let mut zw = ZipWriter::new();
    zw.add_deflated(
        "xl/workbook.xml",
        br#"<?xml version="1.0" encoding="UTF-8"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
<sheets><sheet name="Sheet1" sheetId="1" r:id="rId1"/></sheets></workbook>"#,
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
    if let Some(styles) = styles_xml {
        zw.add_deflated("xl/styles.xml", styles).unwrap();
    }
    if let Some(sst) = sst_xml {
        zw.add_deflated("xl/sharedStrings.xml", sst).unwrap();
    }
    zw.add_deflated("xl/worksheets/sheet1.xml", sheet_xml)
        .unwrap();
    zw.finish().unwrap()
}

fn assert_batches_match_ref(xlsx: &[u8], opts: &SheetReadOptions) {
    let r1 = SheetReader::open_with_limits(xlsx, opts.limits).unwrap();
    let (s_schema, s_batches) = r1.read_batches(opts).unwrap();
    let r2 = SheetReader::open_with_limits(xlsx, opts.limits).unwrap();
    let ref_sheet = r2.read_sheet(opts).unwrap();
    let (r_schema, r_batches) =
        stury::formats::sheet::sheet_to_batches(&ref_sheet, opts.has_header, &opts.limits).unwrap();
    assert_eq!(s_schema, r_schema);
    assert_eq!(s_batches.len(), r_batches.len());
    for (sb, rb) in s_batches.iter().zip(r_batches.iter()) {
        assert_eq!(sb.len(), rb.len());
        for (sc, rc) in sb.columns.iter().zip(rb.columns.iter()) {
            assert_col_eq(sc, rc, sb.len());
        }
    }
}

#[test]
fn xlsx_streaming_style_spacing_prefixed_attrs_and_malformed_xml_parity() {
    let date_styles = br#"<?xml version="1.0" encoding="UTF-8"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
<cellXfs count="2"><xf numFmtId="0"/><xf numFmtId="14" applyNumberFormat="1"/></cellXfs>
</styleSheet>"#;
    let sst = br#"<?xml version="1.0" encoding="UTF-8"?>
<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="1" uniqueCount="1">
  <si><t>col</t></si>
</sst>"#;

    // P0 #1: spaced/signed style indices (`s=" 1 "`, `s="+1"`) must not swallow Date32 style.
    for ws in [
        br#"<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="1"><c r="A1" t="s"><v>0</v></c></row><row r="2"><c r="A2" s=" 1 "><v>45000</v></c></row></sheetData></worksheet>"#.as_slice(),
        br#"<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="1"><c r="A1" t="s"><v>0</v></c></row><row r="2"><c r="A2" s="+1"><v>45000</v></c></row></sheetData></worksheet>"#.as_slice(),
    ] {
        let xlsx = minimal_xlsx_with_styles(ws, Some(sst), Some(date_styles));
        let opts = SheetReadOptions::default();
        assert_batches_match_ref(&xlsx, &opts);
        let (sch, _) = SheetReader::open(&xlsx).unwrap().read_batches(&opts).unwrap();
        assert_eq!(sch.columns[0].logical_type, LogicalType::Date32);
    }

    // P0 #2: namespace-prefixed attributes (`x:t`, `x:s`) must fall back instead of being ignored.
    let prefixed_bool = minimal_xlsx_with_styles(
        br#"<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:x="urn:x"><sheetData><row r="1"><c r="A1" t="s"><v>0</v></c></row><row r="2"><c r="A2" x:t="b"><v>1</v></c></row></sheetData></worksheet>"#,
        Some(sst),
        None,
    );
    assert_batches_match_ref(&prefixed_bool, &SheetReadOptions::default());
    let (sch_b, _) = SheetReader::open(&prefixed_bool)
        .unwrap()
        .read_batches(&SheetReadOptions::default())
        .unwrap();
    assert_eq!(sch_b.columns[0].logical_type, LogicalType::Bool);

    let prefixed_style = minimal_xlsx_with_styles(
        br#"<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:x="urn:x"><sheetData><row r="1"><c r="A1" t="s"><v>0</v></c></row><row r="2"><c r="A2" x:s="1"><v>45000</v></c></row></sheetData></worksheet>"#,
        Some(sst),
        Some(date_styles),
    );
    assert_batches_match_ref(&prefixed_style, &SheetReadOptions::default());
    let (sch_s, _) = SheetReader::open(&prefixed_style)
        .unwrap()
        .read_batches(&SheetReadOptions::default())
        .unwrap();
    assert_eq!(sch_s.columns[0].logical_type, LogicalType::Date32);

    // P0 #3: illegal characters (`<`, `"`, `'`, `\x0C`) in open tags must be rejected as InvalidXml.
    let malformed: &[&[u8]] = &[
        b"<?xml version=\"1.0\"?><worksheet><sheetData><row r=\"1\" a<b=\"1\"><c r=\"A1\"><v>1</v></c></row></sheetData></worksheet>",
        b"<?xml version=\"1.0\"?><worksheet><sheetData><row r=\"1\" a\"b=\"1\"><c r=\"A1\"><v>1</v></c></row></sheetData></worksheet>",
        b"<?xml version=\"1.0\"?><worksheet><sheetData><row r=\"1\" a'b=\"1\"><c r=\"A1\"><v>1</v></c></row></sheetData></worksheet>",
        b"<?xml version=\"1.0\"?><worksheet><sheetData><row r=\"1\"\x0C><c r=\"A1\"><v>1</v></c></row></sheetData></worksheet>",
        b"<?xml version=\"1.0\"?><worksheet><sheetData><row r=\"1\" foo=\x0C\"1\"><c r=\"A1\"><v>1</v></c></row></sheetData></worksheet>",
    ];
    for bad in malformed {
        let xlsx = minimal_xlsx_with_parts(bad, None);
        let r = SheetReader::open(&xlsx).unwrap();
        assert!(
            matches!(
                r.read_batches(&SheetReadOptions::default()),
                Err(SheetError::InvalidXml(_))
            ),
            "expected InvalidXml for {:?}",
            String::from_utf8_lossy(bad)
        );
    }
}

#[test]
fn xlsx_streaming_empty_trailing_coords_neg_zero_and_second_sheetdata_parity() {
    // P0 #4: empty far-corner trailing row / empty cell must not trigger false LimitExceeded.
    let tight = SheetLimits {
        max_dense_cells: 100,
        ..Default::default()
    };
    let opts_tight = SheetReadOptions {
        has_header: false,
        limits: tight,
        ..Default::default()
    };
    for ws in [
        br#"<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="1"><c r="A1"><v>1</v></c></row><row r="50000"></row></sheetData></worksheet>"#.as_slice(),
        br#"<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="1"><c r="A1"><v>1</v></c></row><row r="2"><c r="Z50000" s="1"></c></row></sheetData></worksheet>"#.as_slice(),
    ] {
        let xlsx = minimal_xlsx_with_parts(ws, None);
        assert_batches_match_ref(&xlsx, &opts_tight);
    }

    // P1 #6: `-0` integer in Float64 column canonicalizes to `+0.0`, while `-0.0` / `-0e0` stay `-0.0`.
    let neg_zero = minimal_xlsx_with_parts(
        br#"<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="1"><c r="A1"><v>1.5</v></c></row><row r="2"><c r="A2"><v>-0</v></c></row><row r="3"><c r="A3"><v>-0.0</v></c></row><row r="4"><c r="A4"><v>-0e0</v></c></row></sheetData></worksheet>"#,
        None,
    );
    let opts_nohdr = SheetReadOptions {
        has_header: false,
        ..Default::default()
    };
    assert_batches_match_ref(&neg_zero, &opts_nohdr);
    let (_, batches) = SheetReader::open(&neg_zero)
        .unwrap()
        .read_batches(&opts_nohdr)
        .unwrap();
    match &batches[0].columns[0].data {
        ColumnData::FlatF64(v) => {
            assert_eq!(v[1].to_bits(), 0.0f64.to_bits());
            assert_eq!(v[2].to_bits(), (-0.0f64).to_bits());
            assert_eq!(v[3].to_bits(), (-0.0f64).to_bits());
        }
        other => panic!("expected FlatF64, got {other:?}"),
    }

    // P1 #7: second `<sheetData>` after a > 64 KiB first `<sheetData>` must not be dropped.
    let mut xml = String::from(
        r#"<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>"#,
    );
    for r in 1..=1500u32 {
        xml.push_str(&format!(r#"<row r="{r}"><c r="A{r}"><v>{r}</v></c></row>"#));
    }
    xml.push_str(
        r#"</sheetData><sheetData><row r="1501"><c r="A1501"><v>99999</v></c></row></sheetData></worksheet>"#,
    );
    assert!(xml.len() > 65_536);
    let multi_sd = minimal_xlsx_with_parts(xml.as_bytes(), None);
    assert_batches_match_ref(&multi_sd, &opts_nohdr);
    let (_, sd_batches) = SheetReader::open(&multi_sd)
        .unwrap()
        .read_batches(&opts_nohdr)
        .unwrap();
    let total_rows: usize = sd_batches.iter().map(VectorBatch::len).sum();
    assert_eq!(total_rows, 1501);
}

#[test]
fn xlsx_streaming_early_stop_budget_monotonicity_carry_cap_and_store_size_check() {
    // P1 #5a: row-1 fallback on a ~2 MiB sheet + ~1 MiB SST fits inside a 3.5 MiB budget
    // (proves styles/SST are NOT double-inflated and streaming aborts immediately at row 1).
    let mut sst = String::from(
        r#"<?xml version="1.0" encoding="UTF-8"?><sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><si><t>h</t></si>"#,
    );
    let pad = "S".repeat(1000);
    for _ in 0..1000 {
        sst.push_str(&format!("<si><t>{pad}</t></si>"));
    }
    sst.push_str("</sst>");

    let mut ws_early = String::from(
        r#"<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>"#,
    );
    // Row 1 uses boolean type to trigger immediate row-1 fallback!
    ws_early.push_str(r#"<row r="1"><c r="A1" t="b"><v>1</v></c></row>"#);
    for r in 2..=40_000u32 {
        ws_early.push_str(&format!(r#"<row r="{r}"><c r="A{r}"><v>{r}</v></c></row>"#));
    }
    ws_early.push_str("</sheetData></worksheet>");
    assert!(ws_early.len() > 1_500_000);

    let early_xlsx = minimal_xlsx_with_parts(ws_early.as_bytes(), Some(sst.as_bytes()));
    let lim_early = SheetLimits {
        max_uncompressed_bytes: 3_600_000,
        ..Default::default()
    };
    let r_early = SheetReader::open_with_limits(&early_xlsx, lim_early).unwrap();
    let (_, b_early) = r_early
        .read_batches(&SheetReadOptions {
            has_header: false,
            limits: lim_early,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(b_early.iter().map(VectorBatch::len).sum::<usize>(), 40_000);

    // P1 #5b: late fallback after inflating ~2 MiB MUST NOT bypass a 3 MiB decompression budget!
    let mut ws_late = String::from(
        r#"<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>"#,
    );
    for r in 1..=39_999u32 {
        ws_late.push_str(&format!(r#"<row r="{r}"><c r="A{r}"><v>{r}</v></c></row>"#));
    }
    // Last row triggers fallback after ~1.8 MiB has already been inflated.
    ws_late.push_str(
        r#"<row r="40000"><c r="A40000" t="b"><v>1</v></c></row></sheetData></worksheet>"#,
    );
    let late_xlsx = minimal_xlsx_with_parts(ws_late.as_bytes(), None);
    let lim_late = SheetLimits {
        max_uncompressed_bytes: 2_600_000,
        ..Default::default()
    };
    let r_late = SheetReader::open_with_limits(&late_xlsx, lim_late).unwrap();
    let err_late = r_late
        .read_batches(&SheetReadOptions {
            has_header: false,
            limits: lim_late,
            ..Default::default()
        })
        .unwrap_err();
    assert!(
        matches!(err_late, SheetError::LimitExceeded(_)),
        "late fallback must not bypass max_uncompressed_bytes, got {err_late:?}"
    );

    // P1 #5c: > 4 MiB preamble (exceeding streaming carry cap) falls back cleanly and parses.
    let big_comment = "C".repeat(4 * 1024 * 1024 + 1024);
    let carry_ws = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><!--{big_comment}--><sheetData><row r="1"><c r="A1"><v>7</v></c></row></sheetData></worksheet>"#
    );
    let carry_xlsx = minimal_xlsx_with_parts(carry_ws.as_bytes(), None);
    let opts_nohdr = SheetReadOptions {
        has_header: false,
        ..Default::default()
    };
    assert_batches_match_ref(&carry_xlsx, &opts_nohdr);

    // P1 #8b: forged STORED entry with raw.len() != uncomp_size rejects upfront without charging budget.
    let mut zw = ZipWriter::new();
    let forged_payload = vec![b'X'; 32 * 1024];
    let ok_payload = vec![b'Y'; 8 * 1024];
    zw.add_stored("forged.bin", &forged_payload).unwrap();
    zw.add_stored("ok.bin", &ok_payload).unwrap();
    let mut zbytes = zw.finish().unwrap();
    // Mutate CDFH uncomp_size of `forged.bin` from 32 KiB to 4 bytes while comp_size stays 32 KiB.
    let name_pos = zbytes
        .windows(10)
        .rposition(|w| w == b"forged.bin")
        .unwrap();
    let uncomp_pos = name_pos - 22;
    assert_eq!(
        u32::from_le_bytes(zbytes[uncomp_pos..uncomp_pos + 4].try_into().unwrap()),
        32 * 1024
    );
    zbytes[uncomp_pos..uncomp_pos + 4].copy_from_slice(&4u32.to_le_bytes());

    let arc = ZipArchive::open(
        &zbytes,
        &SheetLimits {
            max_uncompressed_bytes: 16 * 1024,
            ..Default::default()
        },
    )
    .unwrap();
    let err_store = arc.read_entry(&arc.entries()[0]).unwrap_err();
    assert!(
        matches!(err_store, SheetError::InvalidZip(_)),
        "expected InvalidZip for forged STORED size, got {err_store:?}"
    );
    // Budget must NOT have been charged by the rejected forged STORED entry, so 8 KiB `ok.bin` succeeds!
    assert_eq!(arc.read_entry(&arc.entries()[1]).unwrap(), ok_payload);
}

#[test]
fn sheet_dos_caps_sparse_tape_formula_fuel_xml_attrs_and_ods_overflow() {
    use stury::formats::sheet::dates::parse_ods_time_duration_days;
    use stury::formats::sheet::formula::{normalize_formula, recalculate_workbook};
    use stury::formats::sheet::workbook_to_tree_tape;

    // 1. Sparse sheet (`A1` = 64 KiB header, `A1048576` = 1) rejected by tree-tape byte cap.
    let mut wb = WorkbookData::new(SheetFormat::Xlsx);
    let mut sh = SheetData::new("Sparse");
    sh.set(0, 0, CellData::value(CellValue::Str("H".repeat(64 * 1024))));
    sh.set(1_048_575, 0, CellData::value(CellValue::Int(1)));
    wb.sheets.push(sh);
    let err = workbook_to_tree_tape(&wb, true, &SheetLimits::default()).unwrap_err();
    assert!(matches!(err, SheetError::LimitExceeded(_)));

    // 2. `normalize_formula` on 200k unclosed '[' finishes linearly without quadratic scans.
    let unclosed = "[".repeat(200_000);
    assert_eq!(normalize_formula(&unclosed).len(), 200_000);

    // 3. Uncharged `<si/>`, numeric `<c><v>1</v></c>`, and ODS `<text:p/>` floods honor budgets.
    let mut sst_flood = String::from(
        r#"<?xml version="1.0"?><sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">"#,
    );
    for _ in 0..4_000 {
        sst_flood.push_str("<si/>");
    }
    sst_flood.push_str("</sst>");
    let empty_ws = r#"<?xml version="1.0"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData/></worksheet>"#;
    let xlsx_si = minimal_xlsx_with_parts(empty_ws.as_bytes(), Some(sst_flood.as_bytes()));
    let err_si = SheetReader::open(&xlsx_si)
        .unwrap()
        .read_workbook(&SheetReadOptions {
            limits: SheetLimits {
                max_uncompressed_bytes: 64 * 1024,
                ..Default::default()
            },
            ..Default::default()
        })
        .unwrap_err();
    assert!(matches!(err_si, SheetError::LimitExceeded(_)));

    let mut num_ws = String::from(
        r#"<?xml version="1.0"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="1">"#,
    );
    for _ in 0..2_000 {
        num_ws.push_str("<c><v>1</v></c>");
    }
    num_ws.push_str("</row></sheetData></worksheet>");
    let xlsx_num = minimal_xlsx_with_parts(num_ws.as_bytes(), None);
    let err_num = SheetReader::open(&xlsx_num)
        .unwrap()
        .read_workbook(&SheetReadOptions {
            limits: SheetLimits {
                max_uncompressed_bytes: 64 * 1024,
                ..Default::default()
            },
            ..Default::default()
        })
        .unwrap_err();
    assert!(matches!(err_num, SheetError::LimitExceeded(_)));

    let mut ods_p = String::from(
        r#"<?xml version="1.0"?><office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"><office:body><office:spreadsheet><table:table table:name="S"><table:table-row><table:table-cell office:value-type="string">"#,
    );
    for _ in 0..4_000 {
        ods_p.push_str("<text:p/>");
    }
    ods_p.push_str(
        "</table:table-cell></table:table-row></table:table></office:spreadsheet></office:body></office:document-content>",
    );
    let mut zw = ZipWriter::new();
    zw.add_stored(
        "mimetype",
        b"application/vnd.oasis.opendocument.spreadsheet",
    )
    .unwrap();
    zw.add_deflated("content.xml", ods_p.as_bytes()).unwrap();
    let ods_bytes = zw.finish().unwrap();
    let err_ods = SheetReader::open(&ods_bytes)
        .unwrap()
        .read_workbook(&SheetReadOptions {
            limits: SheetLimits {
                max_uncompressed_bytes: 64 * 1024,
                ..Default::default()
            },
            ..Default::default()
        })
        .unwrap_err();
    assert!(matches!(err_ods, SheetError::LimitExceeded(_)));

    // 4. Formula fuel cap catches literal-range fan-out and wildcard runs cleanly.
    let mut wb_fuel = WorkbookData::new(SheetFormat::Xlsx);
    let mut sf = SheetData::new("Fuel");
    for r in 0..5_000u32 {
        sf.set(r, 0, CellData::value(CellValue::Int(1)));
    }
    for r in 0..500u32 {
        sf.set(
            r,
            1,
            CellData {
                value: CellValue::Empty,
                formula: Some("SUM(A1:A5000)".into()),
                style_id: None,
            },
        );
    }
    wb_fuel.sheets.push(sf);
    let err_fuel = recalculate_workbook(&mut wb_fuel, None, &SheetLimits::default()).unwrap_err();
    assert!(matches!(err_fuel, SheetError::LimitExceeded(_)));

    // 5. XML start tag exceeding 4096 attributes rejected with LimitExceeded.
    let mut wide_xml = String::from(
        r#"<?xml version="1.0"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="1"><c "#,
    );
    for i in 0..4_200usize {
        wide_xml.push_str(&format!(r#"a{i}="" "#));
    }
    wide_xml.push_str("/></row></sheetData></worksheet>");
    let xlsx_wide = minimal_xlsx_with_parts(wide_xml.as_bytes(), None);
    let err_wide = SheetReader::open(&xlsx_wide)
        .unwrap()
        .read_workbook(&SheetReadOptions::default())
        .unwrap_err();
    assert!(matches!(err_wide, SheetError::LimitExceeded(_)));

    // 6. Overflowing ODS duration returns `#NUM!` instead of `Float(inf)`.
    let huge_dur = format!("PT{}S", "9".repeat(320));
    assert_eq!(parse_ods_time_duration_days(&huge_dur), None);
    let ods_dur_xml = format!(
        r#"<?xml version="1.0"?><office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0"><office:body><office:spreadsheet><table:table table:name="T"><table:table-row><table:table-cell office:value-type="time" office:time-value="{huge_dur}"/></table:table-row></table:table></office:spreadsheet></office:body></office:document-content>"#
    );
    let mut zw2 = ZipWriter::new();
    zw2.add_stored(
        "mimetype",
        b"application/vnd.oasis.opendocument.spreadsheet",
    )
    .unwrap();
    zw2.add_deflated("content.xml", ods_dur_xml.as_bytes())
        .unwrap();
    let ods_dur_bytes = zw2.finish().unwrap();
    let wb_dur = SheetReader::open(&ods_dur_bytes)
        .unwrap()
        .read_workbook(&SheetReadOptions::default())
        .unwrap();
    assert_eq!(
        wb_dur.sheets[0].value_at(0, 0),
        &CellValue::Error("#NUM!".into())
    );
}

#[test]
fn sheet_formula_sparse_column_range_scan_charges_fuel_for_skipped_columns() {
    use stury::formats::sheet::formula::recalculate_workbook;

    let mut wb = WorkbookData::new(SheetFormat::Xlsx);
    let mut sh = SheetData::new("SparseCol");
    // Populate 5,000 values in column B while leaving column A completely empty.
    for r in 0..5_000u32 {
        sh.set(r, 1, CellData::value(CellValue::Int(1)));
    }
    // 500 formulas scanning empty A1:A5000 visit 500 * 5,000 = 2.5M BTree entries in column B
    // (exceeding the 2M step fuel limit even though 0 cells match column A).
    for r in 0..500u32 {
        sh.set(r, 2, CellData::formula("SUM(A1:A5000)", CellValue::Empty));
    }
    wb.sheets.push(sh);
    let err = recalculate_workbook(&mut wb, None, &SheetLimits::default()).unwrap_err();
    assert!(matches!(err, SheetError::LimitExceeded(_)));
}

#[test]
fn sheet_formula_dag_range_scan_bounds_non_matching_target_cells() {
    use stury::formats::sheet::formula::recalculate_workbook;

    let mut wb = WorkbookData::new(SheetFormat::Xlsx);
    let mut sh = SheetData::new("DagScan");
    // 2,000 formula cells in column B are in `target`, while column A has zero formula cells.
    for r in 0..2_000u32 {
        sh.set(r, 1, CellData::formula("1+0", CellValue::Empty));
    }
    // 1,500 formula cells in column C reference A1:A2000: 0 DAG edges are added, yet scanning
    // `target.range` across rows 0..2000 visits >2M non-matching formula cells in columns B and C.
    for r in 0..1_500u32 {
        sh.set(r, 2, CellData::formula("SUM(A1:A2000)", CellValue::Empty));
    }
    wb.sheets.push(sh);
    let err = recalculate_workbook(&mut wb, None, &SheetLimits::default()).unwrap_err();
    assert!(matches!(err, SheetError::LimitExceeded(_)));
}

#[test]
fn sheet_batch_writer_scales_decimals_and_preserves_complex_and_constant_types() {
    use stury::formats::sheet::SheetBatchWriter;
    use stury::model::columnar::{
        BufferBacking, BufferBackingList, ColumnData, ColumnVector, LogicalType, ScalarValue,
        StringView, VARIANT_EMPTY_METADATA, VariantColumn, VectorBatch,
    };
    use stury::model::format::FormatId;
    use stury::model::write::{FormatBatchWriter, WriteOptions};

    let mut vbufs = BufferBackingList::new();
    // Variant BASIC_ARRAY `[7]`: hdr=0x03 (off_size=1), len=1, offsets=[0, 2], elem=[PRIM_INT8(3<<2), 7].
    let vraw = vec![0x03u8, 1, 0, 2, 0x03 << 2, 7];
    let _ = vbufs.push(BufferBacking::from_vec(vraw.clone()));
    let vc = VariantColumn::from_parts(
        VARIANT_EMPTY_METADATA.to_vec(),
        vec![StringView::try_from_slice(&vraw, 0, 0).unwrap()],
        vbufs,
    );
    let mut sbufs = BufferBackingList::new();
    let _ = sbufs.push(BufferBacking::from_vec(b"v".to_vec()));
    let sv = StringView::try_from_slice(b"v", 0, 0).unwrap();

    let schema = vec![
        LogicalType::Decimal {
            precision: 9,
            scale: 2,
        },
        LogicalType::Decimal {
            precision: 18,
            scale: -2,
        },
        LogicalType::Decimal {
            precision: 38,
            scale: 3,
        },
        LogicalType::Decimal {
            precision: 10,
            scale: 2,
        },
        LogicalType::UInt64,
        LogicalType::Decimal {
            precision: 38,
            scale: 0,
        },
        LogicalType::List(Box::new(LogicalType::Int64)),
        LogicalType::Struct(vec![("k".into(), LogicalType::Utf8)].into()),
        LogicalType::Variant,
    ];
    let batch = VectorBatch {
        columns: vec![
            ColumnVector::new(schema[0].clone(), ColumnData::FlatI32(vec![12_345])),
            ColumnVector::new(schema[1].clone(), ColumnData::FlatI64(vec![5])),
            ColumnVector::new(schema[2].clone(), ColumnData::FlatI128(vec![-98_765])),
            ColumnVector::new(
                schema[3].clone(),
                ColumnData::Constant {
                    value: ScalarValue::Decimal128 {
                        value: 4_250,
                        precision: 10,
                        scale: 2,
                    },
                    len: 1,
                },
            ),
            ColumnVector::new(
                schema[4].clone(),
                ColumnData::Constant {
                    value: ScalarValue::UInt64(9_001),
                    len: 1,
                },
            ),
            ColumnVector::new(
                schema[5].clone(),
                ColumnData::Constant {
                    value: ScalarValue::Int128(-77),
                    len: 1,
                },
            ),
            ColumnVector::new(
                schema[6].clone(),
                ColumnData::List {
                    offsets: vec![0, 2],
                    values: Box::new(ColumnVector::new(
                        LogicalType::Int64,
                        ColumnData::FlatI64(vec![1, 2]),
                    )),
                },
            ),
            ColumnVector::new(
                schema[7].clone(),
                ColumnData::Struct {
                    fields: vec![(
                        "k".into(),
                        ColumnVector::new(
                            LogicalType::Utf8,
                            ColumnData::StringView {
                                views: vec![sv],
                                buffers: sbufs,
                            },
                        ),
                    )],
                    len: 1,
                },
            ),
            ColumnVector::new(schema[8].clone(), ColumnData::Variant(Box::new(vc))),
        ],
        sel: None,
        raw_len: 1,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };

    let cols = [
        "d32", "d64", "d128", "dconst", "u64c", "i128c", "lst", "obj", "var",
    ];
    for fmt in [FormatId::Xlsx, FormatId::Ods] {
        let mut bytes = Vec::new();
        let mut w = SheetBatchWriter::new(fmt, WriteOptions::default()).unwrap();
        w.begin(&cols, &schema, &mut bytes).unwrap();
        w.write_batch(&batch, &mut bytes).unwrap();
        w.finish(&mut bytes).unwrap();

        let wb = SheetReader::open(&bytes)
            .unwrap()
            .read_workbook(&SheetReadOptions::default())
            .unwrap();
        let sh = &wb.sheets[0];
        assert_eq!(sh.value_at(1, 0), &CellValue::Float(123.45), "fmt={fmt:?}");
        assert_eq!(sh.value_at(1, 1), &CellValue::Int(500), "fmt={fmt:?}");
        assert_eq!(sh.value_at(1, 2), &CellValue::Float(-98.765), "fmt={fmt:?}");
        assert_eq!(sh.value_at(1, 3), &CellValue::Float(42.5), "fmt={fmt:?}");
        assert_eq!(sh.value_at(1, 4), &CellValue::Int(9_001), "fmt={fmt:?}");
        assert_eq!(sh.value_at(1, 5), &CellValue::Int(-77), "fmt={fmt:?}");
        assert_eq!(
            sh.value_at(1, 6),
            &CellValue::Str("[1,2]".into()),
            "fmt={fmt:?}"
        );
        assert_eq!(
            sh.value_at(1, 7),
            &CellValue::Str("{\"k\":\"v\"}".into()),
            "fmt={fmt:?}"
        );
        assert_eq!(
            sh.value_at(1, 8),
            &CellValue::Str("[7]".into()),
            "fmt={fmt:?}"
        );
    }
}
