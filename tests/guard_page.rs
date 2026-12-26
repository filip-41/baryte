//! Guard-page memory-safety tests for SIMD JSON kernels and parser.
//!
//! Places inputs right-aligned against a `PROT_NONE` end page and left-aligned against
//! a `PROT_NONE` start page so any 1-byte SIMD over-read or under-read triggers SIGSEGV.

#![cfg(all(
    any(target_os = "macos", target_os = "linux"),
    feature = "std",
    feature = "fmt-json",
    not(miri)
))]

mod common;

use core::ffi::c_void;
use core::ptr;
use core::slice;

use common::find_first_key_with_tier;
use stury::formats::json::{
    Framing, ParseOptions, PrefilterMode, StreamOptions, build_with_tier, parse_with_tier,
    validate_stream_with_tier, validate_with_tier,
};
use stury::host::{InlineExecutor, NeverCancel};
use stury::kern::IsaTier;
use stury::model::{DemandSink, NodeKind, NodeRole, SinkAction};

fn supported_tiers() -> Vec<IsaTier> {
    IsaTier::ALL
        .into_iter()
        .filter(|t| t.is_supported())
        .collect()
}

const PROT_NONE: i32 = 0;
const PROT_READ: i32 = 1;
const PROT_WRITE: i32 = 2;

#[cfg(target_os = "macos")]
const MAP_PRIVATE: i32 = 0x0002;
#[cfg(target_os = "macos")]
const MAP_ANON: i32 = 0x1000;

#[cfg(target_os = "linux")]
const MAP_PRIVATE: i32 = 0x0002;
#[cfg(target_os = "linux")]
const MAP_ANON: i32 = 0x0020;

#[cfg(target_os = "macos")]
const SC_PAGESIZE: i32 = 29;
#[cfg(target_os = "linux")]
const SC_PAGESIZE: i32 = 30;

unsafe extern "C" {
    fn sysconf(name: i32) -> isize;
    fn mmap(
        addr: *mut c_void,
        len: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: isize,
    ) -> *mut c_void;
    fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
}

struct GuardedRegion {
    base: *mut u8,
    total_len: usize,
    rw_start: *mut u8,
    rw_len: usize,
}

impl GuardedRegion {
    fn new(rw_pages: usize) -> Self {
        // SAFETY: `sysconf(_SC_PAGESIZE)` is a standard POSIX query with no memory hazards.
        let page = unsafe { sysconf(SC_PAGESIZE) };
        assert!(page > 0, "sysconf(_SC_PAGESIZE) failed");
        let page = page as usize;
        let rw_len = page * rw_pages;
        let total_len = page + rw_len + page;

        // SAFETY: Anonymous private mapping of `total_len` bytes.
        let raw = unsafe {
            mmap(
                ptr::null_mut(),
                total_len,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANON,
                -1,
                0,
            )
        };
        assert!(!raw.is_null() && raw as isize != -1, "mmap failed");
        let base = raw.cast::<u8>();

        // SAFETY: First and last pages are page-aligned subranges of our mapping.
        unsafe {
            assert_eq!(mprotect(base.cast(), page, PROT_NONE), 0);
            assert_eq!(mprotect(base.add(page + rw_len).cast(), page, PROT_NONE), 0);
        }

        Self {
            base,
            total_len,
            // SAFETY: `base + page` is within the allocation.
            rw_start: unsafe { base.add(page) },
            rw_len,
        }
    }

    fn run_right_and_left<F: Fn(&[u8])>(&self, input: &[u8], f: F) {
        assert!(input.len() <= self.rw_len);
        // SAFETY: `rw_len - input.len()` stays within the RW middle pages.
        let right_ptr = unsafe { self.rw_start.add(self.rw_len - input.len()) };
        // SAFETY: Non-overlapping copy of `input.len()` bytes into writable memory.
        unsafe {
            ptr::copy_nonoverlapping(input.as_ptr(), right_ptr, input.len());
            f(slice::from_raw_parts(right_ptr, input.len()));
            ptr::copy_nonoverlapping(input.as_ptr(), self.rw_start, input.len());
            f(slice::from_raw_parts(self.rw_start, input.len()));
        }
    }
}

impl Drop for GuardedRegion {
    fn drop(&mut self) {
        // SAFETY: `self.base` and `self.total_len` came directly from `mmap`.
        unsafe {
            let _ = munmap(self.base.cast(), self.total_len);
        }
    }
}

#[test]
fn guard_page_json_all_lengths_and_shapes() {
    let region = GuardedRegion::new(2);
    let tiers = supported_tiers();

    let def = ParseOptions::default();
    let mut buf = Vec::with_capacity(512);
    for inner_len in 0..=300 {
        buf.clear();
        buf.push(b'"');
        for i in 0..inner_len {
            buf.push(b'a' + ((i % 26) as u8));
        }
        buf.push(b'"');
        region.run_right_and_left(&buf, |s| {
            let t_port = build_with_tier(s, IsaTier::Portable, def).unwrap();
            for &tier in &tiers {
                assert!(validate_with_tier(s, tier, def).is_ok(), "{tier:?}");
                let t = build_with_tier(s, tier, def).unwrap();
                assert_eq!(t.nodes(), t_port.nodes(), "{tier:?}");
            }
        });
    }

    let cases: &[&[u8]] = &[
        b"",
        b" ",
        b"null",
        b"true",
        b"false",
        b"0",
        b"-1234567890123456789.123456789e-12",
        b"[]",
        b"{}",
        b"[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20]",
        br#"{"k":"v","esc":"a\"b\\c\n\u0041\uD83D\uDE00","arr":[true,false,null,-0.5]}"#,
        r#"{"utf8":"café 世界 🦀🚀🎉","n":42}"#.as_bytes(),
        b"[1,2,",
        b"\"unterminated\\",
        b"{\"a\":1, \"b\": \"\\uD800\"}",
        b"{\"a\":1} trailing",
        // Trailing-comma inputs right at the `PROT_NONE` boundary.
        br#"{"a":0,"b":1234567890123456,"#,
        br#"{"a":0,"key_123456789":1,"#,
        // `run_number_blocks` (>= 160 B coordinate array-of-arrays).
        br#"{"coords":[[1.25,-2.5],[3.75,-4.5],[5.125,-6.25],[7.5,-8.75],[9.0,-10.0],[11.5,-12.5],[13.25,-14.75],[15.5,-16.25],[17.0,-18.5],[19.75,-20.25]]}"#,
        // `scan_escaped_string_64` (>= 160 B escaped string with surrogates & escapes).
        br#"{"esc":"line1\nline2\t\"quoted\"\\slash\u0041\uD83D\uDE00padding_text_0123456789_abcdef\nmore\"escapes\"\\and\u00E9tail_0123456789_abcdef\nend"}"#,
        // `> 160 B` multi-byte UTF-8 string exercising 64 B Keiser-Lemire loop + `kl_validate_tail_64`.
        r#"{"utf8":"café naïve résumé 日本語 🦀🚀🎉 αβγδεζηθικλμνξοπρστυφχψω — Москва 東京 서울 — 0123456789 café 世界 🦀🔥✨ end_tail_é"}"#.as_bytes(),
    ];

    for &case in cases {
        region.run_right_and_left(case, |s| {
            let v_port = validate_with_tier(s, IsaTier::Portable, def).is_ok();
            let b_port = build_with_tier(s, IsaTier::Portable, def).ok();
            for &tier in &tiers {
                assert_eq!(validate_with_tier(s, tier, def).is_ok(), v_port, "{tier:?}");
                let b = build_with_tier(s, tier, def).ok();
                assert_eq!(b.is_some(), b_port.is_some(), "{tier:?}");
                if let (Some(t1), Some(t2)) = (b, &b_port) {
                    assert_eq!(t1.nodes(), t2.nodes(), "{tier:?}");
                    assert_eq!(t1.root_close(), t2.root_close(), "{tier:?}");
                }
                let _ = find_first_key_with_tier(s, b"k", tier, def);
            }
        });
    }

    let core = r#"{"first":123,"mid":"héllo\"world\\","last":[1,2,-3.5e2]}"#.as_bytes();
    for pad in 0..=70 {
        buf.clear();
        buf.resize(pad, b' ');
        buf.extend_from_slice(core);
        region.run_right_and_left(&buf, |s| {
            let t_port = build_with_tier(s, IsaTier::Portable, def).unwrap();
            for &tier in &tiers {
                let t = build_with_tier(s, tier, def).unwrap();
                assert_eq!(t.nodes(), t_port.nodes(), "{tier:?}");
                assert!(
                    find_first_key_with_tier(s, b"first", tier, def)
                        .unwrap()
                        .is_some()
                );
            }
        });
    }

    // Guard-page test for `SkipRestOfContainer` and `SkipSubtree` right at `PROT_NONE`.
    struct GuardSkipSink {
        seen_val: bool,
    }
    impl DemandSink for GuardSkipSink {
        const CAN_SKIP: bool = true;
        type Regs = ();
        fn init_regs(&mut self) {}
        fn finish_regs(&mut self, _: ()) {}
        fn on_scalar(
            &mut self,
            _: (),
            _: u64,
            _: u32,
            _: NodeKind,
            role: NodeRole,
            _: u16,
        ) -> ((), SinkAction) {
            if role == NodeRole::Value && !self.seen_val {
                self.seen_val = true;
                return ((), SinkAction::SkipRestOfContainer);
            }
            ((), SinkAction::Continue)
        }
        fn on_open(&mut self, _: (), _: u64, _: NodeKind, _: NodeRole) -> ((), SinkAction) {
            ((), SinkAction::Continue)
        }
        fn on_close(&mut self, _: (), _: u64, _: NodeKind) -> ((), SinkAction) {
            ((), SinkAction::Continue)
        }
    }
    let skip_doc = br#"{"a":1,"b":"skip_me_0123456789abcdef0123456789","c":[1,2,3,{"d":"x\"y"}]}"#;
    region.run_right_and_left(skip_doc, |s| {
        for &tier in &tiers {
            let mut sk = GuardSkipSink { seen_val: false };
            parse_with_tier(s, &mut sk, tier, def).unwrap();
        }
    });

    // Guard-page test for pretty-printed `\n` and `\r\n` indent prediction across tail lengths `0..=35`.
    for eol in ["\n", "\r\n"] {
        for tail_pad in 0..=35 {
            let pretty = format!(
                "{{{eol}  \"a\": 1,{eol}  \"b\": [{eol}    \"x\",{eol}    \"y\"{eol}  ]{eol}}}{}",
                " ".repeat(tail_pad)
            );
            region.run_right_and_left(pretty.as_bytes(), |s| {
                for &tier in &tiers {
                    assert!(validate_with_tier(s, tier, def).is_ok(), "{tier:?}");
                }
            });
        }
    }

    // Guard-page test for NDJSON + RFC 7464 + Concatenated + RelaxedSkip streams activating `MemberGaps`.
    let mut nd_stream = Vec::new();
    let mut rfc_stream = Vec::new();
    let mut cat_stream = Vec::new();
    for i in 0..12 {
        let rec = format!(
            "{{\"id\":{i},\"user\":\"alice_{i}\",\"active\":true,\"score\":{i}.25,\"tag\":\"ops\"}}"
        );
        nd_stream.extend_from_slice(rec.as_bytes());
        nd_stream.push(b'\n');
        rfc_stream.push(0x1E);
        rfc_stream.extend_from_slice(rec.as_bytes());
        rfc_stream.push(b'\n');
        cat_stream.extend_from_slice(rec.as_bytes());
    }
    let exec = InlineExecutor;
    for (framing, data) in [
        (Framing::Ndjson, &nd_stream),
        (Framing::Rfc7464, &rfc_stream),
        (Framing::Concatenated, &cat_stream),
    ] {
        region.run_right_and_left(data, |s| {
            for &tier in &tiers {
                let st = validate_stream_with_tier(
                    s,
                    framing,
                    StreamOptions::default(),
                    tier,
                    &exec,
                    &NeverCancel,
                )
                .unwrap();
                assert_eq!(st.emitted, 12, "{framing:?} {tier:?}");
            }
        });
    }
    region.run_right_and_left(&nd_stream, |s| {
        for &tier in &tiers {
            let st = validate_stream_with_tier(
                s,
                Framing::Ndjson,
                StreamOptions {
                    prefilter: PrefilterMode::RelaxedSkip {
                        needles: &[b"alice_11"],
                    },
                    ..StreamOptions::default()
                },
                tier,
                &exec,
                &NeverCancel,
            )
            .unwrap();
            assert_eq!(st.emitted, 1, "{tier:?}");
            assert_eq!(st.skipped_prefilter, 11, "{tier:?}");
        }
    });
}

#[test]
fn guard_page_utf8_simd_all_tiers_and_lengths() {
    use stury::kern::utf8::{validate_utf8, validate_utf8_with_tier};

    let region = GuardedRegion::new(2);
    let tiers = supported_tiers();

    // Sweeps lengths 0..=300 for pure ASCII, multi-byte UTF-8, and trailing invalid bytes
    // right-aligned against `PROT_NONE` end page and left-aligned against `PROT_NONE` start page.
    let mut buf = Vec::with_capacity(512);
    for len in 0..=300 {
        buf.clear();
        for i in 0..len {
            buf.push(b'a' + ((i % 26) as u8));
        }
        region.run_right_and_left(&buf, |s| {
            assert!(validate_utf8(s));
            for &tier in &tiers {
                assert!(validate_utf8_with_tier(s, tier), "ascii len={len} {tier:?}");
            }
        });
    }

    let utf8_cases: &[&[u8]] = &[
        b"",
        b"x",
        "café".as_bytes(),
        "日本語🦀🚀🎉".as_bytes(),
        // > 160 B multi-byte UTF-8 spanning multiple 64 B SIMD blocks + tail.
        "café naïve résumé 日本語 🦀🚀🎉 αβγδεζηθικλμνξοπρστυφχψω — Москва 東京 서울 — 0123456789 café 世界 🦀🔥✨ tail_é".as_bytes(),
        // Invalid sequences right at page boundaries (overlong, lone continuation, surrogate, truncated 4-byte).
        &[0x80],
        &[0xC0, 0xAF],
        &[0xE0, 0x80, 0xAF],
        &[0xED, 0xA0, 0x80],
        &[0xF0, 0x9F, 0xA6],
        &[0xF4, 0x90, 0x80, 0x80],
        b"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\xF0\x9F",
        b"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\xED\xA0\x80",
    ];
    for &case in utf8_cases {
        region.run_right_and_left(case, |s| {
            let port = validate_utf8_with_tier(s, IsaTier::Portable);
            assert_eq!(validate_utf8(s), port);
            for &tier in &tiers {
                assert_eq!(
                    validate_utf8_with_tier(s, tier),
                    port,
                    "utf8 tier mismatch for len={} {tier:?}",
                    s.len()
                );
            }
        });
    }
}

#[cfg(feature = "fmt-csv")]
#[test]
fn guard_page_csv_simd_block_boundaries() {
    use stury::formats::csv::{CsvOptions, read_csv_batches};

    let region = GuardedRegion::new(2);
    let exec = InlineExecutor;
    let opts = CsvOptions {
        delimiter: Some(b','),
        quote: b'"',
        has_header: Some(true),
        reject_errors: true,
        chunk_size: 256,
        ..CsvOptions::default()
    };

    // Sweep field lengths 0..=260 across 64 B SIMD `scan_csv_block` boundaries right at `PROT_NONE`.
    let mut buf = Vec::with_capacity(512);
    for pad in 0..=260 {
        buf.clear();
        buf.extend_from_slice(b"k,v\n1,\"");
        for i in 0..pad {
            buf.push(b'a' + ((i % 26) as u8));
        }
        buf.extend_from_slice(b"\"\n");
        region.run_right_and_left(&buf, |s| {
            let (_, batches) =
                read_csv_batches(s, opts.clone(), None, Vec::new(), &exec, &NeverCancel).unwrap();
            let rows: usize = batches.iter().map(|b| b.len()).sum();
            assert_eq!(rows, 1, "csv pad={pad}");
        });
    }

    // Exercise escaped quotes `""`, CRLF, multi-line quoted fields, and malformed trailing quotes
    // right-aligned against `PROT_NONE` end page and left-aligned against `PROT_NONE` start page.
    let csv_cases: &[&[u8]] = &[
        b"a,b,c\n1,2,3\n",
        b"a,b,c\r\n1,\"hello,\"\"world\"\"\",3\r\n4,\"multi\nline\",6\r\n",
        b"a,b\n1,2\n3,4\n5,6\n7,8\n9,10\n11,12\n13,14\n15,16\n17,18\n19,20\n21,22\n23,24",
        b"a,b\n\"unterminated quote right at guard page",
        b"a,b\n1,\"x\"bad\n",
        b"a,b\n1,2,3,4\n",
    ];
    for &case in csv_cases {
        region.run_right_and_left(case, |s| {
            let _ = read_csv_batches(s, opts.clone(), None, Vec::new(), &exec, &NeverCancel);
        });
    }
}
