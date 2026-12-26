//! Versioned C99/C11 ABI and Zero-Copy Apache Arrow C Data/Stream bindings for `stury`.
//!
//! All `unsafe` code is strictly isolated inside this crate with documented `// SAFETY:`
//! invariants and every `extern "C"` entrypoint is wrapped in [`ffi_guard!`] so no Rust panic
//! can ever unwind across FFI.

pub mod arrow;
pub mod bytes;
pub mod db;
pub mod doc;
pub mod edit;
pub mod error;
pub mod ops;
pub mod schema;

use std::ffi::{CStr, c_char};

use stury::FormatId;

use crate::bytes::{req_bytes, req_str};

/// Versioned ABI number returned by [`stury_abi_version`].
pub const STURY_ABI_VERSION: u32 = 1;

/// C ABI format identifier (`stury_format_t`).
pub type SturyFormat = u32;

pub const STURY_FORMAT_JSON: SturyFormat = 0;
pub const STURY_FORMAT_JSONC: SturyFormat = 1;
pub const STURY_FORMAT_JSON5: SturyFormat = 2;
pub const STURY_FORMAT_YAML: SturyFormat = 3;
pub const STURY_FORMAT_XML: SturyFormat = 4;
pub const STURY_FORMAT_NDJSON: SturyFormat = 5;
pub const STURY_FORMAT_RFC7464: SturyFormat = 6;
pub const STURY_FORMAT_CSV: SturyFormat = 7;
pub const STURY_FORMAT_TSV: SturyFormat = 8;
pub const STURY_FORMAT_PARQUET: SturyFormat = 9;
pub const STURY_FORMAT_TOML: SturyFormat = 10;
pub const STURY_FORMAT_HTML: SturyFormat = 11;
pub const STURY_FORMAT_CBOR: SturyFormat = 12;
pub const STURY_FORMAT_MSGPACK: SturyFormat = 13;
pub const STURY_FORMAT_INI: SturyFormat = 14;
pub const STURY_FORMAT_DOTENV: SturyFormat = 15;
pub const STURY_FORMAT_HCL: SturyFormat = 16;
pub const STURY_FORMAT_PROPERTIES: SturyFormat = 17;
pub const STURY_FORMAT_LUA: SturyFormat = 18;
pub const STURY_FORMAT_XLSX: SturyFormat = 19;
pub const STURY_FORMAT_ODS: SturyFormat = 20;
pub const STURY_FORMAT_ARROW_IPC: SturyFormat = 21;
pub const STURY_FORMAT_STY: SturyFormat = 22;
pub const STURY_FORMAT_UNKNOWN: SturyFormat = 255;

/// Static NUL-terminated library version string matching `stury::VERSION`.
static VERSION_CSTR: &CStr = {
    const BYTES: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();
    match CStr::from_bytes_with_nul(BYTES) {
        Ok(s) => s,
        Err(_) => unreachable!(),
    }
};

/// Maps a [`FormatId`] to its stable C ABI [`SturyFormat`] discriminant.
#[must_use]
pub const fn format_to_c(fmt: FormatId) -> SturyFormat {
    match fmt {
        FormatId::Json => STURY_FORMAT_JSON,
        FormatId::Jsonc => STURY_FORMAT_JSONC,
        FormatId::Json5 => STURY_FORMAT_JSON5,
        FormatId::Yaml => STURY_FORMAT_YAML,
        FormatId::Xml => STURY_FORMAT_XML,
        FormatId::Ndjson => STURY_FORMAT_NDJSON,
        FormatId::Rfc7464 => STURY_FORMAT_RFC7464,
        FormatId::Csv => STURY_FORMAT_CSV,
        FormatId::Tsv => STURY_FORMAT_TSV,
        FormatId::Parquet => STURY_FORMAT_PARQUET,
        FormatId::Toml => STURY_FORMAT_TOML,
        FormatId::Html => STURY_FORMAT_HTML,
        FormatId::Cbor => STURY_FORMAT_CBOR,
        FormatId::MsgPack => STURY_FORMAT_MSGPACK,
        FormatId::Ini => STURY_FORMAT_INI,
        FormatId::Dotenv => STURY_FORMAT_DOTENV,
        FormatId::Hcl => STURY_FORMAT_HCL,
        FormatId::Properties => STURY_FORMAT_PROPERTIES,
        FormatId::Lua => STURY_FORMAT_LUA,
        FormatId::Xlsx => STURY_FORMAT_XLSX,
        FormatId::Ods => STURY_FORMAT_ODS,
        FormatId::ArrowIpc => STURY_FORMAT_ARROW_IPC,
        FormatId::Sty => STURY_FORMAT_STY,
        _ => STURY_FORMAT_UNKNOWN,
    }
}

/// Maps a C ABI [`SturyFormat`] discriminant to [`FormatId`].
#[must_use]
pub const fn format_from_c(fmt: SturyFormat) -> Option<FormatId> {
    match fmt {
        STURY_FORMAT_JSON => Some(FormatId::Json),
        STURY_FORMAT_JSONC => Some(FormatId::Jsonc),
        STURY_FORMAT_JSON5 => Some(FormatId::Json5),
        STURY_FORMAT_YAML => Some(FormatId::Yaml),
        STURY_FORMAT_XML => Some(FormatId::Xml),
        STURY_FORMAT_NDJSON => Some(FormatId::Ndjson),
        STURY_FORMAT_RFC7464 => Some(FormatId::Rfc7464),
        STURY_FORMAT_CSV => Some(FormatId::Csv),
        STURY_FORMAT_TSV => Some(FormatId::Tsv),
        STURY_FORMAT_PARQUET => Some(FormatId::Parquet),
        STURY_FORMAT_TOML => Some(FormatId::Toml),
        STURY_FORMAT_HTML => Some(FormatId::Html),
        STURY_FORMAT_CBOR => Some(FormatId::Cbor),
        STURY_FORMAT_MSGPACK => Some(FormatId::MsgPack),
        STURY_FORMAT_INI => Some(FormatId::Ini),
        STURY_FORMAT_DOTENV => Some(FormatId::Dotenv),
        STURY_FORMAT_HCL => Some(FormatId::Hcl),
        STURY_FORMAT_PROPERTIES => Some(FormatId::Properties),
        STURY_FORMAT_LUA => Some(FormatId::Lua),
        STURY_FORMAT_XLSX => Some(FormatId::Xlsx),
        STURY_FORMAT_ODS => Some(FormatId::Ods),
        STURY_FORMAT_ARROW_IPC => Some(FormatId::ArrowIpc),
        STURY_FORMAT_STY => Some(FormatId::Sty),
        _ => None,
    }
}

/// Returns the static NUL-terminated library version string (e.g. `"0.0.1-dev"`).
#[unsafe(no_mangle)]
pub extern "C" fn stury_version() -> *const c_char {
    ffi_guard!(ret: VERSION_CSTR.as_ptr(), { VERSION_CSTR.as_ptr() })
}

/// Returns the versioned C ABI number (`STURY_ABI_VERSION`, currently `1`).
#[unsafe(no_mangle)]
pub extern "C" fn stury_abi_version() -> u32 {
    ffi_guard!(ret: STURY_ABI_VERSION, { STURY_ABI_VERSION })
}

/// Non-destructively sniffs `data[..len]` and returns the detected [`SturyFormat`] (or
/// `STURY_FORMAT_UNKNOWN` if unrecognized or `data == NULL`).
///
/// # Safety
/// If `data` is non-NULL, it must point to `len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn stury_sniff(data: *const u8, len: usize) -> SturyFormat {
    ffi_guard!(ret: STURY_FORMAT_UNKNOWN, {
        // SAFETY: Caller guarantees `data` is readable for `len` bytes when non-NULL.
        let Ok(bytes) = (unsafe { req_bytes(data, len, "data") }) else {
            return STURY_FORMAT_UNKNOWN;
        };
        stury::sniff(bytes)
            .format
            .map_or(STURY_FORMAT_UNKNOWN, format_to_c)
    })
}

/// Resolves a format name or alias (e.g. `"json"`, `"parquet"`, `"ndjson"`, `"arrow"`) into a
/// [`SturyFormat`] (or `STURY_FORMAT_UNKNOWN` if unrecognized).
///
/// # Safety
/// If `name` is non-NULL, it must point to `len` readable UTF-8 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn stury_format_from_name(name: *const c_char, len: usize) -> SturyFormat {
    ffi_guard!(ret: STURY_FORMAT_UNKNOWN, {
        // SAFETY: Caller guarantees `name` is readable for `len` bytes when non-NULL.
        let Ok(s) = (unsafe { req_str(name, len, "name") }) else {
            return STURY_FORMAT_UNKNOWN;
        };
        FormatId::from_name(s).map_or(STURY_FORMAT_UNKNOWN, format_to_c)
    })
}
