//! Unconditional format identifiers, static capability matrix ([`FormatCaps`]), record framing,
//! and duplicate-key policies shared across readers, writers, query engines, and CLI.

#![forbid(unsafe_code)]

use core::fmt;
use core::ops::{BitAnd, BitOr, BitOrAssign};

use crate::model::facts::FactMask;

/// Duplicate object-key resolution policy for format parsers and columnar projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Duplicates {
    /// Keep the last occurrence of a repeated key (RFC 8259 / jq default).
    #[default]
    Last,
    /// Keep the first occurrence (enables early `SkipSubtree` / `SkipRestOfContainer`).
    First,
    /// Reject duplicate keys.
    Refuse,
    /// Retain all duplicate keys.
    All,
}

/// Record delimiter framing for streaming formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RecordFraming {
    /// Newline-delimited records (`\n`, NDJSON / JSON Lines).
    Newline,
    /// RFC 7464 JSON Text Sequences prefixed by ASCII Record Separator (`0x1E`).
    RecordSeparator,
}

/// Structured data format identifier used across readers, writers, CST editors, and CLI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
#[non_exhaustive]
pub enum FormatId {
    /// Strict RFC 8259 JSON.
    Json = 0,
    /// JSON with comments and optional trailing commas.
    Jsonc = 1,
    /// JSON5 superset.
    Json5 = 2,
    /// YAML 1.2 (block and flow collections).
    Yaml = 3,
    /// XML 1.0/1.1 markup.
    Xml = 4,
    /// Newline-delimited JSON (`NDJSON` / `JSONL`).
    Ndjson = 5,
    /// RFC 7464 `0x1E`-framed JSON Text Sequences (`json-seq`).
    Rfc7464 = 6,
    /// RFC 4180 Comma-Separated Values.
    Csv = 7,
    /// Tab-Separated Values.
    Tsv = 8,
    /// Apache Parquet columnar binary format.
    Parquet = 9,
    /// TOML configuration format.
    Toml = 10,
    /// HTML5 markup.
    Html = 11,
    /// CBOR (RFC 8949) binary format.
    Cbor = 12,
    /// MessagePack binary format.
    MsgPack = 13,
    /// INI configuration format.
    Ini = 14,
    /// `.env` key-value format.
    Dotenv = 15,
    /// HashiCorp Configuration Language.
    Hcl = 16,
    /// Java `.properties` key-value format.
    Properties = 17,
    /// Lua table data format.
    Lua = 18,
    /// Office Open XML spreadsheet (`.xlsx`).
    Xlsx = 19,
    /// OpenDocument spreadsheet (`.ods`).
    Ods = 20,
    /// Apache Arrow IPC file or stream (`.arrow`, `.ipc`, `.feather`).
    ArrowIpc = 21,
}

/// Bitflag capability set describing what a [`FormatId`] supports natively.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(transparent)]
pub struct CapFlags(u32);

impl CapFlags {
    /// Empty capability set.
    pub const NONE: Self = Self(0);
    /// Format supports bounded-RAM sequential streaming reads.
    pub const STREAM_READ: Self = Self(1 << 0);
    /// Format supports lock-free parallel random-access (`ReadAt`) scanning.
    pub const RANDOM_ACCESS_PARALLEL: Self = Self(1 << 1);
    /// Format natively represents typed tabular rows/columns.
    pub const TABULAR_NATIVE: Self = Self(1 << 2);
    /// Format supports multiple top-level documents in a single stream.
    pub const MULTI_DOC: Self = Self(1 << 3);
    /// Format parses into an ordered markup tree (`Document`/`Element`/`Attr`/`Text`).
    pub const MARKUP_TREE: Self = Self(1 << 4);
    /// Format has a lossless byte-preserving CST edit driver.
    pub const HAS_CST: Self = Self(1 << 5);
    /// Format allows non-string map keys natively.
    pub const NON_STRING_KEYS: Self = Self(1 << 6);
    /// Format allows `NaN` / `Infinity` floating-point values natively.
    pub const NON_FINITE_FLOATS: Self = Self(1 << 7);
    /// Format represents raw binary bytes natively.
    pub const NATIVE_BYTES: Self = Self(1 << 8);
    /// Format represents date/timestamp values natively.
    pub const NATIVE_TEMPORAL: Self = Self(1 << 9);
    /// Format supports comments natively.
    pub const COMMENTS: Self = Self(1 << 10);
    /// Format has a streaming [`crate::model::write::FormatWriter`] implementation.
    pub const WRITE_TREE: Self = Self(1 << 11);
    /// Format has a streaming [`crate::model::write::FormatBatchWriter`] implementation.
    pub const WRITE_BATCH: Self = Self(1 << 12);
    /// Format writer supports multi-line pretty indentation (`--indent` / `--tab`).
    pub const WRITE_PRETTY: Self = Self(1 << 13);
    /// Format writer supports recursive object key sorting (`-S`).
    pub const WRITE_SORT_KEYS: Self = Self(1 << 14);
    /// Format writer supports ASCII-only escaping (`-a`).
    pub const WRITE_ASCII: Self = Self(1 << 15);

    /// Raw `u32` capability bitmask.
    #[inline]
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Returns `true` when no capability bits are set.
    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Returns `true` when every bit in `other` is set in `self`.
    #[inline]
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Returns `true` when any bit in `other` is set in `self`.
    #[inline]
    #[must_use]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    /// Returns the union of `self` and `other`.
    #[inline]
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns bits set in `self` and unset in `other`.
    #[inline]
    #[must_use]
    pub const fn difference(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }
}

impl BitOr for CapFlags {
    type Output = Self;
    #[inline]
    fn bitor(self, rhs: Self) -> Self {
        self.union(rhs)
    }
}

impl BitOrAssign for CapFlags {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for CapFlags {
    type Output = Self;
    #[inline]
    fn bitand(self, rhs: Self) -> Self {
        Self(self.0 & rhs.0)
    }
}

/// Static capability descriptor for a [`FormatId`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FormatCaps {
    /// Supported reader, writer, editing, and data-model capability flags.
    pub flags: CapFlags,
    /// Semantic fact kinds natively representable by this format without loss.
    pub native_facts: FactMask,
    /// Format's default duplicate object-key policy.
    pub default_duplicates: Duplicates,
    /// Default streaming record framing, if the format is record-framed.
    pub default_framing: Option<RecordFraming>,
}

const fn cap_or(a: CapFlags, b: CapFlags) -> CapFlags {
    a.union(b)
}

const JSON_WRITE_CAPS: CapFlags = CapFlags::WRITE_TREE
    .union(CapFlags::WRITE_BATCH)
    .union(CapFlags::WRITE_PRETTY)
    .union(CapFlags::WRITE_SORT_KEYS)
    .union(CapFlags::WRITE_ASCII);

const NDJSON_WRITE_CAPS: CapFlags = CapFlags::WRITE_TREE
    .union(CapFlags::WRITE_BATCH)
    .union(CapFlags::WRITE_SORT_KEYS)
    .union(CapFlags::WRITE_ASCII);

const XML_FACTS: FactMask = FactMask::XML_ATTR
    .union(FactMask::XML_NAMESPACE)
    .union(FactMask::XML_PI)
    .union(FactMask::XML_DOCTYPE)
    .union(FactMask::XML_CDATA)
    .union(FactMask::COMMENT);

const YAML_FACTS: FactMask = FactMask::YAML_TAG
    .union(FactMask::YAML_ANCHOR)
    .union(FactMask::YAML_ALIAS)
    .union(FactMask::STYLE)
    .union(FactMask::COMMENT);

const JSONC_FACTS: FactMask = FactMask::COMMENT;
const JSON5_FACTS: FactMask = FactMask::COMMENT.union(FactMask::STYLE);

impl FormatId {
    /// Returns the static [`FormatCaps`] descriptor for this format.
    #[inline]
    #[must_use]
    pub const fn caps(self) -> FormatCaps {
        match self {
            Self::Json => FormatCaps {
                flags: cap_or(
                    CapFlags::RANDOM_ACCESS_PARALLEL
                        .union(CapFlags::MULTI_DOC)
                        .union(CapFlags::HAS_CST),
                    JSON_WRITE_CAPS,
                ),
                native_facts: FactMask::NONE,
                default_duplicates: Duplicates::Last,
                default_framing: None,
            },
            Self::Jsonc => FormatCaps {
                flags: CapFlags::HAS_CST.union(CapFlags::COMMENTS),
                native_facts: JSONC_FACTS,
                default_duplicates: Duplicates::Last,
                default_framing: None,
            },
            Self::Json5 => FormatCaps {
                flags: CapFlags::HAS_CST
                    .union(CapFlags::COMMENTS)
                    .union(CapFlags::NON_FINITE_FLOATS),
                native_facts: JSON5_FACTS,
                default_duplicates: Duplicates::Last,
                default_framing: None,
            },
            Self::Ndjson => FormatCaps {
                flags: cap_or(
                    CapFlags::STREAM_READ
                        .union(CapFlags::RANDOM_ACCESS_PARALLEL)
                        .union(CapFlags::TABULAR_NATIVE)
                        .union(CapFlags::MULTI_DOC),
                    NDJSON_WRITE_CAPS,
                ),
                native_facts: FactMask::NONE,
                default_duplicates: Duplicates::Last,
                default_framing: Some(RecordFraming::Newline),
            },
            Self::Rfc7464 => FormatCaps {
                flags: cap_or(
                    CapFlags::STREAM_READ
                        .union(CapFlags::RANDOM_ACCESS_PARALLEL)
                        .union(CapFlags::MULTI_DOC),
                    NDJSON_WRITE_CAPS,
                ),
                native_facts: FactMask::NONE,
                default_duplicates: Duplicates::Last,
                default_framing: Some(RecordFraming::RecordSeparator),
            },
            Self::Csv | Self::Tsv => FormatCaps {
                flags: CapFlags::STREAM_READ
                    .union(CapFlags::RANDOM_ACCESS_PARALLEL)
                    .union(CapFlags::TABULAR_NATIVE)
                    .union(CapFlags::WRITE_BATCH),
                native_facts: FactMask::NONE,
                default_duplicates: Duplicates::Last,
                default_framing: Some(RecordFraming::Newline),
            },
            Self::Yaml => FormatCaps {
                flags: CapFlags::MULTI_DOC
                    .union(CapFlags::HAS_CST)
                    .union(CapFlags::NON_STRING_KEYS)
                    .union(CapFlags::NON_FINITE_FLOATS)
                    .union(CapFlags::COMMENTS)
                    .union(CapFlags::WRITE_TREE)
                    .union(CapFlags::WRITE_BATCH)
                    .union(CapFlags::WRITE_PRETTY)
                    .union(CapFlags::WRITE_SORT_KEYS)
                    .union(CapFlags::WRITE_ASCII),
                native_facts: YAML_FACTS,
                default_duplicates: Duplicates::Refuse,
                default_framing: None,
            },
            Self::Xml => FormatCaps {
                flags: CapFlags::MARKUP_TREE
                    .union(CapFlags::HAS_CST)
                    .union(CapFlags::COMMENTS)
                    .union(CapFlags::WRITE_TREE)
                    .union(CapFlags::WRITE_BATCH)
                    .union(CapFlags::WRITE_PRETTY)
                    .union(CapFlags::WRITE_SORT_KEYS),
                native_facts: XML_FACTS,
                default_duplicates: Duplicates::All,
                default_framing: None,
            },
            Self::Html => FormatCaps {
                flags: CapFlags::MARKUP_TREE.union(CapFlags::COMMENTS),
                native_facts: XML_FACTS,
                default_duplicates: Duplicates::All,
                default_framing: None,
            },
            Self::Parquet => FormatCaps {
                flags: CapFlags::RANDOM_ACCESS_PARALLEL
                    .union(CapFlags::TABULAR_NATIVE)
                    .union(CapFlags::NON_FINITE_FLOATS)
                    .union(CapFlags::NATIVE_BYTES)
                    .union(CapFlags::NATIVE_TEMPORAL)
                    .union(CapFlags::WRITE_BATCH),
                native_facts: FactMask::NONE,
                default_duplicates: Duplicates::Last,
                default_framing: None,
            },
            Self::Toml => FormatCaps {
                flags: CapFlags::COMMENTS
                    .union(CapFlags::NON_FINITE_FLOATS)
                    .union(CapFlags::NATIVE_TEMPORAL),
                native_facts: FactMask::COMMENT.union(FactMask::STYLE),
                default_duplicates: Duplicates::Refuse,
                default_framing: None,
            },
            Self::Cbor => FormatCaps {
                flags: CapFlags::STREAM_READ
                    .union(CapFlags::MULTI_DOC)
                    .union(CapFlags::NON_STRING_KEYS)
                    .union(CapFlags::NON_FINITE_FLOATS)
                    .union(CapFlags::NATIVE_BYTES)
                    .union(CapFlags::NATIVE_TEMPORAL),
                native_facts: FactMask::CBOR_TAG.union(FactMask::RAW_NUMERIC),
                default_duplicates: Duplicates::Last,
                default_framing: None,
            },
            Self::MsgPack => FormatCaps {
                flags: CapFlags::STREAM_READ
                    .union(CapFlags::MULTI_DOC)
                    .union(CapFlags::NON_STRING_KEYS)
                    .union(CapFlags::NON_FINITE_FLOATS)
                    .union(CapFlags::NATIVE_BYTES)
                    .union(CapFlags::NATIVE_TEMPORAL),
                native_facts: FactMask::MSGPACK_EXT,
                default_duplicates: Duplicates::Last,
                default_framing: None,
            },
            Self::Ini | Self::Dotenv | Self::Hcl | Self::Properties => FormatCaps {
                flags: CapFlags::COMMENTS,
                native_facts: FactMask::COMMENT,
                default_duplicates: Duplicates::Last,
                default_framing: None,
            },
            Self::Lua => FormatCaps {
                flags: CapFlags::COMMENTS
                    .union(CapFlags::NON_STRING_KEYS)
                    .union(CapFlags::NON_FINITE_FLOATS),
                native_facts: FactMask::COMMENT,
                default_duplicates: Duplicates::Last,
                default_framing: None,
            },
            Self::Xlsx | Self::Ods => FormatCaps {
                flags: CapFlags::TABULAR_NATIVE.union(CapFlags::NATIVE_TEMPORAL),
                native_facts: FactMask::NONE,
                default_duplicates: Duplicates::Last,
                default_framing: None,
            },
            Self::ArrowIpc => FormatCaps {
                flags: CapFlags::STREAM_READ
                    .union(CapFlags::RANDOM_ACCESS_PARALLEL)
                    .union(CapFlags::TABULAR_NATIVE)
                    .union(CapFlags::NON_FINITE_FLOATS)
                    .union(CapFlags::NATIVE_BYTES)
                    .union(CapFlags::NATIVE_TEMPORAL)
                    .union(CapFlags::WRITE_BATCH),
                native_facts: FactMask::NONE,
                default_duplicates: Duplicates::Last,
                default_framing: None,
            },
        }
    }

    /// Returns `true` ONLY when every valid document in `self` is already a lexically valid,
    /// semantically identical document in `dst` with zero fact loss.
    #[inline]
    #[must_use]
    pub const fn is_strict_subset_of(self, dst: Self) -> bool {
        matches!(
            (self, dst),
            (Self::Json, Self::Json | Self::Jsonc | Self::Json5)
                | (Self::Jsonc, Self::Jsonc | Self::Json5)
                | (Self::Json5, Self::Json5)
        ) || (self as u8 == dst as u8)
    }

    /// Canonical lowercase CLI/API name for this format.
    #[inline]
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Json => "json",
            Self::Jsonc => "jsonc",
            Self::Json5 => "json5",
            Self::Ndjson => "ndjson",
            Self::Rfc7464 => "json-seq",
            Self::Yaml => "yaml",
            Self::Toml => "toml",
            Self::Xml => "xml",
            Self::Html => "html",
            Self::Csv => "csv",
            Self::Tsv => "tsv",
            Self::Parquet => "parquet",
            Self::Cbor => "cbor",
            Self::MsgPack => "msgpack",
            Self::Ini => "ini",
            Self::Dotenv => "dotenv",
            Self::Hcl => "hcl",
            Self::Properties => "properties",
            Self::Lua => "lua",
            Self::Xlsx => "xlsx",
            Self::Ods => "ods",
            Self::ArrowIpc => "arrow",
        }
    }

    /// Parses a case-insensitive format name or common alias (`jsonl`, `yml`, `rfc7464`, `pq`, ...).
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        let lower = name.trim().to_ascii_lowercase();
        match lower.as_str() {
            "json" => Some(Self::Json),
            "jsonc" => Some(Self::Jsonc),
            "json5" => Some(Self::Json5),
            "ndjson" | "jsonl" => Some(Self::Ndjson),
            "json-seq" | "jsonseq" | "rfc7464" | "seq" => Some(Self::Rfc7464),
            "yaml" | "yml" => Some(Self::Yaml),
            "toml" => Some(Self::Toml),
            "xml" => Some(Self::Xml),
            "html" | "htm" => Some(Self::Html),
            "csv" => Some(Self::Csv),
            "tsv" => Some(Self::Tsv),
            "parquet" | "pq" => Some(Self::Parquet),
            "cbor" => Some(Self::Cbor),
            "msgpack" | "mp" => Some(Self::MsgPack),
            "ini" | "cfg" => Some(Self::Ini),
            "dotenv" | "env" => Some(Self::Dotenv),
            "hcl" | "tf" | "tfvars" => Some(Self::Hcl),
            "properties" | "props" => Some(Self::Properties),
            "lua" => Some(Self::Lua),
            "xlsx" => Some(Self::Xlsx),
            "ods" => Some(Self::Ods),
            "arrow" | "arrow-ipc" | "ipc" | "feather" => Some(Self::ArrowIpc),
            _ => None,
        }
    }

    /// Infers a [`FormatId`] from a file extension (with or without leading `.`).
    #[must_use]
    pub fn from_extension(ext: &str) -> Option<Self> {
        let ext = ext.strip_prefix('.').unwrap_or(ext);
        Self::from_name(ext)
    }
}

impl fmt::Display for FormatId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_names_extensions_and_caps() {
        assert_eq!(FormatId::from_name("JSON"), Some(FormatId::Json));
        assert_eq!(FormatId::from_name("jsonl"), Some(FormatId::Ndjson));
        assert_eq!(FormatId::from_name("rfc7464"), Some(FormatId::Rfc7464));
        assert_eq!(FormatId::from_name("json-seq"), Some(FormatId::Rfc7464));
        assert_eq!(FormatId::from_extension(".yml"), Some(FormatId::Yaml));
        assert_eq!(FormatId::from_extension("pq"), Some(FormatId::Parquet));
        assert_eq!(FormatId::from_name("unknown"), None);

        assert!(FormatId::Json.is_strict_subset_of(FormatId::Jsonc));
        assert!(FormatId::Json.is_strict_subset_of(FormatId::Json5));
        assert!(FormatId::Jsonc.is_strict_subset_of(FormatId::Json5));
        assert!(!FormatId::Json5.is_strict_subset_of(FormatId::Json));

        assert!(FormatId::Json.caps().flags.contains(CapFlags::WRITE_PRETTY));
        assert!(
            !FormatId::Ndjson
                .caps()
                .flags
                .contains(CapFlags::WRITE_PRETTY)
        );
        assert!(FormatId::Xml.caps().flags.contains(CapFlags::MARKUP_TREE));
        assert!(FormatId::Yaml.caps().flags.contains(CapFlags::HAS_CST));
        assert!(
            FormatId::Parquet
                .caps()
                .flags
                .contains(CapFlags::RANDOM_ACCESS_PARALLEL)
        );
    }
}
