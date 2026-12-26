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
    /// Native `.sty` (`STYF v1.0`) single-file columnar binary container.
    Sty = 22,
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
    /// Format has a parser projecting into [`crate::model::TreeTape`].
    pub const READ_TREE: Self = Self(1 << 16);
    /// Format exposes columnar tabular batches (`MorselSource` / `TableSource`).
    pub const READ_TABLE: Self = Self(1 << 17);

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

const fn mk_caps(
    flags: u32,
    native_facts: FactMask,
    default_duplicates: Duplicates,
    default_framing: Option<RecordFraming>,
) -> FormatCaps {
    FormatCaps {
        flags: CapFlags(flags),
        native_facts,
        default_duplicates,
        default_framing,
    }
}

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

const STYLE_COMMENT: FactMask = FactMask::COMMENT.union(FactMask::STYLE);

impl FormatId {
    /// Returns the static [`FormatCaps`] descriptor for this format.
    #[inline]
    #[must_use]
    pub const fn caps(self) -> FormatCaps {
        use CapFlags as C;
        use Duplicates as D;
        use FactMask as F;
        const SR: u32 = C::STREAM_READ.0;
        const PAR: u32 = C::RANDOM_ACCESS_PARALLEL.0;
        const TAB: u32 = C::TABULAR_NATIVE.0;
        const MD: u32 = C::MULTI_DOC.0;
        const MK: u32 = C::MARKUP_TREE.0;
        const CST: u32 = C::HAS_CST.0;
        const NSK: u32 = C::NON_STRING_KEYS.0;
        const NFF: u32 = C::NON_FINITE_FLOATS.0;
        const NB: u32 = C::NATIVE_BYTES.0;
        const NT: u32 = C::NATIVE_TEMPORAL.0;
        const COM: u32 = C::COMMENTS.0;
        const WT: u32 = C::WRITE_TREE.0;
        const WB: u32 = C::WRITE_BATCH.0;
        const WP: u32 = C::WRITE_PRETTY.0;
        const WS: u32 = C::WRITE_SORT_KEYS.0;
        const WA: u32 = C::WRITE_ASCII.0;
        const RT: u32 = C::READ_TREE.0;
        const RTB: u32 = C::READ_TABLE.0;
        const ND_W: u32 = WT | WB | WS | WA;
        const JSON_W: u32 = ND_W | WP;
        const CFG_FLAT: u32 = CST | RT | WT | WS | WA;
        const CFG_PRETTY: u32 = CFG_FLAT | WP;
        const BIN_TREE: u32 = SR | MD | NSK | NFF | NB | NT | RT | WT | WS;

        match self {
            Self::Json => mk_caps(PAR | CST | RT | JSON_W, F::NONE, D::Last, None),
            Self::Jsonc => mk_caps(
                CST | COM | RT | WT | WP | WS | WA,
                F::COMMENT,
                D::Last,
                None,
            ),
            Self::Json5 => mk_caps(
                CST | COM | NFF | RT | WT | WP | WS | WA,
                STYLE_COMMENT,
                D::Last,
                None,
            ),
            Self::Ndjson => mk_caps(
                SR | PAR | TAB | MD | RT | RTB | ND_W,
                F::NONE,
                D::Last,
                Some(RecordFraming::Newline),
            ),
            Self::Rfc7464 => mk_caps(
                SR | PAR | MD | RT | ND_W,
                F::NONE,
                D::Last,
                Some(RecordFraming::RecordSeparator),
            ),
            Self::Csv | Self::Tsv => mk_caps(
                SR | PAR | TAB | RTB | WB,
                F::NONE,
                D::Last,
                Some(RecordFraming::Newline),
            ),
            Self::Yaml => mk_caps(
                MD | CST | NSK | NFF | COM | RT | JSON_W,
                YAML_FACTS,
                D::Refuse,
                None,
            ),
            Self::Xml => mk_caps(
                MK | CST | COM | RT | WT | WB | WP | WS,
                XML_FACTS,
                D::All,
                None,
            ),
            Self::Html => mk_caps(MK | COM | RT | WT | WP, XML_FACTS, D::All, None),
            Self::Parquet => mk_caps(PAR | TAB | NFF | NB | NT | RTB | WB, F::NONE, D::Last, None),
            Self::Toml => mk_caps(COM | NFF | NT | CFG_PRETTY, STYLE_COMMENT, D::Refuse, None),
            Self::Hcl => mk_caps(
                COM | CFG_PRETTY,
                STYLE_COMMENT.union(F::TEMPLATE_EXPR),
                D::Last,
                None,
            ),
            Self::Cbor => mk_caps(BIN_TREE, F::CBOR_TAG.union(F::RAW_NUMERIC), D::Last, None),
            Self::MsgPack => mk_caps(BIN_TREE, F::MSGPACK_EXT, D::Last, None),
            Self::Ini => mk_caps(COM | CFG_PRETTY, STYLE_COMMENT, D::Last, None),
            Self::Dotenv => mk_caps(COM | CFG_FLAT, STYLE_COMMENT, D::Last, None),
            Self::Properties => mk_caps(COM | CFG_FLAT, F::COMMENT, D::Last, None),
            Self::Lua => mk_caps(COM | NSK | NFF | CFG_PRETTY, STYLE_COMMENT, D::Last, None),
            Self::Xlsx | Self::Ods => mk_caps(TAB | NT | RTB | RT | WB, F::NONE, D::Last, None),
            Self::ArrowIpc => mk_caps(
                SR | PAR | TAB | NFF | NB | NT | RTB | WB,
                F::NONE,
                D::Last,
                None,
            ),
            Self::Sty => mk_caps(PAR | TAB | NFF | NB | NT | RTB | WB, F::NONE, D::Last, None),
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
            Self::Sty => "sty",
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
            "ndjson" | "jsonl" | "ldjson" | "jsonlines" => Some(Self::Ndjson),
            "json-seq" | "jsonseq" | "rfc7464" | "seq" => Some(Self::Rfc7464),
            "yaml" | "yml" => Some(Self::Yaml),
            "toml" | "toml1.0" | "toml1.1" | "toml:1.0" | "toml:1.1" => Some(Self::Toml),
            "xml" => Some(Self::Xml),
            "html" | "htm" | "html5" => Some(Self::Html),
            "csv" => Some(Self::Csv),
            "tsv" | "tab" => Some(Self::Tsv),
            "parquet" | "pq" | "parq" => Some(Self::Parquet),
            "cbor" => Some(Self::Cbor),
            "msgpack" | "mp" | "mpk" | "msgpk" => Some(Self::MsgPack),
            "ini" | "cfg" => Some(Self::Ini),
            "dotenv" | "env" => Some(Self::Dotenv),
            "hcl" | "hcl2" | "tf" | "tfvars" => Some(Self::Hcl),
            "properties" | "props" | "java-properties" => Some(Self::Properties),
            "lua" | "lua5.4" | "lua-config" => Some(Self::Lua),
            "xlsx" | "xlsm" | "excel" => Some(Self::Xlsx),
            "ods" | "odf" | "opendocument" => Some(Self::Ods),
            "arrow" | "arrow-ipc" | "arrows" | "arrow:stream" | "arrow:file" | "ipc"
            | "feather" => Some(Self::ArrowIpc),
            "sty" | "styf" => Some(Self::Sty),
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
