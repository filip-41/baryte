//! Linear-time regex engine and cut-bounded `~peg` runtime (`no_std + alloc`,
//! `#![forbid(unsafe_code)]`, zero global state, zero `lang` dependencies).

#![forbid(unsafe_code)]

pub mod peg;
pub mod regex;

pub use peg::{
    CapEventKind, CapSlot, PACKRAT_SLOTS_PER_POS, PACKRAT_TABLE_BYTES, PACKRAT_WINDOW_BYTES,
    PegBatchOptions, PegBatchSource, PegEngine, PegError, PegFailure, PegLimits, PegMatch,
    PegScratch, PegStatus, PegTapeResult, SourceLoc, offset_to_line_col,
};
pub use regex::{
    CaptureBackendKind, CompiledGrok, CompiledRegex, DEFAULT_DENSE_DFA_LIMIT,
    DEFAULT_HYBRID_CACHE_CAPACITY, DEFAULT_NFA_SIZE_LIMIT, DEFAULT_ONEPASS_LIMIT,
    DEFAULT_REGEX_CACHE_CAPACITY, GrokRegistry, RegexBackendKind, RegexCache, RegexError,
    RegexOptions, RegexScratch, compile_iregexp, is_valid_iregexp, validate_and_translate_iregexp,
};
