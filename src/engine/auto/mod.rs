//! Linear-time regex engine and cut-bounded `~peg` runtime (`no_std + alloc`,
//! `#![forbid(unsafe_code)]`, zero global state, zero `lang` dependencies).

#![forbid(unsafe_code)]

pub(crate) mod peg;
pub(crate) mod regex;

pub use peg::{
    CapEventKind, CapSlot, PACKRAT_TABLE_BYTES, PegBatchOptions, PegBatchSource, PegEngine,
    PegError, PegFailure, PegLimits, PegMatch, PegReadAtMorsel, PegReadAtSource,
    PegReadAtWorkerState, PegScratch, PegStatus, PegTapeResult, SourceLoc, offset_to_line_col,
};
#[allow(unused_imports)]
pub(crate) use peg::{PACKRAT_SLOTS_PER_POS, PACKRAT_WINDOW_BYTES};
pub use regex::{
    CaptureBackendKind, CompiledGrok, CompiledRegex, GrokRegistry, RegexBackendKind, RegexCache,
    RegexError, RegexOptions, RegexScratch, compile_iregexp, is_valid_iregexp,
};
#[allow(unused_imports)]
pub(crate) use regex::{
    DEFAULT_DENSE_DFA_LIMIT, DEFAULT_HYBRID_CACHE_CAPACITY, DEFAULT_NFA_SIZE_LIMIT,
    DEFAULT_ONEPASS_LIMIT, DEFAULT_REGEX_CACHE_CAPACITY, validate_and_translate_iregexp,
};
