//! RFC 9485 I-Regexp compiler and linear-time matcher backed by `regex-automata`.
//!
//! When `query-peg` is enabled, delegates to [`crate::engine::auto::regex::CompiledRegex`].
//! Otherwise validates/translates RFC 9485 directly onto `regex-automata`'s `PikeVM`.

#![forbid(unsafe_code)]

#[cfg(feature = "query-peg")]
mod impl_mod {
    use alloc::sync::Arc;

    use crate::engine::auto::regex::{
        CompiledRegex, RegexOptions, RegexScratch, validate_and_translate_iregexp,
    };

    /// Reusable scratch state for [`IRegexp`] matching.
    pub(crate) struct IRegexpScratch(RegexScratch);

    impl IRegexpScratch {
        #[inline]
        pub(crate) fn new() -> Self {
            Self(RegexScratch::new())
        }
    }

    /// Compiled linear-time RFC 9485 I-Regexp matcher backed by [`CompiledRegex`].
    #[derive(Debug, Clone)]
    pub struct IRegexp {
        re: Arc<CompiledRegex>,
    }

    impl IRegexp {
        /// Parses and compiles an RFC 9485 I-Regexp pattern.
        #[must_use]
        pub fn compile(pattern: &str) -> Option<Self> {
            let body = validate_and_translate_iregexp(pattern).ok()?;
            let re = CompiledRegex::compile(
                &body,
                &RegexOptions {
                    unicode: true,
                    ..RegexOptions::default()
                },
            )
            .ok()?;
            Some(Self { re: Arc::new(re) })
        }

        /// Evaluates full-string matching (RFC 9535 `match()`), reusing `sc`.
        #[inline]
        #[must_use]
        pub(crate) fn is_full_match_with(&self, input: &str, sc: &mut IRegexpScratch) -> bool {
            self.re.is_full_match(input.as_bytes(), &mut sc.0)
        }

        /// Evaluates unanchored substring matching (RFC 9535 `search()`), reusing `sc`.
        #[inline]
        #[must_use]
        pub(crate) fn is_search_match_with(&self, input: &str, sc: &mut IRegexpScratch) -> bool {
            self.re.is_match(input.as_bytes(), &mut sc.0)
        }

        /// Evaluates full-string matching (RFC 9535 `match()`).
        #[inline]
        #[must_use]
        pub fn is_full_match(&self, input: &str) -> bool {
            let mut sc = IRegexpScratch::new();
            self.is_full_match_with(input, &mut sc)
        }

        /// Evaluates unanchored substring matching (RFC 9535 `search()`).
        #[inline]
        #[must_use]
        pub fn is_search_match(&self, input: &str) -> bool {
            let mut sc = IRegexpScratch::new();
            self.is_search_match_with(input, &mut sc)
        }
    }

    /// Returns `true` if `pattern` conforms strictly to RFC 9485 I-Regexp.
    #[inline]
    #[must_use]
    pub fn is_valid_iregexp(pattern: &str) -> bool {
        crate::engine::auto::regex::is_valid_iregexp(pattern)
    }
}

#[cfg(not(feature = "query-peg"))]
mod impl_mod {
    use alloc::format;
    use alloc::sync::Arc;

    use regex_automata::nfa::thompson::pikevm::PikeVM;
    use regex_automata::nfa::thompson::{self, pikevm};
    use regex_automata::util::syntax;
    use regex_automata::{Anchored, Input};

    use crate::engine::iregexp_syntax::parse_iregexp;

    const NFA_SIZE_LIMIT: usize = 2 * 1024 * 1024;

    /// Reusable scratch state for [`IRegexp`] matching.
    pub(crate) struct IRegexpScratch(Option<pikevm::Cache>);

    impl IRegexpScratch {
        #[inline]
        pub(crate) const fn new() -> Self {
            Self(None)
        }

        #[inline]
        fn cache_for(&mut self, vm: &PikeVM) -> &mut pikevm::Cache {
            let cache = self.0.get_or_insert_with(|| vm.create_cache());
            cache.reset(vm);
            cache
        }
    }

    fn build_vm(src: &str) -> Option<PikeVM> {
        PikeVM::builder()
            .syntax(syntax::Config::new().unicode(true).nest_limit(128))
            .thompson(thompson::Config::new().nfa_size_limit(Some(NFA_SIZE_LIMIT)))
            .build(src)
            .ok()
    }

    /// Compiled linear-time RFC 9485 I-Regexp matcher backed by `regex-automata`.
    #[derive(Debug, Clone)]
    pub struct IRegexp {
        full: Arc<PikeVM>,
        search: Arc<PikeVM>,
    }

    impl IRegexp {
        /// Parses and compiles an RFC 9485 I-Regexp pattern.
        #[must_use]
        pub fn compile(pattern: &str) -> Option<Self> {
            let body = parse_iregexp(pattern, true).ok()?;
            let anchored = format!(r"\A(?:{body})\z");
            Some(Self {
                full: Arc::new(build_vm(&anchored)?),
                search: Arc::new(build_vm(&body)?),
            })
        }

        /// Evaluates full-string matching (RFC 9535 `match()`), reusing `sc`.
        #[inline]
        #[must_use]
        pub(crate) fn is_full_match_with(&self, input: &str, sc: &mut IRegexpScratch) -> bool {
            self.full.is_match(
                sc.cache_for(&self.full),
                Input::new(input.as_bytes()).anchored(Anchored::Yes),
            )
        }

        /// Evaluates unanchored substring matching (RFC 9535 `search()`), reusing `sc`.
        #[inline]
        #[must_use]
        pub(crate) fn is_search_match_with(&self, input: &str, sc: &mut IRegexpScratch) -> bool {
            self.search
                .is_match(sc.cache_for(&self.search), Input::new(input.as_bytes()))
        }

        /// Evaluates full-string matching (RFC 9535 `match()`).
        #[inline]
        #[must_use]
        pub fn is_full_match(&self, input: &str) -> bool {
            let mut sc = IRegexpScratch::new();
            self.is_full_match_with(input, &mut sc)
        }

        /// Evaluates unanchored substring matching (RFC 9535 `search()`).
        #[inline]
        #[must_use]
        pub fn is_search_match(&self, input: &str) -> bool {
            let mut sc = IRegexpScratch::new();
            self.is_search_match_with(input, &mut sc)
        }
    }

    /// Returns `true` if `pattern` conforms strictly to RFC 9485 I-Regexp.
    #[inline]
    #[must_use]
    pub fn is_valid_iregexp(pattern: &str) -> bool {
        parse_iregexp(pattern, false).is_ok()
    }
}

pub(crate) use impl_mod::IRegexpScratch;
pub use impl_mod::{IRegexp, is_valid_iregexp};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iregexp_rejects_double_quantifiers_and_decouples_validation_from_cap() {
        assert!(!is_valid_iregexp("(){1}*"));
        assert!(!is_valid_iregexp("(){1}{2}"));
        assert!(IRegexp::compile("(){1}*").is_none());
        assert!(IRegexp::compile("(){1}{2}").is_none());
        if !cfg!(miri) {
            assert!(IRegexp::compile("(){1000000}").unwrap().is_full_match(""));
        }
        assert!(is_valid_iregexp("a{5000}"));
        assert!(IRegexp::compile("a{5000}").is_none());
    }
}
