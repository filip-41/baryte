//! Tag atoms, 64-bit metadata bitsets, namespaces, and WHATWG SVG/MathML foreign-content
//! case-adjustment tables.

#![forbid(unsafe_code)]

/// Markup namespace of an HTML5 tree node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum Namespace {
    /// HTML namespace (`http://www.w3.org/1999/xhtml`).
    #[default]
    Html = 0,
    /// SVG namespace (`http://www.w3.org/2000/svg`).
    Svg = 1,
    /// MathML namespace (`http://www.w3.org/1998/Math/MathML`).
    MathMl = 2,
}

/// Canonical HTML namespace URI.
pub const HTML_NS_URI: &[u8] = b"http://www.w3.org/1999/xhtml";
/// Canonical SVG namespace URI.
pub const SVG_NS_URI: &[u8] = b"http://www.w3.org/2000/svg";
/// Canonical MathML namespace URI.
pub const MATHML_NS_URI: &[u8] = b"http://www.w3.org/1998/Math/MathML";
/// Canonical XML namespace URI.
pub const XML_NS_URI: &[u8] = b"http://www.w3.org/XML/1998/namespace";
/// Canonical XMLNS namespace URI.
pub const XMLNS_NS_URI: &[u8] = b"http://www.w3.org/2000/xmlns/";
/// Canonical XLink namespace URI.
pub const XLINK_NS_URI: &[u8] = b"http://www.w3.org/1999/xlink";

/// Namespace of a foreign adjusted attribute.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub(crate) enum AttrNs {
    None = 0,
    Xlink = 1,
    Xml = 2,
    Xmlns = 3,
}

macro_rules! define_tags {
    ($($variant:ident => $name:literal),* $(,)?) => {
        /// Compact tag atom for standard HTML, SVG, and MathML elements (`0` = custom/unknown).
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        #[repr(u16)]
        pub(crate) enum TagAtom {
            Other = 0,
            $($variant,)*
        }

        impl TagAtom {
            /// Interns an ASCII-lowercased tag name into a [`TagAtom`].
            #[inline]
            pub(crate) fn from_lower(s: &[u8]) -> Self {
                match s {
                    $($name => Self::$variant,)*
                    _ => Self::Other,
                }
            }

            /// Interns a tag name (ASCII case-insensitively) into a [`TagAtom`].
            pub(crate) fn from_ascii_ci(s: &[u8]) -> Self {
                if s.len() > 20 {
                    return Self::Other;
                }
                let mut buf = [0u8; 20];
                for (dst, &b) in buf.iter_mut().zip(s) {
                    *dst = b.to_ascii_lowercase();
                }
                Self::from_lower(&buf[..s.len()])
            }

            /// Canonical lowercase ASCII name for built-in atoms (`""` for [`Self::Other`]).
            #[inline]
            #[allow(dead_code)]
            pub(crate) const fn as_bytes(self) -> &'static [u8] {
                match self {
                    Self::Other => b"",
                    $(Self::$variant => $name,)*
                }
            }
        }
    };
}

define_tags! {
    // 1..=11: table-scoped tags; 10..=70: default/button/list-scoped tags (61 bits -> u64).
    Html => b"html",
    Tbody => b"tbody",
    Tfoot => b"tfoot",
    Thead => b"thead",
    Tr => b"tr",
    Td => b"td",
    Th => b"th",
    Colgroup => b"colgroup",
    Template => b"template",
    Table => b"table",
    Caption => b"caption",
    // 12..=70: remaining default/button/list-scoped HTML tags.
    A => b"a",
    Address => b"address",
    Applet => b"applet",
    Article => b"article",
    Aside => b"aside",
    B => b"b",
    Big => b"big",
    Blockquote => b"blockquote",
    Body => b"body",
    Button => b"button",
    Center => b"center",
    Code => b"code",
    Dd => b"dd",
    Details => b"details",
    Dialog => b"dialog",
    Dir => b"dir",
    Div => b"div",
    Dl => b"dl",
    Dt => b"dt",
    Em => b"em",
    Fieldset => b"fieldset",
    Figcaption => b"figcaption",
    Figure => b"figure",
    Font => b"font",
    Footer => b"footer",
    Form => b"form",
    H1 => b"h1",
    H2 => b"h2",
    H3 => b"h3",
    H4 => b"h4",
    H5 => b"h5",
    H6 => b"h6",
    Header => b"header",
    Hgroup => b"hgroup",
    I => b"i",
    Li => b"li",
    Listing => b"listing",
    Main => b"main",
    Marquee => b"marquee",
    Menu => b"menu",
    Nav => b"nav",
    Nobr => b"nobr",
    Object => b"object",
    Ol => b"ol",
    P => b"p",
    Pre => b"pre",
    Ruby => b"ruby",
    S => b"s",
    Search => b"search",
    Section => b"section",
    Select => b"select",
    Small => b"small",
    Strike => b"strike",
    Strong => b"strong",
    Summary => b"summary",
    Tt => b"tt",
    U => b"u",
    Ul => b"ul",
    Xmp => b"xmp",
    // 64+: non-scoped HTML, SVG, and MathML tags.
    AnnotationXml => b"annotation-xml",
    Area => b"area",
    Base => b"base",
    Basefont => b"basefont",
    Bgsound => b"bgsound",
    Br => b"br",
    Col => b"col",
    Desc => b"desc",
    Embed => b"embed",
    ForeignObject => b"foreignobject",
    Frame => b"frame",
    Frameset => b"frameset",
    Head => b"head",
    Hr => b"hr",
    Iframe => b"iframe",
    Image => b"image",
    Img => b"img",
    Input => b"input",
    Isindex => b"isindex",
    Keygen => b"keygen",
    Link => b"link",
    Malignmark => b"malignmark",
    Math => b"math",
    Meta => b"meta",
    Mglyph => b"mglyph",
    Mi => b"mi",
    Mn => b"mn",
    Mo => b"mo",
    Ms => b"ms",
    Mtext => b"mtext",
    Noembed => b"noembed",
    Noframes => b"noframes",
    Noscript => b"noscript",
    Optgroup => b"optgroup",
    Option => b"option",
    Param => b"param",
    Plaintext => b"plaintext",
    Rb => b"rb",
    Rp => b"rp",
    Rt => b"rt",
    Rtc => b"rtc",
    Script => b"script",
    Source => b"source",
    Span => b"span",
    Style => b"style",
    Sub => b"sub",
    Sup => b"sup",
    Svg => b"svg",
    Textarea => b"textarea",
    Title => b"title",
    Track => b"track",
    Var => b"var",
    Wbr => b"wbr",
}

/// Bitmask flags describing HTML5 element semantics.
pub(crate) mod meta {
    /// HTML5 void element (no end tag in serialization).
    pub(crate) const VOID: u32 = 1 << 0;
    /// Active formatting element (`a`, `b`, `big`, `code`, `em`, `font`, `i`, `nobr`, `s`, `small`, `strike`, `strong`, `tt`, `u`).
    pub(crate) const FORMATTING: u32 = 1 << 1;
    /// WHATWG 13.2.4.2 special HTML element category.
    pub(crate) const SPECIAL: u32 = 1 << 2;
    /// Implicitly closed by "generate implied end tags".
    pub(crate) const IMPLIED_END: u32 = 1 << 3;
    /// Additionally closed by "generate all implied end tags thoroughly".
    pub(crate) const THOROUGH_IMPLIED: u32 = 1 << 4;
    /// Start tag in `InBody` that closes an open `<p>` in button scope.
    pub(crate) const P_CLOSER: u32 = 1 << 5;
    /// Heading tag (`h1`..`h6`).
    pub(crate) const HEADING: u32 = 1 << 6;
    /// Scope barrier for default/list/button scopes.
    pub(crate) const BARRIER_DEFAULT: u32 = 1 << 7;
    /// Additional barrier for list-item scope (`ol`, `ul`).
    pub(crate) const BARRIER_LIST: u32 = 1 << 8;
    /// Additional barrier for button scope (`button`).
    pub(crate) const BARRIER_BUTTON: u32 = 1 << 9;
    /// Barrier for table scope (`html`, `table`, `template`).
    pub(crate) const BARRIER_TABLE: u32 = 1 << 10;
    /// Element whose misplaced content triggers foster parenting (`table`, `tbody`, `tfoot`, `thead`, `tr`).
    pub(crate) const FOSTER_HOST: u32 = 1 << 11;
    /// Foreign-content breakout start tag (WHATWG 13.2.6.5).
    pub(crate) const FOREIGN_BREAKOUT: u32 = 1 << 12;
    /// Rawtext/non-escaped serialization element (`script`, `style`, `xmp`, `iframe`, `noembed`, `noframes`, `plaintext`).
    pub(crate) const RAW_SERIALIZE: u32 = 1 << 13;
    /// Whitespace-sensitive element during pretty-printing (`pre`, `textarea`, `script`, `style`, `code`, `xmp`, `listing`, `plaintext`).
    pub(crate) const PRESERVE_WS: u32 = 1 << 14;
}

impl TagAtom {
    /// Returns the static metadata bitmask for this HTML tag atom.
    #[inline]
    pub(crate) const fn flags(self) -> u32 {
        use TagAtom::*;
        use meta::*;
        match self {
            Area | Base | Br | Col | Embed | Hr | Img | Input | Link | Meta | Source | Track
            | Wbr => {
                let mut f = VOID | SPECIAL;
                if matches!(self, Br | Embed | Hr | Img | Meta) {
                    f |= FOREIGN_BREAKOUT;
                }
                if matches!(self, Hr) {
                    f |= P_CLOSER;
                }
                f
            }
            Basefont | Bgsound | Param | Keygen => SPECIAL,
            A | Big | Code | Em | I | Nobr | S | Small | Strike | Strong | Tt | U => {
                let mut f = FORMATTING;
                if matches!(
                    self,
                    Big | Code | Em | I | Nobr | S | Small | Strike | Strong | Tt | U
                ) {
                    f |= FOREIGN_BREAKOUT;
                }
                if matches!(self, Code) {
                    f |= PRESERVE_WS;
                }
                f
            }
            B => FORMATTING | FOREIGN_BREAKOUT,
            Font => FORMATTING,
            Address | Article | Aside | Blockquote | Center | Details | Dialog | Dir | Div | Dl
            | Fieldset | Figcaption | Figure | Footer | Header | Hgroup | Main | Menu | Nav
            | Ol | Search | Section | Summary | Ul => {
                let mut f = SPECIAL | P_CLOSER;
                if matches!(self, Ol | Ul) {
                    f |= BARRIER_LIST | FOREIGN_BREAKOUT;
                }
                if matches!(self, Blockquote | Center | Div | Dl | Menu) {
                    f |= FOREIGN_BREAKOUT;
                }
                f
            }
            P => SPECIAL | IMPLIED_END | P_CLOSER | FOREIGN_BREAKOUT,
            Pre | Listing => SPECIAL | P_CLOSER | FOREIGN_BREAKOUT | PRESERVE_WS,
            H1 | H2 | H3 | H4 | H5 | H6 => SPECIAL | P_CLOSER | HEADING | FOREIGN_BREAKOUT,
            Dd | Dt | Li => {
                let mut f = SPECIAL | IMPLIED_END;
                if matches!(self, Dd | Dt | Li) {
                    f |= FOREIGN_BREAKOUT;
                }
                f
            }
            Optgroup | Option | Rb | Rp | Rt | Rtc => IMPLIED_END,
            Applet | Marquee | Object => SPECIAL | BARRIER_DEFAULT,
            Button => SPECIAL | BARRIER_BUTTON,
            Html => SPECIAL | BARRIER_DEFAULT | BARRIER_TABLE,
            Table => SPECIAL | BARRIER_DEFAULT | BARRIER_TABLE | FOSTER_HOST | FOREIGN_BREAKOUT,
            Template => SPECIAL | BARRIER_DEFAULT | BARRIER_TABLE,
            Caption => SPECIAL | BARRIER_DEFAULT | THOROUGH_IMPLIED,
            Td | Th => SPECIAL | BARRIER_DEFAULT | THOROUGH_IMPLIED,
            Tbody | Tfoot | Thead | Tr => SPECIAL | THOROUGH_IMPLIED | FOSTER_HOST,
            Colgroup => SPECIAL | THOROUGH_IMPLIED,
            Body | Head => SPECIAL | FOREIGN_BREAKOUT,
            Form | Frame | Frameset | Select | Title => SPECIAL,
            Textarea => SPECIAL | PRESERVE_WS,
            Script | Style | Xmp | Iframe | Noembed | Noframes | Plaintext => {
                let mut f = SPECIAL | RAW_SERIALIZE;
                if matches!(self, Script | Style | Xmp | Plaintext) {
                    f |= PRESERVE_WS;
                }
                if matches!(self, Plaintext) {
                    f |= P_CLOSER;
                }
                f
            }
            Noscript => SPECIAL,
            Ruby | Span | Sub | Sup | Var => FOREIGN_BREAKOUT,
            _ => 0,
        }
    }

    /// Returns `true` when `self` is a standard HTML5 void element.
    #[inline]
    pub(crate) const fn is_void(self) -> bool {
        (self.flags() & meta::VOID) != 0
    }

    /// Returns `true` when `self` is a WHATWG active formatting element.
    #[inline]
    pub(crate) const fn is_formatting(self) -> bool {
        (self.flags() & meta::FORMATTING) != 0
    }

    /// Returns `true` when `self` is a WHATWG special HTML element.
    #[inline]
    pub(crate) const fn is_special_html(self) -> bool {
        (self.flags() & meta::SPECIAL) != 0
    }

    /// Returns `true` when `self` is a heading element (`h1`..`h6`).
    #[inline]
    pub(crate) const fn is_heading(self) -> bool {
        (self.flags() & meta::HEADING) != 0
    }

    /// Returns `true` when `self` is a rawtext element serialized without entity escaping.
    #[inline]
    pub(crate) const fn is_raw_serialize(self) -> bool {
        (self.flags() & meta::RAW_SERIALIZE) != 0
    }

    /// Returns `true` when `self` preserves internal whitespace during pretty-printing.
    #[inline]
    pub(crate) const fn preserves_ws(self) -> bool {
        (self.flags() & meta::PRESERVE_WS) != 0
    }
}

/// Returns `true` if `tag_lower` is an HTML5 void element name (ASCII case-insensitive).
#[inline]
pub fn is_void_element(tag: &[u8]) -> bool {
    TagAtom::from_ascii_ci(tag).is_void()
}

/// Returns `true` if a foreign element `(ns, atom)` is a WHATWG MathML text integration point.
#[inline]
pub(crate) const fn is_mathml_text_integration_point(ns: Namespace, atom: TagAtom) -> bool {
    matches!(
        (ns, atom),
        (
            Namespace::MathMl,
            TagAtom::Mi | TagAtom::Mo | TagAtom::Mn | TagAtom::Ms | TagAtom::Mtext
        )
    )
}

/// Returns `true` if `(ns, atom)` is a WHATWG special element in the foreign namespaces
/// (MathML `mi`/`mo`/`mn`/`ms`/`mtext`/`annotation-xml`, SVG `foreignObject`/`desc`/`title`).
#[inline]
pub(crate) const fn is_special_foreign(ns: Namespace, atom: TagAtom) -> bool {
    match ns {
        Namespace::Html => false,
        Namespace::MathMl => matches!(
            atom,
            TagAtom::Mi
                | TagAtom::Mo
                | TagAtom::Mn
                | TagAtom::Ms
                | TagAtom::Mtext
                | TagAtom::AnnotationXml
        ),
        Namespace::Svg => matches!(
            atom,
            TagAtom::ForeignObject | TagAtom::Desc | TagAtom::Title
        ),
    }
}

/// Adjusts an ASCII-lowercased SVG element name to its canonical camelCase form per WHATWG 13.2.6.5.
pub(crate) fn adjust_svg_tag_name(lower: &[u8]) -> Option<&'static str> {
    match lower {
        b"altglyph" => Some("altGlyph"),
        b"altglyphdef" => Some("altGlyphDef"),
        b"altglyphitem" => Some("altGlyphItem"),
        b"animatecolor" => Some("animateColor"),
        b"animatemotion" => Some("animateMotion"),
        b"animatetransform" => Some("animateTransform"),
        b"clippath" => Some("clipPath"),
        b"feblend" => Some("feBlend"),
        b"fecolormatrix" => Some("feColorMatrix"),
        b"fecomponenttransfer" => Some("feComponentTransfer"),
        b"fecomposite" => Some("feComposite"),
        b"feconvolvematrix" => Some("feConvolveMatrix"),
        b"fediffuselighting" => Some("feDiffuseLighting"),
        b"fedisplacementmap" => Some("feDisplacementMap"),
        b"fedistantlight" => Some("feDistantLight"),
        b"fedropshadow" => Some("feDropShadow"),
        b"feflood" => Some("feFlood"),
        b"fefunca" => Some("feFuncA"),
        b"fefuncb" => Some("feFuncB"),
        b"fefuncg" => Some("feFuncG"),
        b"fefuncr" => Some("feFuncR"),
        b"fegaussianblur" => Some("feGaussianBlur"),
        b"feimage" => Some("feImage"),
        b"femerge" => Some("feMerge"),
        b"femergenode" => Some("feMergeNode"),
        b"femorphology" => Some("feMorphology"),
        b"feoffset" => Some("feOffset"),
        b"fepointlight" => Some("fePointLight"),
        b"fespecularlighting" => Some("feSpecularLighting"),
        b"fespotlight" => Some("feSpotLight"),
        b"fetile" => Some("feTile"),
        b"feturbulence" => Some("feTurbulence"),
        b"foreignobject" => Some("foreignObject"),
        b"glyphref" => Some("glyphRef"),
        b"lineargradient" => Some("linearGradient"),
        b"radialgradient" => Some("radialGradient"),
        b"textpath" => Some("textPath"),
        _ => None,
    }
}

/// Adjusts an ASCII-lowercased SVG attribute name to its canonical camelCase form per WHATWG 13.2.6.5.
pub(crate) fn adjust_svg_attr_name(lower: &[u8]) -> Option<&'static str> {
    match lower {
        b"attributename" => Some("attributeName"),
        b"attributetype" => Some("attributeType"),
        b"basefrequency" => Some("baseFrequency"),
        b"baseprofile" => Some("baseProfile"),
        b"calcmode" => Some("calcMode"),
        b"clippathunits" => Some("clipPathUnits"),
        b"diffuseconstant" => Some("diffuseConstant"),
        b"edgemode" => Some("edgeMode"),
        b"filterunits" => Some("filterUnits"),
        b"glyphref" => Some("glyphRef"),
        b"gradienttransform" => Some("gradientTransform"),
        b"gradientunits" => Some("gradientUnits"),
        b"kernelmatrix" => Some("kernelMatrix"),
        b"kernelunitlength" => Some("kernelUnitLength"),
        b"keypoints" => Some("keyPoints"),
        b"keysplines" => Some("keySplines"),
        b"keytimes" => Some("keyTimes"),
        b"lengthadjust" => Some("lengthAdjust"),
        b"limitingconeangle" => Some("limitingConeAngle"),
        b"markerheight" => Some("markerHeight"),
        b"markerunits" => Some("markerUnits"),
        b"markerwidth" => Some("markerWidth"),
        b"maskcontentunits" => Some("maskContentUnits"),
        b"maskunits" => Some("maskUnits"),
        b"numoctaves" => Some("numOctaves"),
        b"pathlength" => Some("pathLength"),
        b"patterncontentunits" => Some("patternContentUnits"),
        b"patterntransform" => Some("patternTransform"),
        b"patternunits" => Some("patternUnits"),
        b"pointsatx" => Some("pointsAtX"),
        b"pointsaty" => Some("pointsAtY"),
        b"pointsatz" => Some("pointsAtZ"),
        b"preservealpha" => Some("preserveAlpha"),
        b"preserveaspectratio" => Some("preserveAspectRatio"),
        b"primitiveunits" => Some("primitiveUnits"),
        b"refx" => Some("refX"),
        b"refy" => Some("refY"),
        b"repeatcount" => Some("repeatCount"),
        b"repeatdur" => Some("repeatDur"),
        b"requiredextensions" => Some("requiredExtensions"),
        b"requiredfeatures" => Some("requiredFeatures"),
        b"specularconstant" => Some("specularConstant"),
        b"specularexponent" => Some("specularExponent"),
        b"spreadmethod" => Some("spreadMethod"),
        b"startoffset" => Some("startOffset"),
        b"stddeviation" => Some("stdDeviation"),
        b"stitchtiles" => Some("stitchTiles"),
        b"surfacescale" => Some("surfaceScale"),
        b"systemlanguage" => Some("systemLanguage"),
        b"tablevalues" => Some("tableValues"),
        b"targetx" => Some("targetX"),
        b"targety" => Some("targetY"),
        b"textlength" => Some("textLength"),
        b"viewbox" => Some("viewBox"),
        b"viewtarget" => Some("viewTarget"),
        b"xchannelselector" => Some("xChannelSelector"),
        b"ychannelselector" => Some("yChannelSelector"),
        b"zoomandpan" => Some("zoomAndPan"),
        _ => None,
    }
}

/// Adjusts an ASCII-lowercased MathML attribute name per WHATWG 13.2.6.5.
#[inline]
pub(crate) fn adjust_mathml_attr_name(lower: &[u8]) -> Option<&'static str> {
    if lower == b"definitionurl" {
        Some("definitionURL")
    } else {
        None
    }
}

/// Adjusts foreign XML/XLink/XMLNS attributes per WHATWG 13.2.6.5.
pub(crate) fn adjust_foreign_attr(lower: &[u8]) -> Option<(&'static str, AttrNs)> {
    match lower {
        b"xlink:actuate" => Some(("xlink:actuate", AttrNs::Xlink)),
        b"xlink:arcrole" => Some(("xlink:arcrole", AttrNs::Xlink)),
        b"xlink:href" => Some(("xlink:href", AttrNs::Xlink)),
        b"xlink:role" => Some(("xlink:role", AttrNs::Xlink)),
        b"xlink:show" => Some(("xlink:show", AttrNs::Xlink)),
        b"xlink:title" => Some(("xlink:title", AttrNs::Xlink)),
        b"xlink:type" => Some(("xlink:type", AttrNs::Xlink)),
        b"xml:lang" => Some(("xml:lang", AttrNs::Xml)),
        b"xml:space" => Some(("xml:space", AttrNs::Xml)),
        b"xmlns" => Some(("xmlns", AttrNs::Xmlns)),
        b"xmlns:xlink" => Some(("xmlns:xlink", AttrNs::Xmlns)),
        _ => None,
    }
}
