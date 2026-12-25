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
            #[inline]
            pub(crate) fn from_lower(s: &[u8]) -> Self {
                match s { $($name => Self::$variant,)* _ => Self::Other }
            }

            pub(crate) fn from_ascii_ci(s: &[u8]) -> Self {
                if s.len() > 20 { return Self::Other; }
                let mut buf = [0u8; 20];
                for (dst, &b) in buf.iter_mut().zip(s) { *dst = b.to_ascii_lowercase(); }
                Self::from_lower(&buf[..s.len()])
            }

            #[inline]
            pub(crate) const fn as_bytes(self) -> &'static [u8] {
                match self { Self::Other => b"", $(Self::$variant => $name,)* }
            }

            #[inline(always)]
            pub(crate) const fn hash16(self) -> u16 {
                match self {
                    Self::Other => 0,
                    $(Self::$variant => crate::model::hash_name16($name),)*
                }
            }
        }
    };
}

define_tags! {
    // 1..=11: table-scoped tags; 10..=70: default/button/list-scoped tags (61 bits -> u64).
    Html => b"html", Tbody => b"tbody", Tfoot => b"tfoot", Thead => b"thead", Tr => b"tr",
    Td => b"td", Th => b"th", Colgroup => b"colgroup", Template => b"template", Table => b"table",
    Caption => b"caption",
    // 12..=70: remaining default/button/list-scoped HTML tags.
    A => b"a", Address => b"address", Applet => b"applet", Article => b"article", Aside => b"aside",
    B => b"b", Big => b"big", Blockquote => b"blockquote", Body => b"body", Button => b"button",
    Center => b"center", Code => b"code", Dd => b"dd", Details => b"details", Dialog => b"dialog",
    Dir => b"dir", Div => b"div", Dl => b"dl", Dt => b"dt", Em => b"em", Fieldset => b"fieldset",
    Figcaption => b"figcaption", Figure => b"figure", Font => b"font", Footer => b"footer",
    Form => b"form", H1 => b"h1", H2 => b"h2", H3 => b"h3", H4 => b"h4", H5 => b"h5", H6 => b"h6",
    Header => b"header", Hgroup => b"hgroup", I => b"i", Li => b"li", Listing => b"listing",
    Main => b"main", Marquee => b"marquee", Menu => b"menu", Nav => b"nav", Nobr => b"nobr",
    Object => b"object", Ol => b"ol", P => b"p", Pre => b"pre", Ruby => b"ruby", S => b"s",
    Search => b"search", Section => b"section", Select => b"select", Small => b"small",
    Strike => b"strike", Strong => b"strong", Summary => b"summary", Tt => b"tt", U => b"u",
    Ul => b"ul", Xmp => b"xmp",
    // 71+: non-scoped HTML, SVG, and MathML tags.
    AnnotationXml => b"annotation-xml", Area => b"area", Base => b"base", Basefont => b"basefont",
    Bgsound => b"bgsound", Br => b"br", Col => b"col", Desc => b"desc", Embed => b"embed",
    ForeignObject => b"foreignobject", Frame => b"frame", Frameset => b"frameset", Head => b"head",
    Hr => b"hr", Iframe => b"iframe", Image => b"image", Img => b"img", Input => b"input",
    Isindex => b"isindex", Keygen => b"keygen", Link => b"link", Malignmark => b"malignmark",
    Math => b"math", Meta => b"meta", Mglyph => b"mglyph", Mi => b"mi", Mn => b"mn", Mo => b"mo",
    Ms => b"ms", Mtext => b"mtext", Noembed => b"noembed", Noframes => b"noframes",
    Noscript => b"noscript", Optgroup => b"optgroup", Option => b"option", Param => b"param",
    Plaintext => b"plaintext", Rb => b"rb", Rp => b"rp", Rt => b"rt", Rtc => b"rtc",
    Script => b"script", Source => b"source", Span => b"span", Style => b"style", Sub => b"sub",
    Sup => b"sup", Svg => b"svg", Textarea => b"textarea", Title => b"title", Track => b"track",
    Var => b"var", Wbr => b"wbr",
}

/// Bitmask flags describing HTML5 element semantics.
pub(crate) mod meta {
    pub(crate) const VOID: u32 = 1 << 0;
    pub(crate) const FORMATTING: u32 = 1 << 1;
    pub(crate) const SPECIAL: u32 = 1 << 2;
    pub(crate) const IMPLIED_END: u32 = 1 << 3;
    pub(crate) const THOROUGH_IMPLIED: u32 = 1 << 4;
    pub(crate) const P_CLOSER: u32 = 1 << 5;
    pub(crate) const HEADING: u32 = 1 << 6;
    pub(crate) const BARRIER_DEFAULT: u32 = 1 << 7;
    pub(crate) const BARRIER_LIST: u32 = 1 << 8;
    pub(crate) const BARRIER_BUTTON: u32 = 1 << 9;
    pub(crate) const BARRIER_TABLE: u32 = 1 << 10;
    pub(crate) const FOSTER_HOST: u32 = 1 << 11;
    pub(crate) const FOREIGN_BREAKOUT: u32 = 1 << 12;
    pub(crate) const RAW_SERIALIZE: u32 = 1 << 13;
    pub(crate) const PRESERVE_WS: u32 = 1 << 14;
}

macro_rules! flag_preds {
    ($($fn:ident => $bit:ident),* $(,)?) => {$(
        #[inline] pub(crate) const fn $fn(self) -> bool { (self.flags() & meta::$bit) != 0 }
    )*};
}

impl TagAtom {
    /// Returns the static metadata bitmask for this HTML tag atom.
    #[inline(always)]
    pub(crate) const fn flags(self) -> u32 {
        use TagAtom::*;
        use meta::*;
        match self {
            Area | Base | Col | Input | Link | Source | Track | Wbr => VOID | SPECIAL,
            Br | Embed | Img | Meta => VOID | SPECIAL | FOREIGN_BREAKOUT,
            Hr => VOID | SPECIAL | FOREIGN_BREAKOUT | P_CLOSER,
            A | Font => FORMATTING,
            B | Big | Em | I | Nobr | S | Small | Strike | Strong | Tt | U => {
                FORMATTING | FOREIGN_BREAKOUT
            }
            Code => FORMATTING | FOREIGN_BREAKOUT | PRESERVE_WS,
            Address | Article | Aside | Details | Dialog | Dir | Fieldset | Figcaption | Figure
            | Footer | Header | Hgroup | Main | Nav | Search | Section | Summary => {
                SPECIAL | P_CLOSER
            }
            Blockquote | Center | Div | Dl | Menu => SPECIAL | P_CLOSER | FOREIGN_BREAKOUT,
            Ol | Ul => SPECIAL | P_CLOSER | BARRIER_LIST | FOREIGN_BREAKOUT,
            P => SPECIAL | IMPLIED_END | P_CLOSER | FOREIGN_BREAKOUT,
            Pre | Listing => SPECIAL | P_CLOSER | FOREIGN_BREAKOUT | PRESERVE_WS,
            H1 | H2 | H3 | H4 | H5 | H6 => SPECIAL | P_CLOSER | HEADING | FOREIGN_BREAKOUT,
            Dd | Dt | Li => SPECIAL | IMPLIED_END | FOREIGN_BREAKOUT,
            Optgroup | Option | Rb | Rp | Rt | Rtc => IMPLIED_END,
            Applet | Marquee | Object => SPECIAL | BARRIER_DEFAULT,
            Button => SPECIAL | BARRIER_BUTTON,
            Html | Template => SPECIAL | BARRIER_DEFAULT | BARRIER_TABLE,
            Table => SPECIAL | BARRIER_DEFAULT | BARRIER_TABLE | FOSTER_HOST | FOREIGN_BREAKOUT,
            Caption | Td | Th => SPECIAL | BARRIER_DEFAULT | THOROUGH_IMPLIED,
            Tbody | Tfoot | Thead | Tr => SPECIAL | THOROUGH_IMPLIED | FOSTER_HOST,
            Colgroup => SPECIAL | THOROUGH_IMPLIED,
            Body | Head => SPECIAL | FOREIGN_BREAKOUT,
            Basefont | Bgsound | Form | Frame | Frameset | Keygen | Noscript | Param | Select
            | Title => SPECIAL,
            Textarea => SPECIAL | PRESERVE_WS,
            Iframe | Noembed | Noframes => SPECIAL | RAW_SERIALIZE,
            Script | Style | Xmp => SPECIAL | RAW_SERIALIZE | PRESERVE_WS,
            Plaintext => SPECIAL | RAW_SERIALIZE | PRESERVE_WS | P_CLOSER,
            Ruby | Span | Sub | Sup | Var => FOREIGN_BREAKOUT,
            _ => 0,
        }
    }

    flag_preds!(
        is_void => VOID,
        is_formatting => FORMATTING,
        is_special_html => SPECIAL,
        is_heading => HEADING,
        is_raw_serialize => RAW_SERIALIZE,
        preserves_ws => PRESERVE_WS,
    );

    /// Returns `true` for HTML5 void elements plus obsolete void-serialized elements
    /// (`basefont`, `bgsound`, `frame`, `keygen`, `param`) per WHATWG §13.3.
    #[inline]
    pub(crate) const fn is_serialize_void(self) -> bool {
        use TagAtom::*;
        self.is_void() || matches!(self, Basefont | Bgsound | Frame | Keygen | Param)
    }

    /// Returns `true` for block/structural/head HTML elements where pretty-printer newlines
    /// between siblings do not introduce rendered inline whitespace.
    #[inline]
    pub(crate) const fn is_pretty_block(self) -> bool {
        use TagAtom::*;
        (self.is_special_html()
            && !matches!(
                self,
                Applet
                    | Area
                    | Br
                    | Button
                    | Embed
                    | Iframe
                    | Img
                    | Input
                    | Keygen
                    | Marquee
                    | Object
                    | Param
                    | Source
                    | Textarea
                    | Track
                    | Wbr
            ))
            || matches!(self, Optgroup | Option)
    }
}

/// Returns `true` if `tag` is an HTML5 void element name (ASCII case-insensitive).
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

/// Returns `true` if `(ns, atom)` is a WHATWG special element in the foreign namespaces.
#[inline]
pub(crate) const fn is_special_foreign(ns: Namespace, atom: TagAtom) -> bool {
    match ns {
        Namespace::Html => false,
        Namespace::MathMl => {
            is_mathml_text_integration_point(ns, atom) || matches!(atom, TagAtom::AnnotationXml)
        }
        Namespace::Svg => matches!(
            atom,
            TagAtom::ForeignObject | TagAtom::Desc | TagAtom::Title
        ),
    }
}

const SVG_TAGS: &str = "\
altGlyph altGlyphDef altGlyphItem animateColor animateMotion animateTransform clipPath \
feBlend feColorMatrix feComponentTransfer feComposite feConvolveMatrix feDiffuseLighting \
feDisplacementMap feDistantLight feDropShadow feFlood feFuncA feFuncB feFuncG feFuncR \
feGaussianBlur feImage feMerge feMergeNode feMorphology feOffset fePointLight \
feSpecularLighting feSpotLight feTile feTurbulence foreignObject glyphRef \
linearGradient radialGradient textPath";

const SVG_ATTRS: &str = "\
attributeName attributeType baseFrequency baseProfile calcMode clipPathUnits diffuseConstant \
edgeMode filterUnits glyphRef gradientTransform gradientUnits kernelMatrix kernelUnitLength \
keyPoints keySplines keyTimes lengthAdjust limitingConeAngle markerHeight markerUnits \
markerWidth maskContentUnits maskUnits numOctaves pathLength patternContentUnits \
patternTransform patternUnits pointsAtX pointsAtY pointsAtZ preserveAlpha preserveAspectRatio \
primitiveUnits refX refY repeatCount repeatDur requiredExtensions requiredFeatures \
specularConstant specularExponent spreadMethod startOffset stdDeviation stitchTiles \
surfaceScale systemLanguage tableValues targetX targetY textLength viewBox viewTarget \
xChannelSelector yChannelSelector zoomAndPan";

#[inline]
fn lookup_ci(list: &'static str, lower: &[u8]) -> Option<&'static str> {
    list.split(' ')
        .find(|s| s.as_bytes().eq_ignore_ascii_case(lower))
}

/// Adjusts an ASCII-lowercased SVG element name to its canonical camelCase form per WHATWG 13.2.6.5.
#[inline]
pub(crate) fn adjust_svg_tag_name(lower: &[u8]) -> Option<&'static str> {
    lookup_ci(SVG_TAGS, lower)
}

/// Adjusts an ASCII-lowercased SVG attribute name to its canonical camelCase form per WHATWG 13.2.6.5.
#[inline]
pub(crate) fn adjust_svg_attr_name(lower: &[u8]) -> Option<&'static str> {
    lookup_ci(SVG_ATTRS, lower)
}

/// Adjusts an ASCII-lowercased MathML attribute name per WHATWG 13.2.6.5.
#[inline]
pub(crate) fn adjust_mathml_attr_name(lower: &[u8]) -> Option<&'static str> {
    (lower == b"definitionurl").then_some("definitionURL")
}

/// Adjusts foreign XML/XLink/XMLNS attributes per WHATWG 13.2.6.5.
pub(crate) fn adjust_foreign_attr(lower: &[u8]) -> Option<(&'static str, AttrNs)> {
    const TABLE: &[(&str, AttrNs)] = &[
        ("xlink:actuate", AttrNs::Xlink),
        ("xlink:arcrole", AttrNs::Xlink),
        ("xlink:href", AttrNs::Xlink),
        ("xlink:role", AttrNs::Xlink),
        ("xlink:show", AttrNs::Xlink),
        ("xlink:title", AttrNs::Xlink),
        ("xlink:type", AttrNs::Xlink),
        ("xml:lang", AttrNs::Xml),
        ("xml:space", AttrNs::Xml),
        ("xmlns", AttrNs::Xmlns),
        ("xmlns:xlink", AttrNs::Xmlns),
    ];
    TABLE.iter().find(|&&(k, _)| k.as_bytes() == lower).copied()
}
