//! Lazy jq 1.8.2 standard prelude (`PRELUDE_DEFS`) and native builtin registry.
//!
//! Only prelude definitions transitively referenced by the user's query are parsed and compiled.

const NATIVE_BUILTINS: [&str; 4] = [
    "acos acosh add arrays ascii_downcase ascii_upcase asin asinh atan atanh base64url_decode base64url_encode booleans builtins cbrt ceil cos cosh debug empty erf erfc error exp exp10 exp2 explode expm1 fabs floor frexp fromjson fromrfc3339 gamma get_jq_origin get_prog_origin get_search_list gmtime halt have_decnum have_literal_numbers hex_decode hex_encode implode infinite input input_filename input_line_number inputs isinfinite isnan isnormal iterables j0 j1 keys keys_unsorted length lgamma lgamma_r localtime log log10 log1p log2 logb ltrim max md5 min mktime modf modulemeta nan nearbyint not now nulls numbers objects rint round rtrim scalars sha256 significand sin sinh sort sqrt stderr strings tan tanh tgamma tojson tonumber torfc3339 tostring trim trunc type unique utf8bytelength uuid_v4 uuid_v7 values y0 y1",
    "_flatten _group_by_impl _max_by_impl _min_by_impl _sort_by_impl _strindices _unique_by_impl bsearch contains delpaths endswith error format getpath halt_error has path range select split startswith strflocaltime strftime strptime",
    "atan2 copysign drem fdim fmax fmin fmod hypot jn ldexp nextafter nexttoward pow range remainder scalb scalbln setpath yn",
    "_match_impl fma range",
];

/// Lazy jq standard prelude definitions `(name, arity, src)`.
#[rustfmt::skip]
const PRELUDE_DEFS: &[(&str, u8, &str)] = &[
    ("map", 1, "def map(f): [.[] | f];"),
    ("map_values", 1, "def map_values(f): .[] |= f;"),
    ("recurse", 1, "def recurse(f): def r: ., (f | r); r;"),
    ("recurse", 0, "def recurse: recurse(.[]?);"),
    ("recurse", 2, "def recurse(f; cond): def r: ., (f | select(cond) | r); r;"),
    ("env", 0, "def env: $ENV;"),
    ("sort_by", 1, "def sort_by(f): _sort_by_impl(map([f]));"),
    ("group_by", 1, "def group_by(f): _group_by_impl(map([f]));"),
    ("unique_by", 1, "def unique_by(f): _unique_by_impl(map([f]));"),
    ("max_by", 1, "def max_by(f): _max_by_impl(map([f]));"),
    ("min_by", 1, "def min_by(f): _min_by_impl(map([f]));"),
    ("to_entries", 0, "def to_entries: [keys_unsorted[] as $k | {key: $k, value: .[$k]}];"),
    ("from_entries", 0, r#"def from_entries: add(.[] | { ((.key // .Key // .name // .Name) | if type == "string" then . else error("Cannot use \(type) (\(tojson)) as object key") end): if has("value") then .value else .Value end }) // {};"#),
    ("with_entries", 1, "def with_entries(f): to_entries | map(f) | from_entries;"),
    ("reverse", 0, "def reverse: [.[length - 1 - range(0; length)]];"),
    ("join", 1, r#"def join($x): reduce .[] as $i (null; (if .==null then "" else .+$x end) | . + ($i | if type=="boolean" or type=="number" then tostring end)) // "";"#),
    ("_flatten_any", 1, r#"def _flatten_any($x): reduce .[] as $i ([]; if $i | type == "array" and $x != 0 then . + ($i | _flatten_any($x - 1)) else . + [$i] end);"#),
    ("flatten", 1, r#"def flatten($x): if $x < 0 then error("flatten depth must not be negative") elif ($x | type) == "number" then _flatten($x) else _flatten_any($x) end;"#),
    ("flatten", 0, "def flatten: _flatten(-1);"),
    ("ltrimstr", 1, "def ltrimstr($left): if startswith($left) then .[$left | length:] end;"),
    ("rtrimstr", 1, "def rtrimstr($right): if endswith($right) then .[:length - ($right | length)] end;"),
    ("trimstr", 1, "def trimstr($x): ltrimstr($x) | rtrimstr($x);"),
    ("match", 2, "def match(re; mode): _match_impl(re; mode; false) | .[];"),
    ("match", 1, r#"def match($val): ($val|type) as $vt | if $vt == "string" then match($val; null) elif $vt == "array" and ($val | length) > 1 then match($val[0]; $val[1]) elif $vt == "array" and ($val | length) > 0 then match($val[0]; null) else error($vt + " not a string or array") end;"#),
    ("test", 2, "def test(re; mode): _match_impl(re; mode; true);"),
    ("test", 1, r#"def test($val): ($val|type) as $vt | if $vt == "string" then test($val; null) elif $vt == "array" and ($val | length) > 1 then test($val[0]; $val[1]) elif $vt == "array" and ($val | length) > 0 then test($val[0]; null) else error($vt + " not a string or array") end;"#),
    ("capture", 2, "def capture(re; mods): match(re; mods) | reduce (.captures | .[] | select(.name != null) | { (.name) : .string }) as $pair ({}; . + $pair);"),
    ("capture", 1, r#"def capture($val): ($val|type) as $vt | if $vt == "string" then capture($val; null) elif $vt == "array" and ($val | length) > 1 then capture($val[0]; $val[1]) elif $vt == "array" and ($val | length) > 0 then capture($val[0]; null) else error($vt + " not a string or array") end;"#),
    ("scan", 2, r#"def scan($re; $flags): match($re; "g" + $flags) | if (.captures|length > 0) then [ .captures | .[] | .string ] else .string end;"#),
    ("scan", 1, "def scan($re): scan($re; null);"),
    ("splits", 2, r#"def splits($re; $flags): .[foreach (match($re; $flags+"g"), null) as {$offset, $length} (null; {start: .next, end: $offset, next: ($offset+$length)})];"#),
    ("splits", 1, "def splits($re): splits($re; null);"),
    ("split", 2, "def split($re; $flags): [ splits($re; $flags) ];"),
    ("sub", 3, r#"def sub($re; s; $flags): . as $in | (reduce match($re; $flags) as $edit ({result: [], previous: 0}; $in[ .previous: ($edit | .offset) ] as $gap | [reduce ( $edit | .captures | .[] | select(.name != null) | { (.name) : .string } ) as $pair ({}; . + $pair) | s ] as $inserts | reduce range(0; $inserts|length) as $ix (.; .result[$ix] += $gap + $inserts[$ix]) | .previous = ($edit | .offset + .length ) ) | .result[] + $in[.previous:] ) // $in;"#),
    ("sub", 2, r#"def sub($re; s): sub($re; s; "");"#),
    ("gsub", 3, r#"def gsub($re; s; flags): sub($re; s; flags + "g");"#),
    ("gsub", 2, r#"def gsub($re; s): sub($re; s; "g");"#),
    ("tostream", 0, "def tostream: path(def r: (.[]?|r), .; r) as $p | getpath($p) | reduce path(.[]?) as $q ([$p, .]; [$p+$q]);"),
    ("fromstream", 1, r#"def fromstream(f): { x: null, e: false } as $init | foreach f as $i ($init; if .e then $init else . end | if $i | length == 2 then setpath(["e"]; $i[0] | length == 0) | setpath(["x"] + $i[0]; $i[1]) else setpath(["e"]; $i[0] | length == 1) end; if .e then .x else empty end);"#),
    ("truncate_stream", 1, "def truncate_stream(stream): . as $n | null | stream | . as $input | if (.[0] | length) > $n then setpath([0]; .[0][$n:]) else empty end;"),
    ("finites", 0, r#"def finites: select(type == "number" and (isinfinite | not));"#),
    ("isfinite", 0, r#"def isfinite: type == "number" and (isinfinite | not);"#),
    ("normals", 0, "def normals: select(isnormal);"),
    ("add", 1, "def add(f): reduce f as $x (null; . + $x);"),
    ("del", 1, "def del(f): delpaths([path(f)]);"),
    ("paths", 0, "def paths: path(recurse) | select(length > 0);"),
    ("paths", 1, "def paths(node_filter): path(recurse | select(node_filter)) | select(length > 0);"),
    ("pick", 1, "def pick(pathexps): . as $top | reduce path(pathexps) as $p (null; setpath($p; $top | getpath($p)));"),
    ("walk", 1, r#"def walk(f): def w: if type == "object" then map_values(w) elif type == "array" then map(w) else . end | f; w;"#),
    ("first", 0, "def first: .[0];"),
    ("first", 1, "def first(g): label $out | g | ., break $out;"),
    ("last", 0, "def last: .[-1];"),
    ("last", 1, "def last(g): reduce g as $item ([]; [$item]) | if length == 0 then empty else .[0] end;"),
    ("isempty", 1, "def isempty(g): label $out | (g | false, break $out), true;"),
    ("limit", 2, r#"def limit($n; g): if ($n | type) != "number" then error("limit count must be a number") elif $n > 0 then label $out | foreach g as $item ($n; . - 1; $item, if . <= 0 then break $out else empty end) elif $n == 0 then empty else error("limit doesn't support negative count") end;"#),
    ("skip", 2, r#"def skip($n; g): if ($n | type) != "number" then error("skip count must be a number") elif $n > 0 then foreach g as $item ($n; . - 1; if . < 0 then $item else empty end) elif $n == 0 then g else error("skip doesn't support negative count") end;"#),
    ("nth", 1, "def nth($n): .[$n];"),
    ("nth", 2, r#"def nth($n; f): if $n < 0 then error("nth doesn't support negative indices") else first(skip($n; f)) end;"#),
    ("any", 2, "def any(generator; condition): isempty(generator | condition or empty) | not;"),
    ("all", 2, "def all(generator; condition): isempty(generator | condition and empty);"),
    ("any", 1, "def any(condition): any(.[]; condition);"),
    ("all", 1, "def all(condition): all(.[]; condition);"),
    ("any", 0, "def any: any(.);"),
    ("all", 0, "def all: all(.);"),
    ("in", 1, "def in(xs): . as $x | xs | has($x);"),
    ("inside", 1, "def inside(xs): . as $x | xs | contains($x);"),
    ("until", 2, "def until(cond; update): def _until: if cond then . else (update | _until) end; _until;"),
    ("while", 2, "def while(cond; update): def _while: if cond then ., (update | _while) else empty end; _while;"),
    ("repeat", 1, "def repeat(f): def _repeat: f, _repeat; _repeat;"),
    ("IN", 1, "def IN(s): any(s == .; .);"),
    ("IN", 2, "def IN(src; s): any(src == s; .);"),
    ("combinations", 0, "def combinations: if length == 0 then [] else .[0][] as $x | (.[1:] | combinations) as $w | [$x] + $w end;"),
    ("combinations", 1, "def combinations(n): . as $dot | [range(n) | $dot] | combinations;"),
    ("transpose", 0, "def transpose: [range(0; map(length) | max // 0) as $i | [.[][$i]]];"),
    ("indices", 1, r#"def indices($i): if type == "array" and ($i | type) == "array" then .[$i] elif type == "array" then .[[$i]] elif type == "string" and ($i | type) == "string" then _strindices($i) else .[$i] end;"#),
    ("index", 1, "def index($i): indices($i) | .[0];"),
    ("rindex", 1, "def rindex($i): indices($i) | .[-1:][0];"),
    ("debug", 1, "def debug(msg): (msg | debug | empty), .;"),
    ("halt_error", 0, "def halt_error: halt_error(5);"),
    ("todateiso8601", 0, r#"def todateiso8601: strftime("%Y-%m-%dT%H:%M:%SZ");"#),
    ("todate", 0, "def todate: todateiso8601;"),
    ("fromdateiso8601", 0, r#"def fromdateiso8601: strptime("%Y-%m-%dT%H:%M:%SZ") | mktime;"#),
    ("fromdate", 0, "def fromdate: fromdateiso8601;"),
    ("abs", 0, "def abs: if . < 0 then - . else . end;"),
    ("toboolean", 0, r#"def toboolean: if type == "boolean" then . elif . == "true" then true elif . == "false" then false else error("\(type) (\(tojson)) cannot be parsed as a boolean") end;"#),
    ("INDEX", 2, "def INDEX(stream; idx_expr): reduce stream as $row ({}; .[$row | idx_expr | tostring] = $row);"),
    ("INDEX", 1, "def INDEX(idx_expr): INDEX(.[]; idx_expr);"),
    ("JOIN", 2, "def JOIN($idx; idx_expr): [.[] | [., $idx[idx_expr]]];"),
    ("JOIN", 3, "def JOIN($idx; stream; idx_expr): stream | [., $idx[idx_expr]];"),
    ("JOIN", 4, "def JOIN($idx; stream; idx_expr; join_expr): stream | [., $idx[idx_expr]] | join_expr;"),
    ("avg", 0, "def avg: if length == 0 then null else add / length end;"),
    ("avg", 1, "def avg(f): map(f) | avg;"),
    ("quantile", 1, r#"def quantile($p): if length == 0 then null else sort | . as $s | (($s | length) - 1) * $p | (floor) as $lo | (ceil) as $hi | if $lo == $hi then $s[$lo] else $s[$lo] + ($s[$hi] - $s[$lo]) * (. - $lo) end end;"#),
    ("quantile", 2, "def quantile($p; f): map(f) | quantile($p);"),
    ("median", 0, "def median: quantile(0.5);"),
    ("median", 1, "def median(f): map(f) | median;"),
    ("variance", 0, "def variance: if length == 0 then null else avg as $m | map((. - $m) | . * .) | add / length end;"),
    ("variance", 1, "def variance(f): map(f) | variance;"),
    ("stddev", 0, "def stddev: variance | if . == null then null else sqrt end;"),
    ("stddev", 1, "def stddev(f): map(f) | stddev;"),
    ("frequency", 0, "def frequency: group_by(.) | map({value: .[0], count: length}) | sort_by(-.count);"),
    ("frequency", 1, "def frequency(f): map(f) | frequency;"),
    ("union", 1, "def union($b): (. + $b) | unique;"),
    ("intersect", 1, "def intersect($b): [unique[] | select(IN($b[]))];"),
    ("except", 1, "def except($b): [unique[] | select(IN($b[]) | not)];"),
    ("fill_forward", 0, r#"def fill_forward: reduce .[] as $x ({out: [], last: null}; if $x == null then .out += [.last] elif ($x | type) == "object" and (.last | type) == "object" then (.last as $l | $x | with_entries(if .value == null then .value = $l[.key] else . end)) as $m | {out: (.out + [$m]), last: $m} else {out: (.out + [$x]), last: $x} end) | .out;"#),
    ("melt", 3, r#"def melt($ids; $kname; $vname): [ .[] as $row | ($row | with_entries(select(.key | IN($ids[])))) as $base | ($row | to_entries[] | select(.key | IN($ids[]) | not)) | $base + {($kname): .key, ($vname): .value} ];"#),
    ("melt", 1, r#"def melt($ids): melt($ids; "variable"; "value");"#),
    ("pivot", 3, r#"def pivot($ids; $kcol; $vcol): (map(.[$kcol] | tostring) | unique) as $cols | group_by([.[$ids[]]]) | map( (.[0] | with_entries(select(.key | IN($ids[])))) + (reduce $cols[] as $c ({}; .[$c] = null)) + (reduce .[] as $r ({}; .[$r[$kcol] | tostring] = $r[$vcol])) );"#),
];

/// Returns `true` if `(name, arity)` is a known native builtin (not counting lazy prelude defs).
#[must_use]
pub(super) fn is_known_builtin(name: &str, arity: usize) -> bool {
    NATIVE_BUILTINS
        .get(arity)
        .is_some_and(|s| s.split(' ').any(|b| b == name))
}

/// Finds the source of a lazy prelude definition by `(name, arity)`.
pub(crate) fn find_prelude_def(name: &str, arity: usize) -> Option<&'static str> {
    let a = u8::try_from(arity).ok()?;
    PRELUDE_DEFS
        .iter()
        .find(|&&(n, ar, _)| ar == a && n == name)
        .map(|&(_, _, src)| src)
}

/// Special-form jq built-in functions handled directly in the compiler `(name, arity)`.
const SPECIAL_FORMS: &[(&str, usize)] = &[
    ("empty", 0),
    ("not", 0),
    ("error", 0),
    ("error", 1),
    ("halt", 0),
    ("halt_error", 1),
    ("path", 1),
    ("select", 1),
    ("getpath", 1),
    ("delpaths", 1),
    ("setpath", 2),
    ("map", 1),
    ("sort_by", 1),
    ("group_by", 1),
    ("unique_by", 1),
    ("min_by", 1),
    ("max_by", 1),
];

/// Collects all known public arities for `name` across native builtins, lazy prelude, and special
/// compiler forms (sorted and deduplicated).
pub(super) fn known_func_arities(name: &str, out: &mut alloc::vec::Vec<usize>) {
    for (ar, list) in NATIVE_BUILTINS.iter().enumerate() {
        if list.split(' ').any(|b| b == name) && !out.contains(&ar) {
            out.push(ar);
        }
    }
    for &(n, ar, _) in PRELUDE_DEFS {
        if n == name && !out.contains(&usize::from(ar)) {
            out.push(usize::from(ar));
        }
    }
    for &(n, ar) in SPECIAL_FORMS {
        if n == name && !out.contains(&ar) {
            out.push(ar);
        }
    }
    out.sort_unstable();
}

/// Iterates all public built-in and prelude function names (excluding internal `_`-prefixed helpers).
pub(super) fn all_public_func_names() -> impl Iterator<Item = &'static str> {
    NATIVE_BUILTINS
        .iter()
        .flat_map(|s| s.split(' '))
        .chain(PRELUDE_DEFS.iter().map(|&(n, _, _)| n))
        .chain(SPECIAL_FORMS.iter().map(|&(n, _)| n))
        .filter(|n| !n.is_empty() && !n.starts_with('_'))
}
