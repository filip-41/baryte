# Builtin Functions & `std/*` Modules

This reference lists every builtin registered in `sq`'s compiler (`src/lang/sq/check.rs`). Builtins are partitioned into **sequence-consuming** functions (accepting a `Sequence` whole), **value** functions, **fact/attribute** functions, and optional namespaced `std/*` modules.

## Sequence & Aggregation Builtins

| Function | Arity | Category / Behavior |
| --- | :---: | --- |
| `count(seq)` | 1 | Count of items in `seq` |
| `sum(seq)` | 1 | Sum of numeric items |
| `avg(seq)` / `mean(seq)` | 1 | Arithmetic mean |
| `min(seq)`, `max(seq)` | 1 | Minimum / maximum value |
| `first(seq)`, `last(seq)` | 1 | First / last item (`absent` if empty) |
| `collect(seq)` | 1 | Materializes `seq` into an array |
| `any(seq)`, `all(seq)` | 1 | Boolean existential / universal fold |
| `distinct(seq)`, `dedup(seq)` | 1 | Distinct elements / adjacent deduplication |
| `count_distinct(seq)` | 1 | Exact distinct count |
| `approx_count_distinct(seq)` | 1 | `UltraLogLog` approximate distinct count |
| `reverse(seq)` | 1 | Reverses element order |
| `sort(seq[, key_fn])` | 1–2 | Stable sort, optionally by key closure |
| `flatten(seq[, depth])` | 1–2 | Flattens nested lists |
| `str_join(seq[, sep])` | 1–2 | Joins string sequence with separator |
| `from_members(seq)` | 1 | Reconstructs an object from `{ key, value }` members |
| `chunk(seq, n)` | 2 | Splits sequence into chunks of size `n` |
| `windows(seq, n)` | 2 | Sliding windows of width `n` |
| `unnest(seq, field)` | 2 | Unnests nested array field |
| `unsparsify(seq[, fill])` | 1–2 | Uniformly aligns sparse object rows |
| `union(a, b)`, `intersect(a, b)`, `except(a, b)` | 2 | Set operations on two sequences |
| `zip(s1, ...)` | 1–64 | Zips 1 to 64 sequences (returns `Sequence`) |
| `pivot(seq, row_k, col_k, val)` | 4 | Pivots long rows into wide table |
| `melt(seq, id_cols[, var_name[, val_name]])` | 2–4 | Unpivots wide columns into long rows |

### Statistical & Time-Series Sequence Builtins

| Function | Arity | Behavior |
| --- | :---: | --- |
| `median(seq)` | 1 | Exact median |
| `approx_median(seq)` | 1 | Approximate median (KLL sketch) |
| `percentile(seq, p)` | 2 | Exact percentile `p` in `[0, 1]` |
| `approx_quantile(seq, q)` | 2 | KLL approximate quantile `q` |
| `approx_quantile_rel(seq, q, alpha)` | 3 | DDSketch relative-error quantile |
| `variance(seq)`, `stddev(seq)` | 1 | Population variance / standard deviation |
| `sample_variance(seq)`, `sample_stddev(seq)` | 1 | Sample variance / standard deviation |
| `iqr(seq)`, `mad(seq)` | 1 | Interquartile range / median absolute deviation |
| `zscore(seq)`, `minmax_scale(seq)`, `fractions(seq)` | 1 | Standardized / min-max / share-of-total series |
| `summary(seq)` | 1 | Summary statistics object |
| `histogram(seq, bins)` | 2 | Fixed-bin histogram |
| `corr(a, b)`, `cov(a, b)`, `linreg(a, b)` | 2 | Pearson correlation, covariance, linear regression |
| `cumsum(seq)`, `cummin(seq)`, `cummax(seq)` | 1 | Running sum / min / max |
| `deltas(seq)`, `pct_change(seq)` | 1 | First differences / relative percent changes |
| `fill_forward(seq)`, `fill_backward(seq)` | 1 | Carry last/next non-null observation |
| `ewma(seq, alpha)`, `moving_avg(seq, width)` | 2 | Exponentially weighted / simple moving average |

## Value Builtins

### Strings & Regex

| Function | Arity | Behavior |
| --- | :---: | --- |
| `lower(s)`, `upper(s)` | 1 | Case conversion |
| `trim(s[, chars])`, `ltrim(s[, chars])`, `rtrim(s[, chars])` | 1–2 | Whitespace or character-set trimming |
| `clean_whitespace(s)` | 1 | Collapses internal whitespace and trims ends |
| `to_snake(s)`, `to_camel(s)`, `to_kebab(s)`, `to_pascal(s)` | 1 | Identifier case conversions |
| `byte_length(s)`, `codepoint_length(s)`, `grapheme_length(s)` | 1 | UTF-8 byte, Unicode scalar, and grapheme counts |
| `starts_with(s, p)`, `ends_with(s, p)`, `contains(s, p)` | 2 | Prefix, suffix, and substring checks |
| `split(s, sep[, limit])` | 2–3 | Splits string |
| `substr(s, start[, len])` | 2–3 | Substring extraction |
| `pad_left(s, width[, ch])`, `pad_right(s, width[, ch])` | 2–3 | String padding |
| `replace(s, from, to[, limit])` | 3–4 | Literal string replacement |
| `matches(val, pat)` | 2 | Tests value against pattern (`~r`, `~g`, `~p`, `~peg`) |
| `regex_match(s, pat[, flags])`, `regex_capture(s, pat[, flags])` | 2–3 | Regex test / capture groups |
| `regex_replace(s, pat, repl[, flags])`, `regex_replace_all(s, pat, repl[, flags])` | 3–4 | First / global regex replacement |
| `parse(s, pat[, fmt])`, `try_parse(s, pat[, fmt])` | 2–3 | Parses string using `~peg` / `~r` / format |
| `search(val, pat[, opts])` | 2–3 | Searches document recursively (returns `Sequence`) |
| `text(node)`, `raw(node)` | 1 | Markup text content / raw source spelling |

### Conversions, Math & Dates

| Function | Arity | Behavior |
| --- | :---: | --- |
| `to_string`, `try_string`, `to_int`, `try_int`, `to_float`, `try_float`, `to_number`, `try_number`, `to_bool`, `try_bool`, `to_date`, `try_date`, `to_datetime`, `try_datetime` | 1 | Strict (`to_*`) and fallible (`try_*` -> `absent`) coercions |
| `abs(x)`, `floor(x)`, `ceil(x)`, `trunc(x)`, `sqrt(x)`, `log(x)`, `log10(x)`, `log2(x)`, `exp(x)`, `sin(x)`, `cos(x)`, `tan(x)` | 1 | Mathematical functions |
| `round(x[, digits])`, `pow(x, y)`, `clamp(x, lo, hi)` | 1–2 / 2 / 3 | Rounding, exponentiation, clamping |
| `date_part(part, dt)` | 2 | Extracts calendar/clock component (`year`, `month`, `day`, etc.) |

### Collections, Introspection & Merging

| Function | Arity | Behavior |
| --- | :---: | --- |
| `keys(obj)`, `values(obj)`, `members(obj)` | 1 | Keys, values, or `[{key, value}]` entries |
| `type(v)`, `present(v)`, `is_empty(v)` | 1 | Dynamic type tag, presence (`not absent`), emptiness |
| `has(obj, key)`, `nullif(a, b)` | 2 | Key existence check, null-if-equal |
| `prune_nulls(v)`, `prune(v)` | 1 | Strips null / empty entries recursively |
| `deep_merge(a, b)`, `merge_patch(a, b)` | 2 | Recursive merge / RFC 7396 JSON Merge Patch |
| `loc([v])`, `source_format([v])` | 0–1 | Source span location / input `FormatId` name |

### Encoding, Hashing & Networking (Also Available via `std/*`)

All functions in the four built-in `std/*` modules can be called directly from the prelude or imported explicitly under a namespace:

- **`import "std/encode" as enc`:** `hex_encode`, `hex_decode`, `base32_encode`, `base32_decode`, `base58_encode`, `base58_decode`, `base64_encode`, `base64_decode`, `base64url_encode`, `base64url_decode`, `uri_encode`, `uri_decode`, `url_encode`, `url_decode`, `html_escape`.
- **`import "std/crypto" as crypto`:** `md5`, `sha1`, `sha256`, `sha512`, `hmac_sha256`, `hmac_sha512`, `crc32`, `fnv1a64`, `uuid_v7`.
- **`import "std/stats" as stats`:** `approx_count_distinct`, `approx_quantile`, `approx_median`, `approx_quantile_rel`, `mean`, `median`, `percentile`, `variance`, `stddev`, `sample_variance`, `sample_stddev`, `iqr`, `mad`, `corr`, `cov`, `linreg`, `zscore`, `minmax_scale`, `fractions`, `histogram`, `ewma`, `summary`.
- **`import "std/net" as net`:** `parse_url`, `parse_query_string`, `parse_query`, `parse_qs`, `parse_logfmt`, `ip_valid`, `ip_class`, `ip_canonical`, `ip_in_cidr`.

## Fact & Attribute Builtins (Sets `uses_facts = true`)

| Function | Arity | Behavior |
| --- | :---: | --- |
| `facts(v)` | 1 | Returns map of all semantic facts attached to `v` |
| `fact(v, name)` | 2 | Reads named semantic fact on `v` (same as `v.@name`) |
| `attr(v, name)` | 2 | Reads named markup attribute on `v` (same as `v.&name`) |
| `copy_facts(dst, src)` | 2 | Copies semantic facts from `src` onto `dst` |
