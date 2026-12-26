# Expressions, Types, Pipes, Closures, Modules & Embeds

## Comments, Identifiers & Keywords

- Line comments start with `#`.
- **Hard keywords** (reserved in expression position, permitted after `.` and as object/shape keys):
  `absent`, `and`, `def`, `elif`, `else`, `false`, `for`, `group`, `if`, `in`, `input`, `is`, `let`, `match`, `not`, `null`, `or`, `same`, `then`, `true`, `where`, `with`, `yield`.
- **Contextual keywords** (clause heads, declarations, update/check/window verbs):
  `order`, `limit`, `offset`, `by`, `into`, `on`, `before`, `after`, `join`, `left_join`, `right_join`, `full_join`, `semi_join`, `anti_join`, `shape`, `source`, `import`, `include`, `as`, `update`, `check`, `nulls`, `asc`, `desc`, `from`, `to`, `set`, `drop`, `rename`, `insert`, `append`, `prepend`, `move`, `merge`, `assert`, `warn`, `over`, `partition`, `rows`, `range`, `groups`, `between`, `unbounded`, `preceding`, `following`, `current`, `row`, `exclude`, `ties`, `no`, `others`, `ignore`, `respect`, `rollup`, `cube`, `grouping_sets`.

Predefined root bindings in scope:

- `input`: Current input document or table (`Value`).
- `inputs`: Streamed sequence of all input items (`Sequence`, without requiring `-s`).
- `args`: Caller-supplied arguments object.
- `sources`: Bound named external sources.

## Literals & Data Construction

- **Scalars:** `null`, `absent`, `true`, `false`, integers (`42`, `-7`, arbitrary-precision `BigInt`), floats (`3.14`, `1e-5`), single- or double-quoted strings (`"hi"`, `'hi'`), and interpolated format strings (`f"hello {user.name}"`, `f'id={id}'`).
- **Arrays & spreads:** `[1, 2, ...more]`
- **Objects, computed keys, shorthands & spreads:** `{ a: 1, b, [dyn_key]: 2, ...base }`

## Navigation, Optional Chaining & Operators

- **Field & index access:** `x.name`, `x?.name` (returns `absent` if missing/null), `x[0]`, `x?[0]`, slices `x[1:4]`, `x?[1:]`, and project-all `x[*]`.
- **Semantic facts & markup attributes:** `x.@comment`, `x.&href`, and `x with { @comment: "note", &id: "1" }` (see [Update & Facts](update-and-facts.md)).
- **Arithmetic:** `+`, `-`, `*`, `/`, `%`, unary `-`.
- **Comparison & membership:** `==`, `!=`, `<`, `<=`, `>`, `>=`, `in`, `not in`, `same` (fact-sensitive equality), `is` (type/pattern test). Plain `==` / `!=` compares semantic values only and never forces loading format facts.
- **Logic & coalescing:** `not`, `and`, `or`, `??` (coalesces `null` and `absent`).
- **Conditionals:** `if cond then a elif cond2 then b else c` (`else` optional; yields `absent` when omitted and no branch matches).

## Pipes (`|`)

`sq` uses single-bar `|` for left-to-right pipeline composition (note: `|>` is explicitly rejected with a syntax error so pipelines stay uniform):

```sq
input.users
  | sort(u -> u.score)
  | reverse()
```

The static category checker distinguishes **`Value`** from **`Sequence`** expressions. Sequence-consuming builtins (`count`, `sum`, `avg`, `sort`, `distinct`, `collect`, etc.) consume the upstream sequence as a whole; value functions map naturally or compose with explicit arguments.

## Functions (`def`), Recursion & Closures

Define named functions (optionally typed) with `def`, including bounded recursion (bounded by `max_call_depth = 256` and `max_steps = 10_000_000`):

```sq
def fact(n: int): int =
  if n <= 1 then 1 else n * fact(n - 1)

fact(6)
```

Arrow closures use `param -> body` or `(a, b) -> body`:

```sq
let double = x -> x * 2
let add = (a, b) -> a + b
add(double(3), 4)
```

Local bindings use `let pat[: Type] = expr` with destructuring patterns (object, array, rest `...rest`, wildcard `_`).

## Pattern Matching & Pattern Literals (`match`, `~r`, `~g`, `~p`, `~peg`)

`match` supports literals, `absent`, wildcards `_`, bindings, array/object destructuring with `...rest`, alternation `p1 | p2`, optional guards (`if cond`), and first-class pattern literals:

- `~r/pattern/flags`: Regular expression (with named captures `(?<name>...)` and typed captures).
- `~g/glob/`: Glob pattern.
- `~p{...}`: Structural pattern literal.
- `~peg{...}`: Cut-bounded Parsing Expression Grammar (`PEG`) literal for structured parsing of log lines and semi-structured text.

```sq
match input.event {
  { kind: "error", code, msg } if code >= 500 -> f"fatal {code}: {msg}",
  { kind: "error", msg } -> f"err: {msg}",
  _ -> "ok"
}
```

## Modules (`import`, `include`, `std/*`)

- **Namespaced import:** `import "helpers.sq" as h` (calls `h.fn(...)`).
- **Standard library modules:** `import "std/encode" as enc`, `import "std/crypto" as crypto`, `import "std/stats" as stats`, `import "std/net" as net` (see [Builtins](builtins.md)).
- **Flat include:** `include "shared.sq"`.
- Module resolution uses the caller-supplied `ModuleLoader` (`search_paths`, zero ambient filesystem access in library builds), validates relative paths against traversal, and enforces `MAX_IMPORT_DEPTH = 64` and cycle detection.

## Cross-Language Embeds (`~lang{...}`)

Invoke any of `stury`'s other query languages inline using `~lang[(target)][:mode][#...]{...}[#...]`:

- Supported tags: `~jq{...}`, `~sql{...}`, `~jsonpath{...}`, `~xpath{...}`, `~css{...}`, `~peg{...}`.
- Optional `(target)` overrides the subject (defaults to `input`).
- Optional raw hash delimiters (`~jq#{ .a | "{" }#`) allow unbalanced braces inside the embedded query.
- Optional `:mode` selects how multi-value results are bridged back into `sq`.

```sq
let names = ~jsonpath(input){$.items[*].name}
let links = ~css(input.html){a.external}
let parsed = ~jq(input){.records | map({id, score})}
```
