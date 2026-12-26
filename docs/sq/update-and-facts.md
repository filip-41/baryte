# Lossless Document Updates (`update` / `doc update`) & Semantic Facts

`sq` provides declarative, snapshot-based lossless editing across every CST-backed format (`json`, `jsonc`, `json5`, `yaml`, `xml`, `toml`, `hcl`, `ini`, `dotenv`, `properties`, `lua`) as well as in-memory `doc update { ... }` expressions. Comments, key ordering, quote styles, indentation, CRLF endings, and UTF-8 BOM / UTF-16 encodings are preserved byte-for-byte on untargeted spans.

## Top-Level `update { ... }` vs Expression `doc update { ... }`

- **Top-level `update { ... }` (`SqProgramMode::Update`):** Mutates `input` losslessly via `CstTree` (`ops::edit::EditSession`). Static root `set input.<key> = <const>` programs on JSON and HCL take a zero-CST surgical fast path. Under `SqWrapMode::Edit` (e.g. `stury edit --sq`), bare update verbs wrap automatically into `update { ... }`.
- **Expression `doc update { ... }`:** Evaluates an update block against an expression `doc`, returning the updated value inside any normal `sq` query.

## Snapshot Semantics & 3-Pass Conflict Validation

All update verbs inside a block evaluate their right-hand expressions against an **immutable snapshot** of the document, recording ordered `UpdateIntent`s (`src/lang/sq/update.rs`):

1. **Pass 1:** Validates per-target uniqueness (e.g. rejects assigning or dropping the same path twice, rejects replacing or dropping the root document with `set`/`drop`, rejects duplicate inserted keys).
2. **Pass 2–3:** Validates cross-verb conflicts (such as mutating a descendant of a dropped or replaced subtree, or conflicting renames/moves on the same sibling).
3. **Deterministic phase ordering & atomic commit:** Validated intents are sorted into deterministic commit phases and applied atomically to `EditSession`. If any conflict is detected, zero bytes are modified.

`let` and `where` statements inside an update block must precede update verbs. `yield` is not permitted inside `update { ... }`.

## Update Verbs

| Verb | Syntax | Semantics |
| --- | --- | --- |
| `set` | `set target = expr` | Replaces value (or `.@fact` / `.&attr`) at `target`, autovivifying missing intermediate objects; errors if `expr` evaluates to `absent` |
| `set?` | `set? target = expr` | Like `set`, but silently skips the edit when `expr` evaluates to `absent` |
| `drop` | `drop target` | Deletes object member, array element, `.@fact`, or `.&attr` at `target` (skips missing targets) |
| `rename` | `rename target -> new_key` | Renames an existing object member key while keeping its value and trivia |
| `insert` | `insert key = expr before\|after anchor` | Inserts an object member immediately before or after sibling `anchor` |
| `insert` (array) | `insert expr before\|after anchor` | Inserts an array item immediately before or after sibling `anchor` |
| `move` | `move target before\|after anchor` | Reorders sibling `target` before or after sibling `anchor` in the same container |
| `append` | `append target = expr` | Appends `expr` to the end of the array at `target` |
| `prepend` | `prepend target = expr` | Prepends `expr` to the beginning of the array at `target` |
| `merge` | `merge target = obj_expr` | Shallow-merges entries of `obj_expr` into the object at `target` (root allowed) |
| `for` | `for pat in source [where cond] { ... }` | Applies nested update verbs over matched elements |

### Example

```sq
update {
  let next_port = input.server.port + 1
  where input.env == "staging"

  set input.server.port = next_port
  set? input.server.host = args?.host
  rename input.server.old_name -> service_name
  insert tls = true after input.server.port
  append input.server.hosts = "edge-3.internal"
  merge input.labels = { managed_by: "stury", tier: "web" }
  drop input.server.deprecated

  for item in input.pools where item.weight == 0 {
    drop item
  }
}
```

## Semantic Facts (`.@`) & Markup Attributes (`.&`)

`stury` represents format-native metadata (comments, YAML tags/anchors/styles, XML attributes/namespaces/PI/CDATA, CBOR tags, MessagePack ext types, HCL templates) in a sparse `TreeFacts` overlay rather than polluting semantic values:

- **Reading facts & attributes:**
  - `node.@comment`, `node.@tag`, `node.@style`, or `fact(node, "comment")`, `facts(node)`.
  - `elem.&id`, `elem.&href`, or `attr(elem, "href")` for XML/HTML attributes.
- **Attaching facts in expressions:**
  - `value with { @comment: "generated", &id: "item-1" }`
  - `copy_facts(dst, src)`
- **Updating facts in `update { ... }`:**
  - `set input.port.@comment = "HTTPS listener"`
  - `set input.link.&rel = "noopener"`
  - `drop input.link.&target`
- **Value equality (`==` / `!=`) vs fact-sensitive equality (`same`):**
  - `a == b` and `a != b` compare semantic values **only** and never trigger fact loading (`CompiledSq::uses_facts` stays `false`).
  - `a same b` compares both semantic values and attached semantic facts.
