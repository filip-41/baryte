# Structural Shapes & Declarative Validation (`shape` & `check`)

`sq` supports lightweight structural typing (`shape`, `input:`, `source`) and declarative multi-rule validation (`check { ... }`) that emits structured findings (`SqCheckResult`, `SqFinding`, `SqLoc`, `SqSeverity`) for both CLI reports (`--report json|sarif|github|gitlab|junit`) and library callers.

## Type Expressions (`TypeExpr`)

| Syntax | Meaning |
| --- | --- |
| `bool`, `int`, `float`, `number`, `string`, `bytes`, `date`, `time`, `datetime` | Primitive scalar types |
| `any`, `seq` | Dynamic value / sequence parameter |
| `[T]` | Homogeneous list of `T` |
| `{T}` | String-keyed map with values of type `T` |
| `{ a: int, b?: string }` / `{ a: int, ... }` | Inline closed or open (`...`) object type |
| `T?` | Nullable `T` (`T` or `null`) |
| `A \| B` | Union type |
| `ShapeName` / `alias.ShapeName` | Reference to a named `shape` declaration (local or imported) |

## Structural `shape` Declarations

Declare reusable record contracts with `shape`. Shapes are **closed by default** (enabling compile-time field-typo checking with `did_you_mean` suggestions); append `...` to declare an open shape that permits extra keys:

```sq
shape Endpoint {
  host: string,
  port: int,
  tls?: bool,
}

shape Config {
  service: string,
  endpoints: [Endpoint],
  ...
}

input: Config
```

When a program declares `shape` and `input:` with no query body (`ProgramBody::ShapeOnly`), compiling in check mode validates the input document against the declared shape automatically.

## Declarative `check { ... }` Blocks

`check { ... }` runs all assertions and warnings against `input` and collects every finding rather than stopping at the first failure:

```sq
shape Deploy {
  name: string,
  replicas: int,
  env: string,
  ports: [int],
}

input: Deploy

check {
  assert input.replicas >= 1 else "replicas must be at least 1"
  assert input.env in ["dev", "staging", "prod"] else f"unknown env: {input.env}"
  warn input.replicas >= 2 else "single replica provides no failover"

  for p in input.ports {
    assert on p: (p >= 1 and p <= 65535) else f"port {p} out of range"
  }
}
```

### Statements Inside `check`

- `let pat[: Type] = expr`: Local helper bindings.
- `where cond`: Guard skipping subsequent rules in the enclosing scope when false.
- `assert [on view:] cond [else message]`: Records an `SqSeverity::Error` finding when `cond` is false; optional `on view:` pins the diagnostic location (`SqLoc`) to a specific sub-node.
- `warn [on view:] cond [else message]`: Records an `SqSeverity::Warning` finding when `cond` is false (non-fatal unless treated as strict by caller).
- `for pat in source [where cond] { ... }`: Iterates rules over collections, preserving per-element paths and locations.

Under `SqWrapMode::Check` (e.g. `stury check --sq`), a bare `assert`/`warn`/`for` sequence or plain boolean expression wraps automatically into `check { ... }`.
