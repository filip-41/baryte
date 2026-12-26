# Stury Query (`sq`) Reference

`sq` is `stury`'s default query, declarative validation (`shape` + `check`), and lossless document-update (`update { ... }` / `doc update { ... }`) language.

Every `sq` program compiles through a single pure `#![no_std]` + `alloc` compiler (`src/lang/sq`) and executes on `stury`'s shared runtime with zero duplicate engine:

- **Vectorized relational fast path (`PlanArena`):** Eligible `for` / `group` / `join` / `over (...)` / `order by` / `limit` queries over tabular sources (CSV, Parquet, Arrow, NDJSON, `.sty`, `.dbsty/`, sheets) lower directly to `stury`'s push-based morsel engine.
- **Iterative bytecode VM (`JqVm`, `EvalDialect::Sq`):** Dynamic tree expressions, closures, bounded recursion, pattern matching, `check` rules, and `update` intent collection execute iteratively on `JqVm` with explicit `max_steps` (`10_000_000`), `max_call_depth` (`256`), and `max_mem_bytes` (`64 MiB`) budgets.
- **Lossless CST updates (`ops::edit`):** `update { ... }` and `doc update { ... }` collect snapshot intents, validate conflicts across 3 passes, and commit surgically through `CstTree` (with a zero-CST fast path for static root JSON/HCL `set` edits).

## Quick Tour

```sq
# Querying and transforming structured data
for item in input.orders where item.total >= 100 {
  order by item.total desc
  limit 10
  yield { id: item.id, customer: item.customer, total: item.total }
}
```

```sq
# Grouping and analytical windows
group r in input by region: r.region into rows {
  let rev = sum(for x in rows { yield x.amount })
  order by rev desc
  yield { region, revenue: rev, count: count(rows) }
}
```

```sq
# Lossless document update preserving comments & formatting
update {
  set input.server.port = 9090
  insert tls = true after input.server.port
  drop input.server.legacy_flag
}
```

## Reference Chapters

- [Expressions, Types, Pipes, Closures, Modules & Embeds](expressions.md)
- [Queries, Joins, Grouping (`rollup`/`cube`/`grouping_sets`) & Windows (`over`)](queries-and-joins.md)
- [Structural Shapes & Declarative Validation (`shape` & `check`)](shapes-and-check.md)
- [Lossless Document Updates (`update` / `doc update`) & Semantic Facts](update-and-facts.md)
- [Standard Library & Builtin Functions](builtins.md)

## Top-Level Execution Modes (`SqProgramMode`)

A `.sq` file or inline expression has one of three modes:

1. **`Query`:** Evaluates an expression and emits zero, one, or many values (top-level `absent` emits nothing).
2. **`Update`:** Explicit `update { ... }` block (or unwrapped update verbs when invoked under `SqWrapMode::Edit`, e.g., `stury edit --sq`).
3. **`Check`:** Explicit `check { ... }` block or shape-only program (or unwrapped `assert`/`warn`/`for`/bool expressions under `SqWrapMode::Check`, e.g., `stury check --sq`).
