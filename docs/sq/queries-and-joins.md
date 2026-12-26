# Queries, Joins, Grouping & Windows

`sq` provides composable relational query blocks (`for`, `group`, joins, and declarative `over (...)` windows) that lower directly to `stury`'s vectorized push morsel engine (`PlanArena`) when operating on tabular sources, and fall back seamlessly to `JqVm` for arbitrary nested JSON/YAML/XML trees.

## `for` Blocks

```sq
for pat in source [where cond] {
  [let pat[: Type] = expr]
  [where cond]
  [join | left_join | right_join | full_join | semi_join | anti_join pat in rhs on cond]
  [order by expr [asc | desc] [nulls first | nulls last], ...]
  [limit expr]
  [offset expr]
  yield expr | for ... | group ...
}
```

- `where` may appear in the header (`for r in input where r.active`) and/or inside the body after `let` or `join` clauses.
- `order by` supports multiple keys, `asc`/`desc`, and explicit `nulls first` / `nulls last`.
- `limit` + `order by` lowers to dynamic vectorized `TopK` pushdown on tabular sources.
- `yield` may emit a structured object (`yield { id: r.id, total: r.total }`) or a bare scalar (`yield r.id`).

## Joins

Six join kinds are supported directly inside `for` blocks:

| Keyword | Semantics |
| --- | --- |
| `join` | Inner join |
| `left_join` | Left outer join (unmatched right binding is `absent`/`null`) |
| `right_join` | Right outer join (unmatched left binding is `absent`/`null`) |
| `full_join` | Full outer join |
| `semi_join` | Left semi join (keep left rows with at least one match) |
| `anti_join` | Left anti join (keep left rows with no match) |

```sq
source users = "users.csv"

for o in input {
  left_join u in users on o.user_id == u.id
  where o.amount > 0
  order by o.amount desc
  yield { order_id: o.id, user: u?.name ?? "unknown", amount: o.amount }
}
```

## Grouping (`group`, `rollup`, `cube`, `grouping_sets`)

`group` partitions an input sequence into groups bound to `into <name>` (a `Sequence` of rows in that group):

```sq
group r in input by dept = r.dept, role = r.role into rows {
  where count(rows) >= 5
  order by dept asc
  yield {
    dept,
    role,
    headcount: count(rows),
    avg_salary: avg(for x in rows { yield x.salary })
  }
}
```

### Multi-Dimensional Grouping Extensions

`group` natively supports SQL-style OLAP grouping sets (capped at `MAX_CUBE_KEYS = 12` for `cube` to prevent combinatorial blowup):

```sq
# Hierarchical subtotals + grand total
group r in input by rollup(region = r.region, country = r.country) into rows {
  yield { region, country, total: sum(for x in rows { yield x.sales }) }
}

# Full power-set cross-tabulation
group r in input by cube(region = r.region, tier = r.tier) into rows {
  yield { region, tier, n: count(rows) }
}

# Explicit grouping sets
group r in input by grouping_sets((region = r.region), (tier = r.tier), ()) into rows {
  yield { region, tier, n: count(rows) }
}
```

## Declarative Windows (`over (...)`)

Analytical window functions use declarative SQL-style `over (...)` clauses directly inside `yield` / `let` expressions in `for` blocks:

```sq
for r in input {
  yield {
    dept: r.dept,
    emp: r.emp,
    salary: r.salary,
    rn: row_number() over (partition by r.dept order by r.salary desc),
    running_total: sum(r.salary) over (
      partition by r.dept
      order by r.hired_at asc
      rows between unbounded preceding and current row
    ),
    prev_salary: lag(r.salary, 1) over (partition by r.dept order by r.hired_at asc)
  }
}
```

### Supported Window Functions

- **Ranking & distribution:** `row_number()`, `rank()`, `dense_rank()`, `percent_rank()`, `cume_dist()`
- **Aggregates:** `count()`, `count(x)`, `sum(x)`, `avg(x)`, `min(x)`, `max(x)`
- **Value navigation:** `first_value(x)`, `last_value(x)`, `nth_value(x, n)`, `lag(x[, offset[, default]])`, `lead(x[, offset[, default]])`

### Window Modifiers & Frames

- **Null treatment:** `ignore nulls` / `respect nulls`
- **Frame units:** `rows`, `range`, `groups`
- **Frame bounds:** `unbounded preceding`, `<N> preceding`, `current row`, `<N> following`, `unbounded following` (both single-bound and `between <start> and <end>`)
- **Frame exclusion:** `exclude current row`, `exclude group`, `exclude ties`, `exclude no others`

On columnar tabular sources, `stury` coalesces compatible window specifications and executes sliding aggregates in `O(P log P)` using segment trees (`src/engine/window/segtree.rs`).

## Streaming Multi-Document `inputs`

When processing multi-document streams (NDJSON, RFC 7464, multi-doc YAML, CBOR, MessagePack), `inputs` exposes the sequence directly without buffering all documents under `-s`:

```sq
for doc in inputs where doc.level == "ERROR" {
  yield { ts: doc.ts, msg: doc.msg }
}
```
