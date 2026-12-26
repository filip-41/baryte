# The playground (`playground/`)

A static page that runs the `stury` CLI directly in the browser via WASI (`wasm32-wasip1`).
[pages.yml](../.github/workflows/pages.yml) compiles `stury` to `wasm32-wasip1`, optimizes the module with `wasm-opt`,
runs `node playground/check.mjs`, and deploys a content-hashed bundle to GitHub Pages on pushes to `main`.

## Running locally

```sh
rustup target add wasm32-wasip1
cargo build --target wasm32-wasip1 --bin stury --profile release-cli
cp target/wasm32-wasip1/release-cli/stury.wasm playground/stury.wasm
node playground/check.mjs
python3 -m http.server 8000 -d playground
```

`playground/stury.wasm` is gitignored — do not commit compiled `.wasm` binaries. Serve `playground/` over HTTP rather
than `file://` so ES modules, `fetch()`, and Web Workers load. You can also pass a custom module path via `STURY_WASM`
when running `node playground/check.mjs`, or pass an assembled Pages directory (`node playground/check.mjs dist/playground`).

## Files

| File | Role |
| --- | --- |
| [index.html](index.html), [playground.css](playground.css) | Page markup and styles |
| [playground.js](playground.js) | File tabs, examples, output rendering, diffs, persistence, shared links, and run timeout |
| [worker.js](worker.js) | Web Worker running scripts off the main thread |
| [shell.js](shell.js) | Subset shell for the command box (`stury` and `cat`) |
| [wasi.js](wasi.js) | In-memory WASI preview1 host covering the imports `stury.wasm` requests |
| [examples.js](examples.js) | Sidebar examples backed by sample files in `playground/files/` |
| [check.mjs](check.mjs) | Node smoke test verifying WASI imports and running every example |

## Shell and limits

- Supports quotes, pipes, `&&`, `||`, `;`, `#` comments, `<`, `>`, `>>`, `2>`, `2>&1`, `/dev/null`, and globs (`*`,
  `?`, `[...]`). Unsupported shell syntax (`$VAR`, `$(...)`, `{a,b}`, `&`, `<<`, subshells) reports an explicit error.
- `#ex=ID` selects an example; `#z=...` encodes files and commands (capped at 1 MiB decompressed). Edits persist in
  `localStorage` per origin.
- Runs single-threaded (GitHub Pages does not send COOP/COEP headers), with no network and UTC as local time.
- Per-command timeout: 8 s (terminates and respawns the worker, preserving earlier results).
- Output caps: 2 MiB per command to screen, 4 MiB total displayed per run, 64 MiB for pipes and file redirects.
- Requires WebAssembly SIMD128 when built with `+simd128` (Chrome 91+, Firefox 89+, Safari 16.4+).
