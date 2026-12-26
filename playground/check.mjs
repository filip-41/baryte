// Runs every example of the playground under Node through its scripts and WASI Wasm module,
// verifying asset wiring, WASI import coverage, and that every example command succeeds as expected.
//
//   node playground/check.mjs                # checks playground/ directly (finds built stury.wasm)
//   node playground/check.mjs dist/playground # checks a versioned Pages bundle

import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const root = path.resolve(process.argv[2] ?? 'playground');
const indexHtml = fs.readFileSync(path.join(root, 'index.html'), 'utf8');

// Supports both direct `playground/` (with `wasi.js` beside `index.html`) and a Pages bundle
// where all versioned assets sit inside one content-hashed subdirectory beside `index.html`.
let dir = root;
if (!fs.existsSync(path.join(root, 'wasi.js'))) {
  const subdirs = fs
    .readdirSync(root, { withFileTypes: true })
    .filter((entry) => entry.isDirectory());
  if (subdirs.length !== 1) {
    throw new Error(`${root} should hold one versioned asset directory beside index.html, found ${subdirs.length}`);
  }
  dir = path.join(root, subdirs[0].name);
  if (
    !indexHtml.includes(`src="${subdirs[0].name}/playground.js"`) ||
    !indexHtml.includes(`href="${subdirs[0].name}/playground.css"`)
  ) {
    throw new Error('index.html does not load the scripts and styles of the built directory');
  }
} else if (!indexHtml.includes('src="playground.js"') || !indexHtml.includes('href="playground.css"')) {
  throw new Error('index.html does not reference playground.js and playground.css');
}

function findWasm() {
  const candidates = [
    process.env.STURY_WASM,
    path.join(dir, 'stury.wasm'),
    path.resolve('target/wasm32-wasip1/release-cli/stury.wasm'),
    path.resolve('target/wasm32-wasip1/release/stury.wasm'),
  ].filter(Boolean);
  for (const p of candidates) {
    if (fs.existsSync(p)) return p;
  }
  throw new Error(
    `stury.wasm not found; build with 'cargo build --target wasm32-wasip1 --bin stury --profile release-cli' or set STURY_WASM`,
  );
}

const wasmPath = findWasm();
const { createHost, Tree } = await import(pathToFileURL(path.join(dir, 'wasi.js')));
const { execute } = await import(pathToFileURL(path.join(dir, 'shell.js')));
const { EXAMPLES } = await import(pathToFileURL(path.join(dir, 'examples.js')));
const module = new WebAssembly.Module(fs.readFileSync(wasmPath));

const hostImports = new Set(Object.keys(createHost({ args: [], tree: new Tree() }).imports));
const missing = WebAssembly.Module.imports(module)
  .filter((imp) => imp.module !== 'wasi_snapshot_preview1' || !hostImports.has(imp.name))
  .map((imp) => `${imp.module}.${imp.name}`);
if (missing.length > 0) throw new Error(`stury.wasm imports unsupported host functions: ${missing.join(', ')}`);

// Exit 1 (failed check / diff) and exit 5 (bad record / parse error) are demonstrated on purpose.
const EXPECTED_EXITS = new Set([0, 1, 5]);
const problems = [];
let commands = 0;
for (const example of EXAMPLES) {
  const files = example.files.map((name) => [
    name,
    new Uint8Array(fs.readFileSync(path.join(dir, 'files', example.base ?? '', name))),
  ]);
  for (const result of execute(module, example.script, files).results) {
    if (result.kind === 'comment') continue;
    commands += 1;
    const where = `${example.id}, line ${result.line}`;
    if (result.kind === 'error') {
      problems.push(`${where}: ${result.message}`);
    } else if (result.fault) {
      problems.push(`${where}: ${result.fault}`);
    } else if (!EXPECTED_EXITS.has(result.exit)) {
      const stderr = result.chunks
        .filter((c) => c.fd === 2)
        .map((c) => new TextDecoder().decode(c.data))
        .join('')
        .trim();
      problems.push(`${where}: exit ${result.exit} from ${result.source}${stderr ? ` (${stderr})` : ''}`);
    }
  }
}

if (problems.length > 0) {
  console.error(problems.join('\n'));
  process.exit(1);
}
console.log(`${EXAMPLES.length} examples, ${commands} commands, all run (${path.relative(process.cwd(), wasmPath)})`);
