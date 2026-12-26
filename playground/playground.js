// The playground UI: editable file tabs, a command box, and output from stury running in a worker.

import { EXAMPLES } from './examples.js';
import { normalize } from './shell.js';

const RUN_LIMIT_MS = 8000;
const STUCK_MS = 400;
const RUN_DELAY_MS = 300;
const SAVE_DELAY_MS = 500;
const SCREEN_LIMIT = 2 << 20;
const SHOWN_LIMIT = 4 << 20;
const LINK_LIMIT = 1 << 20;
const LONG_LINK = 8000;
const MAX_FILES = 32;
const KEPT_EDITS = 24;
const STORE_KEY = 'stury-playground-2';
const DEFAULT_ORIGIN = `#ex=${EXAMPLES[0].id}`;

const EXIT_MEANING = {
  1: 'a check failed or the inputs differ',
  2: 'a usage or file error',
  3: 'the filter does not compile',
  4: 'no output',
  5: 'a parse or runtime error',
};

const $ = (id) => document.getElementById(id);
const ui = Object.fromEntries(
  ['example-select', 'example-list', 'tabs', 'add-file', 'rename-file',
    'remove-file', 'editor', 'gutter', 'script', 'script-lines', 'run', 'share', 'reset', 'timing', 'output',
    'toasts', 'announce'].map((id) => [id.replace(/-([a-z])/g, (_, c) => c.toUpperCase()), $(id)]),
);

const encoder = new TextEncoder();
const strictDecoder = new TextDecoder('utf-8', { fatal: true });

const state = { origin: '', files: [], active: 0, script: '' };
let baseline = { files: [], script: '' };
let engine = null;
let lastFiles = new Map();
let lastGutterLines = -1;

function h(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key === 'class') node.className = value;
    else if (key.startsWith('on')) node.addEventListener(key.slice(2), value);
    else if (value !== false && value != null) node.setAttribute(key, value === true ? '' : value);
  }
  node.append(...children);
  return node;
}

// ---------------------------------------------------------------------------------------------------------------
// Worker engine: one run at a time, newest request superseding any waiting one.

class Engine {
  constructor(module) {
    this.module = module;
    this.job = null;
    this.waiting = null;
    this.nextId = 1;
    this.spawnFails = 0;
    this.dead = false;
    this.spawn();
  }

  spawn() {
    this.dead = false;
    this.worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
    this.worker.onmessage = ({ data }) => this.receive(data);
    const onErr = (event) => {
      const msg = event.message || 'the worker stopped';
      this.spawnFails += 1;
      if (this.spawnFails >= 2) {
        this.dead = true;
        this.worker.terminate();
        if (this.job) this.finish({ failed: msg });
        if (this.waiting) {
          const w = this.waiting;
          this.waiting = null;
          w.resolve({ failed: msg });
        }
        showFailure(`The playground worker failed to start (${msg}).`, () => {
          this.spawnFails = 0;
          this.spawn();
          runNow();
        });
        return;
      }
      if (this.job) this.stop({ failed: msg });
      else {
        this.worker.terminate();
        this.spawn();
      }
    };
    this.worker.onerror = onErr;
    this.worker.onmessageerror = onErr;
    this.worker.postMessage({ type: 'init', module: this.module });
  }

  request(script, files) {
    return new Promise((resolve) => {
      if (this.dead) {
        this.spawnFails = 0;
        this.spawn();
      }
      const job = { script, sent: files, resolve, results: [], files: new Map(files), running: null };
      if (this.job === null) return this.start(job);
      this.waiting?.resolve({ superseded: true });
      this.waiting = job;
      if (performance.now() - this.job.began > STUCK_MS) this.stop({ superseded: true });
    });
  }

  start(job) {
    job.id = this.nextId++;
    job.began = performance.now();
    this.job = job;
    this.worker.postMessage({ type: 'run', id: job.id, script: job.script, files: job.sent, limits: { screen: SCREEN_LIMIT } });
    this.arm();
  }

  arm() {
    clearTimeout(this.job.timer);
    this.job.timer = setTimeout(() => this.stop({ stopped: this.job.running ?? {} }), RUN_LIMIT_MS);
  }

  receive(msg) {
    this.spawnFails = 0;
    const job = this.job;
    if (job === null || msg.id !== job.id) return;
    if (msg.type === 'begin') {
      job.running = { source: msg.source, line: msg.line };
      this.arm();
    } else if (msg.type === 'result') {
      job.running = null;
      job.results.push(msg.result);
      for (const [path, bytes] of msg.files) job.files.set(path, bytes);
      for (const path of msg.removed) job.files.delete(path);
    } else if (msg.type === 'done') {
      this.finish({});
    } else if (msg.type === 'failed') {
      this.finish({ failed: msg.message });
    }
  }

  stop(outcome) {
    this.worker.terminate();
    this.spawn();
    this.finish(outcome);
  }

  finish(outcome) {
    const job = this.job;
    clearTimeout(job.timer);
    this.job = null;
    job.resolve({ results: job.results, files: job.files, ...outcome });
    if (this.waiting) {
      const next = this.waiting;
      this.waiting = null;
      this.start(next);
    }
  }
}

async function loadModule() {
  const response = await fetch(new URL('stury.wasm', import.meta.url));
  if (!response.ok) throw new Error(`stury.wasm did not load (HTTP ${response.status})`);
  let compiling = true;
  let reader = null;
  if (typeof response.clone === 'function' && response.body) {
    const cloned = response.clone();
    reader = cloned.body.getReader();
    (async () => {
      let size = 0;
      try {
        while (compiling) {
          const { done, value } = await reader.read();
          if (done || !compiling) break;
          size += value.length;
          ui.timing.textContent = `Loading stury, ${(size / (1 << 20)).toFixed(1)} MB`;
        }
      } catch {
        // Progress tracking must never abort module compilation.
      }
    })();
  }
  try {
    // Pass the original fetch Response so the browser preserves its URL for Wasm code caching across reloads.
    return await WebAssembly.compileStreaming(response);
  } finally {
    compiling = false;
    reader?.cancel().catch(() => {});
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Execution and output rendering.

let runTimer = null;

function scheduleRun() {
  clearTimeout(runTimer);
  runTimer = setTimeout(runNow, RUN_DELAY_MS);
}

async function runNow(asked = false) {
  clearTimeout(runTimer);
  if (!engine) return;
  const files = state.files.map((f) => [f.name, encoder.encode(f.text)]);
  ui.timing.textContent = 'Running';
  const outcome = await engine.request(state.script, files);
  if (outcome.superseded) return;
  render(outcome, files);
  if (asked === true) {
    const nonZero = outcome.results.filter((r) => r.exit > 0 || r.kind === 'error').length;
    ui.announce.textContent = `${ui.timing.textContent}. ${nonZero} did not exit with 0.`;
  }
}

function render(outcome, sent) {
  lastFiles = outcome.files;
  const view = { left: SHOWN_LIMIT, known: new Set([...outcome.files.keys(), ...state.files.map((f) => f.name)]), link: null };
  const nodes = [];
  let commands = 0;
  let ms = 0;
  for (const r of outcome.results) {
    if (r.kind === 'comment') {
      if (r.text) nodes.push(h('p', { class: 'note' }, r.text));
      continue;
    }
    commands += 1;
    ms += r.ms ?? 0;
    nodes.push(renderRun(r, view));
  }
  if (outcome.stopped) {
    const text = `stopped after ${RUN_LIMIT_MS / 1000} seconds, and the commands after it did not run`;
    nodes.push(outcome.stopped.source
      ? renderRun({ kind: 'stopped', ...outcome.stopped, text: `playground: ${text}\n` }, view)
      : h('p', { class: 'empty' }, `The run was ${text}.`));
  } else if (outcome.failed) {
    nodes.push(h('p', { class: 'empty' }, `The run failed (${outcome.failed}).`));
  } else if (commands === 0) {
    nodes.push(h('p', { class: 'empty' }, 'Type a stury command in the Commands box.'));
  }

  const before = new Map(sent);
  const written = [...outcome.files].filter(([path, bytes]) => !sameBytes(before.get(path), bytes));
  if (written.length > 0) {
    nodes.push(
      h('h3', {}, 'Files written'),
      h('p', { class: 'tip' }, 'Every run starts from the files in the tabs, so what a command writes is listed here and the tab keeps its text.'),
      ...written.map(([path, bytes]) => renderWritten(path, before.get(path), bytes)),
    );
  }
  if (view.link !== null && !store.tips.positions) {
    nodes.unshift(h('p', { class: 'tip' }, `A position such as ${view.link} is a link to that place in the file.`));
  }

  ui.output.replaceChildren(...nodes);
  const count = `${commands} ${commands === 1 ? 'command' : 'commands'}`;
  ui.timing.textContent = outcome.stopped ? `${count}, then stopped` : commands === 0 ? '' : `${count}, ${ms.toFixed(1)} ms`;
}

function renderRun(r, view) {
  const out = h('pre', { class: 'out' });
  const meta = h('div', { class: 'meta' });
  if (r.kind === 'error' || r.kind === 'stopped') {
    out.append(h('span', { class: 'err' }, r.kind === 'error' ? `playground: ${r.message}\n` : r.text));
  } else {
    for (const chunk of r.chunks) {
      if (view.left <= 0) {
        out.append(h('span', { class: 'err' }, `playground: the rest is not shown, the page shows ${SHOWN_LIMIT >> 20} MiB of output for a run\n`));
        break;
      }
      view.left -= chunk.data.length;
      out.append(...renderChunk(chunk, view));
    }
    if (r.fault) out.append(h('span', { class: 'err' }, `playground: ${r.fault}\n`));
    const kind = r.fault || r.exit > 1 ? 'bad' : r.exit === 1 ? 'no' : 'zero';
    const meaning = r.fault ? null : EXIT_MEANING[r.exit];
    meta.append(h('span', { class: `exit ${kind}` }, `exit ${r.exit}`));
    if (meaning) meta.append(h('span', {}, meaning));
    meta.append(h('span', {}, `${r.ms.toFixed(1)} ms`), ...r.wrote.map((path) => h('span', {}, `wrote ${path}`)));
  }
  if (r.line) {
    meta.append(h('button', { class: 'line', type: 'button', title: 'Show this command', onclick: () => showCommand(r.line) }, `line ${r.line}`));
  }
  return h('div', { class: 'run' }, h('pre', { class: 'cmd' }, r.source), out, meta);
}

function decodeOrNull(bytes) {
  try {
    const text = strictDecoder.decode(bytes);
    return text.includes('\0') ? null : text;
  } catch {
    return null;
  }
}

function renderChunk(chunk, view) {
  const text = decodeOrNull(chunk.data);
  if (text === null) return [hexdump(chunk.data)];
  const nodes = renderAnsi(text, view);
  return chunk.fd === 2 ? [h('span', { class: 'err' }, ...nodes)] : nodes;
}

function renderAnsi(text, view) {
  const nodes = [];
  let classes = [];
  let at = 0;
  const flush = (end) => {
    if (end <= at) return;
    const parts = linkify(text.slice(at, end), view);
    if (classes.length === 0) nodes.push(...parts);
    else nodes.push(h('span', { class: classes.join(' ') }, ...parts));
  };
  for (const match of text.matchAll(/\x1b\[([0-9;]*)m/g)) {
    flush(match.index);
    at = match.index + match[0].length;
    for (const code of match[1].split(';').map(Number)) {
      if (code === 0) classes = [];
      else if (code === 1) classes = [...classes.filter((c) => c !== 'sgr-bold'), 'sgr-bold'];
      else if (code === 39) classes = classes.filter((c) => c === 'sgr-bold');
      else if ((code >= 30 && code <= 37) || (code >= 90 && code <= 97)) {
        classes = [...classes.filter((c) => c === 'sgr-bold'), `sgr-${code}`];
      }
    }
  }
  flush(text.length);
  return nodes;
}

// Scans for `:line:col` first then reads the file path backwards so long lines without positions stay linear.
function linkify(text, view) {
  const nodes = [];
  let at = 0;
  for (const match of text.matchAll(/:(\d+):(\d+)/g)) {
    let start = match.index;
    while (start > at && match.index - start < 255 && /[\w.\-/]/.test(text[start - 1])) start -= 1;
    const path = normalize(text.slice(start, match.index));
    if (!path || !view.known.has(path)) continue;
    if (start > at) nodes.push(text.slice(at, start));
    const shown = text.slice(start, match.index + match[0].length);
    view.link ??= shown;
    nodes.push(h('a', {
      class: 'loc',
      href: '#',
      title: 'Show in the file',
      onclick: (event) => {
        event.preventDefault();
        showLocation(path, Number(match[1]), Number(match[2]));
      },
    }, shown));
    at = match.index + match[0].length;
  }
  if (at < text.length) nodes.push(text.slice(at));
  return nodes;
}

function hexdump(bytes) {
  const shown = bytes.subarray(0, 256);
  const rows = [];
  for (let i = 0; i < shown.length; i += 16) {
    const row = shown.subarray(i, i + 16);
    const hex = [...row].map((b) => b.toString(16).padStart(2, '0')).join(' ');
    const ascii = [...row].map((b) => (b >= 32 && b < 127 ? String.fromCharCode(b) : '.')).join('');
    rows.push(`${i.toString(16).padStart(6, '0')}  ${hex.padEnd(47)}  ${ascii}`);
  }
  rows.push(`${bytes.length} bytes of binary output${bytes.length > shown.length ? ', the first 256 shown' : ''}`);
  return h('span', {}, rows.join('\n') + '\n');
}

function sameBytes(a, b) {
  if (!a || a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

function renderWritten(path, before, after) {
  const head = h('header', {}, h('b', {}, path), h('span', {}, before ? `changed, ${after.length} bytes` : `new file, ${after.length} bytes`));
  const box = h('div', { class: 'written' }, head);
  if (after.length > 256 * 1024) {
    box.append(h('div', { class: 'note' }, `File is ${(after.length / (1 << 20)).toFixed(2)} MB (preview skipped).`));
    return box;
  }
  const text = decodeOrNull(after);
  if (text === null) return box.append(h('pre', { class: 'diff' }, hexdump(after))), box;
  head.append(h('button', { class: 'ghost', type: 'button', onclick: () => adoptFile(path, text) }, before ? 'Apply to the tab' : 'Open as a tab'));
  const oldText = before ? decodeOrNull(before) : null;
  const rows = oldText === null ? splitLines(text).map((line) => ['same', line]) : diffLines(splitLines(oldText), splitLines(text));
  box.append(h('div', { class: 'diff' }, ...collapse(rows).map(([kind, line]) => h('div', { class: kind }, line || ' '))));
  return box;
}

function splitLines(text) {
  const lines = text.split('\n');
  if (lines[lines.length - 1] === '') lines.pop();
  return lines;
}

function diffLines(a, b) {
  if (a.length * b.length > 1_000_000) return b.map((line) => ['same', line]);
  const width = b.length + 1;
  const lcs = new Uint32Array((a.length + 1) * width);
  for (let i = a.length - 1; i >= 0; i--) {
    for (let j = b.length - 1; j >= 0; j--) {
      lcs[i * width + j] = a[i] === b[j] ? lcs[(i + 1) * width + j + 1] + 1 : Math.max(lcs[(i + 1) * width + j], lcs[i * width + j + 1]);
    }
  }
  const rows = [];
  let i = 0, j = 0;
  while (i < a.length && j < b.length) {
    if (a[i] === b[j]) rows.push(['same', a[i++]]), j += 1;
    else if (lcs[(i + 1) * width + j] >= lcs[i * width + j + 1]) rows.push(['del', a[i++]]);
    else rows.push(['add', b[j++]]);
  }
  while (i < a.length) rows.push(['del', a[i++]]);
  while (j < b.length) rows.push(['add', b[j++]]);
  return rows;
}

function collapse(rows) {
  if (rows.length <= 40 || rows.every(([kind]) => kind === 'same')) return rows.slice(0, 200);
  const keep = new Uint8Array(rows.length);
  rows.forEach(([kind], i) => {
    if (kind === 'same') return;
    for (let k = Math.max(0, i - 3); k <= Math.min(rows.length - 1, i + 3); k++) keep[k] = 1;
  });
  const out = [];
  for (let i = 0; i < rows.length; i++) {
    if (keep[i]) out.push(rows[i]);
    else if (out[out.length - 1]?.[0] !== 'gap') out.push(['gap', '⋯']);
  }
  return out;
}

function showCommand(line) {
  const lines = ui.script.value.split('\n');
  if (line > lines.length) return;
  const start = lines.slice(0, line - 1).reduce((n, text) => n + text.length + 1, 0);
  ui.script.focus();
  ui.script.setSelectionRange(start, start + lines[line - 1].length);
  const block = ui.scriptLines.children[line - 1];
  if (block) {
    ui.script.scrollTop = Math.max(0, block.offsetTop - ui.script.clientHeight / 3);
    ui.scriptLines.scrollTop = ui.script.scrollTop;
  }
}

// ---------------------------------------------------------------------------------------------------------------
// File tabs and editors: one textarea per file preserves undo history, caret, and scroll position.

const activeFile = () => state.files[state.active] ?? null;
const clashes = (a, b) => a === b || a.startsWith(`${b}/`) || b.startsWith(`${a}/`);

function makeArea(file) {
  const area = h('textarea', {
    class: 'file-text', spellcheck: 'false', autocomplete: 'off', autocapitalize: 'off', autocorrect: 'off', wrap: 'off',
  });
  area.value = file.text;
  area.addEventListener('input', () => {
    file.text = area.value;
    renderGutter();
    changed();
  });
  area.addEventListener('scroll', () => { ui.gutter.scrollTop = area.scrollTop; });
  area.addEventListener('keydown', runKey);
  return area;
}

function makeTab(file, index) {
  const selected = index === state.active;
  return h('button', {
    class: 'tab',
    type: 'button',
    role: 'tab',
    id: `tab-${index}`,
    'aria-selected': String(selected),
    tabindex: selected ? '0' : '-1',
    title: selected ? 'Double-click or press F2 to rename' : null,
    onclick: () => selectFile(index),
    ondblclick: () => renameFile(index),
    onkeydown: (event) => tabKey(event, index),
  }, file.name);
}

function renderTabs() {
  const refocus = ui.tabs.contains(document.activeElement);
  ui.tabs.replaceChildren(...state.files.map(makeTab));
  ui.renameFile.disabled = ui.removeFile.disabled = state.files.length === 0;
  ui.addFile.disabled = state.files.length >= MAX_FILES;
  if (refocus) ui.tabs.children[state.active]?.focus();
}

function tabKey(event, index) {
  const count = state.files.length;
  const to = { ArrowRight: (index + 1) % count, ArrowLeft: (index + count - 1) % count, Home: 0, End: count - 1 }[event.key];
  if (to !== undefined) selectFile(to);
  else if (event.key === 'F2') renameFile(index);
  else if (event.key === 'Delete') removeFile(index);
  else return;
  event.preventDefault();
}

function renderEditor() {
  const file = activeFile();
  for (const other of state.files) {
    other.area ??= makeArea(other);
    if (!other.area.isConnected) ui.editor.append(other.area);
    other.area.hidden = other !== file;
    other.area.setAttribute('aria-label', `Contents of ${other.name}`);
  }
  ui.editor.classList.toggle('none', file === null);
  if (file) ui.editor.setAttribute('aria-labelledby', `tab-${state.active}`);
  else ui.editor.removeAttribute('aria-labelledby');
  if (file?.scroll) [file.area.scrollTop, file.area.scrollLeft] = file.scroll;
  renderGutter();
}

function renderGutter() {
  const area = activeFile()?.area;
  const lines = area ? area.value.split('\n').length : 0;
  if (lines !== lastGutterLines) {
    lastGutterLines = lines;
    let text = '';
    for (let i = 1; i <= lines; i++) text += i + '\n';
    ui.gutter.textContent = text;
  }
  ui.gutter.scrollTop = area?.scrollTop ?? 0;
}

const SCRIPT_OP_RE = /&&|\|\||[12]>&[12]|[12]>>?|>>?|<|\||;/y;
const HIGHLIGHT_LIMIT = 50_000;

function highlightScriptLine(line, ctx) {
  if (!line) {
    ctx.cont = false;
    return ['\u200b'];
  }
  const out = [];
  let i = 0;
  let expectProg = ctx.inQuote === null && !ctx.cont;
  let atWordStart = !ctx.cont;
  ctx.cont = false;
  const push = (cls, text) => out.push(cls ? h('span', { class: cls }, text) : text);

  while (i < line.length) {
    if (ctx.inQuote !== null) {
      const q = ctx.inQuote;
      let k = i;
      while (k < line.length) {
        if (q === '"' && line[k] === '\\') k += 2;
        else if (line[k] === q) { k += 1; ctx.inQuote = null; break; }
        else k += 1;
      }
      push('tok-str', line.slice(i, k));
      i = k;
      expectProg = false;
      atWordStart = false;
      continue;
    }
    const ch = line[i];
    if (ch === ' ' || ch === '\t') {
      let k = i + 1;
      while (k < line.length && (line[k] === ' ' || line[k] === '\t')) k += 1;
      out.push(line.slice(i, k));
      i = k;
      atWordStart = true;
    } else if (ch === '#' && atWordStart) {
      push('tok-comment', line.slice(i));
      break;
    } else if (ch === '\\') {
      if (i + 1 === line.length) {
        push('tok-op', '\\');
        ctx.cont = true;
        break;
      }
      out.push(line.slice(i, i + 2));
      i += 2;
      expectProg = false;
      atWordStart = false;
    } else if (ch === "'" || ch === '"') {
      ctx.inQuote = ch;
      let k = i + 1;
      while (k < line.length) {
        if (ch === '"' && line[k] === '\\') k += 2;
        else if (line[k] === ch) { k += 1; ctx.inQuote = null; break; }
        else k += 1;
      }
      push('tok-str', line.slice(i, k));
      i = k;
      expectProg = false;
      atWordStart = false;
    } else {
      SCRIPT_OP_RE.lastIndex = i;
      const op = SCRIPT_OP_RE.exec(line);
      if (op) {
        push('tok-op', op[0]);
        i += op[0].length;
        expectProg = op[0] === '|' || op[0] === '&&' || op[0] === '||' || op[0] === ';';
        atWordStart = true;
        continue;
      }
      let k = i + 1;
      while (k < line.length && !/[\s'"\\|&;<>]/.test(line[k])) k += 1;
      const tok = line.slice(i, k);
      const cls = expectProg && (tok === 'stury' || tok === 'cat') ? 'tok-prog' : atWordStart && tok.startsWith('-') ? 'tok-flag' : null;
      push(cls, tok);
      i = k;
      expectProg = false;
      atWordStart = false;
    }
  }
  return out;
}

function renderScriptLines() {
  const value = ui.script.value;
  const lines = value.split('\n');
  if (value.length > HIGHLIGHT_LIMIT) {
    ui.scriptLines.replaceChildren(...lines.map((line) => h('div', {}, line || '\u200b')));
  } else {
    const ctx = { inQuote: null, cont: false };
    ui.scriptLines.replaceChildren(...lines.map((line) => h('div', {}, ...highlightScriptLine(line, ctx))));
  }
  ui.scriptLines.parentElement.style.setProperty('--digits', String(lines.length).length);
  ui.scriptLines.scrollTop = ui.script.scrollTop;
}

function selectFile(index) {
  const leaving = activeFile();
  if (leaving?.area) leaving.scroll = [leaving.area.scrollTop, leaving.area.scrollLeft];
  state.active = index;
  renderTabs();
  renderEditor();
}

function uniqueName(wanted, skip = null) {
  const taken = (name) => state.files.some((f) => f !== skip && clashes(f.name, name));
  if (!taken(wanted)) return wanted;
  const dot = wanted.lastIndexOf('.');
  const [stem, ext] = dot > 0 ? [wanted.slice(0, dot), wanted.slice(dot)] : [wanted, ''];
  for (let n = 2; ; n++) if (!taken(`${stem}-${n}${ext}`)) return `${stem}-${n}${ext}`;
}

function addFile() {
  if (state.files.length >= MAX_FILES) return;
  state.files.push({ name: uniqueName('new.json'), text: '' });
  selectFile(state.files.length - 1);
  renameFile(state.active);
  changed();
}

function removeFile(index) {
  const file = state.files[index];
  if (!file) return;
  state.files.splice(index, 1);
  file.area?.remove();
  if (index < state.active || state.active === state.files.length) state.active = Math.max(0, state.active - 1);
  renderTabs();
  renderEditor();
  changed();
  toast(`Removed ${file.name}`, 'Undo', () => {
    if (state.files.length >= MAX_FILES) return;
    const at = Math.min(index, state.files.length);
    state.files.splice(at, 0, { name: uniqueName(file.name), text: file.text });
    selectFile(at);
    changed();
  });
}

function renameFile(index) {
  const file = state.files[index];
  if (!file) return;
  selectFile(index);
  const input = h('input', { value: file.name, 'aria-label': 'File name', spellcheck: 'false', autocapitalize: 'off', autocorrect: 'off' });
  let done = false;
  // Replaces only this tab so a blur caused by clicking another tab still reaches that tab.
  const commit = (keep, byKey) => {
    if (done || !input.isConnected) return;
    done = true;
    const raw = input.value.trim();
    const name = normalize(raw);
    if (keep && raw && !name) {
      toast(`${raw} is not a valid file path here`);
    } else if (keep && name && name !== file.name) {
      if (state.files.some((f) => f !== file && clashes(f.name, name))) {
        toast(`${name} is the name of another file, or a folder of one`);
      } else {
        file.name = name;
        file.area?.setAttribute('aria-label', `Contents of ${name}`);
        changed();
      }
    }
    const tab = makeTab(file, state.files.indexOf(file));
    input.replaceWith(tab);
    if (byKey) tab.focus();
  };
  input.addEventListener('blur', () => commit(true, false));
  input.addEventListener('keydown', (event) => {
    if (event.key === 'Enter') commit(true, true);
    else if (event.key === 'Escape') commit(false, true);
  });
  ui.tabs.children[index].replaceWith(input);
  input.focus();
  input.select();
}

function adoptFile(path, text) {
  let index = state.files.findIndex((f) => f.name === path);
  if (index >= 0) {
    state.files[index].text = text;
    if (state.files[index].area) state.files[index].area.value = text;
  } else if (state.files.length >= MAX_FILES || state.files.some((f) => clashes(f.name, path))) {
    toast(`${path} cannot be opened beside the files in the tabs`);
    return -1;
  } else {
    state.files.push({ name: path, text });
    index = state.files.length - 1;
  }
  selectFile(index);
  changed();
  return index;
}

function showLocation(path, line, column) {
  if (!store.tips.positions) {
    store.tips.positions = true;
    persist();
  }
  let index = state.files.findIndex((f) => f.name === path);
  if (index < 0) {
    const text = lastFiles.has(path) ? decodeOrNull(lastFiles.get(path)) : null;
    if (text === null) return;
    index = adoptFile(path, text);
    if (index < 0) return;
  }
  selectFile(index);
  const area = state.files[index].area;
  const lines = area.value.split('\n');
  let offset = Math.max(0, column - 1);
  for (let i = 0; i < Math.min(line - 1, lines.length); i++) offset += lines[i].length + 1;
  area.focus();
  area.setSelectionRange(offset, Math.min(offset + 1, area.value.length));
  area.scrollTop = Math.max(0, (line - 1) * parseFloat(getComputedStyle(area).lineHeight) - area.clientHeight / 2);
  ui.gutter.scrollTop = area.scrollTop;
}

// ---------------------------------------------------------------------------------------------------------------
// Examples, persistence, and shared links.

const fileCache = new Map();

function fetchFile(name) {
  if (!fileCache.has(name)) {
    fileCache.set(name, fetch(new URL(`files/${name}`, import.meta.url)).then((r) => {
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      return r.text();
    }).catch((err) => {
      fileCache.delete(name);
      throw new Error(`The file ${name} of this example did not load (${err.message}).`);
    }));
  }
  return fileCache.get(name);
}

function renderExamples() {
  ui.exampleList.replaceChildren();
  ui.exampleSelect.replaceChildren(h('option', { value: '', id: 'shared-option' }, 'A shared link'));
  let group = null;
  let section = null;
  let optgroup = null;
  for (const example of EXAMPLES) {
    if (example.group !== group) {
      group = example.group;
      section = h('div', { class: 'ex-group' }, h('h3', {}, group));
      ui.exampleList.append(section);
      optgroup = h('optgroup', { label: group });
      ui.exampleSelect.append(optgroup);
    }
    section.append(h('a', { href: `#ex=${example.id}`, 'data-id': example.id }, example.title));
    optgroup.append(h('option', { value: example.id }, example.title));
  }
}

function markExample() {
  const id = state.origin.startsWith('#ex=') ? state.origin.slice(4) : '';
  for (const link of ui.exampleList.querySelectorAll('a')) {
    if (link.dataset.id === id) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  }
  $('shared-option').hidden = $('shared-option').disabled = id !== '';
  ui.exampleSelect.value = id;
}

function applyState(next) {
  for (const file of state.files) file.area?.remove();
  state.origin = next.origin;
  state.files = next.files.map(({ name, text }) => ({ name, text }));
  state.active = Math.min(next.active ?? 0, Math.max(0, state.files.length - 1));
  state.script = next.script;
  ui.script.value = state.script;
  ui.reset.disabled = !isDirty();
  renderScriptLines();
  renderTabs();
  renderEditor();
  markExample();
}

async function readOrigin(hash) {
  if (hash.startsWith('#z=')) return { origin: hash, ...(await unpack(hash.slice(3))) };
  const id = hash.startsWith('#ex=') ? hash.slice(4) : '';
  const example = EXAMPLES.find((e) => e.id === id) ?? EXAMPLES[0];
  const prefix = example.base ?? '';
  const texts = await Promise.all(example.files.map((name) => fetchFile(prefix + name)));
  return { origin: `#ex=${example.id}`, files: example.files.map((name, i) => ({ name, text: texts[i] })), script: example.script };
}

let opening = 0;

async function openOrigin(hash) {
  const turn = ++opening;
  let next;
  try {
    next = await readOrigin(hash);
  } catch (err) {
    if (turn !== opening) return;
    if (hash.startsWith('#z=')) {
      toast(err.message);
      await openOrigin(DEFAULT_ORIGIN);
    } else {
      showFailure(err.message, () => openOrigin(hash));
    }
    return;
  }
  if (turn !== opening) return;
  saveNow();
  baseline = next;
  applyState({ ...next, ...store.edits[editKey(next.origin)] });
  if (location.hash !== next.origin) {
    try { history.replaceState(null, '', next.origin); } catch {}
  }
  if (next.origin.length <= LONG_LINK) store.last = next.origin;
  persist();
  runNow();
}

function showFailure(message, retry) {
  const again = retry ? [' ', h('button', { class: 'ghost', type: 'button', onclick: retry }, 'Try again')] : [];
  ui.output.replaceChildren(h('p', { class: 'empty' }, message, ...again));
  ui.announce.textContent = message;
}

const store = (() => {
  try {
    const saved = JSON.parse(localStorage.getItem(STORE_KEY));
    if (saved && typeof saved.edits === 'object') return { last: saved.last ?? null, edits: saved.edits, tips: saved.tips ?? {} };
  } catch {}
  return { last: null, edits: {}, tips: {} };
})();
let saveTimer = null;
let saveRefused = false;

function editKey(origin) {
  if (!origin.startsWith('#z=')) return origin;
  let hash = 0x811c9dc5;
  for (let i = 0; i < origin.length; i++) hash = Math.imul(hash ^ origin.charCodeAt(i), 0x01000193);
  return `z:${(hash >>> 0).toString(16)}`;
}

const isDirty = () => state.script !== baseline.script
  || state.files.length !== baseline.files.length
  || state.files.some((f, i) => f.name !== baseline.files[i].name || f.text !== baseline.files[i].text);

function saveNow() {
  clearTimeout(saveTimer);
  if (state.origin === '') return;
  const key = editKey(state.origin);
  if (isDirty()) {
    store.edits[key] = {
      files: state.files.map(({ name, text }) => ({ name, text })),
      script: state.script,
      active: state.active,
      at: Date.now(),
    };
  } else {
    delete store.edits[key];
  }
  persist();
}

function persist() {
  const newest = Object.entries(store.edits).sort((a, b) => b[1].at - a[1].at);
  for (let keep = Math.min(newest.length, KEPT_EDITS); ; keep = Math.floor(keep / 2)) {
    store.edits = Object.fromEntries(newest.slice(0, keep));
    try {
      localStorage.setItem(STORE_KEY, JSON.stringify(store));
      return;
    } catch {
      if (keep === 0) break;
    }
  }
  if (!saveRefused) toast('This browser is not keeping your edits, so a reload starts from the example');
  saveRefused = true;
}

function changed() {
  ui.reset.disabled = !isDirty();
  clearTimeout(saveTimer);
  saveTimer = setTimeout(saveNow, SAVE_DELAY_MS);
  scheduleRun();
}

function reset() {
  applyState(baseline);
  saveNow();
  runNow();
}

function base64url(bytes) {
  let binary = '';
  for (let i = 0; i < bytes.length; i += 0x8000) binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(binary).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

function fromBase64url(text) {
  return Uint8Array.from(atob(text.replace(/-/g, '+').replace(/_/g, '/')), (ch) => ch.charCodeAt(0));
}

async function pipe(bytes, transform, limit = Infinity) {
  const reader = new Blob([bytes]).stream().pipeThrough(transform).getReader();
  const parts = [];
  let size = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    size += value.length;
    if (size > limit) {
      await reader.cancel();
      throw new RangeError('over the limit');
    }
    parts.push(value);
  }
  return new Uint8Array(await new Blob(parts).arrayBuffer());
}

async function makeLink() {
  const payload = { s: state.script, f: state.files.map((f) => [f.name, f.text]) };
  const packed = await pipe(encoder.encode(JSON.stringify(payload)), new CompressionStream('deflate-raw'));
  return `${location.origin}${location.pathname}#z=${base64url(packed)}`;
}

async function unpack(text) {
  let payload;
  try {
    payload = JSON.parse(new TextDecoder().decode(await pipe(fromBase64url(text), new DecompressionStream('deflate-raw'), LINK_LIMIT)));
  } catch (err) {
    if (err instanceof RangeError) throw new Error(`That link holds more than ${LINK_LIMIT >> 20} MB, which the playground does not open`);
    throw new Error('That link could not be read');
  }
  if (typeof payload?.s !== 'string' || !Array.isArray(payload.f)) throw new Error('That link could not be read');
  const files = [];
  for (const entry of payload.f.slice(0, MAX_FILES)) {
    if (!Array.isArray(entry) || typeof entry[0] !== 'string' || typeof entry[1] !== 'string') continue;
    const name = normalize(entry[0].slice(0, 200));
    if (name && !files.some((f) => clashes(f.name, name))) files.push({ name, text: entry[1] });
  }
  return { files, script: payload.s };
}

async function shareLink() {
  const link = makeLink();
  try {
    // Safari only allows clipboard writes initiated synchronously inside the click gesture.
    if (window.ClipboardItem && navigator.clipboard.write) {
      await navigator.clipboard.write([new ClipboardItem({ 'text/plain': link.then((url) => new Blob([url], { type: 'text/plain' })) })]);
    } else {
      await navigator.clipboard.writeText(await link);
    }
    const url = await link;
    toast(url.length > LONG_LINK ? `Link copied. It is ${url.length} characters long, and some apps cut a link of that length.` : 'Link copied');
  } catch {
    const field = h('input', { value: await link, readonly: true, 'aria-label': 'Link to these files and commands' });
    toast('Copy the link from here', 'Close', () => {}, field);
    field.focus();
    field.select();
  }
}

function toast(text, label = null, action = null, extra = null) {
  const node = h('div', { class: 'toast' }, text);
  if (extra) node.append(extra);
  const close = () => node.remove();
  if (label) node.append(h('button', { type: 'button', onclick: () => (close(), action()) }, label));
  ui.toasts.append(node);
  if (!extra) setTimeout(close, label ? 7000 : 2500);
}

// ---------------------------------------------------------------------------------------------------------------

function runKey(event) {
  if (event.key === 'Enter' && (event.metaKey || event.ctrlKey)) {
    event.preventDefault();
    runNow(true);
  }
}

function bind() {
  ui.script.addEventListener('input', () => {
    state.script = ui.script.value;
    renderScriptLines();
    changed();
  });
  ui.script.addEventListener('scroll', () => { ui.scriptLines.scrollTop = ui.script.scrollTop; });
  ui.script.addEventListener('keydown', runKey);
  ui.run.addEventListener('click', () => runNow(true));
  ui.share.addEventListener('click', shareLink);
  ui.reset.addEventListener('click', reset);
  ui.addFile.addEventListener('click', addFile);
  ui.renameFile.addEventListener('click', () => renameFile(state.active));
  ui.removeFile.addEventListener('click', () => removeFile(state.active));
  ui.exampleSelect.addEventListener('change', () => { if (ui.exampleSelect.value) location.hash = `#ex=${ui.exampleSelect.value}`; });
  window.addEventListener('hashchange', () => openOrigin(location.hash));
  window.addEventListener('pagehide', saveNow);
}

async function startEngine() {
  ui.timing.textContent = 'Loading stury';
  try {
    engine = new Engine(await loadModule());
    document.documentElement.dataset.ready = 'true';
    if (state.origin) runNow();
  } catch (err) {
    engine = null;
    ui.timing.textContent = 'Failed to load';
    showFailure(
      err instanceof WebAssembly.CompileError
        ? 'This browser cannot run stury. It needs WebAssembly SIMD, which Chrome 91, Firefox 89 and Safari 16.4 have.'
        : `stury did not load (${err.message ?? err}).`,
      err instanceof WebAssembly.CompileError ? null : startEngine,
    );
  }
}

renderExamples();
bind();
openOrigin(location.hash || store.last || DEFAULT_ORIGIN);
startEngine();
