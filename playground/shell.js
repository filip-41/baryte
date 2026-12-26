// Small subset shell for the command box: quotes, pipes, &&/||, stdin/stdout/stderr redirects, # comments,
// and globs. Only `stury` and `cat` exist; unsupported shell features report explicit errors.

import { concat, resolve, run, Tree } from './wasi.js';

const encoder = new TextEncoder();
const EMPTY = new Uint8Array(0);
const SCREEN_LIMIT = 2 << 20;
const CAPTURE_LIMIT = 64 << 20;

export const normalize = (path) => resolve('', path);
const literal = (word) => word.map((part) => part.text ?? part.glob).join('');

// Splits a script into comments, parsed commands, and errors, each carrying source text and starting line.
export function parse(text) {
  const items = [];
  let tokens = [];
  let word = null;
  let problem = null;
  let start = 0;
  let line = 1;
  let firstLine = 1;
  let i = 0;

  const open = () => {
    if (word === null) {
      if (tokens.length === 0) firstLine = line;
      word = { parts: [], bare: true };
    }
    return word;
  };
  const put = (ch) => {
    const parts = open().parts;
    const last = parts[parts.length - 1];
    if (last?.text !== undefined) last.text += ch;
    else parts.push({ text: ch });
  };
  const endWord = () => {
    if (word !== null) tokens.push({ word: word.parts });
    word = null;
  };
  const operator = (op) => {
    endWord();
    if (tokens.length === 0) firstLine = line;
    tokens.push(op);
  };
  const refuse = (message) => {
    if (tokens.length === 0 && word === null) firstLine = line;
    problem ??= message;
  };
  const endCommand = (end) => {
    endWord();
    const source = text.slice(start, end).trim();
    if (problem !== null) items.push({ kind: 'error', source, line: firstLine, message: problem });
    else if (tokens.length > 0) items.push(buildCommand(tokens, source, firstLine));
    tokens = [];
    problem = null;
    start = end + 1;
  };
  const isVar = (at) => /[A-Za-z_{(]/.test(text[at + 1] ?? '');
  const refuseVar = (at) => refuse(
    text[at + 1] === '('
      ? 'command substitution is not supported'
      : 'there are no shell variables here, so a filter that has $ needs single quotes',
  );

  while (i < text.length) {
    const ch = text[i];
    if (ch === '\\' && text[i + 1] === '\n') {
      line += 1;
      i += 2;
    } else if (ch === '\\' && i + 1 < text.length) {
      put(text[i + 1]);
      word.bare = false;
      i += 2;
    } else if (ch === "'" || ch === '"') {
      const close = closingQuote(text, i);
      if (close < 0) {
        refuse(`no closing ${ch} quote`);
        endCommand(text.length);
        return items;
      }
      open().bare = false;
      for (let k = i + 1; k < close; k++) {
        if (text[k] === '\n') line += 1;
        if (ch === '"' && text[k] === '\\' && '"\\$`\n'.includes(text[k + 1])) {
          if (text[++k] === '\n') {
            line += 1;
            continue;
          }
        } else if (ch === '"' && text[k] === '$' && isVar(k)) {
          refuseVar(k);
        } else if (ch === '"' && text[k] === '`') {
          refuse('command substitution is not supported');
        }
        put(text[k]);
      }
      i = close + 1;
    } else if (ch === '\n' || ch === ';') {
      endCommand(i);
      if (ch === '\n') line += 1;
      i += 1;
    } else if (ch === ' ' || ch === '\t' || ch === '\r') {
      endWord();
      i += 1;
    } else if (ch === '#' && word === null) {
      const end = text.indexOf('\n', i);
      const stop = end < 0 ? text.length : end;
      if (tokens.length === 0 && problem === null) {
        items.push({ kind: 'comment', text: text.slice(i + 1, stop).trim(), line });
        start = stop + 1;
      }
      i = stop;
    } else if (ch === '|') {
      const or = text[i + 1] === '|';
      operator({ op: or ? '||' : '|' });
      i += or ? 2 : 1;
    } else if (ch === '&') {
      const next = text[i + 1];
      if (next === '&') operator({ op: '&&' });
      else if (next === '>') refuse('&> is not supported, write > file 2>&1');
      else refuse('a command cannot run in the background here');
      i += next === '&' || next === '>' ? 2 : 1;
    } else if (ch === '<') {
      const here = text[i + 1] === '<';
      if (here) refuse('here-documents are not supported');
      else operator({ op: '<' });
      i += here ? 2 : 1;
    } else if (ch === '>') {
      let fd = 1;
      if (word?.bare && /^\d+$/.test(literal(word.parts))) {
        fd = Number(literal(word.parts));
        word = null;
      }
      i += 1;
      const dup = /^&(\d+)/.exec(text.slice(i, i + 4));
      if (dup) {
        operator({ op: 'dup', fd, to: Number(dup[1]) });
        i += dup[0].length;
      } else if (text[i] === '&') {
        refuse('>& needs a stream number, as in 2>&1');
        i += 1;
      } else {
        const append = text[i] === '>';
        operator({ op: '>', fd, append });
        i += append ? 1 : 0;
      }
    } else if (ch === '(' || ch === ')') {
      refuse('subshells are not supported, and a filter that has ( needs quotes');
      i += 1;
    } else if (ch === '`') {
      refuse('command substitution is not supported');
      i += 1;
    } else if (ch === '$' && isVar(i)) {
      refuseVar(i);
      i += 1;
    } else if (ch === '~' && word === null && /^(\/|\s|$)/.test(text.slice(i + 1, i + 2))) {
      refuse('there is no home directory here');
      i += 1;
    } else if (ch === '{' && /^\{[^{}\s'"]*,[^{}\s'"]*\}/.test(text.slice(i))) {
      refuse('brace expansion is not supported');
      i += 1;
    } else if (ch === '*' || ch === '?') {
      open().parts.push({ glob: ch });
      i += 1;
    } else if (ch === '[') {
      const set = /^\[[^\]\s'"|&;<>()]+\]/.exec(text.slice(i));
      if (set) open().parts.push({ glob: set[0] });
      else put(ch);
      i += set ? set[0].length : 1;
    } else {
      put(ch);
      i += 1;
    }
  }
  endCommand(text.length);
  return items;
}

function closingQuote(text, open) {
  const quote = text[open];
  for (let k = open + 1; k < text.length; k++) {
    if (quote === '"' && text[k] === '\\') k += 1;
    else if (text[k] === quote) return k;
  }
  return -1;
}

function buildCommand(tokens, source, line) {
  const error = (message) => ({ kind: 'error', source, line, message });
  const pipelines = [{ when: null, stages: [{ words: [], redirects: [] }] }];
  for (let k = 0; k < tokens.length; k++) {
    const token = tokens[k];
    const stages = pipelines[pipelines.length - 1].stages;
    const stage = stages[stages.length - 1];
    if (token.word) {
      stage.words.push(token.word);
    } else if (token.op === '|') {
      stages.push({ words: [], redirects: [] });
    } else if (token.op === '&&' || token.op === '||') {
      pipelines.push({ when: token.op, stages: [{ words: [], redirects: [] }] });
    } else if (token.op === 'dup') {
      if (token.fd < 1 || token.fd > 2 || token.to < 1 || token.to > 2) return error('only streams 1 and 2 can be redirected');
      stage.redirects.push({ kind: 'dup', fd: token.fd, to: token.to });
    } else {
      const target = tokens[++k];
      if (!target?.word) return error(`${token.op} needs a file name`);
      if (token.op === '>' && (token.fd < 1 || token.fd > 2)) return error('only streams 1 and 2 can be redirected');
      const path = literal(target.word);
      stage.redirects.push(token.op === '<'
        ? { kind: 'input', path }
        : { kind: 'output', fd: token.fd, path, append: token.append });
    }
  }
  for (const p of pipelines) {
    if (p.stages.some((s) => s.words.length === 0 && s.redirects.length === 0)) {
      return error(p.stages.length > 1 ? 'a pipe needs a command on both sides' : `${p.when ?? pipelines[1].when} needs a command on both sides`);
    }
  }
  return { kind: 'command', source, line, pipelines };
}

function segmentPattern(segment) {
  let re = '';
  for (const part of segment) {
    if (part.glob === '*') re += '[^/]*';
    else if (part.glob === '?') re += '[^/]';
    else if (part.glob) re += part.glob.replace(/^\[!/, '[^').replace(/\\/g, '\\\\');
    else re += part.text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  }
  try {
    return new RegExp(`^${re}$`);
  } catch {
    return /^$/;
  }
}

// Sorted matching paths (files and directories); dotfiles require an explicit leading dot.
function glob(word, tree) {
  const segments = [[]];
  for (const part of word) {
    if (part.glob) {
      segments[segments.length - 1].push(part);
      continue;
    }
    part.text.split('/').forEach((piece, k) => {
      if (k > 0) segments.push([]);
      if (piece !== '') segments[segments.length - 1].push({ text: piece });
    });
  }
  let found = [{ shown: '', dir: '' }];
  for (let k = 0; k < segments.length && found.length > 0; k++) {
    const segment = segments[k];
    const last = k === segments.length - 1;
    const name = literal(segment);
    const next = [];
    for (const { shown, dir } of found) {
      const under = (entry) => (dir === '' ? entry : `${dir}/${entry}`);
      const step = (entry) => ({ shown: shown + entry + (last ? '' : '/'), dir: under(entry) });
      if (name === '' || name === '.') {
        if (!last) next.push({ shown: `${shown}${name}/`, dir });
      } else if (name === '..') {
        return [];
      } else if (!segment.some((part) => part.glob)) {
        if (tree.isDir(under(name)) || (last && tree.files.has(under(name)))) next.push(step(name));
      } else {
        const pattern = segmentPattern(segment);
        const dotted = segment[0].text?.startsWith('.') ?? false;
        for (const [entry, isDir] of tree.list(dir)) {
          if ((last || isDir) && pattern.test(entry) && (dotted || !entry.startsWith('.'))) next.push(step(entry));
        }
      }
    }
    found = next;
  }
  return found.map((hit) => hit.shown).sort();
}

function expand(words, tree) {
  const args = [];
  for (const word of words) {
    const hits = word.some((part) => part.glob) ? glob(word, tree) : [];
    args.push(...(hits.length > 0 ? hits : [literal(word)]));
  }
  return args;
}

function cat(args, tree, stdin, limits) {
  const chunks = [];
  const written = { 1: 0, 2: 0 };
  let exit = 0;
  const emit = (fd, bytes) => {
    if (limits[fd] === 0) return null;
    written[fd] += bytes.length;
    if (written[fd] > limits[fd]) {
      return {
        exit: 141,
        fault: `output stopped at ${Math.round(limits[fd] / (1 << 20))} MiB`,
        cut: fd,
        chunks: chunks.filter((c) => c.fd !== fd),
      };
    }
    chunks.push({ fd, data: bytes.slice() });
    return null;
  };
  for (const arg of args.length > 0 ? args : ['-']) {
    const path = arg === '-' ? null : normalize(arg);
    const data = arg === '-' ? stdin : path === null ? null : tree.read(path);
    if (data) {
      const over = emit(1, data);
      if (over) return over;
    } else {
      const why = path !== null && tree.isDir(path) ? 'Is a directory' : 'No such file or directory';
      const over = emit(2, encoder.encode(`cat: ${arg}: ${why}\n`));
      if (over) return over;
      exit = 1;
    }
  }
  return { exit, chunks };
}

const BLOCK_MSG = { ISDIR: 'is a directory', NOTDIR: 'not a directory', NOENT: 'no such directory' };

function runPipeline(module, tree, pipeline, limits, result) {
  const say = (message, exit) => {
    result.chunks.push({ fd: 2, data: encoder.encode(`playground: ${message}\n`) });
    result.exit = exit;
  };
  const screen = { to: 'screen' };
  const nowhere = { to: 'nowhere' };
  let stdin = EMPTY;

  for (let s = 0; s < pipeline.stages.length; s++) {
    const stage = pipeline.stages[s];
    const pipe = { to: 'pipe', parts: [] };
    const routes = { 1: s === pipeline.stages.length - 1 ? screen : pipe, 2: screen };
    for (const r of stage.redirects) {
      if (r.kind === 'dup') {
        routes[r.fd] = routes[r.to];
        continue;
      }
      const path = normalize(r.path);
      if (r.kind === 'input') {
        if (r.path === '/dev/null') {
          stdin = EMPTY;
        } else {
          const data = path === null ? null : tree.read(path);
          if (!data) return say(`${r.path}: ${path !== null && tree.isDir(path) ? 'is a directory' : 'no such file'}`, 1);
          stdin = data.slice();
        }
      } else if (r.path === '/dev/null') {
        routes[r.fd] = nowhere;
      } else if (r.path === '/dev/stdout' || r.path === '/dev/stderr') {
        routes[r.fd] = routes[r.path === '/dev/stdout' ? 1 : 2];
      } else if (r.path.startsWith('/dev/')) {
        return say(`${r.path}: no such device`, 1);
      } else {
        const blocked = path === null ? 'NOENT' : tree.blocked(path);
        if (blocked !== null) return say(`${r.path}: ${BLOCK_MSG[blocked]}`, 1);
        // Truncate before launch so a command reading its own target sees an empty file.
        if (!r.append || !tree.files.has(path)) tree.write(path, EMPTY);
        routes[r.fd] = { to: 'file', path, parts: [] };
        if (!result.wrote.includes(path)) result.wrote.push(path);
      }
    }
    const limitOf = (route) => (route === nowhere ? 0 : route === screen ? limits.screen : limits.capture);
    const streamLimits = { 1: limitOf(routes[1]), 2: limitOf(routes[2]) };

    const [program, ...args] = expand(stage.words, tree);
    let out;
    if (program === undefined) out = { exit: 0, chunks: [] };
    else if (program === 'stury') out = run(module, { args, tree, stdin, env: limits.env, limits: streamLimits });
    else if (program === 'cat') out = cat(args, tree, stdin, streamLimits);
    else return say(`only stury and cat run here, not ${program}`, 127);

    result.exit = out.exit;
    result.ms += out.ms ?? 0;
    for (const chunk of out.chunks) {
      const route = routes[chunk.fd];
      if (route === screen) result.chunks.push(chunk);
      else if (route !== nowhere) route.parts.push(chunk.data);
    }
    for (const route of new Set([routes[1], routes[2]])) {
      if (route.to !== 'file') continue;
      const kept = tree.read(route.path);
      tree.write(route.path, concat(kept ? [kept, ...route.parts] : route.parts));
    }
    if (out.fault) {
      const route = out.cut ? routes[out.cut] : screen;
      result.fault = route === screen ? out.fault : `${out.fault} on the way to ${route.to === 'file' ? route.path : 'the next command'}`;
      return;
    }
    stdin = concat(pipe.parts);
  }
}

export function runCommand(module, tree, item, limits = {}) {
  const result = { kind: 'command', source: item.source, line: item.line, chunks: [], exit: 0, ms: 0, fault: null, wrote: [] };
  const bounds = { screen: SCREEN_LIMIT, capture: CAPTURE_LIMIT, ...limits };
  for (const pipeline of item.pipelines) {
    if (pipeline.when === '&&' && result.exit !== 0) continue;
    if (pipeline.when === '||' && result.exit === 0) continue;
    runPipeline(module, tree, pipeline, bounds, result);
    if (result.fault) break;
  }
  return result;
}

export function execute(module, text, files, limits = {}, report = () => {}) {
  const tree = new Tree(files);
  const results = [];
  let seen = tree.stamps();
  for (const item of parse(text)) {
    let result = item;
    if (item.kind === 'command') {
      report({ type: 'begin', source: item.source, line: item.line });
      result = runCommand(module, tree, item, limits);
    }
    results.push(result);
    report({ type: 'result', result, ...tree.changes(seen) });
    seen = tree.stamps();
  }
  return { results, files: tree.entries() };
}
