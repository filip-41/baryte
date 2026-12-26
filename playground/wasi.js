// WASI preview1 host for the stury CLI: argv, an in-memory file tree, and captured stdout/stderr.
// Implements the imports requested by Rust's wasm32-wasip1 stdlib. One host serves one process run.

const E = {
  OK: 0,
  BADF: 8,
  EXIST: 20,
  INVAL: 28,
  ISDIR: 31,
  NOENT: 44,
  NOTDIR: 54,
  NOTEMPTY: 55,
  NOTSUP: 58,
  SPIPE: 70,
};
const TYPE = { CHARACTER_DEVICE: 2, DIRECTORY: 3, REGULAR_FILE: 4 };
const O_CREAT = 1, O_DIRECTORY = 2, O_EXCL = 4, O_TRUNC = 8;
const FD_APPEND = 1;
const PREOPEN = 3;
const ALL_RIGHTS = 0x0fff_ffffn;
const EMPTY = new Uint8Array(0);

const encoder = new TextEncoder();
const decoder = new TextDecoder();

export class Exit extends Error {
  constructor(code) {
    super(`exit ${code}`);
    this.code = code;
  }
}

export class OutputLimit extends Error {
  constructor(fd, limit) {
    const what = fd === 0 ? 'file write' : 'output';
    super(`${what} stopped at ${Math.round(limit / (1 << 20))} MiB`);
    this.fd = fd;
  }
}

// Joins `rel` onto directory `base`, returning null if the path climbs above root.
export function resolve(base, rel) {
  const parts = base ? base.split('/') : [];
  for (const part of rel.split('/')) {
    if (part === '' || part === '.') continue;
    if (part === '..') {
      if (parts.length === 0) return null;
      parts.pop();
    } else {
      parts.push(part);
    }
  }
  return parts.join('/');
}

// Monotonic stamp per mutation so `Tree.changes` reports only files touched by a command.
let lastStamp = 0;
const touch = (file) => ((file.stamp = ++lastStamp), file);

// In-memory file tree. Directories exist explicitly in `dirs` or implicitly whenever a file lies beneath them.
export class Tree {
  constructor(files = []) {
    this.files = new Map();
    this.dirs = new Set();
    for (const [path, bytes] of files) if (this.blocked(path) === null) this.write(path, bytes);
  }

  ensureParents(path) {
    for (let slash = path.indexOf('/'); slash >= 0; slash = path.indexOf('/', slash + 1)) {
      this.dirs.add(path.slice(0, slash));
    }
  }

  write(path, bytes) {
    this.ensureParents(path);
    this.files.set(path, touch({ buf: bytes.slice(), len: bytes.length }));
  }

  // Returns why a file cannot be created at `path` (existing directory or file ancestor), or null.
  blocked(path) {
    if (path === '' || this.isDir(path)) return 'ISDIR';
    for (let slash = path.indexOf('/'); slash >= 0; slash = path.indexOf('/', slash + 1)) {
      if (this.files.has(path.slice(0, slash))) return 'NOTDIR';
    }
    return null;
  }

  stamps() {
    return new Map([...this.files].map(([path, f]) => [path, f.stamp]));
  }

  changes(seen) {
    const files = [];
    for (const [path, f] of this.files) if (seen.get(path) !== f.stamp) files.push([path, f.buf.slice(0, f.len)]);
    return { files, removed: [...seen.keys()].filter((path) => !this.files.has(path)) };
  }

  read(path) {
    const f = this.files.get(path);
    return f ? f.buf.subarray(0, f.len) : null;
  }

  isDir(path) {
    if (path === '' || this.dirs.has(path)) return true;
    const prefix = path + '/';
    for (const key of this.files.keys()) if (key.startsWith(prefix)) return true;
    for (const d of this.dirs) if (d.startsWith(prefix)) return true;
    return false;
  }

  // Direct children of `path` sorted lexicographically, as [name, isDir] pairs.
  list(path) {
    const prefix = path === '' ? '' : path + '/';
    const names = new Map();
    for (const key of this.files.keys()) {
      if (!key.startsWith(prefix)) continue;
      const rest = key.slice(prefix.length);
      const slash = rest.indexOf('/');
      names.set(slash < 0 ? rest : rest.slice(0, slash), slash >= 0);
    }
    for (const d of this.dirs) {
      if (!d.startsWith(prefix)) continue;
      const rest = d.slice(prefix.length);
      if (rest === '') continue;
      const slash = rest.indexOf('/');
      names.set(slash < 0 ? rest : rest.slice(0, slash), true);
    }
    return [...names].sort((a, b) => (a[0] < b[0] ? -1 : 1));
  }

  entries() {
    return [...this.files].map(([path, f]) => [path, f.buf.slice(0, f.len)]);
  }
}

export function concat(parts) {
  if (parts.length === 0) return EMPTY;
  if (parts.length === 1) return parts[0];
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const p of parts) {
    out.set(p, at);
    at += p.length;
  }
  return out;
}

// `limits` maps fd (1 or 2) to a byte cap; 0 discards the stream.
export function createHost({ args, env = [], tree, stdin = EMPTY, limits = {} }) {
  let memory = null;
  const view = () => new DataView(memory.buffer);
  const bytes = (ptr, len) => new Uint8Array(memory.buffer, ptr, len);
  const string = (ptr, len) => decoder.decode(bytes(ptr, len));

  const argv = args.map((a) => encoder.encode(a));
  const envv = env.map((e) => encoder.encode(e));
  const chunks = [];
  const written = { 1: 0, 2: 0 };
  const fds = new Map([
    [0, { kind: 'stdin', pos: 0 }],
    [1, { kind: 'out' }],
    [2, { kind: 'out' }],
    [PREOPEN, { kind: 'dir', path: '' }],
  ]);
  let nextFd = PREOPEN + 1;

  function emit(fd, data) {
    const limit = limits[fd] ?? 4 << 20;
    if (limit === 0) return;
    written[fd] += data.length;
    if (written[fd] > limit) throw new OutputLimit(fd, limit);
    const last = chunks[chunks.length - 1];
    if (last?.fd === fd) last.parts.push(data.slice());
    else chunks.push({ fd, parts: [data.slice()] });
  }

  const fileLimit = limits.file ?? (64 << 20);

  function writeAt(file, pos, data) {
    const end = pos + data.length;
    if (end > fileLimit) throw new OutputLimit(0, fileLimit);
    if (end > file.buf.length) {
      const grown = new Uint8Array(Math.min(fileLimit, Math.max(end, file.buf.length * 2, 256)));
      grown.set(file.buf.subarray(0, file.len));
      file.buf = grown;
    }
    if (pos > file.len) file.buf.fill(0, file.len, pos);
    file.buf.set(data, pos);
    if (end > file.len) file.len = end;
    touch(file);
    return end;
  }

  function iovecs(ptr, count) {
    const v = view();
    const list = [];
    for (let i = 0; i < count; i++) list.push([v.getUint32(ptr + 8 * i, true), v.getUint32(ptr + 8 * i + 4, true)]);
    return list;
  }

  function readInto(source, pos, iovs) {
    let total = 0;
    for (const [ptr, len] of iovs) {
      const take = Math.min(len, source.length - pos - total);
      if (take <= 0) break;
      bytes(ptr, take).set(source.subarray(pos + total, pos + total + take));
      total += take;
    }
    return total;
  }

  function stat(buf, type, size) {
    bytes(buf, 64).fill(0);
    const v = view();
    const now = BigInt(Date.now()) * 1000000n;
    v.setBigUint64(buf, 1n, true);
    v.setUint8(buf + 16, type);
    v.setBigUint64(buf + 24, 1n, true);
    v.setBigUint64(buf + 32, BigInt(size), true);
    v.setBigUint64(buf + 40, now, true);
    v.setBigUint64(buf + 48, now, true);
    v.setBigUint64(buf + 56, now, true);
    return E.OK;
  }

  function pathOf(dirfd, ptr, len) {
    const dir = fds.get(dirfd);
    return dir?.kind === 'dir' ? resolve(dir.path, string(ptr, len)) : null;
  }

  function writeStrings(list, ptrs, buf) {
    const v = view();
    let at = buf;
    for (let i = 0; i < list.length; i++) {
      const s = list[i];
      v.setUint32(ptrs + 4 * i, at, true);
      bytes(at, s.length).set(s);
      v.setUint8(at + s.length, 0);
      at += s.length + 1;
    }
    return E.OK;
  }

  function writeSizes(list, count, size) {
    const v = view();
    v.setUint32(count, list.length, true);
    v.setUint32(size, list.reduce((n, s) => n + s.length + 1, 0), true);
    return E.OK;
  }

  const imports = {
    args_sizes_get: (count, size) => writeSizes(argv, count, size),
    args_get: (ptrs, buf) => writeStrings(argv, ptrs, buf),
    environ_sizes_get: (count, size) => writeSizes(envv, count, size),
    environ_get: (ptrs, buf) => writeStrings(envv, ptrs, buf),

    clock_res_get(_id, out) {
      view().setBigUint64(out, 1000n, true);
      return E.OK;
    },

    clock_time_get(id, _precision, out) {
      const ns = id === 0 ? BigInt(Date.now()) * 1000000n : BigInt(Math.round(performance.now() * 1e6));
      view().setBigUint64(out, ns, true);
      return E.OK;
    },

    random_get(ptr, len) {
      for (let done = 0; done < len; done += 65536) {
        crypto.getRandomValues(bytes(ptr + done, Math.min(65536, len - done)));
      }
      return E.OK;
    },

    proc_exit(code) {
      throw new Exit(code);
    },

    sched_yield: () => E.OK,
    poll_oneoff: () => E.NOTSUP,

    fd_prestat_get(fd, buf) {
      if (fd !== PREOPEN) return E.BADF;
      const v = view();
      v.setUint8(buf, 0);
      v.setUint32(buf + 4, 1, true);
      return E.OK;
    },

    fd_prestat_dir_name(fd, ptr, len) {
      if (fd !== PREOPEN) return E.BADF;
      if (len < 1) return E.INVAL;
      bytes(ptr, 1)[0] = 46; // '.'
      return E.OK;
    },

    fd_fdstat_get(fd, buf) {
      const h = fds.get(fd);
      if (!h) return E.BADF;
      bytes(buf, 24).fill(0);
      const v = view();
      const type = h.kind === 'file' ? TYPE.REGULAR_FILE : h.kind === 'dir' ? TYPE.DIRECTORY : TYPE.CHARACTER_DEVICE;
      v.setUint8(buf, type);
      v.setUint16(buf + 2, h.kind === 'file' && h.append ? FD_APPEND : 0, true);
      v.setBigUint64(buf + 8, ALL_RIGHTS, true);
      v.setBigUint64(buf + 16, ALL_RIGHTS, true);
      return E.OK;
    },

    fd_fdstat_set_flags(fd, flags) {
      const h = fds.get(fd);
      if (!h) return E.BADF;
      if (h.kind === 'file') h.append = (flags & FD_APPEND) !== 0;
      return E.OK;
    },

    fd_advise: (fd) => (fds.has(fd) ? E.OK : E.BADF),

    path_open(dirfd, _dirflags, ptr, len, oflags, _rights, _inheriting, fdflags, out) {
      const path = pathOf(dirfd, ptr, len);
      if (path === null) return E.NOENT;
      let handle;
      if (tree.isDir(path)) {
        if ((oflags & O_CREAT) && (oflags & O_EXCL)) return E.EXIST;
        handle = { kind: 'dir', path };
      } else {
        let file = tree.files.get(path);
        if (file) {
          if (oflags & O_DIRECTORY) return E.NOTDIR;
          if ((oflags & O_CREAT) && (oflags & O_EXCL)) return E.EXIST;
          if (oflags & O_TRUNC) touch(file).len = 0;
        } else {
          if (tree.blocked(path) !== null) return E.NOTDIR;
          if (!(oflags & O_CREAT)) return E.NOENT;
          const slash = path.lastIndexOf('/');
          if (slash >= 0 && !tree.isDir(path.slice(0, slash))) return E.NOENT;
          file = touch({ buf: EMPTY, len: 0 });
          tree.files.set(path, file);
        }
        handle = { kind: 'file', file, pos: 0, append: (fdflags & FD_APPEND) !== 0 };
      }
      fds.set(nextFd, handle);
      view().setUint32(out, nextFd++, true);
      return E.OK;
    },

    fd_close: (fd) => (fds.delete(fd) ? E.OK : E.BADF),
    fd_sync: (fd) => (fds.has(fd) ? E.OK : E.BADF),
    fd_datasync: (fd) => (fds.has(fd) ? E.OK : E.BADF),

    fd_read(fd, iovs, count, out) {
      const h = fds.get(fd);
      if (!h) return E.BADF;
      if (h.kind !== 'stdin' && h.kind !== 'file') return h.kind === 'dir' ? E.ISDIR : E.BADF;
      const src = h.kind === 'stdin' ? stdin : h.file.buf.subarray(0, h.file.len);
      const n = readInto(src, h.pos, iovecs(iovs, count));
      h.pos += n;
      view().setUint32(out, n, true);
      return E.OK;
    },

    fd_pread(fd, iovs, count, offset, out) {
      const h = fds.get(fd);
      if (h?.kind !== 'file') return E.BADF;
      view().setUint32(out, readInto(h.file.buf.subarray(0, h.file.len), Number(offset), iovecs(iovs, count)), true);
      return E.OK;
    },

    fd_write(fd, iovs, count, out) {
      const h = fds.get(fd);
      if (!h) return E.BADF;
      let n = 0;
      for (const [ptr, len] of iovecs(iovs, count)) {
        if (len === 0) continue;
        const data = bytes(ptr, len);
        if (h.kind === 'out') emit(fd, data);
        else if (h.kind === 'file') h.pos = writeAt(h.file, h.append ? h.file.len : h.pos, data);
        else return E.BADF;
        n += len;
      }
      view().setUint32(out, n, true);
      return E.OK;
    },

    fd_pwrite(fd, iovs, count, offset, out) {
      const h = fds.get(fd);
      if (h?.kind !== 'file') return E.BADF;
      let pos = Number(offset);
      let n = 0;
      for (const [ptr, len] of iovecs(iovs, count)) {
        pos = writeAt(h.file, pos, bytes(ptr, len));
        n += len;
      }
      view().setUint32(out, n, true);
      return E.OK;
    },

    fd_seek(fd, offset, whence, out) {
      const h = fds.get(fd);
      if (!h) return E.BADF;
      if (h.kind !== 'file') return E.SPIPE;
      const pos = (whence === 0 ? 0 : whence === 1 ? h.pos : h.file.len) + Number(offset);
      if (pos < 0) return E.INVAL;
      h.pos = pos;
      view().setBigUint64(out, BigInt(pos), true);
      return E.OK;
    },

    fd_tell(fd, out) {
      const h = fds.get(fd);
      if (!h) return E.BADF;
      if (h.kind !== 'file') return E.SPIPE;
      view().setBigUint64(out, BigInt(h.pos), true);
      return E.OK;
    },

    fd_filestat_get(fd, buf) {
      const h = fds.get(fd);
      if (!h) return E.BADF;
      if (h.kind === 'file') return stat(buf, TYPE.REGULAR_FILE, h.file.len);
      return stat(buf, h.kind === 'dir' ? TYPE.DIRECTORY : TYPE.CHARACTER_DEVICE, 0);
    },

    fd_filestat_set_size(fd, size) {
      const h = fds.get(fd);
      if (h?.kind !== 'file') return E.BADF;
      const n = Number(size);
      if (n > h.file.len) writeAt(h.file, n, EMPTY);
      else touch(h.file).len = n;
      return E.OK;
    },

    path_filestat_get(dirfd, _flags, ptr, len, buf) {
      const path = pathOf(dirfd, ptr, len);
      if (path === null) return E.NOENT;
      if (tree.isDir(path)) return stat(buf, TYPE.DIRECTORY, 0);
      const file = tree.files.get(path);
      return file ? stat(buf, TYPE.REGULAR_FILE, file.len) : E.NOENT;
    },

    path_readlink(dirfd, ptr, len, _buf, _bufLen, _out) {
      const path = pathOf(dirfd, ptr, len);
      if (path === null) return E.NOENT;
      if (tree.isDir(path) || tree.files.has(path)) return E.INVAL;
      return E.NOENT;
    },

    fd_readdir(fd, buf, bufLen, cookie, out) {
      const h = fds.get(fd);
      if (h?.kind !== 'dir') return E.BADF;
      const names = tree.list(h.path);
      let used = 0;
      for (let i = Number(cookie); i < names.length && used < bufLen; i++) {
        const name = encoder.encode(names[i][0]);
        const entry = new Uint8Array(24 + name.length);
        const v = new DataView(entry.buffer);
        v.setBigUint64(0, BigInt(i + 1), true);
        v.setBigUint64(8, BigInt(i + 1), true);
        v.setUint32(16, name.length, true);
        v.setUint8(20, names[i][1] ? TYPE.DIRECTORY : TYPE.REGULAR_FILE);
        entry.set(name, 24);
        const take = Math.min(entry.length, bufLen - used);
        bytes(buf + used, take).set(entry.subarray(0, take));
        used += take;
      }
      view().setUint32(out, used, true);
      return E.OK;
    },

    path_rename(oldFd, oldPtr, oldLen, newFd, newPtr, newLen) {
      const from = pathOf(oldFd, oldPtr, oldLen);
      const to = pathOf(newFd, newPtr, newLen);
      if (from === null || to === null) return E.NOENT;
      const file = tree.files.get(from);
      if (!file) return tree.isDir(from) ? E.NOTSUP : E.NOENT;
      if (from === to) return E.OK;
      if (tree.isDir(to)) return E.ISDIR;
      if (tree.blocked(to) !== null) return E.NOTDIR;
      const slash = to.lastIndexOf('/');
      if (slash >= 0 && !tree.isDir(to.slice(0, slash))) return E.NOENT;
      tree.files.delete(from);
      tree.ensureParents(to);
      tree.files.set(to, touch(file));
      return E.OK;
    },

    path_unlink_file(dirfd, ptr, len) {
      const path = pathOf(dirfd, ptr, len);
      if (path === null) return E.NOENT;
      if (!tree.files.has(path)) return tree.isDir(path) ? E.ISDIR : E.NOENT;
      tree.files.delete(path);
      return E.OK;
    },

    path_create_directory(dirfd, ptr, len) {
      const path = pathOf(dirfd, ptr, len);
      if (path === null) return E.NOENT;
      if (path === '' || tree.isDir(path) || tree.files.has(path)) return E.EXIST;
      const slash = path.lastIndexOf('/');
      if (slash >= 0) {
        const parent = path.slice(0, slash);
        if (tree.files.has(parent)) return E.NOTDIR;
        for (let s = parent.indexOf('/'); s >= 0; s = parent.indexOf('/', s + 1)) {
          if (tree.files.has(parent.slice(0, s))) return E.NOTDIR;
        }
        if (!tree.isDir(parent)) return E.NOENT;
      }
      tree.dirs.add(path);
      return E.OK;
    },

    path_remove_directory(dirfd, ptr, len) {
      const path = pathOf(dirfd, ptr, len);
      if (path === null) return E.NOENT;
      if (path === '') return E.INVAL;
      if (tree.files.has(path)) return E.NOTDIR;
      if (!tree.isDir(path)) return E.NOENT;
      if (tree.list(path).length > 0) return E.NOTEMPTY;
      tree.dirs.delete(path);
      return E.OK;
    },
  };

  return {
    imports,
    attach(m) {
      memory = m;
    },
    output: () => chunks.map(({ fd, parts }) => ({ fd, data: concat(parts) })),
  };
}

// Runs the module once against `tree` (mutated in place). `cut` names the fd that hit its limit, if any.
export function run(module, { args, tree, stdin, env, limits }) {
  const host = createHost({ args: ['stury', ...args], tree, stdin, env, limits });
  const started = performance.now();
  let exit = 0;
  let fault = null;
  let cut = null;
  try {
    const instance = new WebAssembly.Instance(module, { wasi_snapshot_preview1: host.imports });
    host.attach(instance.exports.memory);
    instance.exports._start();
  } catch (err) {
    if (err instanceof Exit) {
      exit = err.code;
    } else if (err instanceof OutputLimit) {
      exit = 141;
      fault = err.message;
      cut = err.fd;
    } else {
      exit = 134;
      fault = /call stack|recursion/i.test(err?.message ?? '')
        ? 'the filter recursed too deep for the browser stack'
        : `stury stopped unexpectedly (${err?.message ?? err})`;
    }
  }
  return { exit, fault, cut, ms: performance.now() - started, chunks: host.output() };
}
