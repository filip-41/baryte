#![no_main]
#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, OnceLock};

use libfuzzer_sys::fuzz_target;
use stury::host::{IoError, NeverCancel, ReadAt, StoreFile, StoreLock, StoreVfs, WriteAt};
use stury::model::columnar::{LogicalType, ScalarValue};
use stury::ops::store::{ColumnSpec, DbEngine, DbOptions, Durability};

const MAX_FUZZ_INPUT: usize = 65_536;
const MAX_VFS_TOTAL_BYTES: usize = 512 * 1024;
const MAX_SINGLE_FILE_BYTES: usize = 128 * 1024;

// ============================================================================
// Pure-Rust Castagnoli CRC32C + RocksDB Masking (for CRC-forging wire fuzzing)
// ============================================================================

const fn crc32c_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut j = 0;
        while j < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0x82F6_3B78;
            } else {
                crc >>= 1;
            }
            j += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

const CRC32C_TABLE: [u32; 256] = crc32c_table();

fn crc32c_bytes(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc = CRC32C_TABLE[((crc ^ u32::from(b)) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}

#[inline]
fn mask_crc32c(crc: u32) -> u32 {
    crc.rotate_right(15).wrapping_add(0xA282_EAD8)
}

fn masked_crc32c(data: &[u8]) -> u32 {
    mask_crc32c(crc32c_bytes(data))
}

fn recompute_page_crc(page: &mut [u8]) {
    if page.len() < 64 {
        return;
    }
    let mut crc = 0xFFFF_FFFFu32;
    for &b in &page[..60] {
        crc = CRC32C_TABLE[((crc ^ u32::from(b)) & 0xFF) as usize] ^ (crc >> 8);
    }
    for &b in &page[64..] {
        crc = CRC32C_TABLE[((crc ^ u32::from(b)) & 0xFF) as usize] ^ (crc >> 8);
    }
    let masked = mask_crc32c(!crc);
    page[60..64].copy_from_slice(&masked.to_le_bytes());
}

// ============================================================================
// Bounded In-Memory StoreVfs for Zero-OOM Fuzzing
// ============================================================================

#[derive(Default)]
struct FuzzVfsState {
    files: BTreeMap<String, Vec<u8>>,
    locked: bool,
}

impl FuzzVfsState {
    fn total_bytes(&self) -> usize {
        self.files.values().map(Vec::len).sum()
    }
}

#[derive(Clone)]
struct FuzzStoreVfs {
    state: Arc<Mutex<FuzzVfsState>>,
}

impl FuzzStoreVfs {
    fn from_files(files: BTreeMap<String, Vec<u8>>) -> Self {
        Self {
            state: Arc::new(Mutex::new(FuzzVfsState {
                files,
                locked: false,
            })),
        }
    }

    fn snapshot_files(&self) -> BTreeMap<String, Vec<u8>> {
        self.state.lock().unwrap().files.clone()
    }
}

struct FuzzFile {
    name: String,
    state: Arc<Mutex<FuzzVfsState>>,
}

impl ReadAt for FuzzFile {
    fn len(&self) -> u64 {
        self.state
            .lock()
            .unwrap()
            .files
            .get(&self.name)
            .map_or(0, |v| v.len() as u64)
    }

    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), IoError> {
        let g = self.state.lock().unwrap();
        let data = g.files.get(&self.name).ok_or(IoError::NotFound)?;
        let start = usize::try_from(offset).map_err(|_| IoError::UnexpectedEof)?;
        let end = start.checked_add(buf.len()).ok_or(IoError::UnexpectedEof)?;
        let slice = data.get(start..end).ok_or(IoError::UnexpectedEof)?;
        buf.copy_from_slice(slice);
        Ok(())
    }
}

impl WriteAt for FuzzFile {
    fn write_at(&self, offset: u64, buf: &[u8]) -> Result<usize, IoError> {
        let mut g = self.state.lock().unwrap();
        let cur_total = g.total_bytes();
        let old_len = g.files.get(&self.name).ok_or(IoError::NotFound)?.len();
        let start = usize::try_from(offset).map_err(|_| IoError::InvalidInput)?;
        let end = start.checked_add(buf.len()).ok_or(IoError::InvalidInput)?;
        if end > MAX_SINGLE_FILE_BYTES {
            return Err(IoError::StorageFull);
        }
        let growth = end.saturating_sub(old_len);
        if cur_total.saturating_add(growth) > MAX_VFS_TOTAL_BYTES {
            return Err(IoError::StorageFull);
        }
        let data = g.files.get_mut(&self.name).ok_or(IoError::NotFound)?;
        if end > data.len() {
            data.resize(end, 0);
        }
        data[start..end].copy_from_slice(buf);
        Ok(buf.len())
    }
}

impl StoreFile for FuzzFile {
    fn set_len(&self, new_len: u64) -> Result<(), IoError> {
        let mut g = self.state.lock().unwrap();
        let target = usize::try_from(new_len).map_err(|_| IoError::StorageFull)?;
        if target > MAX_SINGLE_FILE_BYTES {
            return Err(IoError::StorageFull);
        }
        let cur_total = g.total_bytes();
        let old_len = g.files.get(&self.name).ok_or(IoError::NotFound)?.len();
        let growth = target.saturating_sub(old_len);
        if cur_total.saturating_add(growth) > MAX_VFS_TOTAL_BYTES {
            return Err(IoError::StorageFull);
        }
        let data = g.files.get_mut(&self.name).ok_or(IoError::NotFound)?;
        data.resize(target, 0);
        Ok(())
    }

    fn sync_data(&self) -> Result<(), IoError> {
        Ok(())
    }

    fn sync_all(&self) -> Result<(), IoError> {
        Ok(())
    }
}

struct FuzzLock {
    file: FuzzFile,
}

impl ReadAt for FuzzLock {
    fn len(&self) -> u64 {
        self.file.len()
    }
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), IoError> {
        self.file.read_exact_at(offset, buf)
    }
}

impl WriteAt for FuzzLock {
    fn write_at(&self, offset: u64, buf: &[u8]) -> Result<usize, IoError> {
        self.file.write_at(offset, buf)
    }
}

impl StoreFile for FuzzLock {
    fn set_len(&self, new_len: u64) -> Result<(), IoError> {
        self.file.set_len(new_len)
    }
    fn sync_data(&self) -> Result<(), IoError> {
        Ok(())
    }
    fn sync_all(&self) -> Result<(), IoError> {
        Ok(())
    }
}

impl StoreLock for FuzzLock {}

impl Drop for FuzzLock {
    fn drop(&mut self) {
        self.file.state.lock().unwrap().locked = false;
    }
}

impl StoreVfs for FuzzStoreVfs {
    fn open_file(&self, name: &str) -> Result<Box<dyn StoreFile>, IoError> {
        let g = self.state.lock().unwrap();
        if !g.files.contains_key(name) {
            return Err(IoError::NotFound);
        }
        Ok(Box::new(FuzzFile {
            name: String::from(name),
            state: Arc::clone(&self.state),
        }))
    }

    fn open_read_only(&self, name: &str) -> Result<Box<dyn ReadAt>, IoError> {
        let g = self.state.lock().unwrap();
        if !g.files.contains_key(name) {
            return Err(IoError::NotFound);
        }
        Ok(Box::new(FuzzFile {
            name: String::from(name),
            state: Arc::clone(&self.state),
        }))
    }

    fn create_file(&self, name: &str) -> Result<Box<dyn StoreFile>, IoError> {
        let mut g = self.state.lock().unwrap();
        if g.files.contains_key(name) {
            return Err(IoError::AlreadyExists);
        }
        if g.files.len() >= 32 {
            return Err(IoError::StorageFull);
        }
        g.files.insert(String::from(name), Vec::new());
        Ok(Box::new(FuzzFile {
            name: String::from(name),
            state: Arc::clone(&self.state),
        }))
    }

    fn rename(&self, from: &str, to: &str) -> Result<(), IoError> {
        let mut g = self.state.lock().unwrap();
        let data = g.files.remove(from).ok_or(IoError::NotFound)?;
        g.files.insert(String::from(to), data);
        Ok(())
    }

    fn remove_file(&self, name: &str) -> Result<(), IoError> {
        let mut g = self.state.lock().unwrap();
        g.files.remove(name).ok_or(IoError::NotFound)?;
        Ok(())
    }

    fn read_dir_names(&self) -> Result<Vec<String>, IoError> {
        Ok(self.state.lock().unwrap().files.keys().cloned().collect())
    }

    fn sync_dir(&self) -> Result<(), IoError> {
        Ok(())
    }

    fn try_lock_exclusive(&self, name: &str) -> Result<Box<dyn StoreLock>, IoError> {
        let mut g = self.state.lock().unwrap();
        if g.locked {
            return Err(IoError::WouldBlock);
        }
        g.locked = true;
        g.files.entry(String::from(name)).or_default();
        Ok(Box::new(FuzzLock {
            file: FuzzFile {
                name: String::from(name),
                state: Arc::clone(&self.state),
            },
        }))
    }
}

// ============================================================================
// Cached Minimal Valid `.dbsty/` Baseline Directory for Structure-Aware Fuzzing
// ============================================================================

fn baseline_dbsty_files() -> &'static BTreeMap<String, Vec<u8>> {
    static BASELINE: OnceLock<BTreeMap<String, Vec<u8>>> = OnceLock::new();
    BASELINE.get_or_init(|| {
        let vfs = Arc::new(FuzzStoreVfs::from_files(BTreeMap::new()));
        let mut opts = DbOptions::read_write();
        opts.init_seed = 0xF022_DB57;
        opts.durability = Durability::Immediate;
        opts.page_size_exp = 12;
        opts.vlog_threshold_bytes = 128;
        opts.auto_maintenance_mult = 0;

        let db = DbEngine::open(Arc::clone(&vfs) as Arc<dyn StoreVfs>, opts).unwrap();
        let mut w = db.begin_write().unwrap();
        let _ = w
            .create_table(
                "t",
                vec![
                    ColumnSpec {
                        name: String::from("id"),
                        logical_type: LogicalType::Int64,
                        nullable: false,
                    },
                    ColumnSpec {
                        name: String::from("val"),
                        logical_type: LogicalType::Utf8,
                        nullable: true,
                    },
                ],
                vec![0],
            )
            .unwrap();
        w.put(
            "t",
            vec![ScalarValue::Int64(1), ScalarValue::Utf8(String::from("a"))],
        )
        .unwrap();
        w.put(
            "t",
            vec![ScalarValue::Int64(2), ScalarValue::Utf8("V".repeat(256))],
        )
        .unwrap();
        w.commit().unwrap();
        db.flush_and_checkpoint().unwrap();

        let mut w2 = db.begin_write().unwrap();
        w2.put(
            "t",
            vec![ScalarValue::Int64(3), ScalarValue::Utf8(String::from("b"))],
        )
        .unwrap();
        w2.delete("t", &[ScalarValue::Int64(1)]).unwrap();
        w2.commit().unwrap();
        drop(db);

        vfs.snapshot_files()
    })
}

fn exercise_open_verify_and_scan(files: BTreeMap<String, Vec<u8>>, try_rw: bool) {
    // 1. Read-only open + verify + scan_table + scan_rows + point get.
    let ro_vfs = Arc::new(FuzzStoreVfs::from_files(files.clone()));
    if let Ok(db) = DbEngine::open_read_only(
        Arc::clone(&ro_vfs) as Arc<dyn StoreVfs>,
        DbOptions::read_only(),
    ) {
        let _ = db.status();
        let _ = db.verify();
        let tables = db.list_tables();
        if let Ok(rtx) = db.begin_read() {
            for t in tables.iter().take(4) {
                let _ = rtx.scan_table(&t.name, None, &NeverCancel);
                let _ = rtx.scan_table(&t.name, Some(&[0]), &NeverCancel);
                let _ = rtx.scan_rows(&t.name);
                let _ = rtx.get(&t.name, &[ScalarValue::Int64(1)]);
                let _ = rtx.get(&t.name, &[ScalarValue::Int64(2)]);
                let _ = rtx.get(&t.name, &[ScalarValue::Int64(3)]);
            }
        }
    }

    // 2. Read-write recovery open + verify + scan_table (bounded by MAX_VFS_TOTAL_BYTES).
    if try_rw {
        let rw_vfs = Arc::new(FuzzStoreVfs::from_files(files));
        let mut opts = DbOptions::read_write();
        opts.create_if_missing = false;
        opts.page_size_exp = 12;
        opts.auto_maintenance_mult = 0;
        if let Ok(db) = DbEngine::open(Arc::clone(&rw_vfs) as Arc<dyn StoreVfs>, opts) {
            let _ = db.verify();
            if let Ok(rtx) = db.begin_read() {
                for t in db.list_tables().iter().take(4) {
                    let _ = rtx.scan_table(&t.name, None, &NeverCancel);
                }
            }
            let _ = db.close();
        }
    }
}

/// Mode 0: Arbitrary fuzzer-sliced canonical `.dbsty/` files.
fn fuzz_arbitrary_directory(data: &[u8]) {
    const CANONICAL_NAMES: &[&str] = &[
        "CURRENT",
        "LOCK",
        "MANIFEST-0000000000000001.mnf",
        "INDEX-0000000000000002.idx",
        "WAL-0000000000000003.wal",
        "VLOG-0000000000000004.vlg",
        "SEG-0000000000000005.sty",
        "WAL-0000000000000006.wal",
    ];
    let mut files = BTreeMap::new();
    let mut pos = 0usize;
    let mut count = 0usize;
    while pos + 3 <= data.len() && count < 8 {
        let name_idx = (data[pos] as usize) % CANONICAL_NAMES.len();
        let len = u16::from_le_bytes([data[pos + 1], data[pos + 2]]) as usize;
        pos += 3;
        let take = len.min(data.len() - pos);
        files.insert(
            String::from(CANONICAL_NAMES[name_idx]),
            data[pos..pos + take].to_vec(),
        );
        pos += take;
        count += 1;
    }
    exercise_open_verify_and_scan(files, true);
}

/// Mode 1: Structure-aware mutation of a real valid `.dbsty/` directory, with optional
/// CRC32C re-forging so mutations penetrate past checksums into inner wire & B+Tree decoders.
fn fuzz_mutated_baseline(data: &[u8], reforge_crc: bool) {
    let mut files = baseline_dbsty_files().clone();
    let names: Vec<String> = files.keys().cloned().collect();
    if names.is_empty() || data.len() < 4 {
        return;
    }

    let mut pos = 0usize;
    let mut ops = 0usize;
    while pos + 4 <= data.len() && ops < 12 {
        let op = data[pos] & 3;
        let file_idx = (data[pos + 1] as usize) % names.len();
        let fname = &names[file_idx];
        let off_raw = u16::from_le_bytes([data[pos + 2], data[pos + 3]]) as usize;
        pos += 4;
        ops += 1;

        match op {
            0 => {
                // XOR-flip 1..=8 bytes inside the file.
                if let Some(buf) = files.get_mut(fname)
                    && !buf.is_empty()
                {
                    let start = off_raw % buf.len();
                    let n = ((data.get(pos).copied().unwrap_or(1) as usize) & 7) + 1;
                    pos = (pos + 1).min(data.len());
                    for i in 0..n {
                        if start + i < buf.len() && pos < data.len() {
                            buf[start + i] ^= data[pos];
                            pos += 1;
                        }
                    }
                }
            }
            1 => {
                // Overwrite a slice with fuzzer bytes.
                if let Some(buf) = files.get_mut(fname)
                    && !buf.is_empty()
                {
                    let start = off_raw % buf.len();
                    let n = ((data.get(pos).copied().unwrap_or(1) as usize) % 32) + 1;
                    pos = (pos + 1).min(data.len());
                    let take = n.min(buf.len() - start).min(data.len() - pos);
                    buf[start..start + take].copy_from_slice(&data[pos..pos + take]);
                    pos += take;
                }
            }
            2 => {
                // Truncate or append bytes.
                if let Some(buf) = files.get_mut(fname) {
                    if (off_raw & 1) == 0 && !buf.is_empty() {
                        let new_len = (off_raw >> 1) % buf.len();
                        buf.truncate(new_len);
                    } else {
                        let n = ((off_raw >> 1) % 64).min(data.len() - pos);
                        if buf.len() + n <= MAX_SINGLE_FILE_BYTES {
                            buf.extend_from_slice(&data[pos..pos + n]);
                        }
                        pos += n;
                    }
                }
            }
            _ => {
                // Remove file (tests missing live segments / missing CURRENT).
                files.remove(fname);
            }
        }
    }

    if reforge_crc {
        // Recompute CRC32C on mutated CURRENT slots, INDEX pages, VLOG first header, and WAL/MNF
        // first fragment so inner parsers decode mutated fields directly.
        if let Some(cur) = files.get_mut("CURRENT")
            && cur.len() == 8192
        {
            let c0 = masked_crc32c(&cur[0..0xFFC]);
            cur[0xFFC..0x1000].copy_from_slice(&c0.to_le_bytes());
            let c1 = masked_crc32c(&cur[0x1000..0x1FFC]);
            cur[0x1FFC..0x2000].copy_from_slice(&c1.to_le_bytes());
        }
        for (name, buf) in &mut files {
            if name.starts_with("INDEX-") && buf.len() >= 4096 {
                for page in buf.chunks_exact_mut(4096) {
                    recompute_page_crc(page);
                }
            } else if name.starts_with("VLOG-") && buf.len() >= 32 {
                let hcrc = masked_crc32c(&buf[0..28]);
                buf[28..32].copy_from_slice(&hcrc.to_le_bytes());
            } else if (name.starts_with("WAL-") || name.starts_with("MANIFEST-")) && buf.len() >= 16
            {
                let plen = u16::from_le_bytes([buf[4], buf[5]]) as usize;
                if 16 + plen <= buf.len() {
                    let fcrc = masked_crc32c(&buf[4..16 + plen]);
                    buf[0..4].copy_from_slice(&fcrc.to_le_bytes());
                }
            }
        }
        // Keep CURRENT's `active_manifest_crc32c_masked` synchronized if MANIFEST was mutated!
        let m_crc = files
            .iter()
            .find(|(k, _)| k.starts_with("MANIFEST-"))
            .and_then(|(_, mbuf)| {
                files
                    .get("CURRENT")
                    .filter(|c| c.len() == 8192)
                    .and_then(|c| {
                        let mlen = u64::from_le_bytes(c[0x1048..0x1050].try_into().ok()?) as usize;
                        mbuf.get(..mlen).map(masked_crc32c)
                    })
            });
        if let (Some(mc), Some(cur)) = (m_crc, files.get_mut("CURRENT"))
            && cur.len() == 8192
        {
            cur[0x1050..0x1054].copy_from_slice(&mc.to_le_bytes());
            let c1 = masked_crc32c(&cur[0x1000..0x1FFC]);
            cur[0x1FFC..0x2000].copy_from_slice(&c1.to_le_bytes());
        }
    }

    exercise_open_verify_and_scan(files, !reforge_crc);
}

fuzz_target!(|data: &[u8]| {
    if data.is_empty() || data.len() > MAX_FUZZ_INPUT {
        return;
    }
    match data[0] % 3 {
        0 => fuzz_arbitrary_directory(&data[1..]),
        1 => fuzz_mutated_baseline(&data[1..], false),
        _ => fuzz_mutated_baseline(&data[1..], true),
    }
});
