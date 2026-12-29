//! A memory on disk: an immutable base segment plus an append-only log of later changes.
//!
//! Any number of processes may share a store. Writers hold an exclusive lock on `<store>.lock`;
//! readers never lock. Both files carry a generation, and a log only applies to the base
//! of the same generation, so a crash between the two steps of a compaction is harmless.
//! Only one log may hold unfolded records; the lockfile names it, and a writer using
//! another log folds it into the base first. A store id shared by the base, log and lockfile
//! keeps one store from replaying or overwriting another's log.

use crate::index::{build, build_owned, Input, Segment};
use crate::search::View;
use crate::sys::{
    crc32c, file_identity, file_identity_handle, lock_exclusive, private_options, read_exact_at, replace_file,
    sync_dir, unix_now_secs, write_all_at, Bytes, Map,
};
use std::collections::HashSet;
use std::fs::File;
use std::io::{Error, ErrorKind, Read, Result, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};
use std::sync::OnceLock;

/// Version 1 is `magic, gen`; version 2 adds the store id; version 3 checksums record prefixes.
const LOG_MAGIC_V1: [u8; 8] = *b"BABLOG\x01\0";
const LOG_MAGIC_V2: [u8; 8] = *b"BABLOG\x02\0";
const LOG_MAGIC: [u8; 8] = *b"BABLOG\x03\0";
/// Record prefix `len, payload crc` of versions 1 and 2.
const FRAME_V2: usize = 8;
/// Version 3 appends a checksum of the version 2 prefix.
const FRAME: usize = 12;
/// Largest log that is written or replayed.
const MAX_LOG: u64 = 256 << 20;
const LOCK_MAGIC_V1: [u8; 8] = *b"BABLCK\x01\0";
const LOCK_MAGIC: [u8; 8] = *b"BABLCK\x02\0";
/// Log size that triggers folding it into the base.
const COMPACT_AT: u64 = 256 << 10;
const MAX_TEXT: usize = 1 << 20;

const ADD: u8 = 1;
const DELETE: u8 = 2;
/// An [`ADD`] that also records the trust tier.
const ADD_TRUSTED: u8 = 3;
/// Length-prefixed additions that apply together or not at all.
const BATCH: u8 = 4;

#[derive(Debug, Clone)]
struct Note {
    id: u32,
    day: i32,
    session: String,
    text: String,
    /// See [`Input::tier`].
    tier: u8,
}

pub struct Store {
    path: PathBuf,
    wal: PathBuf,
    base: Segment,
    /// Identifies the base file, to notice when another process replaces it.
    base_file: Option<(u64, u64)>,
    base_dead: Vec<u32>,
    log_file: u64,
    /// End of the last record applied.
    log_at: u64,
    /// Offset and header of the last applied record, to detect a recreated log.
    tail: Option<(u64, [u8; 8])>,
    notes: Vec<Note>,
    /// Segment over `notes`, rebuilt lazily; cleared whenever `notes` changes.
    delta: OnceLock<Segment>,
    next_id: u32,
    /// Set once a writer holds the lock; 0 before that.
    store_id: u64,
}

fn segment(inputs: &[Input], gen: u64) -> Result<Segment> {
    Segment::open(Bytes::Owned(build(inputs, gen, 0).into()))
}

/// Builds the delta segment for `notes`; `build` output always passes `Segment::open`,
/// so the only failure mode is running out of memory.
fn delta_segment(notes: &[Note]) -> Segment {
    let inputs = notes.iter().map(input).collect::<Vec<_>>();
    segment(&inputs, 0).expect("self-built segment always validates")
}

#[derive(Clone, Copy)]
struct LogHead {
    gen: u64,
    /// 0 in version 1 logs.
    id: u64,
    len: u64,
    /// Bytes before each record's payload.
    frame: usize,
}

/// Returns `None` without a complete header.
fn log_head(log: &File) -> Option<LogHead> {
    let mut h = [0u8; 24];
    read_exact_at(log, &mut h[..16], 0).ok()?;
    let word = |h: &[u8]| u64::from_le_bytes(h.try_into().unwrap());
    if h[..8] == LOG_MAGIC_V1 {
        return Some(LogHead { gen: word(&h[8..16]), id: 0, len: 16, frame: FRAME_V2 });
    }
    let frame = match h[..8].try_into().unwrap() {
        LOG_MAGIC => FRAME,
        LOG_MAGIC_V2 => FRAME_V2,
        _ => return None,
    };
    read_exact_at(log, &mut h[16..], 16).ok()?;
    Some(LogHead { gen: word(&h[8..16]), id: word(&h[16..]), len: 24, frame })
}

/// Returns the header of the log at `path` and whether records follow it.
fn peek(path: &Path) -> Option<(LogHead, bool)> {
    let log = File::open(path).ok()?;
    let head = log_head(&log)?;
    Some((head, log.metadata().ok()?.len() > head.len))
}

fn new_store_id() -> u64 {
    use std::hash::{BuildHasher, RandomState};
    // `RandomState` is seeded by the OS; the clock and pid cover targets where it is not.
    RandomState::new().hash_one((unix_now_secs(), crate::sys::monotonic_ns(), std::process::id())) | 1
}

fn foreign(wal: &Path) -> Error {
    let msg = format!("{}: log belongs to another store; give each store its own --wal", wal.display());
    Error::new(ErrorKind::InvalidData, msg)
}

/// Appends `suffix` to the file name of `path`.
pub fn sidecar(path: &Path, suffix: &str) -> PathBuf {
    let mut p = path.as_os_str().to_owned();
    p.push(suffix);
    p.into()
}

fn log_path(path: &Path) -> PathBuf {
    sidecar(path, ".log")
}

/// Store files that a log or tombstone file must never alias.
pub(crate) fn store_files(path: &Path) -> Vec<PathBuf> {
    let mut files = vec![path.to_owned()];
    let sidecars = [".bfacts", ".bturns", ".facts.json", ".turns.json"];
    for suffix in [".lock", ".tmp"].into_iter().chain(sidecars) {
        files.push(sidecar(path, suffix));
    }
    files.extend(sidecars.map(|s| sidecar(path, &format!("{s}.tmp"))));
    files
}

/// Resolves symlinks and `..` for the existing part of `path`; the rest stays lexical.
pub(crate) fn canonical(path: &Path) -> Result<PathBuf> {
    let mut out = PathBuf::new();
    for part in std::path::absolute(path)?.components() {
        match part {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            Component::Normal(name) => {
                out.push(name);
                if let Ok(real) = out.canonicalize() {
                    out = real;
                }
            }
            other => out.push(other),
        }
    }
    Ok(out)
}

/// Whether two paths name one file, including names that do not exist yet.
pub(crate) fn same_file(a: &Path, b: &Path) -> Result<bool> {
    if a == b {
        return Ok(true);
    }
    let (a, b) = (canonical(a)?, canonical(b)?);
    if let (Ok(Some(x)), Ok(Some(y))) = (file_identity(&a), file_identity(&b)) {
        if x == y {
            return Ok(true);
        }
    }
    // Default macOS and Windows volumes ignore case.
    if cfg!(any(target_os = "macos", target_os = "windows")) {
        return Ok(a.to_string_lossy().to_lowercase() == b.to_string_lossy().to_lowercase());
    }
    Ok(a == b)
}

/// Rejects a file that is neither empty nor a (possibly torn) log.
fn check_wal(log: &File, path: &Path) -> Result<()> {
    let n = log.metadata()?.len().min(8) as usize;
    let mut head = [0u8; 8];
    read_exact_at(log, &mut head[..n], 0)?;
    if ![LOG_MAGIC_V1, LOG_MAGIC_V2, LOG_MAGIC].iter().any(|m| head[..n] == m[..n]) {
        return Err(invalid(format!("{}: invalid WAL, refusing to overwrite it", path.display())));
    }
    Ok(())
}

/// Whether the file at `path` is a log with records older than generation `gen`.
fn has_stale_records(path: &Path, gen: u64) -> Result<bool> {
    let log = match File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(e),
    };
    let len = log.metadata()?.len();
    Ok(log_head(&log).is_some_and(|h| len > h.len && h.gen < gen))
}

/// Returns the generation stamped in the base at `path`, if readable.
fn disk_gen(path: &Path) -> Option<u64> {
    let mut gen = [0; 8];
    read_exact_at(&File::open(path).ok()?, &mut gen, 8).ok()?;
    Some(u64::from_le_bytes(gen))
}

/// What the lockfile says about the store.
#[derive(Default)]
struct LockRecord {
    /// The log that may hold unfolded records; `None` if never written.
    owner: Option<PathBuf>,
    id: u64,
}

fn read_lock(mut lock: &File, default: &Path) -> Result<LockRecord> {
    let mut b = vec![];
    lock.seek(SeekFrom::Start(0))?;
    lock.take(1 << 16).read_to_end(&mut b)?;
    let n = b.len().min(8);
    if ![LOCK_MAGIC_V1, LOCK_MAGIC].iter().any(|m| b[..n] == m[..n]) {
        return Err(invalid("lockfile holds unrelated data; move <store>.lock aside".into()));
    }
    let (id, rest) = if b.starts_with(&LOCK_MAGIC) {
        match b.get(8..16) {
            Some(id) => (u64::from_le_bytes(id.try_into().unwrap()), b.get(16..)),
            None => (0, None),
        }
    } else {
        (0, b.get(8..))
    };
    let owner = match rest {
        Some([b'D']) => Some(default.to_owned()),
        Some([b'C', path @ ..]) => std::str::from_utf8(path).ok().filter(|p| !p.is_empty()).map(PathBuf::from),
        _ => None,
    };
    Ok(LockRecord { owner, id })
}

/// Follows symlinks so every name of a store shares one log, lockfile and sidecars.
fn resolve(path: &Path) -> PathBuf {
    if let Ok(real) = path.canonicalize() {
        return real;
    }
    // A store that does not exist yet may still sit in a linked directory.
    let parent = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    match (parent.canonicalize(), path.file_name()) {
        (Ok(dir), Some(name)) => dir.join(name),
        _ => path.to_owned(),
    }
}

/// The open log of a writer; empty only while the file is being replaced.
pub(crate) struct Log(Option<File>);

impl Log {
    fn file(&self) -> Result<&File> {
        self.0.as_ref().ok_or_else(|| Error::other("log was not reopened"))
    }
}

/// Exclusive writer access; derefs to the locked handle's log.
pub(crate) struct Writer {
    log: Log,
    // Dropping this releases the lock.
    _lock: File,
}

impl std::ops::Deref for Writer {
    type Target = Log;
    fn deref(&self) -> &Log {
        &self.log
    }
}

impl std::ops::DerefMut for Writer {
    fn deref_mut(&mut self) -> &mut Log {
        &mut self.log
    }
}

fn open_shared(path: &Path) -> Result<File> {
    private_options().read(true).write(true).create(true).truncate(false).open(path)
}

fn invalid(msg: String) -> Error {
    Error::new(ErrorKind::InvalidInput, msg)
}

impl Store {
    /// Opens a store; with `create`, a missing one starts empty.
    pub fn open(path: &Path, create: bool) -> Result<Self> {
        let path = resolve(path);
        Self::open_with_log(&path, create, &log_path(&path))
    }

    pub fn open_with_log(path: &Path, create: bool, wal: &Path) -> Result<Self> {
        let path = &resolve(path);
        for file in store_files(path) {
            if same_file(wal, &file)? || same_file(&sidecar(wal, ".tmp"), &file)? {
                return Err(invalid("store and WAL must be separate".into()));
            }
        }
        match File::open(wal) {
            Ok(f) => check_wal(&f, wal)?,
            Err(e) if e.kind() == ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
        if !create && !path.exists() && !wal.exists() && !Self::lock_record(path).owner.is_some_and(|p| p.exists()) {
            return Err(Error::new(ErrorKind::NotFound, format!("no memory at {}", path.display())));
        }
        let mut s = Self {
            path: path.to_owned(),
            wal: wal.to_owned(),
            base: segment(&[], 0)?,
            base_file: None,
            base_dead: vec![],
            log_file: 0,
            log_at: 0,
            tail: None,
            notes: vec![],
            delta: OnceLock::new(),
            next_id: 1,
            store_id: 0,
        };
        s.refresh()?;
        Ok(s)
    }

    fn lock_record(path: &Path) -> LockRecord {
        // Readers never lock, so a missing or unreadable lockfile just says nothing.
        File::open(sidecar(path, ".lock")).and_then(|f| read_lock(&f, &log_path(path))).unwrap_or_default()
    }

    /// Picks up changes made by other processes.
    pub fn refresh(&mut self) -> Result<()> {
        self.refresh_from(None)
    }

    /// The log a reader replays: the lockfile's owner, else the configured one.
    fn readable_log(&self) -> Result<PathBuf> {
        let record = Self::lock_record(&self.path);
        let expected = Some(self.base.store_id()).filter(|&id| id != 0).or(Some(record.id).filter(|&id| id != 0));
        if let Some((head, records)) = peek(&self.wal).filter(|(h, _)| h.id != 0) {
            let mine_default = same_file(&self.wal, &log_path(&self.path))?;
            if expected.map_or(!mine_default, |id| id != head.id && (records || !mine_default)) {
                return Err(foreign(&self.wal));
            }
        }
        // A former owner now used by another store is not ours to read.
        let owner = record.owner.filter(|owner| {
            peek(owner).is_some_and(|(h, _)| h.id == 0 || expected.is_none_or(|id| id == h.id))
        });
        Ok(owner.unwrap_or_else(|| self.wal.clone()))
    }

    fn refresh_from(&mut self, locked: Option<&File>) -> Result<()> {
        for _ in 0..8 {
            if self.base_replaced()? {
                self.load_base()?;
            }
            let opened;
            let log = match locked {
                Some(l) => l,
                None => match File::open(self.readable_log()?) {
                    Ok(f) => {
                        opened = f;
                        &opened
                    }
                    Err(e) if e.kind() == ErrorKind::NotFound => return Ok(()),
                    Err(e) => return Err(e),
                },
            };
            let Some(LogHead { gen, .. }) = log_head(log) else { return Ok(()) };
            if gen < self.base.gen() {
                return Ok(());
            }
            if gen == self.base.gen() {
                let file = file_identity_handle(log)?.1;
                if file != self.log_file || log.metadata()?.len() < self.log_at || !self.tail_intact(log) {
                    // First use, or the store was deleted and started again.
                    self.load_base()?;
                    self.log_file = file;
                }
                self.replay(log)?;
                if log_head(log).is_some_and(|h| h.gen == gen) {
                    return Ok(());
                }
            }
            // The base was replaced meanwhile.
        }
        Err(Error::other(format!("{}: log is newer than the index", self.path.display())))
    }

    /// File identities are reused, so also compare the generation on disk.
    fn base_replaced(&self) -> Result<bool> {
        Ok(file_identity(&self.path)? != self.base_file
            || self.base_file.is_some() && disk_gen(&self.path).is_some_and(|g| g != self.base.gen()))
    }

    /// Inodes are reused, so also check that the last applied record is still there.
    fn tail_intact(&self, log: &File) -> bool {
        self.tail.is_none_or(|(at, head)| {
            let mut now = [0; 8];
            read_exact_at(log, &mut now, at).is_ok() && now == head
        })
    }

    fn load_base(&mut self) -> Result<()> {
        let (base, file) = match File::open(&self.path) {
            Ok(f) => {
                let id = file_identity_handle(&f)?;
                let base = Segment::open(Bytes::Mapped(Map::new(&f)?))
                    .map_err(|e| Error::new(e.kind(), format!("{}: {e}", self.path.display())))?;
                (base, Some(id))
            }
            Err(e) if e.kind() == ErrorKind::NotFound => (segment(&[], 0)?, None),
            Err(e) => return Err(e),
        };
        self.base_file = file;
        self.next_id = base.next_id().max(1);
        self.base = base;
        self.base_dead.clear();
        self.notes.clear();
        self.delta = OnceLock::new();
        self.log_at = 0;
        self.tail = None;
        Ok(())
    }

    /// Applies complete records past `log_at`; a torn tail is left for later.
    ///
    /// Damage followed by more log is `InvalidData`, and nothing is applied or truncated.
    fn replay(&mut self, mut log: &File) -> Result<()> {
        let Some(head) = log_head(log) else { return Ok(()) };
        self.log_at = self.log_at.max(head.len);
        let len = log.metadata()?.len();
        if len > MAX_LOG {
            let msg = format!("{}: log of {len} bytes is too large; log left untouched", self.path.display());
            return Err(Error::new(ErrorKind::InvalidData, msg));
        }
        if len <= self.log_at {
            return Ok(());
        }
        let mut b = vec![];
        let mut attempts = 0;
        let records = loop {
            b.clear();
            log.seek(SeekFrom::Start(self.log_at))?;
            log.take(MAX_LOG - self.log_at).read_to_end(&mut b)?;
            match scan(&b, head.frame) {
                Ok(records) => break records,
                // An unlocked read can straddle a writer replacing a torn tail, so look again.
                Err(_) if attempts < 2 => std::thread::sleep(std::time::Duration::from_millis(5)),
                Err(what) => {
                    let msg = format!("{}: {what} in the log after byte {}; log left untouched", self.path.display(), self.log_at);
                    return Err(Error::new(ErrorKind::InvalidData, msg));
                }
            }
            attempts += 1;
        };
        let (mut at, mut dead) = (0, HashSet::new());
        for (changes, end) in records {
            for change in changes {
                match change {
                    Change::Add(n, replaces) => {
                        dead.extend(replaces);
                        self.next_id = self.next_id.max(n.id.saturating_add(1));
                        self.notes.push(n);
                    }
                    Change::Delete(id) => {
                        self.next_id = self.next_id.max(id.saturating_add(1));
                        dead.insert(id);
                    }
                }
            }
            self.tail = Some((self.log_at + at as u64, b[at..at + 8].try_into().unwrap()));
            at = end;
        }
        if at == 0 {
            return Ok(());
        }
        self.log_at += at as u64;
        if !dead.is_empty() {
            self.notes.retain(|n| !dead.contains(&n.id));
            let docs = self.base.docs().iter().enumerate();
            self.base_dead.extend(docs.filter(|(_, d)| d.text_len > 0 && dead.contains(&d.id)).map(|(i, _)| i as u32));
            self.base_dead.sort_unstable();
            self.base_dead.dedup();
        }
        // Rebuilt on the next `views`; clearing keeps multi-add ingest O(N) overall.
        self.delta = OnceLock::new();
        Ok(())
    }

    pub fn views(&self) -> [View<'_>; 2] {
        let delta = self.delta.get_or_init(|| delta_segment(&self.notes));
        [View { seg: &self.base, dead: &self.base_dead }, View { seg: delta, dead: &[] }]
    }

    /// Number of uncompacted passages in the WAL delta without forcing a rebuild.
    pub fn delta_len(&self) -> usize {
        self.notes.len()
    }

    /// Number of live passages.
    pub fn len(&self) -> usize {
        self.base.len().saturating_sub(self.base_dead.len()) + self.notes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Size of the index and the log on disk.
    pub fn disk_bytes(&self) -> (u64, u64) {
        let size = |p: &Path| std::fs::metadata(p).map_or(0, |m| m.len());
        let log = Self::lock_record(&self.path).owner.filter(|p| p.exists());
        (size(&self.path), size(log.as_deref().unwrap_or(&self.wal)))
    }

    /// Runs `f` with the store locked and all earlier changes applied.
    fn locked<T>(&mut self, f: impl FnOnce(&mut Self, &mut Log) -> Result<T>) -> Result<T> {
        // Dropping the file releases the lock.
        let mut log = self.lock()?;
        f(self, &mut log)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub(crate) fn wal_path(&self) -> &Path { &self.wal }

    pub fn compact_now(&mut self) -> Result<()> {
        self.locked(Self::compact)
    }

    pub(crate) fn revision(&self) -> (u64, u64, u64, u64) {
        let tail = self.tail.map_or(0, |(_, head)| u64::from_le_bytes(head));
        (self.base.gen(), self.log_file, self.log_at, tail)
    }

    pub(crate) fn next_id(&self) -> u32 {
        self.next_id
    }

    pub(crate) fn lock(&mut self) -> Result<Writer> {
        let lock = open_shared(&sidecar(&self.path, ".lock"))?;
        lock_exclusive(&lock)?;
        self.take_over(&lock)?;
        let file = open_shared(&self.wal)?;
        check_wal(&file, &self.wal)?;
        self.refresh_from(Some(&file))?;
        let head = log_head(&file);
        let len = file.metadata()?.len();
        let mut log = Log(Some(file));
        match head {
            // An empty legacy header is rewritten to carry the store id.
            Some(h) if h.gen == self.base.gen() && (len > h.len || h.id == self.store_id) => {
                if len > self.log_at {
                    // A torn record from a writer that died; replay refused anything worse.
                    log.file()?.set_len(self.log_at)?;
                }
            }
            _ => self.reset_log(&mut log)?,
        }
        Ok(Writer { log, _lock: lock })
    }

    /// Settles the store id, refusing a log that carries another one.
    fn identify(&mut self, record: &LockRecord) -> Result<()> {
        let default = log_path(&self.path);
        let mut known = Some(self.base.store_id()).filter(|&id| id != 0).or(Some(record.id).filter(|&id| id != 0));
        let mine_default = same_file(&self.wal, &default)?;
        if let Some((head, records)) = peek(&self.wal).filter(|(h, _)| h.id != 0) {
            match known {
                Some(id) if id != head.id && (records || !mine_default) => return Err(foreign(&self.wal)),
                None if !mine_default => return Err(foreign(&self.wal)),
                None => known = Some(head.id),
                _ => {}
            }
        }
        let known = known.or_else(|| peek(&default).map(|(h, _)| h.id).filter(|&id| id != 0));
        self.store_id = known.unwrap_or_else(new_store_id);
        Ok(())
    }

    /// Makes `self.wal` the only log that may hold unfolded records.
    fn take_over(&mut self, lock: &File) -> Result<()> {
        if self.base_replaced()? {
            self.load_base()?;
        }
        let default = log_path(&self.path);
        let record = read_lock(lock, &default)?;
        self.identify(&record)?;
        let recorded = record.owner;
        let owner = recorded.clone().unwrap_or_else(|| default.clone());
        let mine_default = same_file(&self.wal, &default)?;
        let same_owner = same_file(&self.wal, &owner)?;
        if !same_owner {
            self.fold(&owner, true)?;
            if !mine_default && !same_file(&default, &owner)? {
                self.fold(&default, false)?;
            }
            // Only the owner's stale records are known to be in the base already.
            if has_stale_records(&self.wal, self.base.gen())? {
                let at = self.wal.display();
                return Err(Error::other(format!("{at}: holds records the index never folded; move it aside")));
            }
        }
        if record.id == self.store_id && recorded.is_some() && same_owner {
            return Ok(());
        }
        let mut new = LOCK_MAGIC.to_vec();
        new.extend_from_slice(&self.store_id.to_le_bytes());
        if mine_default {
            new.push(b'D');
        } else {
            let path = canonical(&self.wal)?;
            new.push(b'C');
            new.extend(path.to_str().ok_or_else(|| invalid("WAL path must be UTF-8".into()))?.bytes());
        }
        // Written before truncating, so a crash never leaves the lockfile empty.
        write_all_at(lock, &new, 0)?;
        lock.set_len(new.len() as u64)?;
        lock.sync_data()?;
        sync_dir(&self.path)
    }

    /// Folds another log's pending records into the base and empties it.
    fn fold(&mut self, other: &Path, owner: bool) -> Result<()> {
        let file = match private_options().read(true).write(true).open(other) {
            Ok(f) => f,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(e),
        };
        // An unrelated file at a former WAL path is left untouched.
        if check_wal(&file, other).is_err() {
            return Ok(());
        }
        let Some(head) = log_head(&file) else { return Ok(()) };
        if file.metadata()?.len() <= head.len
            || head.id != 0 && head.id != self.store_id
            || head.gen > self.base.gen()
            || head.gen < self.base.gen() && !owner
        {
            return Ok(());
        }
        let own = std::mem::replace(&mut self.wal, other.to_owned());
        let done = self.fold_log(&mut Log(Some(file)), head.gen);
        self.wal = own;
        self.log_file = 0;
        self.load_base()?;
        done
    }

    fn fold_log(&mut self, log: &mut Log, gen: u64) -> Result<()> {
        if gen < self.base.gen() {
            return self.reset_log(log);
        }
        self.load_base()?;
        self.replay(log.file()?)?;
        self.compact(log)
    }

    /// Replaces the log with an empty one, so a crash never leaves it without a header.
    fn reset_log(&mut self, log: &mut Log) -> Result<()> {
        let mut h = LOG_MAGIC.to_vec();
        h.extend_from_slice(&self.base.gen().to_le_bytes());
        h.extend_from_slice(&self.store_id.to_le_bytes());
        // Windows cannot replace a file this process still holds open.
        log.0 = None;
        let replaced = replace_file(&self.wal, &h);
        log.0 = Some(open_shared(&self.wal)?);
        replaced?;
        self.log_file = file_identity_handle(log.file()?)?.1;
        self.log_at = h.len() as u64;
        self.tail = None;
        Ok(())
    }

    fn append(&mut self, log: &mut Log, payload: &[u8]) -> Result<()> {
        // A compaction may have replaced the base and then failed.
        if disk_gen(&self.path).is_some_and(|g| g > self.base.gen()) {
            self.load_base()?;
        }
        // Writing without a current header would overwrite it, so finish the reset first.
        let head = match log_head(log.file()?) {
            Some(h) if h.gen == self.base.gen() && self.log_at >= h.len => h,
            _ => {
                self.reset_log(log)?;
                log_head(log.file()?).ok_or_else(|| Error::other("log header missing after reset"))?
            }
        };
        if self.log_at.saturating_add((head.frame + payload.len()) as u64) > MAX_LOG {
            return Err(invalid(format!("record would grow the log past {MAX_LOG} bytes")));
        }
        let b = record(payload, head.frame);
        let file = log.file()?;
        if let Err(e) = write_all_at(file, &b, self.log_at).and_then(|_| file.sync_data()) {
            let _ = file.set_len(self.log_at);
            return Err(e);
        }
        self.replay(file)?;
        if self.log_at > COMPACT_AT {
            // The change is already durable, so a failed compaction must not report failure.
            if let Err(e) = self.compact(log) {
                use std::io::Write;
                let _ = writeln!(std::io::stderr(), "bab: compacting {}: {e}", self.path.display());
            }
        }
        Ok(())
    }

    /// Stores a note durably and returns its id, deleting `replaces` in the same step.
    pub fn add(&mut self, session: &str, day: i32, text: &str, replaces: Option<u32>) -> Result<u32> {
        let mut log = self.lock()?;
        self.add_locked(&mut log, session, day, text, replaces, 0)
    }

    /// Checks a note against the limits every write path shares.
    pub fn check_note(session: &str, text: &str) -> Result<()> {
        let text = text.trim();
        if text.is_empty() || text.len() > MAX_TEXT {
            return Err(invalid(format!("text must be 1 to {MAX_TEXT} bytes")));
        }
        if session.len() > 256 || session.chars().any(char::is_control) {
            return Err(invalid("session must be one line of at most 256 bytes".into()));
        }
        Ok(())
    }

    /// Stores `(session, day, text)` notes in one record, so all or none survive.
    pub fn add_many(&mut self, rows: &[(String, i32, String)]) -> Result<()> {
        rows.iter().try_for_each(|(session, _, text)| Self::check_note(session, text))?;
        if rows.is_empty() {
            return Ok(());
        }
        let mut log = self.lock()?;
        if u64::from(self.next_id) + rows.len() as u64 > u64::from(u32::MAX) {
            return Err(invalid("passage id space exhausted".into()));
        }
        let mut payload = vec![BATCH];
        for (id, (session, day, text)) in (self.next_id..).zip(rows) {
            let note = Note { id, day: *day, session: session.clone(), text: text.trim().into(), tier: 0 };
            let rec = encode(&Change::Add(note, None));
            payload.extend_from_slice(&(rec.len() as u32).to_le_bytes());
            payload.extend_from_slice(&rec);
        }
        if u32::try_from(payload.len()).is_err() {
            return Err(invalid("batch exceeds 4 GiB".into()));
        }
        self.append(&mut log, &payload)
    }

    /// `tier` is [`Input::tier`]; it is durable in the log before any sidecar is written.
    pub(crate) fn add_locked(
        &mut self,
        log: &mut Log,
        session: &str,
        day: i32,
        text: &str,
        replaces: Option<u32>,
        tier: u8,
    ) -> Result<u32> {
        Self::check_note(session, text)?;
        if let Some(id) = replaces.filter(|&id| !self.contains(id)) {
            return Err(invalid(format!("no passage #{id} to replace")));
        }
        let id = self.next_id;
        if id == u32::MAX {
            return Err(invalid("passage id space exhausted".into()));
        }
        let note = Note { id, day, session: session.into(), text: text.trim().into(), tier };
        self.append(log, &encode(&Change::Add(note, replaces)))?;
        Ok(id)
    }

    pub fn delete(&mut self, id: u32) -> Result<bool> {
        self.locked(|s, log| s.delete_locked(log, id))
    }

    // Quarantined IDs must survive replay without publishing the text.
    pub(crate) fn reserve_locked(&mut self, log: &mut Log) -> Result<()> {
        if self.next_id == u32::MAX {
            return Err(invalid("passage id space exhausted".into()));
        }
        self.append(log, &encode(&Change::Delete(self.next_id)))
    }

    pub(crate) fn delete_locked(&mut self, log: &mut Log, id: u32) -> Result<bool> {
        let found = self.contains(id);
        if found {
            self.append(log, &encode(&Change::Delete(id)))?;
        }
        Ok(found)
    }

    pub(crate) fn contains(&self, id: u32) -> bool {
        let live = |(i, d): (usize, &crate::index::Doc)| {
            d.id == id && d.text_len > 0 && self.base_dead.binary_search(&(i as u32)).is_err()
        };
        id != 0 && (self.notes.iter().any(|n| n.id == id) || self.base.docs().iter().enumerate().any(live))
    }

    /// Folds the log into a new base.
    pub(crate) fn compact(&mut self, log: &mut Log) -> Result<()> {
        self.compact_retaining(log, |_| true)
    }

    pub(crate) fn compact_retaining(&mut self, log: &mut Log, retain: impl Fn(&Input) -> bool) -> Result<()> {
        let docs = self.base.docs().iter().enumerate().filter(|(_, d)| d.text_len > 0);
        let keep = docs.map(|(i, _)| self.base_dead.binary_search(&(i as u32)).is_err());
        let live = self.base.inputs().zip(keep).filter(|x| x.1).map(|x| x.0);
        let all: Vec<Input> = live.filter(retain).chain(self.notes.iter().map(input)).collect();
        let bytes = build_owned(&all, self.base.gen() + 1, self.next_id, self.store_id);
        replace_file(&self.path, &bytes)?;
        self.load_base()?;
        self.reset_log(log)
    }

    /// Replaces the index while reserving IDs assigned to imported facts.
    ///
    /// Refuses to drop notes added to the store.
    pub fn rebuild(&mut self, inputs: &[Input]) -> Result<()> {
        self.locked(|s, log| s.rebuild_locked(log, inputs))
    }

    pub(crate) fn rebuild_locked(&mut self, log: &mut Log, inputs: &[Input]) -> Result<()> {
        let turns = self.base.docs().iter().any(|d| d.flags & crate::index::TURN != 0);
        if !self.notes.is_empty() || turns {
            return Err(invalid(format!("{} holds added notes; build into another path", self.path.display())));
        }
        let next = inputs.iter().map(|r| r.id.saturating_add(1)).max().unwrap_or(1).max(self.next_id);
        let bytes = build_owned(inputs, self.base.gen() + 1, next, self.store_id);
        // Rebuilding unchanged input would only wear the disk; compare payload after the 128-byte header.
        if self.base_file.is_some()
            && self.base_dead.is_empty()
            && self.base.next_id() == next
            && self.base.store_id() == self.store_id
            && self.base.raw().len() == bytes.len()
            && self.base.raw().get(128..) == bytes.get(128..)
        {
            return Ok(());
        }
        replace_file(&self.path, &bytes)?;
        self.load_base()?;
        self.reset_log(log)
    }
}

fn input(n: &Note) -> Input<'_> {
    Input { id: n.id, session: &n.session, day: n.day, line: 0, text: &n.text, turn: true, tier: n.tier }
}

enum Change {
    /// A note and the id it replaces; one record, so a crash keeps either the old or the new.
    Add(Note, Option<u32>),
    Delete(u32),
}

fn encode(c: &Change) -> Vec<u8> {
    let mut b = vec![];
    match c {
        Change::Add(n, replaces) => {
            b.push(if n.tier == 0 { ADD } else { ADD_TRUSTED });
            b.extend_from_slice(&replaces.unwrap_or(0).to_le_bytes());
            b.extend_from_slice(&n.id.to_le_bytes());
            b.extend_from_slice(&n.day.to_le_bytes());
            if n.tier != 0 {
                b.push(n.tier);
            }
            b.extend_from_slice(&(n.session.len() as u32).to_le_bytes());
            b.extend_from_slice(n.session.as_bytes());
            b.extend_from_slice(n.text.as_bytes());
        }
        Change::Delete(id) => {
            b.push(DELETE);
            b.extend_from_slice(&id.to_le_bytes());
        }
    }
    b
}

fn decode(b: &[u8]) -> Option<Change> {
    let word = |at: usize| Some(u32::from_le_bytes(b.get(at..at + 4)?.try_into().unwrap()));
    match *b.first()? {
        op @ (ADD | ADD_TRUSTED) => {
            let (tier, len_at) = if op == ADD { (0, 13) } else { (*b.get(13)?, 14) };
            let body: usize = len_at + 4;
            let at = body.checked_add(word(len_at)? as usize)?;
            let session = std::str::from_utf8(b.get(body..at)?).ok()?.into();
            let text = std::str::from_utf8(b.get(at..)?).ok()?.into();
            let note = Note { id: word(5)?, day: word(9)? as i32, session, text, tier };
            Some(Change::Add(note, word(1).filter(|&id| id != 0)))
        }
        DELETE if b.len() == 5 => Some(Change::Delete(word(1)?)),
        _ => None,
    }
}

/// Decodes one log record, expanding a batch.
fn decode_all(b: &[u8]) -> Option<Vec<Change>> {
    let Some((&BATCH, mut rest)) = b.split_first() else { return decode(b).map(|c| vec![c]) };
    let mut out = vec![];
    while !rest.is_empty() {
        let (len, tail) = rest.split_first_chunk::<4>()?;
        let (rec, tail) = tail.split_at_checked(u32::from_le_bytes(*len) as usize)?;
        out.push(decode(rec)?);
        rest = tail;
    }
    Some(out)
}

/// Prefixes `payload` for a log with `frame`-byte prefixes.
fn record(payload: &[u8], frame: usize) -> Vec<u8> {
    let mut b = (payload.len() as u32).to_le_bytes().to_vec();
    b.extend_from_slice(&crc32c(payload).to_le_bytes());
    if frame == FRAME {
        b.extend_from_slice(&crc32c(&b).to_le_bytes());
    }
    b.extend_from_slice(payload);
    b
}

/// Whether the version 3 prefix at the start of `b` passes its own checksum.
fn sound_prefix(b: &[u8]) -> bool {
    b.get(..FRAME).is_some_and(|p| crc32c(&p[..8]).to_le_bytes() == p[8..])
}

/// Returns the unverified payload and its stored checksum from the record at the start of `b`.
fn claimed(b: &[u8], frame: usize) -> Option<(&[u8], u32)> {
    let (len, rest) = b.split_first_chunk::<4>()?;
    let crc = rest.first_chunk::<4>()?;
    if frame == FRAME && !sound_prefix(b) {
        return None;
    }
    let rec = b.get(frame..)?.get(..u32::from_le_bytes(*len) as usize).filter(|r| !r.is_empty())?;
    Some((rec, u32::from_le_bytes(*crc)))
}

/// Returns the payload of a complete, checksummed record at the start of `b`.
fn framed(b: &[u8], frame: usize) -> Option<&[u8]> {
    claimed(b, frame).filter(|&(rec, crc)| crc32c(rec) == crc).map(|x| x.0)
}

/// Whether the unreadable end of a log can only be an unfinished final record.
fn torn(rest: &[u8], frame: usize) -> bool {
    let zeros = |b: &[u8]| b.iter().all(|&x| x == 0);
    let Some(len) = rest.first_chunk::<4>().filter(|_| rest.len() >= frame && !zeros(rest)) else { return true };
    let end = (u32::from_le_bytes(*len) as usize).saturating_add(frame);
    if rest.get(end..).is_some_and(|after| !zeros(after)) {
        return false;
    }
    // A checksummed length is trustworthy, so record text is never mistaken for later records.
    if frame == FRAME && sound_prefix(rest) {
        return true;
    }
    // A damaged length can swallow later records, so look for any that still check out.
    // The checksum budget keeps crafted logs linear; running out means damage.
    let mut budget = rest.len().saturating_mul(4).saturating_add(1 << 20);
    !(1..rest.len().saturating_sub(frame)).any(|at| {
        if !matches!(rest[at + frame], ADD..=BATCH) {
            return false;
        }
        let Some((rec, crc)) = claimed(&rest[at..], frame) else { return false };
        let Some(left) = budget.checked_sub(rec.len()) else { return true };
        budget = left;
        crc32c(rec) == crc && decode_all(rec).is_some()
    })
}

/// Records and their end offsets.
type Records = Vec<(Vec<Change>, usize)>;

fn scan(b: &[u8], frame: usize) -> std::result::Result<Records, &'static str> {
    let (mut out, mut at) = (vec![], 0);
    while at < b.len() {
        let Some(rec) = framed(&b[at..], frame) else {
            if torn(&b[at..], frame) {
                break;
            }
            return Err("corrupt record");
        };
        let changes = decode_all(rec).ok_or("unknown record")?;
        at += frame + rec.len();
        out.push((changes, at));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::{Options, Searcher};
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

    struct Tmp(PathBuf);
    impl Tmp {
        fn new() -> Self {
            static N: AtomicU32 = AtomicU32::new(0);
            let name = format!("bab-test-{}-{}", std::process::id(), N.fetch_add(1, Relaxed));
            let d = std::env::temp_dir().join(name);
            std::fs::create_dir(&d).unwrap();
            Self(d)
        }
        fn store(&self) -> PathBuf {
            self.0.join("m.bab")
        }
    }
    impl Drop for Tmp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn find(s: &mut Store, q: &str) -> Vec<String> {
        s.refresh().unwrap();
        let p = Searcher::new().search(&s.views(), q, &Options::default());
        p.hits.iter().map(|h| h.text.to_string()).collect()
    }

    #[test]
    fn notes_survive_reopening_and_reach_other_handles() {
        let t = Tmp::new();
        assert!(Store::open(&t.store(), false).is_err());
        let mut a = Store::open(&t.store(), true).unwrap();
        let mut b = Store::open(&t.store(), true).unwrap();
        let id = a.add("", 5, "The deploy key lives in the vault", None).unwrap();
        assert_eq!(find(&mut b, "deploy key").len(), 1);
        let new = b.add("", 6, "The deploy key moved to the HSM", Some(id)).unwrap();
        assert_ne!(id, new);
        assert_eq!(find(&mut a, "deploy key"), ["The deploy key moved to the HSM"]);
        assert!(
            a.add("", 6, "x", Some(id)).is_err()
                && a.add("", 6, "  ", None).is_err()
                && a.add("a\nb", 6, "x", None).is_err()
        );
        drop((a, b));
        let mut c = Store::open(&t.store(), false).unwrap();
        assert_eq!(find(&mut c, "deploy key").len(), 1);
        assert!(c.delete(new).unwrap() && !c.delete(new).unwrap());
        assert!(find(&mut c, "deploy key").is_empty() && c.is_empty());
    }

    #[test]
    fn compaction_keeps_live_notes_ids_and_other_readers() {
        let t = Tmp::new();
        let mut a = Store::open(&t.store(), true).unwrap();
        let mut b = Store::open(&t.store(), true).unwrap();
        let first = a.add("s", 1, "zebra crossing", None).unwrap();
        let gone = a.add("s", 1, "zebra stripes", None).unwrap();
        a.delete(gone).unwrap();
        assert_eq!(find(&mut b, "zebra").len(), 1);
        let big = "padding text ".repeat(4000);
        (0..8).for_each(|_| assert!(a.add("p", 1, &big, None).is_ok()));
        assert!(a.base.gen() > 0 && a.log_at < COMPACT_AT);
        for s in [&mut a, &mut b] {
            assert_eq!(find(s, "zebra"), ["zebra crossing"]);
            assert_eq!(s.len(), 9);
        }
        assert!(b.delete(first).unwrap());
        assert!(find(&mut a, "zebra").is_empty());
        assert!(a.add("s", 1, "new", None).unwrap() > gone);
    }

    #[test]
    fn torn_tails_and_stale_logs_are_ignored() {
        let t = Tmp::new();
        let mut a = Store::open(&t.store(), true).unwrap();
        a.add("", 1, "alpha note", None).unwrap();
        let log = log_path(&t.store());
        let whole = std::fs::read(&log).unwrap();
        a.add("", 1, "beta note", None).unwrap();
        let both = std::fs::read(&log).unwrap();
        for cut in whole.len()..both.len() {
            std::fs::write(&log, &both[..cut]).unwrap();
            let mut s = Store::open(&t.store(), false).unwrap();
            assert_eq!(find(&mut s, "note"), ["alpha note"]);
        }
        let mut s = Store::open(&t.store(), false).unwrap();
        s.add("", 1, "gamma note", None).unwrap();
        assert_eq!(find(&mut Store::open(&t.store(), false).unwrap(), "note").len(), 2);

        // A crash while replacing a note must leave the old one or the new one.
        let before = std::fs::read(&log).unwrap();
        s.add("", 1, "omega text", Some(1)).unwrap();
        let after = std::fs::read(&log).unwrap();
        for cut in before.len()..=after.len() {
            std::fs::write(&log, &after[..cut]).unwrap();
            let mut s = Store::open(&t.store(), false).unwrap();
            let all = [find(&mut s, "alpha"), find(&mut s, "omega")].concat();
            let has = |t: &str| all.iter().any(|x| x == t);
            assert_eq!((has("alpha note"), has("omega text")), (cut < after.len(), cut == after.len()));
        }
        std::fs::write(&log, &before).unwrap();
        let mut s = Store::open(&t.store(), false).unwrap();

        // A crash after replacing the base but before resetting the log.
        let old = std::fs::read(&log).unwrap();
        s.locked(|s, log| s.compact(log)).unwrap();
        std::fs::write(&log, &old).unwrap();
        let mut s = Store::open(&t.store(), false).unwrap();
        assert_eq!(find(&mut s, "note").len(), 2);
        s.add("", 1, "delta note", None).unwrap();
        assert_eq!(find(&mut Store::open(&t.store(), false).unwrap(), "note").len(), 3);
    }

    #[test]
    fn a_failed_compaction_still_reports_the_note_as_saved() {
        let t = Tmp::new();
        let mut a = Store::open(&t.store(), true).unwrap();
        // A directory in the way of the temporary file makes every compaction fail.
        std::fs::create_dir(t.0.join("m.bab.tmp")).unwrap();
        let big = "padding text ".repeat(30_000);
        a.add("", 1, &big, None).unwrap();
        a.add("", 1, "zebra", None).unwrap();
        assert_eq!((a.base.gen(), a.len()), (0, 2));
        assert_eq!(find(&mut Store::open(&t.store(), false).unwrap(), "zebra"), ["zebra"]);
    }

    #[test]
    fn a_failed_log_reset_never_overwrites_the_header() {
        let t = Tmp::new();
        let mut a = Store::open(&t.store(), true).unwrap();
        a.add("", 1, "first note", None).unwrap();
        let mut log = a.lock().unwrap();
        let block = sidecar(&log_path(&t.store()), ".tmp");
        std::fs::create_dir(&block).unwrap();
        assert!(a.compact(&mut log).is_err());
        let saved = std::fs::read(log_path(&t.store())).unwrap();
        for _ in 0..2 {
            assert!(a.add_locked(&mut log, "", 1, "second note", None, 0).is_err());
            assert_eq!(std::fs::read(log_path(&t.store())).unwrap(), saved);
        }
        std::fs::remove_dir(&block).unwrap();
        a.add_locked(&mut log, "", 1, "third note", None, 0).unwrap();
        drop(log);
        assert_eq!(find(&mut Store::open(&t.store(), false).unwrap(), "note").len(), 2);
    }

    #[test]
    fn an_oversized_log_is_refused() {
        let t = Tmp::new();
        Store::open(&t.store(), true).unwrap().add("", 1, "kept", None).unwrap();
        let log = File::options().write(true).open(log_path(&t.store())).unwrap();
        log.set_len(MAX_LOG + 1).unwrap();
        let e = Store::open(&t.store(), false).map(|_| ()).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::InvalidData);
        assert_eq!(log.metadata().unwrap().len(), MAX_LOG + 1);
    }

    #[test]
    fn resync_work_is_bounded() {
        // Every ninth byte claims a 64 KiB record; unbounded checksumming would take hours.
        let mut b = vec![0xff; FRAME_V2];
        b.extend([0, 0, 1, 0, 0, 0, 0, 0, ADD].repeat(1 << 19));
        assert!(!torn(&b, FRAME_V2));
    }

    #[test]
    fn a_record_embedded_in_torn_text_is_not_corruption() {
        let inner = record(&encode(&Change::Delete(7)), FRAME);
        let mut payload = vec![ADD; 20];
        payload.extend_from_slice(&inner);
        payload.extend([b'x'; 20]);
        let outer = record(&payload, FRAME);
        for cut in FRAME..outer.len() {
            assert!(torn(&outer[..cut], FRAME), "{cut}");
        }
    }

    #[test]
    fn version_2_logs_are_still_read_and_extended() {
        let t = Tmp::new();
        let mut log = LOG_MAGIC_V2.to_vec();
        log.extend([0; 8]);
        log.extend(5u64.to_le_bytes());
        let note = Note { id: 1, day: 1, session: String::new(), text: "old note".into(), tier: 0 };
        log.extend(record(&encode(&Change::Add(note, None)), FRAME_V2));
        std::fs::write(log_path(&t.store()), log).unwrap();
        Store::open(&t.store(), false).unwrap().add("", 1, "new note", None).unwrap();
        assert!(std::fs::read(log_path(&t.store())).unwrap().starts_with(&LOG_MAGIC_V2));
        assert_eq!(find(&mut Store::open(&t.store(), false).unwrap(), "note").len(), 2);
    }

    #[test]
    fn a_base_rewritten_under_the_same_identity_is_reloaded() {
        let t = Tmp::new();
        let mut a = Store::open(&t.store(), true).unwrap();
        a.add("", 1, "old note", None).unwrap();
        a.compact_now().unwrap();
        let doc = Input { id: 9, session: "", day: 1, line: 0, text: "new note", turn: true, tier: 0 };
        let bytes = build_owned(&[doc], a.base.gen() + 1, 10, a.base.store_id());
        // Writing in place keeps the inode.
        std::fs::write(t.store(), bytes).unwrap();
        assert_eq!(find(&mut a, "note"), ["new note"]);
    }

    #[test]
    fn a_recreated_store_replaces_what_readers_hold() {
        let t = Tmp::new();
        let mut a = Store::open(&t.store(), true).unwrap();
        a.add("", 1, "old note", None).unwrap();
        let mut b = Store::open(&t.store(), false).unwrap();
        std::fs::remove_file(log_path(&t.store())).unwrap();
        Store::open(&t.store(), true).unwrap().add("", 1, "new note, longer than the old one", None).unwrap();
        assert_eq!(find(&mut b, "note"), ["new note, longer than the old one"]);
    }

    #[test]
    fn rebuild_replaces_files_but_never_notes() {
        let t = Tmp::new();
        let doc = |text| Input { id: 0, session: "f.md", day: 0, line: 1, text, turn: false, tier: 0 };
        let mut a = Store::open(&t.store(), true).unwrap();
        a.rebuild(&[doc("old page")]).unwrap();
        let mut b = Store::open(&t.store(), false).unwrap();
        a.rebuild(&[doc("new page")]).unwrap();
        assert_eq!(find(&mut b, "page"), ["new page"]);
        let id = || file_identity(&t.store()).unwrap();
        let before = id();
        a.rebuild(&[doc("new page")]).unwrap();
        assert_eq!(id(), before, "unchanged input must not rewrite the file");
        let id = b.add("", 1, "a note", None).unwrap();
        assert!(a.rebuild(&[]).is_err());
        assert!(b.delete(id).unwrap() && !b.delete(0).unwrap());
        a.rebuild(&[doc("third page"), doc("fourth page")]).unwrap();
        assert!(!b.delete(id).unwrap(), "a deleted id must not reach a file passage");
        assert!(a.add("", 1, "x", None).unwrap() > id);
    }

    #[test]
    fn unrelated_files_are_never_truncated() {
        let t = Tmp::new();
        let log = log_path(&t.store());
        std::fs::write(&log, "server log line\n").unwrap();
        assert!(Store::open(&t.store(), true).is_err());
        assert_eq!(std::fs::read(&log).unwrap(), b"server log line\n");
        // A torn header is our own unfinished write.
        std::fs::write(&log, &LOG_MAGIC[..5]).unwrap();
        Store::open(&t.store(), true).unwrap().add("", 1, "kept", None).unwrap();
        std::fs::write(sidecar(&t.store(), ".lock"), "pid 1234").unwrap();
        assert!(Store::open(&t.store(), true).unwrap().add("", 1, "x", None).is_err());
        assert_eq!(std::fs::read(sidecar(&t.store(), ".lock")).unwrap(), b"pid 1234");
    }

    #[test]
    fn custom_and_default_logs_hand_over_without_loss() {
        let t = Tmp::new();
        let wal = t.0.join("custom.wal");
        let mut a = Store::open_with_log(&t.store(), true, &wal).unwrap();
        let mut b = Store::open(&t.store(), true).unwrap();
        a.add("", 1, "alpha note", None).unwrap();
        b.add("", 1, "beta note", None).unwrap();
        b.compact_now().unwrap();
        a.add("", 1, "gamma note", None).unwrap();
        b.add("", 1, "delta note", None).unwrap();
        let mut s = Store::open(&t.store(), false).unwrap();
        assert_eq!(find(&mut s, "note").len(), 4);
    }

    #[test]
    fn an_unfolded_stale_log_is_refused() {
        let t = Tmp::new();
        let wal = t.0.join("custom.wal");
        Store::open_with_log(&t.store(), true, &wal).unwrap().add("", 1, "only here", None).unwrap();
        let saved = std::fs::read(&wal).unwrap();
        // Forget the owner, as if a foreign writer had advanced the base.
        std::fs::remove_file(sidecar(&t.store(), ".lock")).unwrap();
        let mut b = Store::open(&t.store(), true).unwrap();
        b.compact_now().unwrap();
        assert!(Store::open_with_log(&t.store(), true, &wal).and_then(|mut s| s.add("", 1, "x", None)).is_err());
        assert_eq!(std::fs::read(&wal).unwrap(), saved);
    }

    #[test]
    fn wal_must_not_alias_store_files() {
        let t = Tmp::new();
        let names = ["m.bab", "m.bab.lock", "m.bab.tmp", "no/../m.bab", "m.bab.facts.json", "m.bab.turns.json"];
        for name in names.into_iter().chain(["m.bab.bfacts", "m.bab.bturns", "m.bab.bfacts.tmp", "m.bab.bturns.tmp"]) {
            assert!(Store::open_with_log(&t.store(), true, &t.0.join(name)).is_err(), "{name}");
        }
    }

    #[test]
    fn a_recreated_log_of_equal_identity_is_reread() {
        let t = Tmp::new();
        let mut a = Store::open(&t.store(), true).unwrap();
        a.add("", 1, "first note", None).unwrap();
        let log = log_path(&t.store());
        let mut b = Store::open(&t.store(), false).unwrap();
        let old = std::fs::read(&log).unwrap();
        a.add("", 1, "newer note", None).unwrap();
        let other = Tmp::new();
        let mut c = Store::open(&other.store(), true).unwrap();
        c.add("", 1, "other entry", None).unwrap();
        c.add("", 1, "second entry", None).unwrap();
        let mut replacement = std::fs::read(log_path(&other.store())).unwrap();
        assert!(replacement.len() > old.len());
        // Same store id, as when this store's own log is recreated.
        replacement[16..24].copy_from_slice(&old[16..24]);
        // Rewriting in place keeps the inode.
        std::fs::write(&log, &replacement).unwrap();
        assert_eq!(find(&mut b, "entry").len(), 2);
        assert!(find(&mut b, "first").is_empty());
    }

    #[test]
    fn a_corrupt_middle_record_is_never_truncated() {
        let t = Tmp::new();
        // Opened before any note, so its first refresh has to replay the damage.
        let mut early = Store::open(&t.store(), true).unwrap();
        let log = log_path(&t.store());
        let mut a = Store::open(&t.store(), true).unwrap();
        a.add("", 1, "note 0", None).unwrap();
        let first = std::fs::read(&log).unwrap().len();
        (1..20).for_each(|i| assert!(a.add("", 1, &format!("note {i}"), None).is_ok()));
        let good = std::fs::read(&log).unwrap();
        // Every byte of record 1: length, checksum, opcode, fields and text.
        for at in 24..first {
            for bit in [0x01, 0x80] {
                let mut bad = good.clone();
                bad[at] ^= bit;
                std::fs::write(&log, &bad).unwrap();
                let open = Store::open(&t.store(), true).map(|_| ()).unwrap_err();
                let refresh = early.refresh().unwrap_err();
                let add = early.add("", 1, "more", None).unwrap_err();
                for e in [open, refresh, add] {
                    assert_eq!(e.kind(), ErrorKind::InvalidData, "byte {at}: {e}");
                }
                assert_eq!(std::fs::read(&log).unwrap(), bad, "byte {at}");
            }
        }
        std::fs::write(&log, &good).unwrap();
        early.refresh().unwrap();
        assert_eq!(early.len(), 20);
    }

    #[test]
    fn a_zero_filled_tail_is_torn_not_corrupt() {
        let t = Tmp::new();
        Store::open(&t.store(), true).unwrap().add("", 1, "kept note", None).unwrap();
        let log = log_path(&t.store());
        let mut b = std::fs::read(&log).unwrap();
        b.extend([0; 4096]);
        std::fs::write(&log, &b).unwrap();
        let mut s = Store::open(&t.store(), false).unwrap();
        s.add("", 1, "next note", None).unwrap();
        assert_eq!(find(&mut Store::open(&t.store(), false).unwrap(), "note").len(), 2);
    }

    #[test]
    fn two_stores_cannot_share_a_wal() {
        let t = Tmp::new();
        let (one, two, wal) = (t.store(), t.0.join("other.bab"), t.0.join("shared.wal"));
        Store::open_with_log(&one, true, &wal).unwrap().add("", 1, "first owner", None).unwrap();
        let saved = std::fs::read(&wal).unwrap();
        let steal = |create| Store::open_with_log(&two, create, &wal).and_then(|mut s| s.add("", 1, "x", None));
        assert_eq!(steal(true).unwrap_err().kind(), ErrorKind::InvalidData);
        // Also once the second store has an identity of its own.
        Store::open(&two, true).unwrap().add("", 1, "second owner", None).unwrap();
        assert_eq!(steal(false).unwrap_err().kind(), ErrorKind::InvalidData);
        assert_eq!(std::fs::read(&wal).unwrap(), saved);
        // Compaction stamps the base, which keeps refusing without a lockfile.
        Store::open(&two, false).unwrap().compact_now().unwrap();
        std::fs::remove_file(sidecar(&two, ".lock")).unwrap();
        assert_eq!(steal(false).unwrap_err().kind(), ErrorKind::InvalidData);
    }

    #[test]
    fn legacy_logs_and_lockfiles_are_still_read() {
        let t = Tmp::new();
        let mut log = LOG_MAGIC_V1.to_vec();
        log.extend_from_slice(&0u64.to_le_bytes());
        let note = Note { id: 1, day: 1, session: String::new(), text: "legacy note".into(), tier: 0 };
        let rec = encode(&Change::Add(note, None));
        log.extend_from_slice(&(rec.len() as u32).to_le_bytes());
        log.extend_from_slice(&crc32c(&rec).to_le_bytes());
        log.extend_from_slice(&rec);
        std::fs::write(log_path(&t.store()), log).unwrap();
        std::fs::write(sidecar(&t.store(), ".lock"), [&LOCK_MAGIC_V1[..], b"D"].concat()).unwrap();
        let mut s = Store::open(&t.store(), false).unwrap();
        assert_eq!(find(&mut s, "note"), ["legacy note"]);
        s.add("", 1, "new note", None).unwrap();
        s.compact_now().unwrap();
        assert_ne!(s.base.store_id(), 0);
        assert_eq!(find(&mut Store::open(&t.store(), false).unwrap(), "note").len(), 2);
    }

    #[test]
    fn recorded_tiers_survive_compaction() {
        let t = Tmp::new();
        let mut a = Store::open(&t.store(), true).unwrap();
        let mut log = a.lock().unwrap();
        a.add_locked(&mut log, "", 1, "vetted note", None, 4).unwrap();
        a.compact(&mut log).unwrap();
        assert_eq!(a.base.docs().iter().map(|d| d.tier()).max(), Some(4));
    }

    #[cfg(unix)]
    #[test]
    fn a_symlinked_store_shares_its_files() {
        let t = Tmp::new();
        let link = t.0.join("link.bab");
        let mut a = Store::open(&t.store(), true).unwrap();
        a.add("", 1, "real note", None).unwrap();
        a.compact_now().unwrap();
        std::os::unix::fs::symlink(t.store(), &link).unwrap();
        std::os::unix::fs::symlink(&t.0, t.0.join("dir")).unwrap();
        for path in [link.clone(), t.0.join("dir/m.bab")] {
            Store::open(&path, false).unwrap().add("", 1, "linked note", None).unwrap();
        }
        assert_eq!(find(&mut a, "note").len(), 3);
        assert!(!t.0.join("link.bab.log").exists() && !t.0.join("link.bab.lock").exists());
    }

    #[test]
    fn concurrent_writers_lose_nothing() {
        let t = Tmp::new();
        std::thread::scope(|sc| {
            for w in 0..4 {
                let path = t.store();
                sc.spawn(move || {
                    let mut s = Store::open(&path, true).unwrap();
                    let pad = "lorem ipsum ".repeat(300);
                    (0..40).for_each(|i| assert!(s.add("", 1, &format!("w{w}n{i} {pad}"), None).is_ok()));
                });
            }
        });
        let s = Store::open(&t.store(), false).unwrap();
        let mut ids: Vec<u32> = s.views().iter().flat_map(|v| v.seg.inputs().map(|d| d.id)).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!((s.len(), ids.len()), (160, 160));
        assert!(s.base.gen() > 0);
    }

    #[test]
    fn five_hundred_sequential_adds_stay_exact() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Store>();
        let t = Tmp::new();
        let mut s = Store::open(&t.store(), true).unwrap();
        for i in 0..500 {
            let text = format!("zqx{i}");
            assert_eq!(s.add("s", 1, &text, None).unwrap(), i as u32 + 1);
        }
        assert_eq!(s.len(), 500);
        let mut ids: Vec<u32> = s.views().iter().flat_map(|v| v.seg.inputs().map(|d| d.id)).collect();
        ids.sort_unstable();
        assert_eq!(ids, (1..=500).collect::<Vec<_>>());
        let hits = find(&mut s, "zqx499");
        assert_eq!(hits.first().map(String::as_str), Some("zqx499"));
        assert_eq!(find(&mut s, "zqx0").first().map(String::as_str), Some("zqx0"));
        assert!(s.delete(251).unwrap());
        assert_eq!(s.len(), 499);
        assert!(!find(&mut s, "zqx250").contains(&"zqx250".to_string()));
        assert_eq!(find(&mut s, "zqx499"), hits);
        drop(s);
        let mut r = Store::open(&t.store(), false).unwrap();
        assert_eq!(r.len(), 499);
        let mut ids: Vec<u32> = r.views().iter().flat_map(|v| v.seg.inputs().map(|d| d.id)).collect();
        ids.sort_unstable();
        let want: Vec<u32> = (1..=500).filter(|&i| i != 251).collect();
        assert_eq!(ids, want);
        assert_eq!(find(&mut r, "zqx499"), hits);
        assert!(!find(&mut r, "zqx250").contains(&"zqx250".to_string()));
    }
}
