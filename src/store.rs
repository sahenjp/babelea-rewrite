//! A memory on disk: an immutable base segment plus an append-only log of later changes.
//!
//! Any number of processes may share a store. Writers hold an exclusive lock on the log;
//! readers never lock. Both files carry a generation, and a log only applies to the base
//! of the same generation, so a crash between the two steps of a compaction is harmless.

use crate::index::{build, Input, Segment};
use crate::search::View;
use crate::sys::{crc32c, Bytes, Map};
use std::collections::HashSet;
use std::fs::{File, OpenOptions};
use std::io::{Error, ErrorKind, Read, Result, Seek, SeekFrom, Write};
use std::os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

const LOG_MAGIC: [u8; 8] = *b"BABLOG\x01\0";
const LOG_HEAD: u64 = 16;
/// Log size that triggers folding it into the base.
const COMPACT_AT: u64 = 256 << 10;
const MAX_TEXT: usize = 1 << 20;

const ADD: u8 = 1;
const DELETE: u8 = 2;

#[derive(Debug, Clone)]
struct Note {
    id: u32,
    day: i32,
    session: String,
    text: String,
}

pub struct Store {
    path: PathBuf,
    base: Segment,
    /// Identifies the base file, to notice when another process replaces it.
    base_file: Option<(u64, u64)>,
    base_dead: Vec<u32>,
    log_file: u64,
    /// End of the last record applied.
    log_at: u64,
    notes: Vec<Note>,
    delta: Segment,
    next_id: u32,
}

fn segment(inputs: &[Input], gen: u64) -> Result<Segment> {
    Segment::open(Bytes::Owned(build(inputs, gen, 0).into()))
}

/// Generation in the log header, or `None` without a complete header.
fn log_gen(log: &File) -> Option<u64> {
    let mut h = [0u8; LOG_HEAD as usize];
    log.read_exact_at(&mut h, 0).ok()?;
    (h[..8] == LOG_MAGIC).then(|| u64::from_le_bytes(h[8..].try_into().unwrap()))
}

fn log_path(path: &Path) -> PathBuf {
    let mut p = path.as_os_str().to_owned();
    p.push(".log");
    p.into()
}

fn invalid(msg: String) -> Error {
    Error::new(ErrorKind::InvalidInput, msg)
}

/// Makes the creation or renaming of `path` durable.
fn sync_dir(path: &Path) -> Result<()> {
    let dir = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    File::open(dir)?.sync_all()
}

/// Writes `bytes` beside `path`, syncs, and renames over it.
///
/// Callers hold the lock, so one fixed temporary name is enough and never piles up.
fn replace_file(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    let write = || {
        let mut f = OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).open(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        std::fs::rename(&tmp, path)?;
        sync_dir(path)
    };
    write().inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })
}

impl Store {
    /// Opens a store; with `create`, a missing one starts empty.
    pub fn open(path: &Path, create: bool) -> Result<Self> {
        if !create && !path.exists() && !log_path(path).exists() {
            return Err(Error::new(ErrorKind::NotFound, format!("no memory at {}", path.display())));
        }
        let mut s = Self {
            path: path.to_owned(),
            base: segment(&[], 0)?,
            base_file: None,
            base_dead: vec![],
            log_file: 0,
            log_at: 0,
            notes: vec![],
            delta: segment(&[], 0)?,
            next_id: 1,
        };
        s.refresh()?;
        Ok(s)
    }

    /// Picks up changes made by other processes.
    pub fn refresh(&mut self) -> Result<()> {
        self.refresh_from(None)
    }

    fn refresh_from(&mut self, locked: Option<&File>) -> Result<()> {
        for _ in 0..8 {
            let file = match std::fs::metadata(&self.path) {
                Ok(m) => Some((m.dev(), m.ino())),
                Err(e) if e.kind() == ErrorKind::NotFound => None,
                Err(e) => return Err(e),
            };
            if file != self.base_file {
                self.load_base()?;
            }
            let opened;
            let log = match locked {
                Some(l) => l,
                None => match File::open(log_path(&self.path)) {
                    Ok(f) => {
                        opened = f;
                        &opened
                    }
                    Err(e) if e.kind() == ErrorKind::NotFound => return Ok(()),
                    Err(e) => return Err(e),
                },
            };
            let Some(gen) = log_gen(log) else { return Ok(()) };
            if gen < self.base.gen() {
                return Ok(());
            }
            if gen == self.base.gen() {
                let m = log.metadata()?;
                if m.ino() != self.log_file || m.len() < self.log_at {
                    // First use, or the store was deleted and started again.
                    self.load_base()?;
                    self.log_file = m.ino();
                }
                self.replay(log)?;
                if log_gen(log) == Some(gen) {
                    return Ok(());
                }
            }
            // The base was replaced meanwhile.
        }
        Err(Error::other(format!("{}: log is newer than the index", self.path.display())))
    }

    fn load_base(&mut self) -> Result<()> {
        let (base, file) = match File::open(&self.path) {
            Ok(f) => {
                let m = f.metadata()?;
                let base = Segment::open(Bytes::Mapped(Map::new(&f)?))
                    .map_err(|e| Error::new(e.kind(), format!("{}: {e}", self.path.display())))?;
                (base, Some((m.dev(), m.ino())))
            }
            Err(e) if e.kind() == ErrorKind::NotFound => (segment(&[], 0)?, None),
            Err(e) => return Err(e),
        };
        self.base_file = file;
        self.next_id = base.next_id().max(1);
        self.base = base;
        self.base_dead.clear();
        self.notes.clear();
        self.delta = segment(&[], 0)?;
        self.log_at = LOG_HEAD;
        Ok(())
    }

    /// Applies complete records past `log_at`; an incomplete tail is left for later.
    fn replay(&mut self, mut log: &File) -> Result<()> {
        self.log_at = self.log_at.max(LOG_HEAD);
        if log.metadata()?.len() <= self.log_at {
            return Ok(());
        }
        let mut b = vec![];
        log.seek(SeekFrom::Start(self.log_at))?;
        log.read_to_end(&mut b)?;
        let (mut at, mut dead) = (0, HashSet::new());
        while let Some(head) = b.get(at..at + 8) {
            let len = u32::from_le_bytes(head[..4].try_into().unwrap()) as usize;
            let crc = u32::from_le_bytes(head[4..].try_into().unwrap());
            let Some(rec) = b.get(at + 8..(at + 8).saturating_add(len)).filter(|r| crc32c(r) == crc) else { break };
            match decode(rec) {
                Some(Change::Add(n, replaces)) => {
                    dead.extend(replaces);
                    self.next_id = self.next_id.max(n.id.saturating_add(1));
                    self.notes.push(n);
                }
                Some(Change::Delete(id)) => {
                    dead.insert(id);
                }
                None => return Err(Error::new(ErrorKind::InvalidData, "unknown record in the log")),
            }
            at += 8 + len;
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
        self.delta = segment(&self.notes.iter().map(input).collect::<Vec<_>>(), 0)?;
        Ok(())
    }

    pub fn views(&self) -> [View<'_>; 2] {
        [View { seg: &self.base, dead: &self.base_dead }, View { seg: &self.delta, dead: &[] }]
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
        (size(&self.path), size(&log_path(&self.path)))
    }

    /// Runs `f` with the log locked and all earlier changes applied.
    fn locked<T>(&mut self, f: impl FnOnce(&mut Self, &File) -> Result<T>) -> Result<T> {
        // Dropping the file releases the lock.
        let log = self.lock()?;
        f(self, &log)
    }

    fn lock(&mut self) -> Result<File> {
        let mut open = OpenOptions::new();
        let log = open.read(true).write(true).create(true).truncate(false).mode(0o600).open(log_path(&self.path))?;
        log.lock()?;
        self.refresh_from(Some(&log))?;
        if log_gen(&log) != Some(self.base.gen()) {
            self.reset_log(&log)?;
        } else if log.metadata()?.len() > self.log_at {
            // A torn record from a writer that died; nothing after it can be valid.
            log.set_len(self.log_at)?;
        }
        Ok(log)
    }

    fn reset_log(&mut self, log: &File) -> Result<()> {
        let mut h = LOG_MAGIC.to_vec();
        h.extend_from_slice(&self.base.gen().to_le_bytes());
        log.set_len(0)?;
        log.write_all_at(&h, 0)?;
        log.sync_data()?;
        self.log_at = LOG_HEAD;
        sync_dir(&self.path)
    }

    fn append(&mut self, log: &File, change: &Change) -> Result<()> {
        let rec = encode(change);
        let mut b = (rec.len() as u32).to_le_bytes().to_vec();
        b.extend_from_slice(&crc32c(&rec).to_le_bytes());
        b.extend_from_slice(&rec);
        if let Err(e) = log.write_all_at(&b, self.log_at).and_then(|_| log.sync_data()) {
            let _ = log.set_len(self.log_at);
            return Err(e);
        }
        self.replay(log)?;
        if self.log_at > COMPACT_AT {
            // The change is already durable, so a failed compaction must not report failure.
            if let Err(e) = self.compact(log) {
                eprintln!("bab: compacting {}: {e}", self.path.display());
            }
        }
        Ok(())
    }

    /// Stores a note durably and returns its id, deleting `replaces` in the same step.
    pub fn add(&mut self, session: &str, day: i32, text: &str, replaces: Option<u32>) -> Result<u32> {
        let text = text.trim();
        if text.is_empty() || text.len() > MAX_TEXT {
            return Err(invalid(format!("text must be 1 to {MAX_TEXT} bytes")));
        }
        if session.len() > 256 || session.chars().any(char::is_control) {
            return Err(invalid("session must be one line of at most 256 bytes".into()));
        }
        self.locked(|s, log| {
            if let Some(id) = replaces.filter(|&id| !s.contains(id)) {
                return Err(invalid(format!("no passage #{id} to replace")));
            }
            let id = s.next_id;
            let note = Note { id, day, session: session.into(), text: text.into() };
            s.append(log, &Change::Add(note, replaces))?;
            Ok(id)
        })
    }

    /// Deletes a passage; returns whether it existed.
    pub fn delete(&mut self, id: u32) -> Result<bool> {
        self.locked(|s, log| {
            let found = s.contains(id);
            if found {
                s.append(log, &Change::Delete(id))?;
            }
            Ok(found)
        })
    }

    fn contains(&self, id: u32) -> bool {
        let live = |(i, d): (usize, &crate::index::Doc)| {
            d.id == id && d.text_len > 0 && self.base_dead.binary_search(&(i as u32)).is_err()
        };
        id != 0 && (self.notes.iter().any(|n| n.id == id) || self.base.docs().iter().enumerate().any(live))
    }

    /// Folds the log into a new base.
    fn compact(&mut self, log: &File) -> Result<()> {
        let docs = self.base.docs().iter().enumerate().filter(|(_, d)| d.text_len > 0);
        let keep = docs.map(|(i, _)| self.base_dead.binary_search(&(i as u32)).is_err());
        let live = self.base.inputs().zip(keep).filter(|x| x.1).map(|x| x.0);
        let all: Vec<Input> = live.chain(self.notes.iter().map(input)).collect();
        let bytes = build(&all, self.base.gen() + 1, self.next_id);
        replace_file(&self.path, &bytes)?;
        self.load_base()?;
        self.reset_log(log)
    }

    /// Replaces the whole index with `inputs`, whose ids should be 0: only notes have ids.
    ///
    /// Refuses to drop notes added to the store.
    pub fn rebuild(&mut self, inputs: &[Input]) -> Result<()> {
        self.locked(|s, log| {
            let turns = s.base.docs().iter().any(|d| d.flags & crate::index::TURN != 0);
            if !s.notes.is_empty() || turns {
                return Err(invalid(format!("{} holds added notes; build into another path", s.path.display())));
            }
            // Rebuilding unchanged input would only wear the disk.
            if s.base_file.is_some() && s.base.raw() == build(inputs, s.base.gen(), s.next_id) {
                return Ok(());
            }
            let bytes = build(inputs, s.base.gen() + 1, s.next_id);
            replace_file(&s.path, &bytes)?;
            s.load_base()?;
            s.reset_log(log)
        })
    }
}

fn input(n: &Note) -> Input<'_> {
    Input { id: n.id, session: &n.session, day: n.day, line: 0, text: &n.text, turn: true }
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
            b.push(ADD);
            b.extend_from_slice(&replaces.unwrap_or(0).to_le_bytes());
            b.extend_from_slice(&n.id.to_le_bytes());
            b.extend_from_slice(&n.day.to_le_bytes());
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
        ADD => {
            let at = 17usize.checked_add(word(13)? as usize)?;
            let session = std::str::from_utf8(b.get(17..at)?).ok()?.into();
            let text = std::str::from_utf8(b.get(at..)?).ok()?.into();
            let note = Note { id: word(5)?, day: word(9)? as i32, session, text };
            Some(Change::Add(note, word(1).filter(|&id| id != 0)))
        }
        DELETE if b.len() == 5 => Some(Change::Delete(word(1)?)),
        _ => None,
    }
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
        assert!(a.add("", 6, "x", Some(id)).is_err() && a.add("", 6, "  ", None).is_err() && a.add("a\nb", 6, "x", None).is_err());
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
        let doc = |text| Input { id: 0, session: "f.md", day: 0, line: 1, text, turn: false };
        let mut a = Store::open(&t.store(), true).unwrap();
        a.rebuild(&[doc("old page")]).unwrap();
        let mut b = Store::open(&t.store(), false).unwrap();
        a.rebuild(&[doc("new page")]).unwrap();
        assert_eq!(find(&mut b, "page"), ["new page"]);
        let ino = || std::fs::metadata(t.store()).unwrap().ino();
        let before = ino();
        a.rebuild(&[doc("new page")]).unwrap();
        assert_eq!(ino(), before, "unchanged input must not rewrite the file");
        let id = b.add("", 1, "a note", None).unwrap();
        assert!(a.rebuild(&[]).is_err());
        assert!(b.delete(id).unwrap() && !b.delete(0).unwrap());
        a.rebuild(&[doc("third page"), doc("fourth page")]).unwrap();
        assert!(!b.delete(id).unwrap(), "a deleted id must not reach a file passage");
        assert!(a.add("", 1, "x", None).unwrap() > id);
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
}
