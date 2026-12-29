//! Immutable index segment: one flat little-endian buffer, used in place from `mmap` or memory.
//!
//! Sessions occupy consecutive slots separated by two empty ones, so the neighbour
//! smoothing kernel never mixes sessions and needs no boundary checks.

use crate::kernel::CHUNK;
use crate::lex::Lexer;
use crate::sys::{crc32c, Bytes};
use crate::text;
use std::collections::HashMap;
use std::io::{Error, ErrorKind, Result};
use std::mem::size_of;

const MAGIC: [u8; 8] = *b"BABSEG\x01\0";
const GAP: u32 = 2;
/// Flag in `_reserved[1]`: `_reserved[0]` holds the CRC-32C of all bytes after the header.
const HAS_PAYLOAD_CRC: u32 = 1;
/// Flag in `_reserved[1]`: an 8-byte store id follows the header, under the payload CRC.
const HAS_STORE_ID: u32 = 2;
/// BM25 with k1 = 1.2 and b = 0.5; `TF_MAX` is the saturated term-frequency factor.
const K1: f32 = 1.2;
const B: f32 = 0.5;
pub const TF_MAX: f32 = K1 + 1.0;

/// Marks types that are valid for every bit pattern and have no padding.
///
/// # Safety
/// Implementors must be `repr(C)` without padding, invalid values or pointers.
unsafe trait Pod: Copy {}

#[repr(C)]
#[derive(Clone, Copy)]
struct Header {
    magic: [u8; 8],
    gen: u64,
    text: u64,
    docs: u64,
    sess: u64,
    names: u64,
    speakers: u64,
    dict: u64,
    post: u64,
    len: u64,
    slots: u32,
    n_docs: u32,
    n_sess: u32,
    n_speakers: u32,
    dict_log2: u32,
    next_id: u32,
    total_len: u64,
    _reserved: [u32; 3],
    crc: u32,
}

/// One passage. Empty slots between sessions have `text_len == 0`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Doc {
    pub text_off: u64,
    pub text_len: u32,
    pub sess: u32,
    pub day: i32,
    pub line: u32,
    /// Note id; 0 for passages of files.
    pub id: u32,
    /// 1-based index into the speaker table; 0 means none.
    pub speaker: u16,
    pub flags: u16,
}

/// Set in [`Doc::flags`] when the passage is a conversation turn.
pub const TURN: u16 = 1;
/// [`Doc::flags`] bits holding [`Input::tier`].
const TIER_SHIFT: u16 = 1;
const TIER_MASK: u16 = 7 << TIER_SHIFT;

impl Doc {
    /// Returns [`Input::tier`] as recorded at build time.
    pub fn tier(&self) -> u8 {
        ((self.flags & TIER_MASK) >> TIER_SHIFT) as u8
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Session {
    name_off: u32,
    name_len: u32,
    pub first: u32,
    pub count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Entry {
    hash: u64,
    /// Offset in 4-byte units from the postings section.
    off: u32,
    df: u32,
}

// SAFETY: all fields are integers and the layouts below have no padding (checked in tests).
unsafe impl Pod for Header {}
unsafe impl Pod for Doc {}
unsafe impl Pod for Session {}
unsafe impl Pod for Entry {}
unsafe impl Pod for u64 {}
unsafe impl Pod for u16 {}

fn bytes_of<T: Pod>(v: &[T]) -> &[u8] {
    // SAFETY: Pod types have no padding, so every byte is initialised.
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

fn cast<T: Pod>(b: &[u8]) -> Option<&[T]> {
    // SAFETY: Pod types accept any bit pattern; `align_to` guarantees alignment.
    let (a, m, z) = unsafe { b.align_to::<T>() };
    (a.is_empty() && z.is_empty()).then_some(m)
}

/// A passage to index.
#[derive(Clone, Copy, Debug)]
pub struct Input<'a> {
    pub id: u32,
    pub session: &'a str,
    pub day: i32,
    pub line: u32,
    pub text: &'a str,
    pub turn: bool,
    /// Trust tier of a vetted write plus one; 0 means none was recorded.
    pub tier: u8,
}

/// An opened segment.
pub struct Segment {
    buf: Bytes,
    h: Header,
}

fn bad(what: &str) -> Error {
    Error::new(ErrorKind::InvalidData, format!("not a valid index: {what}"))
}

impl Segment {
    /// Checks the header, section bounds and payload integrity.
    ///
    /// Segments without a payload checksum are only checked for valid UTF-8;
    /// posting lists are bounds-checked as they are read.
    pub fn open(buf: Bytes) -> Result<Self> {
        let b: &[u8] = &buf;
        let h = *b.get(..size_of::<Header>()).and_then(cast::<Header>).ok_or_else(|| bad("too short"))?.first().unwrap();
        if h.magic != MAGIC {
            return Err(bad("wrong magic"));
        }
        if h.crc != crc32c(&b[..size_of::<Header>() - 4]) || h.len != b.len() as u64 {
            return Err(bad("damaged or truncated header"));
        }
        let ends = [h.text, h.docs, h.sess, h.names, h.speakers, h.dict, h.post, h.len];
        if h.text < size_of::<Header>() as u64 || ends.windows(2).any(|w| w[0] > w[1]) || h.dict_log2 == 0 || h.dict_log2 > 31 {
            return Err(bad("section offsets"));
        }
        let s = Self { buf, h };
        let sizes = s.try_docs().map(|d| d.len()) == Some(h.slots as usize)
            && s.try_sessions().map(|x| x.len()) == Some(h.n_sess as usize)
            && s.part::<u64>(h.speakers, h.dict).map(|x| x.len()) == Some(h.n_speakers as usize)
            && s.part::<Entry>(h.dict, h.post).map(|x| x.len()) == Some(1 << h.dict_log2);
        if !sizes {
            return Err(bad("section sizes"));
        }
        if h._reserved[1] & HAS_PAYLOAD_CRC == 0 {
            s.verify_utf8()?;
        } else if h._reserved[0] != crc32c(&s.buf[size_of::<Header>()..]) {
            return Err(bad("payload checksum"));
        }
        if h._reserved[1] & HAS_STORE_ID != 0 && h.text < size_of::<Header>() as u64 + 8 {
            return Err(bad("store id"));
        }
        Ok(s)
    }

    /// Identity of the owning store; 0 for segments written without one.
    pub fn store_id(&self) -> u64 {
        if self.h._reserved[1] & HAS_STORE_ID == 0 {
            return 0;
        }
        let at = size_of::<Header>();
        self.buf.get(at..at + 8).map_or(0, |b| u64::from_le_bytes(b.try_into().unwrap()))
    }

    /// Fails if any passage or session name is out of bounds or not UTF-8.
    pub fn verify_utf8(&self) -> Result<()> {
        let utf8 = |b: Option<&[u8]>| b.is_some_and(|b| std::str::from_utf8(b).is_ok());
        let arena = &self.buf[self.h.text as usize..self.h.docs as usize];
        let text = |d: &Doc| {
            let a = usize::try_from(d.text_off).ok()?;
            arena.get(a..a.checked_add(d.text_len as usize)?)
        };
        if !self.docs().iter().filter(|d| d.text_len > 0).all(|d| utf8(text(d))) {
            return Err(bad("passage text"));
        }
        let names = &self.buf[self.h.names as usize..self.h.speakers as usize];
        let name = |s: &Session| {
            let a = s.name_off as usize;
            names.get(a..a.checked_add(s.name_len as usize)?)
        };
        if !self.sessions().iter().all(|s| utf8(name(s))) {
            return Err(bad("session name"));
        }
        Ok(())
    }

    fn part<T: Pod>(&self, a: u64, b: u64) -> Option<&[T]> {
        cast(&self.buf[a as usize..b as usize])
    }
    fn try_docs(&self) -> Option<&[Doc]> {
        self.part(self.h.docs, self.h.sess)
    }
    fn try_sessions(&self) -> Option<&[Session]> {
        self.part(self.h.sess, self.h.names)
    }
    pub fn docs(&self) -> &[Doc] {
        self.try_docs().unwrap()
    }
    pub fn sessions(&self) -> &[Session] {
        self.try_sessions().unwrap()
    }
    pub fn speakers(&self) -> &[u64] {
        self.part(self.h.speakers, self.h.dict).unwrap()
    }
    pub fn gen(&self) -> u64 {
        self.h.gen
    }
    pub fn next_id(&self) -> u32 {
        self.h.next_id
    }
    pub fn slots(&self) -> usize {
        self.h.slots as usize
    }
    pub fn len(&self) -> usize {
        self.h.n_docs as usize
    }
    pub fn is_empty(&self) -> bool {
        self.h.n_docs == 0
    }
    /// The whole segment as stored.
    pub fn raw(&self) -> &[u8] {
        &self.buf
    }
    /// Sum of passage lengths in terms.
    pub fn total_len(&self) -> u64 {
        self.h.total_len
    }

    pub fn text(&self, d: &Doc) -> &[u8] {
        let arena = &self.buf[self.h.text as usize..self.h.docs as usize];
        let a = d.text_off as usize;
        arena.get(a..a.saturating_add(d.text_len as usize)).unwrap_or(&[])
    }

    pub fn session_name(&self, sess: u32) -> &str {
        let names = &self.buf[self.h.names as usize..self.h.speakers as usize];
        let get = || {
            let s = self.sessions().get(sess as usize)?;
            let a = s.name_off as usize;
            names.get(a..a.checked_add(s.name_len as usize)?)
        };
        get().and_then(|b| std::str::from_utf8(b).ok()).unwrap_or("")
    }

    /// Slots of every session called `name`.
    pub fn slots_named<'a>(&'a self, name: &'a str) -> impl Iterator<Item = u32> + 'a {
        let named = (0..self.sessions().len() as u32).filter(move |&s| self.session_name(s) == name);
        named.flat_map(|s| self.session_slots(s)).map(|s| s as u32)
    }

    /// Slot range of a session, clamped to the segment.
    pub fn session_slots(&self, sess: u32) -> std::ops::Range<usize> {
        let Some(s) = self.sessions().get(sess as usize) else { return 0..0 };
        let end = (s.first as usize).saturating_add(s.count as usize).min(self.slots());
        (s.first as usize).min(end)..end
    }

    /// Hints the CPU to pull the dictionary bucket for `hash` into L1 cache.
    #[inline(always)]
    pub(crate) fn prefetch_dict(&self, hash: u64) {
        let i = (hash >> (64 - self.h.dict_log2)) as usize;
        let off = self.h.dict as usize + i * size_of::<Entry>();
        // SAFETY: `Segment::open` verified `dict` holds `1 << dict_log2` entries inside `buf`.
        #[cfg(target_arch = "x86_64")]
        unsafe {
            std::arch::x86_64::_mm_prefetch(self.buf.as_ptr().add(off).cast(), std::arch::x86_64::_MM_HINT_T0);
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            let ptr = self.buf.as_ptr().add(off);
            std::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) ptr, options(nostack, preserves_flags, readonly));
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let _ = off;
    }

    /// Hints the CPU to pull the posting block at `off` into L1 cache.
    #[inline(always)]
    pub(crate) fn prefetch_post(&self, off: u32) {
        let byte_off = (off as usize).checked_mul(4).and_then(|x| x.checked_add(self.h.post as usize));
        let Some(byte_off) = byte_off.filter(|&at| at < self.buf.len()) else { return };
        // SAFETY: `byte_off < self.buf.len()` stays inside the segment buffer.
        #[cfg(target_arch = "x86_64")]
        unsafe {
            std::arch::x86_64::_mm_prefetch(self.buf.as_ptr().add(byte_off).cast(), std::arch::x86_64::_MM_HINT_T0);
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            let ptr = self.buf.as_ptr().add(byte_off);
            std::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) ptr, options(nostack, preserves_flags, readonly));
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let _ = byte_off;
    }

    /// Returns `(df, posting_word_offset)` for `hash` without constructing a `Postings` iterator.
    #[inline]
    pub(crate) fn lookup_entry(&self, hash: u64) -> Option<(u32, u32)> {
        let dict: &[Entry] = self.part(self.h.dict, self.h.post).unwrap();
        let mask = dict.len() - 1;
        let mut i = (hash >> (64 - self.h.dict_log2)) as usize;
        for _ in 0..dict.len() {
            let e = dict[i];
            if e.hash == hash {
                return Some((e.df, e.off));
            }
            if e.hash == 0 {
                return None;
            }
            i = (i + 1) & mask;
        }
        None
    }

    /// Builds a `Postings` iterator from a previously looked-up `(df, off)`.
    #[inline(always)]
    pub(crate) fn postings_at(&self, df: u32, off: u32) -> Postings<'_> {
        let post = &self.buf[self.h.post as usize..];
        let rest = (off as usize).checked_mul(4).and_then(|at| post.get(at..)).unwrap_or(&[]);
        Postings { rest, left: df, slots: self.slots() }
    }

    /// Returns the document frequency and postings of a term.
    pub fn lookup(&self, hash: u64) -> Option<(u32, Postings<'_>)> {
        let (df, off) = self.lookup_entry(hash)?;
        Some((df, self.postings_at(df, off)))
    }

    /// Iterates over every passage as builder input.
    pub fn inputs(&self) -> impl Iterator<Item = Input<'_>> {
        self.docs().iter().filter(|d| d.text_len > 0).map(|d| Input {
            id: d.id,
            session: self.session_name(d.sess),
            day: d.day,
            line: d.line,
            text: std::str::from_utf8(self.text(d)).unwrap_or(""),
            turn: d.flags & TURN != 0,
            tier: d.tier(),
        })
    }
}

/// One chunk of a posting list: slot offsets and quantised BM25 impacts.
pub struct Block<'a> {
    pub chunk: usize,
    pub docs: &'a [u16],
    pub imps: &'a [u8],
}

/// Iterator over the chunks of a posting list; stops early on malformed data.
#[derive(Clone)]
pub struct Postings<'a> {
    rest: &'a [u8],
    left: u32,
    slots: usize,
}

impl<'a> Iterator for Postings<'a> {
    type Item = Block<'a>;
    #[inline]
    fn next(&mut self) -> Option<Block<'a>> {
        if self.left == 0 || self.rest.len() < 4 {
            return None;
        }
        let head: &[u16] = cast(&self.rest[..4])?;
        let (chunk, n) = (head[0] as usize, head[1] as usize + 1);
        let size = (4 + 3 * n + 3) & !3;
        // Slots of this chunk that exist in the segment.
        let limit = chunk.checked_mul(CHUNK).and_then(|first| self.slots.checked_sub(first)).unwrap_or(0);
        if limit == 0 || size > self.rest.len() || n > self.left as usize {
            return None;
        }
        let docs: &[u16] = cast(&self.rest[4..4 + 2 * n])?;
        // A full scan, not an early exit, so it vectorises.
        if limit < CHUNK && usize::from(docs.iter().fold(0, |m, &d| m.max(d))) >= limit {
            return None;
        }
        let imps = &self.rest[4 + 2 * n..4 + 3 * n];
        self.rest = &self.rest[size..];
        self.left -= n as u32;
        Some(Block { chunk, docs, imps })
    }
}

#[derive(Default)]
struct Lexed {
    /// `(term hash, slot, term frequency)` in slot order.
    posts: Vec<(u64, u32, u32)>,
    /// `(length in terms, speaker hash)` per passage.
    docs: Vec<(u32, u64)>,
}

std::thread_local! {
    static BUILD_LEXER: std::cell::RefCell<Lexer> = std::cell::RefCell::new(Lexer::new());
}

fn lex_part(part: &[(u32, u32, Input)]) -> Lexed {
    BUILD_LEXER.with(|cell| {
        let mut lx = cell.borrow_mut();
        // "may" is a stop word, so May has no month term.
        let months = text::MONTHS.map(|m| lx.hash(m));
        const YEAR_BASE: i32 = 1970;
        const YEAR_SPAN: usize = 160;
        let mut fast_years = [0u64; YEAR_SPAN];
        let mut extra_years: HashMap<i32, u64> = HashMap::new();
        let mut out = Lexed {
            posts: Vec::with_capacity(part.len() * 16),
            docs: Vec::with_capacity(part.len()),
        };
        let mut hs: Vec<u64> = Vec::with_capacity(128);
        for &(slot, _, d) in part {
            let (speaker, body) = if d.turn { text::split_speaker(d.text) } else { (None, d.text) };
            let role = matches!(speaker, Some(s) if text::is_role(s));
            let who = speaker.and_then(|s| lx.hash(s)).unwrap_or(0);
            let terms = lx.terms(if role { body } else { d.text }.as_bytes());
            hs.clear();
            hs.extend(terms.iter().map(|t| t.hash));
            if d.day != 0 {
                let (y, m, _) = text::civil(d.day);
                hs.extend(months[m as usize - 1]);
                let yh = if (YEAR_BASE..YEAR_BASE + YEAR_SPAN as i32).contains(&y) {
                    let idx = (y - YEAR_BASE) as usize;
                    if fast_years[idx] == 0 {
                        let mut buf = [0u8; 4];
                        let mut v = y as u32;
                        for b in buf.iter_mut().rev() {
                            *b = b'0' + (v % 10) as u8;
                            v /= 10;
                        }
                        fast_years[idx] = lx.terms(&buf).first().map_or(1, |t| t.hash);
                    }
                    fast_years[idx]
                } else {
                    *extra_years.entry(y).or_insert_with(|| lx.hash(&y.to_string()).unwrap_or(1))
                };
                hs.push(yh);
            }
            out.docs.push((hs.len() as u32, who));
            if hs.len() <= 20 {
                // Insertion sort beats quicksort setup on short passages.
                for i in 1..hs.len() {
                    let v = hs[i];
                    let mut j = i;
                    while j > 0 && hs[j - 1] > v {
                        hs[j] = hs[j - 1];
                        j -= 1;
                    }
                    hs[j] = v;
                }
            } else {
                hs.sort_unstable();
            }
            let mut i = 0;
            while i < hs.len() {
                let h = hs[i];
                let start = i;
                i += 1;
                while i < hs.len() && hs[i] == h {
                    i += 1;
                }
                out.posts.push((h, slot, (i - start) as u32));
            }
        }
        out
    })
}

/// Splits `items` into up to `parts` runs of similar text size.
fn split_even<'a, 'b>(items: &'a [(u32, u32, Input<'b>)], parts: usize) -> Vec<&'a [(u32, u32, Input<'b>)]> {
    // Products of byte counts and part numbers can exceed a 32-bit `usize`.
    let total: u128 = items.iter().map(|x| x.2.text.len() as u128).sum();
    let (mut out, mut start, mut acc) = (Vec::with_capacity(parts), 0, 0u128);
    for (i, x) in items.iter().enumerate() {
        acc += x.2.text.len() as u128;
        if acc * parts as u128 >= total * (out.len() as u128 + 1) || i + 1 == items.len() {
            out.push(&items[start..=i]);
            start = i + 1;
        }
    }
    out
}

/// Builds a segment. Passages keep their relative order within each session; a passage
/// with an empty session name stands alone.
pub fn build(inputs: &[Input], gen: u64, next_id: u32) -> Vec<u8> {
    build_owned(inputs, gen, next_id, 0)
}

/// Like [`build`], stamping the owning store's id when it is not 0.
pub fn build_owned(inputs: &[Input], gen: u64, next_id: u32, store_id: u64) -> Vec<u8> {
    let mut by_name: HashMap<&str, u32> = HashMap::new();
    let mut names: Vec<&str> = vec![];
    let mut of: Vec<u32> = Vec::with_capacity(inputs.len());
    for d in inputs {
        let s = match of.last() {
            _ if d.session.is_empty() => {
                names.push("");
                names.len() as u32 - 1
            }
            Some(&s) if names[s as usize] == d.session => s,
            _ => *by_name.entry(d.session).or_insert_with(|| {
                names.push(d.session);
                names.len() as u32 - 1
            }),
        };
        of.push(s);
    }
    let mut sess: Vec<Session> = names.iter().map(|_| Session { name_off: 0, name_len: 0, first: 0, count: 0 }).collect();
    for (&s, d) in of.iter().zip(inputs) {
        sess[s as usize].count += !d.text.is_empty() as u32;
    }
    let (mut slot, mut name_off) = (0u32, 0u32);
    for (s, n) in sess.iter_mut().zip(&names) {
        (s.first, s.name_off, s.name_len) = (slot, name_off, n.len() as u32);
        slot += s.count + GAP;
        name_off += s.name_len;
    }
    let slots = slot as usize;
    let mut cursor: Vec<u32> = sess.iter().map(|s| s.first).collect();
    let mut order: Vec<(u32, u32, Input)> = Vec::with_capacity(inputs.len());
    for (&s, &d) in of.iter().zip(inputs) {
        if !d.text.is_empty() {
            order.push((cursor[s as usize], s, d));
            cursor[s as usize] += 1;
        }
    }
    order.sort_unstable_by_key(|x| x.0);

    let bytes: usize = order.iter().map(|x| x.2.text.len()).sum();
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let parts = split_even(&order, (bytes >> 18).clamp(1, cores.min(16)));
    let lexed: Vec<Lexed> = if parts.len() < 2 {
        parts.iter().map(|p| lex_part(p)).collect()
    } else {
        std::thread::scope(|sc| {
            let hs: Vec<_> = parts.iter().map(|p| sc.spawn(|| lex_part(p))).collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        })
    };

    let mut arena: Vec<u8> = Vec::with_capacity(bytes);
    let mut docs = vec![Doc::default(); slots];
    let mut speakers: Vec<u64> = vec![];
    let mut lens = vec![0u32; slots];
    let mut total_len = 0u64;
    for ((slot, sess_id, d), &(dl, who)) in order.iter().zip(lexed.iter().flat_map(|l| &l.docs)) {
        let speaker = match speakers.iter().position(|&s| s == who) {
            _ if who == 0 => 0,
            Some(i) => i as u16 + 1,
            None if speakers.len() < 1024 => {
                speakers.push(who);
                speakers.len() as u16
            }
            None => 0,
        };
        let s = *slot as usize;
        docs[s] = Doc {
            text_off: arena.len() as u64,
            text_len: d.text.len() as u32,
            sess: *sess_id,
            day: d.day,
            line: d.line,
            id: d.id,
            speaker,
            flags: if d.turn { TURN } else { 0 } | (u16::from(d.tier) << TIER_SHIFT & TIER_MASK),
        };
        arena.extend_from_slice(d.text.as_bytes());
        lens[s] = dl;
        total_len += dl as u64;
    }

    // Intern term hashes, then counting-sort postings by term.
    let n_posts: usize = lexed.iter().map(|l| l.posts.len()).sum();
    assert!(n_posts < u32::MAX as usize && slots < u32::MAX as usize, "too much text for one index");
    let init_cap = (n_posts / 4).next_power_of_two().clamp(1 << 12, 1 << 22);
    let mut table: Vec<(u64, u32)> = vec![(0, 0); init_cap];
    let mut terms: Vec<(u64, u32)> = Vec::with_capacity(init_cap / 2);
    let mut tids: Vec<u32> = Vec::with_capacity(n_posts);
    const PREFETCH_AHEAD: usize = 12;
    for l in &lexed {
        let posts = &l.posts;
        for (idx, &(h, _, _)) in posts.iter().enumerate() {
            if terms.len() * 2 >= table.len() {
                table = vec![(0, 0); table.len() * 4];
                let mask = table.len() - 1;
                for (i, t) in terms.iter().enumerate() {
                    if let Some(nt) = terms.get(i + PREFETCH_AHEAD) {
                        prefetch_slice(&table, (nt.0 >> 20) as usize & mask);
                    }
                    let at = probe(&table, t.0);
                    table[at] = (t.0, i as u32);
                }
            }
            if let Some(&(ph, _, _)) = posts.get(idx + PREFETCH_AHEAD) {
                prefetch_slice(&table, (ph >> 20) as usize & (table.len() - 1));
            }
            let at = probe(&table, h);
            if table[at].0 == 0 {
                table[at] = (h, terms.len() as u32);
                terms.push((h, 0));
            }
            terms[table[at].1 as usize].1 += 1;
            tids.push(table[at].1);
        }
    }
    let mut at: Vec<u32> = Vec::with_capacity(terms.len());
    let mut sum = 0u32;
    for t in &terms {
        at.push(sum);
        sum += t.1;
    }
    let starts = at.clone();
    let avg = (total_len as f32 / order.len().max(1) as f32).max(1.0);
    let norm: Vec<f32> = lens.iter().map(|&l| K1 * (1.0 - B + B * l as f32 / avg)).collect();
    let mut sorted: Vec<(u32, u8)> = vec![(0, 0); n_posts];
    for (&t, &(_, slot, tf)) in tids.iter().zip(lexed.iter().flat_map(|l| &l.posts)) {
        let tf = tf as f32;
        let imp = ((tf / (tf + norm[slot as usize]) * 255.0 + 0.5) as u8).max(1);
        let p = &mut at[t as usize];
        sorted[*p as usize] = (slot, imp);
        *p += 1;
    }

    let log2 = ((terms.len() * 3 / 2 + 2).next_power_of_two().trailing_zeros()).max(4);
    let mut dict = vec![Entry::default(); 1 << log2];
    let dict_mask = dict.len() - 1;
    let mut post: Vec<u8> = Vec::with_capacity(n_posts * 3 + terms.len() * 6);
    for (idx, (t, &start)) in terms.iter().zip(&starts).enumerate() {
        if let Some(nt) = terms.get(idx + PREFETCH_AHEAD) {
            prefetch_slice(&dict, (nt.0 >> (64 - log2)) as usize);
        }
        let mut i = (t.0 >> (64 - log2)) as usize;
        while dict[i].hash != 0 {
            i = (i + 1) & dict_mask;
        }
        let off = u32::try_from(post.len() / 4).expect("postings exceed 16 GiB");
        dict[i] = Entry { hash: t.0, off, df: t.1 };
        for run in sorted[start as usize..(start + t.1) as usize].chunk_by(|a, b| a.0 >> 16 == b.0 >> 16) {
            post.extend_from_slice(&((run[0].0 >> 16) as u16).to_le_bytes());
            post.extend_from_slice(&((run.len() - 1) as u16).to_le_bytes());
            for p in run {
                post.extend_from_slice(&(p.0 as u16).to_le_bytes());
            }
            post.extend(run.iter().map(|p| p.1));
            post.resize(post.len().next_multiple_of(4), 0);
        }
    }

    let names: String = names.concat();
    let sections: [&[u8]; 7] = [
        &arena,
        bytes_of(&docs),
        bytes_of(&sess),
        names.as_bytes(),
        bytes_of(&speakers),
        bytes_of(&dict),
        &post,
    ];
    let head_len = size_of::<Header>() + if store_id != 0 { 8 } else { 0 };
    let total_out = sections.iter().enumerate().fold(head_len, |len, (i, s)| {
        let next = len + s.len();
        if matches!(i, 0 | 3) { next.next_multiple_of(8) } else { next }
    });
    let mut out = Vec::with_capacity(total_out);
    out.resize(size_of::<Header>(), 0);
    if store_id != 0 {
        out.extend_from_slice(&store_id.to_le_bytes());
    }
    let mut offs = [0u64; 7];
    for (i, s) in sections.iter().enumerate() {
        offs[i] = out.len() as u64;
        out.extend_from_slice(s);
        // `docs`, `sess`, `speakers` and `dict` need exact sizes, so pad only byte sections.
        if matches!(i, 0 | 3) {
            out.resize(out.len().next_multiple_of(8), 0);
        }
    }
    debug_assert_eq!(out.len(), total_out);
    let mut h = Header {
        magic: MAGIC,
        gen,
        text: offs[0],
        docs: offs[1],
        sess: offs[2],
        names: offs[3],
        speakers: offs[4],
        dict: offs[5],
        post: offs[6],
        len: out.len() as u64,
        slots: slots as u32,
        n_docs: order.len() as u32,
        n_sess: sess.len() as u32,
        n_speakers: speakers.len() as u32,
        dict_log2: log2,
        next_id,
        total_len,
        _reserved: [
            crc32c(&out[size_of::<Header>()..]),
            HAS_PAYLOAD_CRC | if store_id != 0 { HAS_STORE_ID } else { 0 },
            0,
        ],
        crc: 0,
    };
    h.crc = crc32c(&bytes_of(&[h])[..size_of::<Header>() - 4]);
    out[..size_of::<Header>()].copy_from_slice(bytes_of(&[h]));
    out
}

#[inline(always)]
fn prefetch_slice<T>(slice: &[T], idx: usize) {
    if idx < slice.len() {
        // SAFETY: `idx < slice.len()`, so the pointer lies within `slice`.
        #[cfg(target_arch = "x86_64")]
        unsafe {
            std::arch::x86_64::_mm_prefetch(slice.as_ptr().add(idx).cast(), std::arch::x86_64::_MM_HINT_T0);
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            let ptr = slice.as_ptr().add(idx);
            std::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) ptr, options(nostack, preserves_flags, readonly));
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let _ = (slice, idx);
    }
}

fn probe(table: &[(u64, u32)], h: u64) -> usize {
    let mut i = (h >> 20) as usize & (table.len() - 1);
    while table[i].0 != 0 && table[i].0 != h {
        i = (i + 1) & (table.len() - 1);
    }
    i
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sys::Aligned;

    fn seg(texts: &[(&str, &str)]) -> Segment {
        let v: Vec<Input> = texts
            .iter()
            .enumerate()
            .map(|(i, t)| Input { id: i as u32, session: t.0, day: 20_000, line: 0, text: t.1, turn: true, tier: 0 })
            .collect();
        Segment::open(Bytes::Owned(build(&v, 7, 99).into())).unwrap()
    }

    #[test]
    fn layout_has_no_padding() {
        assert_eq!((size_of::<Header>(), size_of::<Doc>()), (128, 32));
        assert_eq!((size_of::<Session>(), size_of::<Entry>()), (16, 16));
    }

    #[test]
    fn sessions_are_grouped_with_gaps() {
        let s = seg(&[("a", "Ann: apples"), ("b", "Bob: pears"), ("a", "Ann: more apples")]);
        assert_eq!((s.len(), s.slots(), s.gen(), s.next_id()), (3, 3 + 4, 7, 99));
        assert_eq!(s.session_slots(0), 0..2);
        assert_eq!(s.session_slots(1), 4..5);
        assert_eq!(s.session_name(1), "b");
        let (df, p) = s.lookup(Lexer::new().hash("apple").unwrap()).unwrap();
        let slots: Vec<u16> = p.flat_map(|b| b.docs.to_vec()).collect();
        assert_eq!((df, slots), (2, vec![0, 1]));
        assert_eq!(s.inputs().map(|d| d.id).collect::<Vec<_>>(), [0, 2, 1]);
    }

    #[test]
    fn postings_cross_chunks() {
        let texts: Vec<String> = (0..70_000).map(|i| format!("common w{i}")).collect();
        let v: Vec<(&str, &str)> = texts.iter().map(|t| ("s", t.as_str())).collect();
        let s = seg(&v);
        let mut lx = Lexer::new();
        let (df, p) = s.lookup(lx.hash("common").unwrap()).unwrap();
        let sizes: Vec<(usize, usize)> = p.map(|b| (b.chunk, b.docs.len())).collect();
        assert_eq!((df, sizes), (70_000, vec![(0, 65_536), (1, 70_000 - 65_536)]));
        assert_eq!(s.lookup(lx.hash("w69999").unwrap()).unwrap().0, 1);
        assert!(s.lookup(lx.hash("absent").unwrap()).is_none());
    }

    /// Rewrites a segment as written before payload checksums existed.
    fn legacy(mut b: Vec<u8>) -> Vec<u8> {
        let end = size_of::<Header>();
        // `_reserved` is the 12 bytes before the header CRC.
        b[end - 16..end - 4].fill(0);
        let crc = crc32c(&b[..end - 4]);
        b[end - 4..end].copy_from_slice(&crc.to_le_bytes());
        b
    }

    #[test]
    fn damaged_text_is_rejected_not_dropped() {
        let v = [Input { id: 1, session: "notes", day: 1, line: 0, text: "remember the milk", turn: false, tier: 0 }];
        let good = build(&v, 0, 2);
        let text = size_of::<Header>();
        let flip = |b: &[u8], at: usize, x: u8| {
            let mut b = b.to_vec();
            b[at] ^= x;
            Segment::open(Bytes::Owned(b.into()))
        };
        // A flip that keeps valid UTF-8 is caught only by the checksum.
        for x in [0x01, 0x80] {
            let e = flip(&good, text, x).err().unwrap();
            assert_eq!(e.kind(), ErrorKind::InvalidData);
        }
        let old = legacy(good);
        let s = Segment::open(Bytes::Owned(old.as_slice().into())).unwrap();
        s.verify_utf8().unwrap();
        assert_eq!(s.inputs().next().unwrap().text, "remember the milk");
        assert!(flip(&old, text, 0x80).is_err());
    }

    #[test]
    fn postings_outside_the_segment_are_dropped() {
        // One block: chunk, count - 1, two slots and two impacts, padded.
        let block = |chunk: u16, last: u16| {
            let mut b: Vec<u16> = vec![chunk, 1, 0, last];
            b.extend([0x0101, 0]);
            Aligned::from(bytes_of(&b))
        };
        for (chunk, last, ok) in [(0, 3, true), (0, 4, false), (1, 0, false), (u16::MAX, 0, false)] {
            let b = block(chunk, last);
            let mut p = Postings { rest: &b, left: 2, slots: 4 };
            assert_eq!(p.next().is_some(), ok, "{chunk} {last}");
        }
    }

    #[test]
    fn damaged_files_never_panic() {
        let good = {
            let v = [Input { id: 1, session: "s", day: 1, line: 0, text: "hello world again", turn: false, tier: 0 }];
            build(&v, 0, 2)
        };
        let mut lx = Lexer::new();
        let key = lx.hash("hello").unwrap();
        for cut in 0..good.len() {
            assert!(Segment::open(Bytes::Owned((&good[..cut]).into())).is_err());
        }
        for i in 0..good.len() {
            let mut b = good.clone();
            b[i] ^= 0xff;
            assert!(Segment::open(Bytes::Owned(b.into())).is_err(), "byte {i}");
        }
        // Legacy segments carry no payload checksum, so accessors must stay in bounds.
        let old = legacy(good);
        for i in size_of::<Header>()..old.len() {
            let mut b = old.clone();
            b[i] ^= 0xff;
            if let Ok(s) = Segment::open(Bytes::Owned(b.into())) {
                for d in s.docs() {
                    s.text(d);
                    s.session_name(d.sess);
                    s.session_slots(d.sess);
                }
                if let Some((_, p)) = s.lookup(key) {
                    p.for_each(|b| assert!(b.chunk < 1));
                }
            }
        }
    }
}
