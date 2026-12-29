//! The `.bfacts` encoding: a query-time prefix followed by the whole store.
//!
//! ```text
//! 0   magic, revision u64, total u32, live u32, hidden u32, derived u32, passages u64, crc u32
//! 44  hidden ids, sorted u64
//!     side section: length u64, crc u32, inspect summary and phonetic postings
//!     body: flags u32, next id u64, string arena, records, index, record table
//!     crc u32 over everything before it
//! ```
//!
//! The index (flag bit 3) holds word postings, subject postings and derived rows, each as
//! `length u64, crc u32, content`, followed by its total length as u64. A record's kind
//! byte carries negation in its high bit.

use super::*;

/// Leading bytes of [`FactStore::to_binary`] output, ending in the format version.
pub const FACTS_MAGIC: [u8; 8] = *b"BABFCT\x02\0";
const HEADER: usize = 44;
const HEADER_CRC_AT: usize = 40;
const ROW: usize = 12;
const KEY: usize = 16;
const RECORD: usize = 16;
const DERIVED_ROW: usize = 12;
const HAS_INDEX: u32 = 8;
const NEGATED: u8 = 0x80;
/// Subject links followed when loading a query's subset.
const SUBSET_HOPS: usize = 3;
/// Budget charged per fact and entity, so empty strings still cost something.
const FACT_COST: u64 = 64;
const ENTITY_COST: u64 = 16;

/// Caps decoded bytes so shared arena slices cannot expand without bound.
fn string_budget(file_len: usize) -> u64 {
    (file_len as u64).saturating_mul(16).max(16 << 20)
}

/// What a query needs to know without decoding any fact.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FactFilter {
    pub revision: u64,
    pub total_facts: u32,
    pub live_facts: u32,
    pub derived_facts: u32,
    /// Fingerprint of the passages the store was saved against.
    pub passages: u64,
    /// Ids that are not live or are challengers, sorted.
    pub hidden: Vec<u64>,
}

impl FactFilter {
    pub fn is_hidden(&self, id: u64) -> bool {
        self.hidden.binary_search(&id).is_ok()
    }
}

/// Reads the revision from the first 16 bytes without validating the rest.
pub fn read_binary_revision(head: &[u8]) -> Option<u64> {
    let rest = head.strip_prefix(&FACTS_MAGIC)?;
    Some(u64::from_le_bytes(*rest.first_chunk()?))
}

fn header_checksum(head: &[u8], hidden: &[u8]) -> u32 {
    crate::sys::crc32c(head).rotate_left(1) ^ crate::sys::crc32c(hidden)
}

/// Validates and reads only the header and hidden ids.
pub fn read_binary_filter(bytes: &[u8]) -> Option<FactFilter> {
    let revision = read_binary_revision(bytes)?;
    let mut r = Reader::new(bytes.get(16..HEADER)?);
    let (total_facts, live_facts, hidden, derived_facts) = (r.u32()?, r.u32()?, r.u32()?, r.u32()?);
    let (passages, crc) = (r.u64()?, r.u32()?);
    let end = HEADER.checked_add((hidden as usize).checked_mul(8)?)?;
    let ids = bytes.get(HEADER..end)?;
    if crc != header_checksum(&bytes[..HEADER_CRC_AT], ids) {
        return None;
    }
    let hidden = ids.as_chunks().0.iter().map(|c| u64::from_le_bytes(*c)).collect();
    Some(FactFilter { revision, total_facts, live_facts, derived_facts, passages, hidden })
}

#[derive(Default)]
struct Writer<'a> {
    out: Vec<u8>,
    arena: Vec<u8>,
    seen: HashMap<&'a str, u32>,
    /// Stores every string separately, for stores that share too much to stay under the cap.
    verbatim: bool,
    /// Budget a reader of this output would spend.
    decoded: u64,
    /// Set when a length or offset does not fit the format; the output is then unusable.
    overflow: bool,
}

impl<'a> Writer<'a> {
    fn u8(&mut self, v: u8) {
        self.out.push(v);
    }

    fn u32(&mut self, v: u32) {
        self.out.extend_from_slice(&v.to_le_bytes());
    }

    fn u64(&mut self, v: u64) {
        self.out.extend_from_slice(&v.to_le_bytes());
    }

    fn len(&mut self, n: usize) {
        let n = u32::try_from(n).unwrap_or_else(|_| {
            self.overflow = true;
            0
        });
        self.u32(n);
    }

    fn finish(self) -> Option<Vec<u8>> {
        (!self.overflow).then_some(self.out)
    }

    fn str(&mut self, s: &'a str) {
        let next = u32::try_from(self.arena.len()).unwrap_or_else(|_| {
            self.overflow = true;
            0
        });
        self.decoded += s.len() as u64;
        let at = if self.verbatim { next } else { *self.seen.entry(s).or_insert(next) };
        if at == next {
            self.arena.extend_from_slice(s.as_bytes());
        }
        self.u32(at);
        self.len(s.len());
    }

    fn opt_str(&mut self, s: Option<&'a str>) {
        self.u8(s.is_some() as u8);
        if let Some(s) = s {
            self.str(s);
        }
    }

    fn day(&mut self, d: Option<i32>) {
        self.u8(d.is_some() as u8);
        self.u32(d.unwrap_or(0) as u32);
    }

    fn fact(&mut self, f: &'a Fact) {
        self.decoded += FACT_COST + ENTITY_COST * f.entities.len() as u64;
        self.u64(f.id);
        self.u8(f.kind as u8 | if f.negated { NEGATED } else { 0 });
        self.u8(f.trust_tier as u8);
        self.str(&f.text);
        self.str(&f.normalized);
        self.str(&f.source_pack);
        self.str(&f.title);
        self.opt_str(f.subject.as_deref());
        self.opt_str(f.predicate.as_deref());
        self.opt_str(f.object.as_deref());
        self.u8(f.slot_key.is_some() as u8);
        if let Some(k) = &f.slot_key {
            self.str(&k.subject);
            self.str(&k.predicate);
        }
        self.len(f.entities.len());
        for e in &f.entities {
            self.u8(e.kind as u8);
            self.str(&e.text);
        }
        self.day(f.validity.from);
        self.day(f.validity.to);
        self.u8(f.validity.explicit as u8);
        self.u32(f.recorded_at as u32);
        self.opt_str(f.domain.as_deref());
        self.u64(f.doc_simhash);
    }

    fn ids<'i>(&mut self, ids: impl ExactSizeIterator<Item = &'i FactId>) {
        self.len(ids.len());
        for &id in ids {
            self.u64(id);
        }
    }
}

/// Bounds-checked cursor; every read fails rather than panics.
struct Reader<'a> {
    rest: &'a [u8],
    arena: &'a str,
    /// Remaining budget for decoded strings, facts and entities.
    budget: u64,
}

impl<'a> Reader<'a> {
    fn new(rest: &'a [u8]) -> Self {
        Self { rest, arena: "", budget: 0 }
    }

    /// Reads a `length, crc, content` section and verifies it.
    fn section(&mut self) -> Option<&'a [u8]> {
        let len = usize::try_from(self.u64()?).ok()?;
        let crc = self.u32()?;
        let content = self.bytes(len)?;
        (crate::sys::crc32c(content) == crc).then_some(content)
    }

    fn bytes(&mut self, n: usize) -> Option<&'a [u8]> {
        let (head, tail) = self.rest.split_at_checked(n)?;
        self.rest = tail;
        Some(head)
    }

    /// Reads a count and that many fixed-size entries.
    fn table(&mut self, stride: usize) -> Option<&'a [u8]> {
        let n = self.u32()? as usize;
        self.bytes(n.checked_mul(stride)?)
    }

    fn take<const N: usize>(&mut self) -> Option<[u8; N]> {
        let (head, tail) = self.rest.split_first_chunk::<N>()?;
        self.rest = tail;
        Some(*head)
    }

    fn u8(&mut self) -> Option<u8> {
        self.take::<1>().map(|b| b[0])
    }

    fn u32(&mut self) -> Option<u32> {
        self.take().map(u32::from_le_bytes)
    }

    fn u64(&mut self) -> Option<u64> {
        self.take().map(u64::from_le_bytes)
    }

    fn bool(&mut self) -> Option<bool> {
        match self.u8()? {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }

    fn str(&mut self) -> Option<String> {
        let at = self.u32()? as usize;
        let len = self.u32()? as usize;
        let found = self.arena.get(at..at.checked_add(len)?)?;
        self.budget = self.budget.checked_sub(len as u64)?;
        Some(found.to_string())
    }

    fn opt_str(&mut self) -> Option<Option<String>> {
        Some(if self.bool()? { Some(self.str()?) } else { None })
    }

    fn day(&mut self) -> Option<Option<i32>> {
        let some = self.bool()?;
        let day = self.u32()? as i32;
        Some(some.then_some(day))
    }

    fn fact(&mut self) -> Option<Fact> {
        self.budget = self.budget.checked_sub(FACT_COST)?;
        let id = self.u64()?;
        let tag = self.u8()?;
        let kind = [FactKind::Statement, FactKind::CodeSymbol, FactKind::Derived].get((tag & !NEGATED) as usize).copied()?;
        let trust_tier = TrustTier::from_u8(self.u8()?)?;
        let (text, normalized, source_pack, title) = (self.str()?, self.str()?, self.str()?, self.str()?);
        let (subject, predicate, object) = (self.opt_str()?, self.opt_str()?, self.opt_str()?);
        let slot_key = if self.bool()? { Some(SlotKey { subject: self.str()?, predicate: self.str()? }) } else { None };
        let mut entities = Vec::new();
        for _ in 0..self.u32()? {
            self.budget = self.budget.checked_sub(ENTITY_COST)?;
            let kind = ENTITY_KINDS.get(self.u8()? as usize)?.0;
            entities.push(Entity { kind, text: self.str()? });
        }
        let validity = Validity { from: self.day()?, to: self.day()?, explicit: self.bool()? };
        let recorded_at = self.u32()? as i32;
        let domain = self.opt_str()?;
        let doc_simhash = self.u64()?;
        Some(Fact {
            id,
            text,
            normalized,
            source_pack,
            title,
            kind,
            trust_tier,
            subject,
            predicate,
            object,
            slot_key,
            entities,
            validity,
            recorded_at,
            domain,
            doc_simhash,
            negated: tag & NEGATED != 0,
        })
    }

    fn ids(&mut self) -> Option<Vec<FactId>> {
        (0..self.u32()?).map(|_| self.u64()).collect()
    }
}

/// `(phonetic key hash, row)` for every fact, sorted.
fn sound_posts(facts: &[&Fact]) -> Vec<(u64, u32)> {
    let part = |first: usize, chunk: &[&Fact]| {
        let mut out = Vec::new();
        for (i, f) in chunk.iter().enumerate() {
            let keys = extract_phonetic_keys(&f.text);
            out.extend(keys.iter().map(|k| (fnv1a(k.as_bytes()), (first + i) as u32)));
        }
        out
    };
    // Targets without threads report an error and stay on this one.
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(8));
    let size = facts.len().div_ceil(threads).max(2048);
    let mut posts = if facts.len() <= size {
        part(0, facts)
    } else {
        std::thread::scope(|scope| {
            let part = &part;
            let spawned: Vec<_> =
                facts.chunks(size).enumerate().map(|(n, c)| scope.spawn(move || part(n * size, c))).collect();
            spawned.into_iter().flat_map(|t| t.join().expect("key extraction panicked")).collect()
        })
    };
    posts.sort_unstable();
    posts.dedup();
    posts
}

/// The inspect summary and phonetic postings, borrowed from an encoded store.
pub(crate) struct Side<'a> {
    pub entities: u32,
    pub packs: Vec<&'a str>,
    /// Indexes into `packs` of those used by a live fact.
    pub live_packs: Vec<u32>,
    /// `(id u64, pack u32)` in id order.
    rows: &'a [u8],
    /// `(key hash u64, first posting u32, count u32)` in hash order.
    keys: &'a [u8],
    /// Row numbers.
    posts: &'a [u8],
}

fn word<const N: usize>(b: &[u8], at: usize) -> [u8; N] {
    b[at..at + N].try_into().expect("fixed-width field inside a checked stride")
}

impl<'a> Side<'a> {
    pub fn read(bytes: &'a [u8], filter: &FactFilter) -> Option<Self> {
        let at = HEADER.checked_add(filter.hidden.len().checked_mul(8)?)?;
        let side = Reader::new(bytes.get(at..)?).section()?;
        let mut r = Reader::new(side);
        let entities = r.u32()?;
        let mut packs = Vec::new();
        for _ in 0..r.u32()? {
            let len = r.u32()? as usize;
            packs.push(std::str::from_utf8(r.bytes(len)?).ok()?);
        }
        let live_packs =
            (0..r.u32()?).map(|_| r.u32().filter(|&p| (p as usize) < packs.len())).collect::<Option<_>>()?;
        let (rows, keys, posts) = (r.table(ROW)?, r.table(KEY)?, r.table(4)?);
        r.rest.is_empty().then_some(Self { entities, packs, live_packs, rows, keys, posts })
    }

    fn row(&self, n: usize) -> Option<(FactId, &'a str)> {
        let at = n.checked_mul(ROW)?;
        let row = self.rows.get(at..at.checked_add(ROW)?)?;
        let pack = u32::from_le_bytes(word(row, 8)) as usize;
        Some((u64::from_le_bytes(word(row, 0)), self.packs.get(pack)?))
    }

    /// Returns `(id, matched keys, pack)` in [`PhoneticIndex::query`] order.
    pub fn sounds(&self, query: &str) -> Vec<(FactId, usize, &'a str)> {
        let keys = self.keys.as_chunks::<KEY>().0;
        let mut rows = Vec::new();
        for key in extract_phonetic_keys(query) {
            let found = keys.binary_search_by_key(&fnv1a(key.as_bytes()), |k| u64::from_le_bytes(word(k, 0)));
            let Ok(at) = found else { continue };
            let start = u32::from_le_bytes(word(&keys[at], 8)) as usize;
            let count = u32::from_le_bytes(word(&keys[at], 12)) as usize;
            let posts = start.checked_mul(4).zip(count.checked_mul(4));
            let posts = posts.and_then(|(at, len)| self.posts.get(at..)?.get(..len)).unwrap_or(&[]);
            rows.extend(posts.as_chunks::<4>().0.iter().map(|p| u32::from_le_bytes(*p)));
        }
        rows.sort_unstable();
        // Rows are in id order, so a stable sort keeps equal scores in id order.
        let mut hits: Vec<(u32, usize)> = rows.chunk_by(|a, b| a == b).map(|c| (c[0], c.len())).collect();
        hits.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        hits.into_iter().filter_map(|(row, n)| self.row(row as usize).map(|(id, pack)| (id, n, pack))).collect()
    }
}

/// The checksummed body of an encoded store.
struct Body<'a> {
    flags: u32,
    next_id: u64,
    records: Reader<'a>,
    /// `(id u64, record offset u32, promoted u32)` in id order.
    table: &'a [u8],
}

fn body(bytes: &[u8]) -> Option<Body<'_>> {
    let (data, crc) = bytes.split_last_chunk::<4>()?;
    if crate::sys::crc32c(data) != u32::from_le_bytes(*crc) {
        return None;
    }
    let filter = read_binary_filter(data)?;
    Side::read(data, &filter)?;
    let at = HEADER + filter.hidden.len() * 8;
    let side = usize::try_from(u64::from_le_bytes(*data.get(at..)?.first_chunk()?)).ok()?;
    let (data, count) = data.split_last_chunk::<4>()?;
    let table = (u32::from_le_bytes(*count) as usize).checked_mul(RECORD)?;
    let (data, table) = data.split_at_checked(data.len().checked_sub(table)?)?;
    // Ids and offsets both ascend as written; a shared record would be decoded repeatedly.
    let rows = table.as_chunks::<RECORD>().0;
    let ascending = |w: &[[u8; RECORD]]| {
        u64::from_le_bytes(word(&w[0], 0)) < u64::from_le_bytes(word(&w[1], 0))
            && u32::from_le_bytes(word(&w[0], 8)) < u32::from_le_bytes(word(&w[1], 8))
    };
    if !rows.windows(2).all(ascending) {
        return None;
    }
    let mut r = Reader::new(data.get(at.checked_add(12)?.checked_add(side)?..)?);
    let (flags, next_id) = (r.u32()?, r.u64()?);
    let arena = usize::try_from(r.u64()?).ok()?;
    let arena = std::str::from_utf8(r.bytes(arena)?).ok()?;
    Some(Body { flags, next_id, records: Reader { rest: r.rest, arena, budget: string_budget(bytes.len()) }, table })
}

/// Files without an index predate the stored negation bit.
fn backfill_negation(f: &mut Fact) {
    f.negated = f.kind == FactKind::Statement && is_negated(&f.normalized);
}

/// Decodes the base fact `id` from the record table, promotion folded into its tier.
fn base_record<'a>(body: &mut Body<'a>, id: FactId) -> Option<Option<Fact>> {
    let table = body.table.as_chunks::<RECORD>().0;
    let Ok(at) = table.binary_search_by_key(&id, |e| u64::from_le_bytes(word(e, 0))) else { return Some(None) };
    let start = u32::from_le_bytes(word(&table[at], 8)) as usize;
    let mut f = record_at(body, start)?;
    if f.id != id {
        return None;
    }
    if body.flags & HAS_INDEX == 0 {
        backfill_negation(&mut f);
    }
    if u32::from_le_bytes(word(&table[at], 12)) != 0 {
        f.trust_tier = f.trust_tier.max(TrustTier::L1Corroborated);
    }
    Some(Some(f))
}

fn record_at(body: &mut Body<'_>, start: usize) -> Option<Fact> {
    let records = &mut body.records;
    let mut r = Reader { rest: records.rest.get(start..)?, arena: records.arena, budget: records.budget };
    let f = r.fact()?;
    records.budget = r.budget;
    Some(f)
}

/// Encodes sorted `key -> ids` lists as a key table followed by the ids.
fn postings(map: &BTreeMap<u64, Vec<FactId>>) -> Option<Vec<u8>> {
    let mut w = Writer::default();
    w.len(map.len());
    let mut start = 0;
    for (&key, ids) in map {
        w.u64(key);
        w.len(start);
        w.len(ids.len());
        start += ids.len();
    }
    w.len(start);
    map.values().flatten().for_each(|&id| w.u64(id));
    w.finish()
}

struct Postings<'a> {
    keys: &'a [u8],
    ids: &'a [u8],
}

impl<'a> Postings<'a> {
    fn read(section: &'a [u8]) -> Option<Self> {
        let mut r = Reader::new(section);
        let (keys, ids) = (r.table(KEY)?, r.table(8)?);
        r.rest.is_empty().then_some(Self { keys, ids })
    }

    fn get(&self, key: u64) -> impl Iterator<Item = FactId> + 'a {
        let keys = self.keys.as_chunks::<KEY>().0;
        let found = keys.binary_search_by_key(&key, |k| u64::from_le_bytes(word(k, 0))).ok();
        let range = found.and_then(|at| {
            let start = u32::from_le_bytes(word(&keys[at], 8)) as usize;
            let count = u32::from_le_bytes(word(&keys[at], 12)) as usize;
            self.ids.get(start.checked_mul(8)?..)?.get(..count.checked_mul(8)?)
        });
        range.unwrap_or(&[]).as_chunks::<8>().0.iter().map(|c| u64::from_le_bytes(*c))
    }
}

fn sound_key(script: Script, skeleton: &str) -> u64 {
    fnv1a(skeleton.as_bytes()) ^ mix(script as u64 + 11)
}

/// The query-time sections stored after the records.
struct Index<'a> {
    words: Postings<'a>,
    subjects: Postings<'a>,
    /// `(id u64, record offset u32)` in id order.
    derived: &'a [u8],
}

impl<'a> Index<'a> {
    fn read(records: &'a [u8]) -> Option<Self> {
        let (rest, len) = records.split_last_chunk::<8>()?;
        let len = usize::try_from(u64::from_le_bytes(*len)).ok()?;
        let mut r = Reader::new(rest.get(rest.len().checked_sub(len)?..)?);
        let words = Postings::read(r.section()?)?;
        let subjects = Postings::read(r.section()?)?;
        let derived = r.section()?;
        r.rest.is_empty().then_some(Self { words, subjects, derived })
    }

    fn derived_offset(&self, id: FactId) -> Option<usize> {
        let rows = self.derived.as_chunks::<DERIVED_ROW>().0;
        let at = rows.binary_search_by_key(&id, |e| u64::from_le_bytes(word(e, 0))).ok()?;
        Some(u32::from_le_bytes(word(&rows[at], 8)) as usize)
    }
}

/// Loads only the facts `query` can reach, plus the store's total active count.
///
/// The subset is read-only: it answers [`crate::reasoning::reason`] for this query, with
/// up to three hops, exactly as the full store does. `use_phonetic` must match the
/// reasoning call. Returns `None` for damaged input or files saved without an index.
pub fn query_binary_subset(bytes: &[u8], query: &str, use_phonetic: bool) -> Option<(FactStore, usize)> {
    let filter = read_binary_filter(bytes)?;
    let mut body = body(bytes)?;
    if body.flags & HAS_INDEX == 0 {
        return None;
    }
    let records = body.records.rest;
    let index = Index::read(records)?;
    let active = (filter.total_facts as usize).checked_sub(filter.hidden.len())?;

    let mut wanted = BTreeSet::new();
    for probe in crate::reasoning::probe_strings(query) {
        let (words, sounds) = crate::reasoning::QueryContentMatcher::new(&probe).posting_keys(use_phonetic);
        for key in words {
            wanted.extend(index.words.get(key));
        }
        for (script, skeleton) in sounds {
            wanted.extend(index.words.get(sound_key(script, &skeleton)));
        }
    }

    let mut store = FactStore::default();
    let mut frontier: Vec<FactId> = wanted.iter().copied().collect();
    for hop in 0..=SUBSET_HOPS {
        let mut next = Vec::new();
        for id in frontier {
            let f = if id & DERIVED_BIT != 0 {
                record_at(&mut body, index.derived_offset(id)?).filter(|f| f.id == id)?
            } else {
                base_record(&mut body, id)??
            };
            if let Some(object) = f.object.as_deref().filter(|_| hop < SUBSET_HOPS) {
                let key = fnv1a(slot_key(object, "is").subject.as_bytes());
                next.extend(index.subjects.get(key).filter(|&id| wanted.insert(id)));
            }
            if id & DERIVED_BIT != 0 {
                store.link(&f, true);
                store.derived.insert(id, f);
            } else {
                store.index(f);
            }
        }
        frontier = next;
    }
    store.active_total = Some(active);
    Some((store, active))
}

impl FactStore {
    fn side(&self) -> Option<Vec<u8>> {
        let mut packs: Vec<&str> = Vec::new();
        let mut pack_ids: HashMap<&str, u32> = HashMap::new();
        let mut entities: HashSet<&str> = HashSet::new();
        let mut live_packs = BTreeSet::new();
        // Base and derived ids each ascend, and every derived id is above every base id.
        let mut rows = Writer::default();
        let facts: Vec<&Fact> = self.facts().collect();
        for f in &facts {
            let pack = *pack_ids.entry(&f.source_pack).or_insert_with(|| {
                packs.push(&f.source_pack);
                packs.len() as u32 - 1
            });
            if self.is_live(f.id) {
                live_packs.insert(pack);
                entities.extend(f.entities.iter().map(|e| e.text.as_str()));
            }
            rows.u64(f.id);
            rows.u32(pack);
        }
        let posts = sound_posts(&facts);

        let mut w = Writer::default();
        w.len(entities.len());
        w.len(packs.len());
        for p in packs {
            w.len(p.len());
            w.out.extend_from_slice(p.as_bytes());
        }
        w.len(live_packs.len());
        live_packs.into_iter().for_each(|p| w.u32(p));
        w.len(self.len());
        w.out.extend_from_slice(&rows.out);
        w.len(posts.chunk_by(|a, b| a.0 == b.0).count());
        let mut start = 0;
        for group in posts.chunk_by(|a, b| a.0 == b.0) {
            w.u64(group[0].0);
            w.len(start);
            w.len(group.len());
            start += group.len();
        }
        w.len(posts.len());
        posts.iter().for_each(|p| w.u32(p.1));
        w.finish()
    }

    /// The query-time sections; `derived` lists each derived record's offset.
    fn index_block(&self, derived: &[u8]) -> Option<Vec<u8>> {
        let mut words: BTreeMap<u64, Vec<FactId>> = BTreeMap::new();
        let mut subjects: BTreeMap<u64, Vec<FactId>> = BTreeMap::new();
        let built = self.words();
        let add = |map: &mut BTreeMap<u64, Vec<FactId>>, key: u64, ids: &[FactId]| {
            let live = ids.iter().copied().filter(|&id| self.is_active(id));
            let list = map.entry(key).or_default();
            list.extend(live);
            list.sort_unstable();
            list.dedup();
            if list.is_empty() {
                map.remove(&key);
            }
        };
        for (&key, ids) in &built.words {
            add(&mut words, key, ids);
        }
        for ((script, skeleton), ids) in &built.sounds {
            add(&mut words, sound_key(*script, skeleton), ids);
        }
        for (subject, ids) in &self.by_subject {
            add(&mut subjects, fnv1a(subject.as_bytes()), ids);
        }
        let mut w = Writer::default();
        for section in [&postings(&words)?, &postings(&subjects)?, derived] {
            w.u64(section.len() as u64);
            w.u32(crate::sys::crc32c(section));
            w.out.extend_from_slice(section);
        }
        w.u64(w.out.len() as u64);
        w.finish()
    }

    /// Encodes the whole store, derived state included, as checksummed little-endian bytes.
    ///
    /// # Panics
    /// If the store exceeds the format's 32-bit limits; see [`FactStore::try_to_binary`].
    pub fn to_binary(&self, revision: u64, passages: u64) -> Vec<u8> {
        self.try_to_binary(revision, passages).expect("store exceeds the binary format")
    }

    /// Like [`FactStore::to_binary`], failing when a count or offset exceeds 4 GiB.
    pub fn try_to_binary(&self, revision: u64, passages: u64) -> std::io::Result<Vec<u8>> {
        let encode = |verbatim| {
            self.encode(revision, passages, verbatim).ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, "store exceeds the binary format")
            })
        };
        let (out, decoded) = encode(false)?;
        if decoded <= string_budget(out.len()) {
            return Ok(out);
        }
        // Never write a file that the reader's own cap would reject.
        Ok(encode(true)?.0)
    }

    /// Returns the encoding and the budget decoding it would spend.
    fn encode(&self, revision: u64, passages: u64, verbatim: bool) -> Option<(Vec<u8>, u64)> {
        let c = &self.config;
        let w = &c.surprise_weights;
        let mut body = Writer { verbatim, ..Writer::default() };
        body.u8(c.max_derivation_depth);
        body.u64(c.corroboration_k as u64);
        body.u32(c.simhash_min_hamming);
        for v in [
            w.novelty,
            w.transition,
            w.reliability,
            w.active_threshold,
            w.dedup_overlap,
            w.min_novelty,
            w.min_reliability,
            w.min_transition_reliability,
        ] {
            body.u64(v.to_bits());
        }
        body.len(self.facts.len());
        let mut table = Writer::default();
        for f in self.facts.values() {
            table.u64(f.id);
            table.len(body.out.len());
            table.u32(self.promoted.contains(&f.id) as u32);
            body.fact(f);
        }
        body.len(self.superseded_by.len());
        for (&old, &new) in &self.superseded_by {
            body.u64(old);
            body.u64(new);
        }
        body.len(self.derived.len());
        let mut derived_rows = Writer::default();
        for f in self.derived.values() {
            derived_rows.u64(f.id);
            derived_rows.len(body.out.len());
            body.fact(f);
            body.u8(self.depth(f.id));
            body.u8(self.edges.get(&f.id).map_or(f.trust_tier, |e| e.tier) as u8);
            let proofs = self.derived_from(f.id);
            body.len(proofs.len());
            for p in proofs {
                body.ids(p.iter());
            }
        }
        body.len(self.disputed_by.len());
        for (&id, by) in &self.disputed_by {
            body.u64(id);
            body.len(by.len());
            for &other in by {
                // The reserved bit marks an open dispute, which does not hide `other`.
                body.u64(if self.challengers.contains(&other) { other } else { other | DERIVED_BIT });
            }
        }
        body.ids(self.tombstones.iter());
        body.ids(self.promoted.iter());
        let derived_rows = derived_rows.finish()?;
        body.out.extend_from_slice(&self.index_block(&derived_rows)?);

        let flags = HAS_INDEX
            | c.derive_enabled as u32
            | (c.allow_same_day_supersede as u32) << 1
            | (c.quarantine_enabled as u32) << 2;
        let mut hidden: Vec<FactId> = self.inactive.iter().copied().collect();
        hidden.sort_unstable();
        let live = self.facts().filter(|f| self.is_live(f.id)).count();
        let side = self.side()?;

        let mut out = Writer::default();
        out.out.reserve(HEADER + hidden.len() * 8 + side.len() + body.arena.len() + body.out.len() + table.out.len() + 40);
        out.out.extend_from_slice(&FACTS_MAGIC);
        out.u64(revision);
        out.len(self.len());
        out.len(live);
        out.len(hidden.len());
        out.len(self.derived.len());
        out.u64(passages);
        out.u32(0);
        hidden.iter().for_each(|&id| out.u64(id));
        let crc = header_checksum(&out.out[..HEADER_CRC_AT], &out.out[HEADER..]).to_le_bytes();
        out.out[HEADER_CRC_AT..HEADER].copy_from_slice(&crc);
        out.u64(side.len() as u64);
        out.u32(crate::sys::crc32c(&side));
        out.out.extend_from_slice(&side);
        out.u32(flags);
        out.u64(self.next_id());
        out.u64(body.arena.len() as u64);
        out.out.extend_from_slice(&body.arena);
        out.out.extend_from_slice(&body.out);
        out.out.extend_from_slice(&table.out);
        out.len(self.facts.len());
        let crc = crate::sys::crc32c(&out.out);
        out.u32(crc);
        if body.overflow || table.overflow {
            return None;
        }
        let decoded = body.decoded;
        out.finish().map(|out| (out, decoded))
    }

    /// Decodes [`FactStore::to_binary`] output and its revision; rejects damaged input.
    ///
    /// Search postings are built on first use.
    pub fn from_binary(bytes: &[u8]) -> Option<(Self, u64)> {
        let revision = read_binary_revision(bytes)?;
        let Body { flags, next_id, records: mut r, .. } = body(bytes)?;
        if flags >= 2 * HAS_INDEX {
            return None;
        }
        let mut config = WriteConfig {
            derive_enabled: flags & 1 != 0,
            allow_same_day_supersede: flags & 2 != 0,
            quarantine_enabled: flags & 4 != 0,
            max_derivation_depth: r.u8()?,
            corroboration_k: usize::try_from(r.u64()?).ok()?,
            simhash_min_hamming: r.u32()?,
            surprise_weights: SurpriseWeights::default(),
        };
        let w = &mut config.surprise_weights;
        for v in [
            &mut w.novelty,
            &mut w.transition,
            &mut w.reliability,
            &mut w.active_threshold,
            &mut w.dedup_overlap,
            &mut w.min_novelty,
            &mut w.min_reliability,
            &mut w.min_transition_reliability,
        ] {
            *v = f64::from_bits(r.u64()?);
        }
        let mut store = Self::new(config);
        for _ in 0..r.u32()? {
            let mut f = r.fact()?;
            if flags & HAS_INDEX == 0 {
                backfill_negation(&mut f);
            }
            if f.id & DERIVED_BIT != 0 || f.kind == FactKind::Derived || store.facts.contains_key(&f.id) {
                return None;
            }
            store.index(f);
        }
        for _ in 0..r.u32()? {
            let (old, new) = (r.u64()?, r.u64()?);
            if !store.facts.contains_key(&old) || !store.facts.contains_key(&new) {
                return None;
            }
            store.superseded_by.insert(old, new);
            store.supersedes.entry(new).or_default().insert(old);
        }
        for _ in 0..r.u32()? {
            let f = r.fact()?;
            if f.id & DERIVED_BIT == 0 || f.kind != FactKind::Derived || store.derived.contains_key(&f.id) {
                return None;
            }
            let depth = r.u8()?;
            let tier = TrustTier::from_u8(r.u8()?)?;
            let proofs: Vec<Vec<FactId>> = (0..r.u32()?).map(|_| r.ids()).collect::<Option<_>>()?;
            let (kind, object) = f.relation()?;
            let subject = f.subject.as_deref()?;
            let edge = Edge {
                kind,
                from: slot_key(subject, kind.predicate()).subject,
                to: object_key(object),
                depth,
                tier,
                validity: f.validity,
                recorded_at: f.recorded_at,
                subject: subject.to_string(),
                object: object.to_string(),
            };
            let id = f.id;
            store.link(&f, true);
            store.derived.insert(id, f);
            store.depth.insert(id, depth);
            store.edges.insert(id, edge);
            store.set_proofs(id, proofs);
        }
        for _ in 0..r.u32()? {
            let id = r.u64()?;
            let mut by = BTreeSet::new();
            for other in r.ids()? {
                if other & DERIVED_BIT == 0 {
                    store.challengers.insert(other);
                }
                by.insert(other & !DERIVED_BIT);
            }
            store.disputed_by.insert(id, by);
        }
        store.tombstones = r.ids()?.into_iter().collect();
        store.promoted = r.ids()?.into_iter().collect();
        if flags & HAS_INDEX != 0 {
            Index::read(r.rest)?;
            let len = usize::try_from(u64::from_le_bytes(*r.rest.last_chunk()?)).ok()?;
            if r.rest.len() != len.checked_add(8)? {
                return None;
            }
            r.rest = &[];
        }
        if !r.rest.is_empty() || next_id != store.next_id() {
            return None;
        }
        // Base edges are a function of the loaded links, so they are not stored.
        let mut seeds = BTreeSet::new();
        for id in store.facts.keys().chain(store.derived.keys()).copied().collect::<Vec<_>>() {
            store.refresh_status(id);
            if id & DERIVED_BIT == 0 {
                store.sync_edge(id, &mut seeds);
            }
        }
        Some((store, revision))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reasoning::{reason, ReasoningConfig};

    const DAY: i32 = 20_000;

    fn large() -> FactStore {
        let mut texts: Vec<String> = vec![
            "Alice works at Acme.".into(),
            "Acme is headquartered in Zurich.".into(),
            "Zurich is located in Switzerland.".into(),
            "Hotel room cost 100 yen.".into(),
            "Hotel meal cost 200 yen.".into(),
            "Flight cost 900 yen.".into(),
            "Paris office opened on 2024-01-05.".into(),
            "Paris office moved on 2024-03-09.".into(),
            "Rome office closed on 2024-05-01.".into(),
            "Alice lives in Tokyo since 2020.".into(),
            "Bob's phone is 555.".into(),
            "データベースのキャッシュを毎晩消します。".into(),
        ];
        texts.extend((0..5000).map(|i| format!("Widget{i} is located in Zone{}.", i % 97)));
        let mut s = FactStore::default();
        s.apply_batch(
            texts.iter().enumerate().map(|(i, t)| Fact::statement(i as u64 + 1, t, "p", DAY, TrustTier::L2Verified)).collect(),
        );
        s
    }

    #[test]
    fn subset_reasoning_equals_the_full_store() {
        let full = large();
        let bytes = full.to_binary(1, 0);
        let config = ReasoningConfig::default();
        for query in [
            "How many things are located in Zone5?",
            "Total hotel cost?",
            "How many days between Paris office events?",
            "Latest Paris office event?",
            "Earliest Paris office event?",
            "Where does Alice work?",
            "What is Alice's phone number?",
            "What is Carol's address?",
            "Where does Alice live?",
            "データベースのキャッシュ",
            "Widget17",
            "Zone3 Switzerland",
        ] {
            let (subset, active) = query_binary_subset(&bytes, query, true).unwrap();
            assert_eq!(active, full.active_len(), "{query}");
            // A word shared by every widget legitimately loads them all.
            assert!(query.contains("located") || subset.len() < 400, "{query}: {}", subset.len());
            assert_eq!(reason(&subset, query, &config), reason(&full, query, &config), "{query}");
        }
        let answer = |q| reason(&query_binary_subset(&bytes, q, true).unwrap().0, q, &config).answer;
        assert_eq!(answer("Total hotel cost?").as_deref(), Some("The total is 300 yen."));
        assert!(answer("How many things are located in Zone5?").is_some());
        // Equality with the full store means nothing if both sides abstain.
        for q in ["How many days between Paris office events?", "Latest Paris office event?", "Earliest Paris office event?"] {
            assert!(answer(q).is_some(), "{q}");
        }
        let get = |q| reason(&query_binary_subset(&bytes, q, true).unwrap().0, q, &config);
        let chained = get("Where does Alice work?").evidence;
        assert!([1, 2, 3].iter().all(|id| chained.contains(id)), "{chained:?}");
        assert_eq!(get("What is Alice's phone number?").mode, crate::reasoning::EpistemicMode::KnownUnknownBoundary);
        let silent = ReasoningConfig { phonetic_weight: 0.0, ..config };
        for q in ["Total hotel cost?", "Where does Alice work?"] {
            let subset = query_binary_subset(&bytes, q, false).unwrap().0;
            assert_eq!(reason(&subset, q, &silent), reason(&full, q, &silent), "{q}");
        }
    }

    #[test]
    fn damaged_index_is_rejected() {
        let mut s = FactStore::default();
        s.apply_write(Fact::statement(1, "Alice does not live in Tokyo.", "p", DAY, TrustTier::L2Verified));
        let bytes = s.to_binary(1, 0);
        assert!(FactStore::from_binary(&bytes).unwrap().0.get(1).unwrap().negated);
        for cut in 0..bytes.len() {
            assert!(query_binary_subset(&bytes[..cut], "Alice", true).is_none(), "{cut}");
        }
    }

    #[test]
    fn shared_strings_cannot_expand_past_the_cap() {
        let title = "t".repeat(64 << 10);
        let mut s = FactStore::default();
        s.apply_batch(
            (1..=600)
                .map(|i| Fact::statement(i, &format!("Note{i}"), "p", DAY, TrustTier::L2Verified).with_title(&title))
                .collect(),
        );
        // A file deduplicated past the cap is what a decompression bomb looks like.
        let (bomb, decoded) = s.encode(1, 0, false).unwrap();
        assert!(decoded > string_budget(bomb.len()));
        assert!(FactStore::from_binary(&bomb).is_none());
        // The public writer falls back to a loadable layout for the same store.
        assert_eq!(FactStore::from_binary(&s.to_binary(1, 0)).unwrap().0.len(), 600);
    }

    /// Recomputes the trailing checksum after `edit` damages the record table.
    fn forged(bytes: &[u8], edit: impl FnOnce(&mut [u8])) -> Vec<u8> {
        let mut b = bytes[..bytes.len() - 4].to_vec();
        let rows = u32::from_le_bytes(word(&b, b.len() - 4)) as usize;
        let end = b.len() - 4;
        edit(&mut b[end - rows * RECORD..end]);
        b.extend(crate::sys::crc32c(&b).to_le_bytes());
        b
    }

    #[test]
    fn records_must_match_their_table_rows() {
        let mut s = FactStore::default();
        for (i, t) in ["Alice lives in Kobe.", "Carol lives in Nara."].iter().enumerate() {
            s.apply_write(Fact::statement(i as u64 + 1, t, "p", DAY, TrustTier::L2Verified));
        }
        let bytes = s.to_binary(1, 0);
        let same = forged(&bytes, |_| {});
        assert!(query_binary_subset(&same, "Alice", true).is_some());
        let shared = forged(&bytes, |t| t.copy_within(8..12, RECORD + 8));
        assert!(body(&shared).is_none() && FactStore::from_binary(&shared).is_none());
        let renamed = forged(&bytes, |t| t[..8].fill(0));
        assert!(base_record(&mut body(&renamed).unwrap(), 0).is_none());
    }

    #[test]
    fn empty_facts_and_entities_spend_the_budget() {
        let mut f = Fact::statement(1, "x", "p", DAY, TrustTier::L2Verified);
        for s in [&mut f.text, &mut f.normalized, &mut f.source_pack, &mut f.title] {
            s.clear();
        }
        (f.subject, f.predicate, f.object, f.slot_key, f.domain) = (None, None, None, None, None);
        f.entities = vec![Entity { kind: ENTITY_KINDS[0].0, text: String::new() }];
        let mut w = Writer::default();
        w.fact(&f);
        let read = |budget| Reader { rest: &w.out, arena: "", budget }.fact();
        assert_eq!(w.decoded, FACT_COST + ENTITY_COST);
        assert!(read(w.decoded).is_some() && read(w.decoded - 1).is_none());
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn oversized_lengths_are_reported_not_panicked() {
        let mut w = Writer::default();
        w.len(u32::MAX as usize);
        assert!(!w.overflow);
        w.len(u32::MAX as usize + 1);
        assert!(w.finish().is_none());
    }

    #[test]
    fn open_disputes_survive_a_round_trip() {
        let mut s = FactStore::default();
        for (i, t) in ["Bob lives in Kobe.", "Bob lives in Nara."].iter().enumerate() {
            s.apply_write(Fact::statement(i as u64 + 1, t, "p", DAY, TrustTier::L2Verified));
        }
        let back = FactStore::from_binary(&s.to_binary(1, 0)).unwrap().0;
        assert_eq!((back.disputed_by(1), back.is_challenger(2)), (vec![2], false));
    }
}
