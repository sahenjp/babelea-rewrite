//! Span retrieval over raw text by description length, without chunks or tokenizer.

use crate::lex::{fit_tokens, Lexer};
use crate::text::{civil, date_window, iso_day};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::hash::{BuildHasher, Hasher};
use std::ops::Range;

/// Deterministic non-cryptographic hasher for internal integer-keyed tables.
#[derive(Clone, Copy, Debug, Default)]
struct FxBuildHasher;

struct FxHasher(u64);

impl FxHasher {
    const K: u64 = 0x517c_c1b7_2722_0a95;

    #[inline]
    fn mix(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(Self::K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let (chunks, rest) = bytes.as_chunks::<8>();
        for &c in chunks {
            self.mix(u64::from_ne_bytes(c));
        }
        for &b in rest {
            self.mix(b as u64);
        }
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.mix(i as u64);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.mix(i);
    }

    #[inline]
    fn write_u128(&mut self, i: u128) {
        self.mix(i as u64);
        self.mix((i >> 64) as u64);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.mix(i as u64);
    }
}

impl BuildHasher for FxBuildHasher {
    type Hasher = FxHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FxHasher(0)
    }
}

type FxMap<K, V> = HashMap<K, V, FxBuildHasher>;
type FxSet<T> = HashSet<T, FxBuildHasher>;

#[inline]
fn for_each_shingle(text: &str, mut f: impl FnMut(u128)) {
    const MASK: u128 = (1u128 << 84) - 1;
    let mut acc = 0u128;
    let mut count = 0usize;
    for ch in text.chars().flat_map(char::to_lowercase) {
        acc = ((acc << 21) | ch as u128) & MASK;
        count += 1;
        if count >= 4 {
            f(acc);
        }
    }
}

const POINTER_FACTOR: f64 = 1.35;
const SMOOTHING: f64 = 0.5;
const CHANCE_PER_BIT: f64 = 0.028;
const GROUNDED_FACTOR: f64 = 1.3;
const GROUNDED_FLOOR: f64 = 0.6;
const MAX_QUERY_CHARS: usize = 512;
const MAX_POSTINGS: usize = 4096;
const REPEAT_SHARE: f64 = 0.25;
const NEIGHBOR_SHARE: f64 = 0.3;
const DATE_BITS: f64 = 6.0;

/// One source text: a document, a file, or a dialogue turn.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SpanRecord {
    pub id: String,
    pub source: String,
    /// Conversation this record is a turn of, scoped to `source`.
    pub session: Option<String>,
    /// Days since 1970-01-01 when the text was written.
    pub day: Option<i32>,
    pub text: String,
}

impl SpanRecord {
    pub fn new(id: impl Into<String>, text: impl Into<String>) -> Self {
        Self { id: id.into(), text: text.into(), ..Self::default() }
    }
}

/// A query with its token budget and limits.
#[derive(Clone, Debug, PartialEq)]
pub struct SpanQuery {
    pub text: String,
    pub budget_tokens: u32,
    /// Anchors relative dates in the query; `None` ignores them.
    pub as_of: Option<i32>,
    pub max_spans: usize,
    pub max_span_tokens: u32,
    /// Drops matches below this share of the strongest gain.
    pub min_relative_gain: f64,
    pub neighbor_turns: bool,
    pub ground_dates: bool,
}

impl SpanQuery {
    pub fn new(text: impl Into<String>, budget_tokens: u32) -> Self {
        Self {
            text: text.into(),
            budget_tokens,
            as_of: None,
            max_spans: 64,
            max_span_tokens: 256,
            min_relative_gain: 0.15,
            neighbor_turns: true,
            ground_dates: true,
        }
    }
}

/// Size class of a span, narrowest first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Granularity {
    Window,
    Clause,
    Sentence,
    Paragraph,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpanRole {
    Direct,
    Neighbor,
}

/// A verbatim slice of one record.
#[derive(Clone, Debug, PartialEq)]
pub struct RetrievedSpan {
    pub record_index: usize,
    pub record_id: String,
    pub source: String,
    pub day: Option<i32>,
    /// Byte range of `text` in the record.
    pub bytes: Range<usize>,
    /// One-based line of the first byte.
    pub line: usize,
    pub granularity: Granularity,
    pub role: SpanRole,
    pub gain_bits: f64,
    /// Byte-exact source slice.
    pub text: String,
    /// `text` as packed, possibly with its record date appended.
    pub rendered: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Grounded,
    Partial,
    Abstain,
}

/// Evidence accounting behind a verdict, independent of the budget.
#[derive(Clone, Debug, PartialEq)]
pub struct Coverage {
    pub verdict: Verdict,
    /// Attested share of informative query words, in `0.0..=1.0`.
    pub confidence: f64,
    pub total_bits: f64,
    pub explained_bits: f64,
    pub missing: Vec<String>,
}

/// Budgeted retrieval result.
#[derive(Clone, Debug, PartialEq)]
pub struct SpanPack {
    /// Disjoint spans in append order.
    pub spans: Vec<RetrievedSpan>,
    /// Rendered spans joined by newlines.
    pub packed: String,
    /// Token count of `packed`, never above `budget_tokens`.
    pub total_tokens: u32,
    pub budget_tokens: u32,
    pub coverage: Coverage,
}

/// Case- and width-folded text with byte back-pointers into the source.
#[derive(Clone, Debug, Default)]
struct Folded {
    chars: Vec<char>,
    /// Source byte range of each folded char.
    src: Vec<(u32, u32)>,
    text: String,
}

const HALF_KANA: [char; 56] = [
    'ヲ', 'ァ', 'ィ', 'ゥ', 'ェ', 'ォ', 'ャ', 'ュ', 'ョ', 'ッ', 'ー', 'ア', 'イ', 'ウ', 'エ', 'オ',
    'カ', 'キ', 'ク', 'ケ', 'コ', 'サ', 'シ', 'ス', 'セ', 'ソ', 'タ', 'チ', 'ツ', 'テ', 'ト', 'ナ',
    'ニ', 'ヌ', 'ネ', 'ノ', 'ハ', 'ヒ', 'フ', 'ヘ', 'ホ', 'マ', 'ミ', 'ム', 'メ', 'モ', 'ヤ', 'ユ',
    'ヨ', 'ラ', 'リ', 'ル', 'レ', 'ロ', 'ワ', 'ン',
];

#[inline]
fn fold_char(c: char) -> char {
    match c {
        '\u{ff01}'..='\u{ff5e}' => char::from_u32(c as u32 - 0xfee0).unwrap_or(c),
        '\u{3000}' => ' ',
        '\u{ff66}'..='\u{ff9d}' => HALF_KANA[c as usize - 0xff66],
        _ => c,
    }
}

/// Composes a kana with a following (han)dakuten.
#[inline]
fn voiced(base: char, mark: char) -> Option<char> {
    let shift = match mark {
        'ﾞ' | '\u{3099}' => match base {
            'ウ' => return Some('ヴ'),
            'カ' | 'キ' | 'ク' | 'ケ' | 'コ' | 'サ' | 'シ' | 'ス' | 'セ' | 'ソ' | 'タ' | 'チ' | 'ツ' | 'テ' | 'ト'
            | 'ハ' | 'ヒ' | 'フ' | 'ヘ' | 'ホ' => 1,
            _ => return None,
        },
        'ﾟ' | '\u{309a}' => match base {
            'ハ' | 'ヒ' | 'フ' | 'ヘ' | 'ホ' => 2,
            _ => return None,
        },
        _ => return None,
    };
    char::from_u32(base as u32 + shift)
}

impl Folded {
    fn new(source: &str) -> Self {
        if source.is_ascii() {
            let n = source.len();
            let mut chars = Vec::with_capacity(n);
            let mut src = Vec::with_capacity(n);
            let mut low_bytes = Vec::with_capacity(n);
            for (at, &b) in source.as_bytes().iter().enumerate() {
                let lb = b.to_ascii_lowercase();
                chars.push(lb as char);
                src.push((at as u32, (at + 1) as u32));
                low_bytes.push(lb);
            }
            // SAFETY: every byte came from ASCII input lowercased to ASCII.
            let text = unsafe { String::from_utf8_unchecked(low_bytes) };
            return Self { chars, src, text };
        }
        let mut f = Self {
            chars: Vec::with_capacity(source.len()),
            src: Vec::with_capacity(source.len()),
            text: String::with_capacity(source.len()),
        };
        for (at, c) in source.char_indices() {
            let (start, end) = (at as u32, (at + c.len_utf8()) as u32);
            if let Some(v) = f.chars.last().and_then(|&b| voiced(b, c)) {
                if let (Some(last), Some(src)) = (f.chars.last_mut(), f.src.last_mut()) {
                    *last = v;
                    src.1 = end;
                }
                continue;
            }
            for low in fold_char(c).to_lowercase() {
                f.chars.push(low);
                f.src.push((start, end));
            }
        }
        f.text.extend(f.chars.iter().copied());
        f
    }

    /// Cuts to `max` chars, preferring a word boundary; returns the source end.
    fn truncate(&mut self, max: usize) -> Option<usize> {
        if self.chars.len() <= max {
            return None;
        }
        let splits = |n: &usize| class(self.chars[*n]) == 0 || class(self.chars[*n]) != class(self.chars[*n - 1]);
        let n = (max.saturating_sub(64).max(1)..=max).rev().find(splits).unwrap_or(max);
        self.chars.truncate(n);
        self.src.truncate(n);
        self.text = self.chars.iter().collect();
        Some(self.src.last().map_or(0, |s| s.1 as usize))
    }

    fn bytes(&self, r: Range<usize>) -> Range<usize> {
        self.src[r.start].0 as usize..self.src[r.end - 1].1 as usize
    }
}

fn key(s: &[char]) -> u128 {
    s.iter().fold(0u128, |k, &c| (k << 21) | c as u128) << 3 | s.len() as u128
}

/// Distinct-char set: inline 128-bit ASCII mask, lazy BMP bitset, and supplementary set.
#[derive(Clone, Debug, Default)]
struct Alphabet {
    ascii: [u64; 2],
    /// 1024 words, allocated only if a non-ASCII BMP char arrives.
    bmp: Vec<u64>,
    other: FxSet<char>,
    count: usize,
}

impl Alphabet {
    #[inline]
    fn insert(&mut self, c: char) {
        let cp = c as u32;
        if cp < 128 {
            let word = &mut self.ascii[(cp >> 6) as usize];
            let bit = 1u64 << (cp & 63);
            if *word & bit == 0 {
                *word |= bit;
                self.count += 1;
            }
        } else if cp <= 0xFFFF {
            if self.bmp.is_empty() {
                self.bmp.resize(1024, 0);
            }
            let word = &mut self.bmp[(cp >> 6) as usize];
            let bit = 1u64 << (cp & 63);
            if *word & bit == 0 {
                *word |= bit;
                self.count += 1;
            }
        } else if self.other.insert(c) {
            self.count += 1;
        }
    }

    #[inline]
    fn contains(&self, c: char) -> bool {
        let cp = c as u32;
        if cp < 128 {
            self.ascii[(cp >> 6) as usize] & (1u64 << (cp & 63)) != 0
        } else if cp <= 0xFFFF {
            self.bmp.get((cp >> 6) as usize).is_some_and(|w| w & (1 << (cp & 63)) != 0)
        } else {
            self.other.contains(&c)
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.count
    }
}

/// Online order-3 character model with additive smoothing and context backoff.
#[derive(Clone, Debug, Default)]
struct SurprisalModel {
    /// Keyed by non-empty context (order 1..=3); order-0 total equals `chars`.
    totals: FxMap<u128, u32>,
    /// Keyed by context followed by one char.
    grams: FxMap<u128, u32>,
    alphabet: Alphabet,
    chars: usize,
}

impl SurprisalModel {
    fn learn(&mut self, s: &[char]) {
        for (i, &c) in s.iter().enumerate() {
            self.alphabet.insert(c);
            let cu = c as u128;
            // Order 0: total is tracked by `self.chars`, avoiding one map probe per char.
            *self.grams.entry((cu << 3) | 1).or_default() += 1;
            let mut ctx = 0u128;
            for order in 1..=i.min(3) {
                ctx |= (s[i - order] as u128) << (21 * (order - 1));
                let total_k = (ctx << 3) | order as u128;
                let gram_k = (((ctx << 21) | cu) << 3) | (order + 1) as u128;
                *self.totals.entry(total_k).or_default() += 1;
                *self.grams.entry(gram_k).or_default() += 1;
            }
        }
        self.chars += s.len();
    }

    /// Bits needed for `s[i]` given up to three preceding chars.
    fn bits(&self, s: &[char], i: usize) -> f64 {
        let v = self.alphabet.len() as f64 + 1.0;
        for order in (1..=i.min(3)).rev() {
            if let Some(&total) = self.totals.get(&key(&s[i - order..i])) {
                let n = self.grams.get(&key(&s[i - order..=i])).copied().unwrap_or(0);
                return -((n as f64 + SMOOTHING) / (total as f64 + SMOOTHING * v)).log2();
            }
        }
        if self.chars > 0 {
            let n = self.grams.get(&key(&s[i..=i])).copied().unwrap_or(0);
            return -((n as f64 + SMOOTHING) / (self.chars as f64 + SMOOTHING * v)).log2();
        }
        v.log2()
    }
}

/// Confidence a match must beat; capped so full attestation always passes.
fn chance_cut(chars: usize) -> f64 {
    (CHANCE_PER_BIT * (chars as f64 + 1.0).log2()).min(0.95)
}

/// Returns the seed length starting at `i`, if any.
fn seed_at(s: &[char], i: usize) -> Option<usize> {
    let pair = s.get(i..i + 2)?;
    if pair.iter().any(|c| !c.is_ascii()) && !pair.iter().any(|c| c.is_whitespace()) {
        return Some(2);
    }
    let tri = s.get(i..i + 3)?;
    tri.iter().all(|c| c.is_ascii() && !c.is_whitespace()).then_some(3)
}

/// An informative query word.
struct Word {
    raw: String,
    folded: String,
    bits: f64,
}

/// Script class: 0 separator, 1 alphanumeric, 2 katakana, 3 kanji.
fn class(c: char) -> u8 {
    match c {
        '\u{30a1}'..='\u{30fa}' | '\u{30fc}' => 2,
        '\u{3400}'..='\u{9fff}' | '々' => 3,
        '\u{3040}'..='\u{30ff}' => 0,
        '_' => 1,
        _ if c.is_alphanumeric() => 1,
        _ => 0,
    }
}

/// Splits `text` into alphanumeric words, katakana runs and kanji runs.
fn runs(text: &str) -> Vec<&str> {
    let mut out = vec![];
    let (mut start, mut kind) = (0, 0);
    for (i, c) in text.char_indices().chain([(text.len(), ' ')]) {
        // Half-width dakuten belong to the preceding katakana.
        let k = if matches!(c, 'ﾞ' | 'ﾟ') { kind } else { class(fold_char(c)) };
        if k != kind {
            if kind != 0 {
                out.push(&text[start..i]);
            }
            (start, kind) = (i, k);
        }
    }
    out
}

fn is_identifier(s: &str) -> bool {
    s.chars().count() >= 6
        && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        && (s.chars().any(|c| c.is_ascii_digit() || c == '_') || s.chars().skip(1).any(|c| c.is_ascii_uppercase()))
}

fn is_date_word(w: &str) -> bool {
    const WORDS: [&str; 18] = [
        "ago",
        "day",
        "days",
        "week",
        "weeks",
        "month",
        "months",
        "year",
        "years",
        "last",
        "past",
        "yesterday",
        "before",
        "昨日",
        "先週",
        "先月",
        "去年",
        "昨年",
    ];
    WORDS.contains(&w) || w.chars().all(|c| c.is_ascii_digit()) || w.contains("一昨") || w.contains("今年")
}

/// Reports whether losing this query word leaves the answer unsupported.
fn is_key_word(w: &str) -> bool {
    const FILLER: [&str; 24] = [
        "what", "which", "where", "when", "does", "show", "tell", "give", "find", "please", "about", "current",
        "currently", "value", "used", "uses", "using", "this", "that", "there", "have", "with", "from", "need",
    ];
    let low = w.to_lowercase();
    let chars = low.chars().count();
    let long_enough = if low.is_ascii() { chars >= 4 } else { chars >= 2 };
    long_enough && !FILLER.contains(&low.as_str()) && low.chars().any(char::is_alphabetic)
}

fn has_relative_date(s: &str) -> bool {
    let low = s.to_lowercase();
    [
        "yesterday",
        "today",
        "tomorrow",
        " ago",
        "last week",
        "next week",
        "last month",
        "昨日",
        "今日",
        "明日",
        "先週",
        "来週",
    ]
    .iter()
    .any(|w| low.contains(w))
}

fn trimmed(text: &str, r: Range<usize>) -> Range<usize> {
    let part = &text[r.clone()];
    let start = r.start + part.len() - part.trim_start().len();
    start..start + part.trim().len()
}

/// Non-empty trimmed pieces of `outer`, each ending where `is_end` says.
fn pieces(text: &str, outer: Range<usize>, is_end: fn(char, Option<char>) -> bool) -> Vec<Range<usize>> {
    let part = &text[outer.clone()];
    let mut out = vec![];
    let mut start = 0;
    let mut iter = part.char_indices().peekable();
    while let Some((i, c)) = iter.next() {
        let next = iter.peek().map(|x| x.1);
        if is_end(c, next) || next.is_none() {
            let end = i + c.len_utf8();
            let r = trimmed(text, outer.start + start..outer.start + end);
            if !r.is_empty() {
                out.push(r);
            }
            start = end;
        }
    }
    out
}

fn sentence_end(c: char, next: Option<char>) -> bool {
    matches!(c, '。' | '！' | '？' | '\n') || (matches!(c, '.' | '!' | '?') && next.is_none_or(char::is_whitespace))
}

fn clause_end(c: char, next: Option<char>) -> bool {
    sentence_end(c, next)
        || matches!(c, '、' | '；')
        || (matches!(c, ',' | ';') && next.is_none_or(char::is_whitespace))
}

fn paragraph_of(text: &str, at: usize) -> Range<usize> {
    let start = text[..at].rfind("\n\n").map_or(0, |i| i + 2);
    let end = text[at..].find("\n\n").map_or(text.len(), |i| at + i);
    trimmed(text, start..end)
}

fn compute_sentences(text: &str) -> Vec<Range<usize>> {
    let mut out = Vec::new();
    let mut p_start = 0usize;
    while p_start <= text.len() {
        let p_end = text[p_start..].find("\n\n").map_or(text.len(), |i| p_start + i);
        let para = trimmed(text, p_start..p_end);
        if !para.is_empty() {
            out.extend(pieces(text, para, sentence_end));
        }
        if p_end == text.len() {
            break;
        }
        p_start = p_end + 2;
    }
    out
}

fn join(spans: &[RetrievedSpan]) -> String {
    spans.iter().map(|s| s.rendered.as_str()).collect::<Vec<_>>().join("\n")
}

fn fits(s: &str, limit: u32) -> bool {
    fit_tokens(s.as_bytes(), limit).0 == s.len()
}

#[derive(Clone, Debug)]
struct Entry {
    record: SpanRecord,
    folded: Folded,
    sentences: Vec<Range<usize>>,
    previous_turn: Option<usize>,
    next_turn: Option<usize>,
}

/// One sentence of one record with the query ranges it can copy.
struct Candidate {
    record: usize,
    sentence: Range<usize>,
    /// `(query range, source byte range, gain)`, best first.
    copies: Vec<(Range<usize>, Range<usize>, f64)>,
    bonus: f64,
}

#[derive(Clone, Copy, Debug)]
struct Posting {
    rec: u32,
    pos: u32,
    prev: char,
}

#[derive(Clone, Debug, Default)]
struct SeedPosting {
    df: u32,
    items: Vec<Posting>,
}

/// Append-only span index; push dialogue turns in conversation order.
#[derive(Clone, Debug, Default)]
pub struct SpanIndex {
    entries: Vec<Entry>,
    model: SurprisalModel,
    seeds: FxMap<u128, SeedPosting>,
    days: BTreeMap<i32, Vec<usize>>,
    latest_turn: FxMap<(String, String), usize>,
}

#[derive(Clone, Copy)]
struct SeedSlot<'a> {
    items: &'a [Posting],
    df: u32,
    len: usize,
    full: bool,
}

impl SpanIndex {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn record(&self, index: usize) -> Option<&SpanRecord> {
        self.entries.get(index).map(|e| &e.record)
    }

    /// Appends a record and returns its position; text past 4 GiB is unsupported.
    pub fn push(&mut self, record: SpanRecord) -> usize {
        let at = self.entries.len();
        let folded = Folded::new(&record.text);
        self.model.learn(&folded.chars);
        for i in 0..folded.chars.len() {
            if let Some(n) = seed_at(&folded.chars, i) {
                let posting = self.seeds.entry(key(&folded.chars[i..i + n])).or_default();
                let rec = at as u32;
                if posting.items.last().is_none_or(|p| p.rec != rec) {
                    posting.df += 1;
                }
                let prev = if i > 0 { folded.chars[i - 1] } else { '\0' };
                posting.items.push(Posting { rec, pos: i as u32, prev });
            }
        }
        let sentences = compute_sentences(&record.text);
        let mentioned = record.text.match_indices('-').filter_map(|(i, _)| record.text.get(i.checked_sub(4)?..i + 6));
        for day in record.day.into_iter().chain(mentioned.filter_map(iso_day)) {
            let list = self.days.entry(day).or_default();
            if list.last() != Some(&at) {
                list.push(at);
            }
        }
        let previous_turn =
            record.session.as_ref().and_then(|s| self.latest_turn.insert((record.source.clone(), s.clone()), at));
        if let Some(p) = previous_turn {
            self.entries[p].next_turn = Some(at);
        }
        self.entries.push(Entry { record, folded, sentences, previous_turn, next_turn: None });
        at
    }

    fn contains_chars(&self, chars: &[char]) -> bool {
        if chars.is_empty() {
            return true;
        }
        if chars.len() <= 4 {
            return self.model.grams.contains_key(&key(chars));
        }
        let mut best_seed: Option<(usize, &[Posting])> = None;
        for i in 0..chars.len() {
            let Some(n) = seed_at(chars, i) else { continue };
            let Some(posting) = self.seeds.get(&key(&chars[i..i + n])) else {
                return false;
            };
            if best_seed.is_none_or(|(_, p)| posting.items.len() < p.len()) {
                best_seed = Some((i, posting.items.as_slice()));
            }
        }
        let Some((offset, postings)) = best_seed else {
            let text: String = chars.iter().collect();
            return self.entries.iter().any(|e| e.folded.text.contains(&text));
        };
        postings.iter().any(|p| {
            let Some(start) = (p.pos as usize).checked_sub(offset) else { return false };
            self.entries[p.rec as usize].folded.chars.get(start..start + chars.len()) == Some(chars)
        })
    }

    fn sentence_of(&self, record: usize, at: usize) -> Range<usize> {
        let entry = &self.entries[record];
        let idx = entry.sentences.partition_point(|r| r.end <= at);
        if let Some(r) = entry.sentences.get(idx) {
            if r.start <= at && at < r.end {
                return r.clone();
            }
        }
        paragraph_of(&entry.record.text, at)
    }

    /// Finds maximal verbatim copies of the query and prices each one.
    /// `common` keeps copies found in most records, for queries made of nothing else.
    fn candidates(&self, q: &[char], bits: &[f64], common: bool) -> Vec<Candidate> {
        let df_cap = if common { self.entries.len() + 1 } else { self.entries.len().div_ceil(2) + 1 };
        let seed_table: Vec<Option<SeedSlot<'_>>> = (0..q.len())
            .map(|i| {
                let len = seed_at(q, i)?;
                let posting = self.seeds.get(&key(&q[i..i + len]))?;
                let items = posting.items.as_slice();
                Some(SeedSlot { items, df: posting.df, len, full: items.len() <= MAX_POSTINGS })
            })
            .collect();

        let mut prefix_bits = Vec::with_capacity(q.len() + 1);
        prefix_bits.push(0.0);
        for &b in bits {
            prefix_bits.push(prefix_bits.last().copied().unwrap_or(0.0) + b);
        }

        let mut found: Vec<(u32, u32, u32, u32)> = Vec::new();
        for (i, slot) in seed_table.iter().enumerate() {
            let Some(SeedSlot { items, df, len: n, .. }) = *slot else { continue };
            let prev_full = i > 0 && seed_table[i - 1].is_some_and(|s| s.full);
            let prev_q = if i > 0 { q[i - 1] } else { '\0' };
            let drop_exact = df as usize >= df_cap;
            for p in items.iter().take(MAX_POSTINGS) {
                // Skip interior seeds using the cached previous char to avoid random entry reads.
                if prev_full && p.pos > 0 && p.prev == prev_q {
                    continue;
                }
                let s = &self.entries[p.rec as usize].folded.chars;
                let (mut a, mut b) = (i, p.pos as usize);
                if !prev_full {
                    while a > 0 && b > 0 && q[a - 1] == s[b - 1] {
                        a -= 1;
                        b -= 1;
                    }
                }
                let mut len = i + n - a;
                while a + len < q.len() && b + len < s.len() && q[a + len] == s[b + len] {
                    len += 1;
                }
                if drop_exact && a == i && len == n {
                    continue;
                }
                found.push((p.rec, b as u32, a as u32, len as u32));
            }
        }
        // Sort by query span so DF is checked once per contiguous run.
        found.sort_unstable_by_key(|&(rec, b, a, len)| (a, len, rec, b));
        found.dedup();

        let mut df_cache: FxMap<&[char], usize> = FxMap::default();
        let mut out_map: FxMap<(usize, usize), Candidate> = FxMap::default();
        let total = self.entries.len() as f64;

        let mut i = 0;
        while i < found.len() {
            let (first_rec, _, a, len) = found[i];
            let mut j = i + 1;
            let mut distinct = 1usize;
            let mut last_rec = first_rec;
            while j < found.len() && found[j].2 == a && found[j].3 == len {
                if found[j].0 != last_rec {
                    distinct += 1;
                    last_rec = found[j].0;
                }
                j += 1;
            }
            if distinct < df_cap {
                let (a_us, len_us) = (a as usize, len as usize);
                let target = &q[a_us..a_us + len_us];
                let df = *df_cache.entry(target).or_insert_with(|| {
                    let Some((rel, seed)) = Self::rarest_seed(&seed_table, a_us, len_us) else {
                        return 0;
                    };
                    if len_us == seed.len || distinct >= seed.df as usize {
                        return seed.df as usize;
                    }
                    self.count_df(seed.items, rel, target, df_cap)
                });
                if df > 0 && df < df_cap {
                    let count = df as f64;
                    let saved = prefix_bits[a_us + len_us] - prefix_bits[a_us];
                    let capacity = ((total + 2.0) / (2.0 * count)).log2().max(0.0) * (1.0 + len_us as f64 / 2.0);
                    // A word present everywhere still locates a span when nothing rarer does.
                    let capacity = if common { capacity.max(1.0) } else { capacity };
                    let log_count = count.log2();
                    if capacity > 0.0 {
                        for &(rec, b, _, _) in &found[i..j] {
                            let (rec, b) = (rec as usize, b as usize);
                            let entry = &self.entries[rec];
                            let window = (entry.folded.chars.len() as f64).clamp(2.0, 2048.0);
                            let cost = POINTER_FACTOR * window.log2() + log_count;
                            // A short record can price a pointer above a rare word, so keep a floor.
                            let gain = (saved - cost).max(saved * 0.1).min(capacity);
                            if gain <= 0.0 {
                                continue;
                            }
                            let bytes = entry.folded.bytes(b..b + len_us);
                            let start = trimmed(&entry.record.text, bytes.clone()).start;
                            let sentence = self.sentence_of(rec, start);
                            out_map
                                .entry((rec, sentence.start))
                                .or_insert_with(|| Candidate { record: rec, sentence, copies: vec![], bonus: 0.0 })
                                .copies
                                .push((a_us..a_us + len_us, bytes, gain));
                        }
                    }
                }
            }
            i = j;
        }
        let mut out: Vec<Candidate> = out_map
            .into_values()
            .map(|mut c| {
                c.copies.sort_by(|x, y| y.2.total_cmp(&x.2).then(x.1.start.cmp(&y.1.start)));
                c
            })
            .collect();
        out.sort_unstable_by_key(|c| (c.record, c.sentence.start));
        out
    }

    fn rarest_seed<'a>(seed_table: &'a [Option<SeedSlot<'a>>], a: usize, len: usize) -> Option<(usize, SeedSlot<'a>)> {
        let mut best: Option<(usize, SeedSlot<'a>)> = None;
        for (i, slot) in seed_table[a..a + len].iter().enumerate() {
            let Some(seed) = *slot else { continue };
            if i + seed.len <= len && best.is_none_or(|(_, b)| seed.items.len() < b.items.len()) {
                best = Some((i, seed));
            }
        }
        best
    }

    fn count_df(&self, postings: &[Posting], rel: usize, target: &[char], df_cap: usize) -> usize {
        let len = target.len();
        let mut count = 0usize;
        let mut last_rec = u32::MAX;
        for p in postings {
            if p.rec == last_rec {
                continue;
            }
            let Some(start) = (p.pos as usize).checked_sub(rel) else { continue };
            if self.entries[p.rec as usize].folded.chars.get(start..start + len) == Some(target) {
                count += 1;
                last_rec = p.rec;
                if count >= df_cap {
                    break;
                }
            }
        }
        count
    }

    /// Greedily picks candidates by residual query bits and sentence novelty.
    fn select(&self, cands: &[Candidate], qlen: usize, max: usize, min_share: f64) -> Vec<(usize, f64)> {
        let mut residual = vec![1.0f64; qlen];
        let mut prefix_res = vec![0.0f64; qlen + 1];
        let mut covered = vec![0u32; qlen];
        let mut stamp = 0u32;
        let mut seen: FxSet<u128> = FxSet::default();
        let mut upper = vec![f64::INFINITY; cands.len()];
        let mut used = vec![false; cands.len()];
        let mut sentence_cache: FxMap<&str, (usize, usize)> = FxMap::default();
        let mut out = vec![];
        let mut strongest = 0.0f64;
        while out.len() < max {
            for k in 0..qlen {
                prefix_res[k + 1] = prefix_res[k] + residual[k];
            }
            if !seen.is_empty() {
                sentence_cache.clear();
            }
            let threshold = strongest * min_share;
            let mut best: Option<(usize, f64)> = None;
            for (i, c) in cands.iter().enumerate() {
                if used[i] || upper[i] < threshold || best.is_some_and(|b| upper[i] <= b.1) {
                    continue;
                }
                stamp = stamp.wrapping_add(1);
                if stamp == 0 {
                    covered.fill(0);
                    stamp = 1;
                }
                let mut gain = c.bonus;
                for (range, _, g) in &c.copies {
                    if covered[range.clone()].iter().all(|&s| s != stamp) {
                        gain += g * (prefix_res[range.end] - prefix_res[range.start]) / range.len() as f64;
                        covered[range.clone()].fill(stamp);
                    }
                }
                upper[i] = gain;
                if gain < threshold || best.is_some_and(|b| gain <= b.1) {
                    continue;
                }
                if !seen.is_empty() {
                    let sentence_text = &self.entries[c.record].record.text[c.sentence.clone()];
                    let (repeated, total) = *sentence_cache.entry(sentence_text).or_insert_with(|| {
                        let (mut rep, mut tot) = (0usize, 0usize);
                        for_each_shingle(sentence_text, |g| {
                            tot += 1;
                            if seen.contains(&g) {
                                rep += 1;
                            }
                        });
                        (rep, tot)
                    });
                    gain *= 1.0 - 0.75 * repeated as f64 / total.max(1) as f64;
                    upper[i] = gain;
                    if gain < threshold || best.is_some_and(|b| gain <= b.1) {
                        continue;
                    }
                }
                best = Some((i, gain));
            }
            let Some((i, gain)) = best else { break };
            strongest = strongest.max(gain);
            if gain <= 0.0 || gain < strongest * min_share {
                break;
            }
            used[i] = true;
            for (range, _, _) in &cands[i].copies {
                range.clone().for_each(|k| residual[k] *= REPEAT_SHARE);
            }
            let c = &cands[i];
            for_each_shingle(&self.entries[c.record].record.text[c.sentence.clone()], |g| {
                seen.insert(g);
            });
            out.push((i, gain));
        }
        out
    }

    /// Retrieves spans that explain `query`; the pack is empty on `Abstain`.
    pub fn search(&self, query: &SpanQuery) -> SpanPack {
        let mut folded = Folded::new(&query.text);
        let asked = &query.text[..folded.truncate(MAX_QUERY_CHARS).unwrap_or(query.text.len())];
        let q = &folded.chars;
        let bits: Vec<f64> = (0..q.len()).map(|i| self.model.bits(q, i)).collect();
        let window = query.as_of.and_then(|d| date_window(&query.text, d)).map(|w| (w.from, w.to));
        let window = window.or_else(|| iso_day(&query.text).map(|d| (d, d)));
        let dated: BTreeSet<usize> = match window {
            Some((from, to)) if from <= to => self.days.range(from..=to).flat_map(|x| x.1.iter().copied()).collect(),
            _ => BTreeSet::new(),
        };

        let mut cands = self.candidates(q, &bits, false);
        if cands.is_empty() && dated.is_empty() {
            cands = self.candidates(q, &bits, true);
        }
        let mut record_gain: FxMap<usize, f64> = FxMap::default();
        for c in &cands {
            let best = record_gain.entry(c.record).or_default();
            *best = best.max(c.copies.first().map_or(0.0, |x| x.2));
        }
        for &r in &dated {
            let text = &self.entries[r].record.text;
            if !record_gain.contains_key(&r) && !text.trim().is_empty() {
                let start = text.len() - text.trim_start().len();
                cands.push(Candidate { record: r, sentence: self.sentence_of(r, start), copies: vec![], bonus: 0.0 });
                record_gain.insert(r, 0.0);
            }
        }
        for c in &mut cands {
            let e = &self.entries[c.record];
            let near = [e.previous_turn, e.next_turn].into_iter().flatten().filter_map(|n| record_gain.get(&n));
            if query.neighbor_turns && !c.copies.is_empty() {
                c.bonus += NEIGHBOR_SHARE * near.copied().fold(0.0, f64::max);
            }
            if dated.contains(&c.record) {
                c.bonus += DATE_BITS;
            }
        }
        let selected = self.select(&cands, q.len(), query.max_spans, query.min_relative_gain);
        let coverage = self.evaluate(asked, &folded, &bits, &cands, &selected, !dated.is_empty());
        let (mut spans, mut packed, mut total) = (vec![], String::new(), 0);
        if coverage.verdict != Verdict::Abstain {
            (spans, packed, total) = self.pack(query, &cands, &selected);
        }
        SpanPack { spans, packed, total_tokens: total, budget_tokens: query.budget_tokens, coverage }
    }

    fn evaluate(
        &self,
        asked: &str,
        folded: &Folded,
        bits: &[f64],
        cands: &[Candidate],
        selected: &[(usize, f64)],
        date_hit: bool,
    ) -> Coverage {
        let mut lexer = Lexer::new();
        let records: BTreeSet<usize> = selected.iter().map(|&(i, _)| cands[i].record).collect();
        let mut stems = FxSet::default();
        for &r in &records {
            stems.extend(lexer.terms(self.entries[r].record.text.as_bytes()).iter().map(|t| t.hash));
        }
        let mut words = vec![];
        let mut unknown = false;
        for raw in runs(asked) {
            let f_word = Folded::new(raw);
            let f = f_word.text;
            let chars = f_word.chars.len();
            if f_word.chars.first().copied().map_or(0, class) == 2 && chars >= 4 && !self.contains_chars(&f_word.chars) {
                unknown = true;
            }
            if is_identifier(raw)
                && !self.contains_chars(&f_word.chars)
                && (self.longest_known_chars(&f_word.chars) as f64) < 0.6 * chars.min(64) as f64
            {
                unknown = true;
            }
            if lexer.terms(raw.as_bytes()).is_empty() || (date_hit && is_date_word(&f)) {
                continue;
            }
            let at = folded.text.find(&f).map_or(0, |b| folded.text[..b].chars().count());
            let weight = bits.iter().skip(at).take(chars).sum::<f64>().max(1.0);
            words.push(Word { raw: raw.into(), folded: f, bits: weight });
        }
        let (mut total, mut explained, mut missing) = (0.0, 0.0, vec![]);
        for w in words {
            let terms = lexer.terms(w.raw.as_bytes());
            let attested = terms.iter().all(|t| stems.contains(&t.hash))
                || (w.folded.chars().count() >= 2
                    && records.iter().any(|&r| self.entries[r].folded.text.contains(&w.folded)));
            total += w.bits;
            if attested {
                explained += w.bits;
            } else if missing.len() < 8 {
                missing.push(w.raw);
            }
        }
        let confidence = if total > 0.0 {
            explained / total
        } else if date_hit {
            1.0
        } else {
            0.0
        };
        let cut = chance_cut(self.model.chars);
        let verdict = if unknown || selected.is_empty() || confidence <= 0.0 || confidence < cut {
            Verdict::Abstain
        } else if confidence >= (cut * GROUNDED_FACTOR).clamp(GROUNDED_FLOOR, 1.0)
            && !missing.iter().any(|w| is_key_word(w))
        {
            Verdict::Grounded
        } else {
            Verdict::Partial
        };
        Coverage { verdict, confidence, total_bits: total, explained_bits: explained, missing }
    }

    fn longest_known_chars(&self, chars: &[char]) -> usize {
        let chars = &chars[..chars.len().min(64)];
        if chars.is_empty() {
            return 0;
        }
        let mut best = 0usize;
        let mut prev_full = false;
        for i in 0..chars.len() {
            let Some(n) = seed_at(chars, i) else {
                prev_full = false;
                continue;
            };
            let Some(posting) = self.seeds.get(&key(&chars[i..i + n])) else {
                prev_full = false;
                continue;
            };
            let prev_q = if i > 0 { chars[i - 1] } else { '\0' };
            for p in &posting.items {
                if prev_full && p.pos > 0 && p.prev == prev_q {
                    continue;
                }
                let s = &self.entries[p.rec as usize].folded.chars;
                let (mut a, mut b) = (i, p.pos as usize);
                if !prev_full {
                    while a > 0 && b > 0 && chars[a - 1] == s[b - 1] {
                        a -= 1;
                        b -= 1;
                    }
                }
                if a + best >= chars.len() || b + best >= s.len() || chars[a + best] != s[b + best] {
                    continue;
                }
                let mut len = i + n - a;
                while a + len < chars.len() && b + len < s.len() && chars[a + len] == s[b + len] {
                    len += 1;
                }
                if len > best {
                    best = len;
                }
            }
            prev_full = true;
        }
        if best > 0 {
            return best;
        }
        // Check 1-2 char matches directly in the model without scanning records.
        if chars.windows(2).any(|w| self.model.grams.contains_key(&key(w))) {
            return 2;
        }
        usize::from(chars.iter().any(|&c| self.model.alphabet.contains(c)))
    }

    #[cfg(test)]
    fn longest_known(&self, word: &str) -> usize {
        let chars: Vec<char> = word.chars().take(64).collect();
        self.longest_known_chars(&chars)
    }

    fn render(&self, record: usize, bytes: Range<usize>, ground: bool) -> String {
        let r = &self.entries[record].record;
        let text = &r.text[bytes];
        match r.day {
            Some(day) if ground && has_relative_date(text) => {
                let (y, m, d) = civil(day);
                format!("{text} [{y:04}-{m:02}-{d:02}]")
            }
            _ => text.to_string(),
        }
    }

    /// Appends the widest level that fits both limits and overlaps no span.
    #[allow(clippy::too_many_arguments)]
    fn add(
        &self,
        query: &SpanQuery,
        spans: &mut Vec<RetrievedSpan>,
        base: &mut String,
        base_tokens: &mut u32,
        record: usize,
        levels: &[(Range<usize>, Granularity)],
        role: SpanRole,
        gain_bits: f64,
    ) -> bool {
        let entry = &self.entries[record].record;
        let mut best = None;
        for (range, granularity) in levels {
            let overlaps = spans
                .iter()
                .any(|s| s.record_index == record && s.bytes.start < range.end && range.start < s.bytes.end);
            if range.is_empty() || overlaps {
                continue;
            }
            let rendered = self.render(record, range.clone(), query.ground_dates);
            let (r_len, r_tokens) = fit_tokens(rendered.as_bytes(), query.max_span_tokens);
            if r_len != rendered.len() {
                continue;
            }
            if spans.is_empty() {
                if r_tokens <= query.budget_tokens {
                    best = Some((range.clone(), *granularity, rendered, r_tokens));
                }
                continue;
            }
            // Account for '\n' conservatively; check exact tokenization only near budget.
            let est = base_tokens.saturating_add(1).saturating_add(r_tokens);
            if est.saturating_add(2) <= query.budget_tokens {
                best = Some((range.clone(), *granularity, rendered, est));
            } else {
                let all = format!("{base}\n{rendered}");
                let (n, used) = fit_tokens(all.as_bytes(), query.budget_tokens);
                if n == all.len() {
                    best = Some((range.clone(), *granularity, rendered, used));
                }
            }
        }
        let Some((bytes, granularity, rendered, used)) = best else { return false };
        if !base.is_empty() {
            base.push('\n');
        }
        base.push_str(&rendered);
        *base_tokens = used;
        spans.push(RetrievedSpan {
            record_index: record,
            record_id: entry.id.clone(),
            source: entry.source.clone(),
            day: entry.day,
            line: 1 + entry.text[..bytes.start].matches('\n').count(),
            text: entry.text[bytes.clone()].to_string(),
            bytes,
            granularity,
            role,
            gain_bits,
            rendered,
        });
        true
    }

    fn pack(
        &self,
        query: &SpanQuery,
        cands: &[Candidate],
        selected: &[(usize, f64)],
    ) -> (Vec<RetrievedSpan>, String, u32) {
        let mut spans: Vec<RetrievedSpan> = vec![];
        let mut base = String::new();
        let mut base_tokens = 0u32;
        for &(i, gain) in selected {
            let c = &cands[i];
            let text = &self.entries[c.record].record.text;
            let at = c.copies.first().map_or(c.sentence.start, |x| x.1.start.max(c.sentence.start));
            let clauses = pieces(text, c.sentence.clone(), clause_end);
            let clause = clauses.into_iter().find(|r| at < r.end).unwrap_or_else(|| c.sentence.clone());
            let levels = [
                (clause.clone(), Granularity::Clause),
                (c.sentence.clone(), Granularity::Sentence),
                (paragraph_of(text, at), Granularity::Paragraph),
            ];
            if self.add(query, &mut spans, &mut base, &mut base_tokens, c.record, &levels, SpanRole::Direct, gain)
                || !spans.is_empty()
            {
                continue;
            }
            // Nothing fits yet: cut a window starting at the copy.
            let n =
                fit_tokens(&text.as_bytes()[at..clause.end.max(at)], query.budget_tokens.min(query.max_span_tokens)).0;
            let window = at..at + text[at..at + n].trim_end().len();
            self.add(
                query,
                &mut spans,
                &mut base,
                &mut base_tokens,
                c.record,
                &[(window, Granularity::Window)],
                SpanRole::Direct,
                gain,
            );
        }
        if query.neighbor_turns {
            for &(i, _) in selected.iter().take(3) {
                let e = &self.entries[cands[i].record];
                for n in [e.previous_turn, e.next_turn].into_iter().flatten() {
                    if spans.len() >= query.max_spans || spans.iter().any(|s| s.record_index == n) {
                        continue;
                    }
                    let text = &self.entries[n].record.text;
                    if let Some(first) = pieces(text, 0..text.len(), sentence_end).into_iter().next() {
                        let levels = [(first, Granularity::Sentence)];
                        self.add(query, &mut spans, &mut base, &mut base_tokens, n, &levels, SpanRole::Neighbor, 0.0);
                    }
                }
            }
        }
        spans.sort_by_key(|s| (s.record_index, s.bytes.start));
        let mut packed = join(&spans);
        // Reordering can shift a token boundary; drop weakest spans until exact.
        while !fits(&packed, query.budget_tokens) {
            let weakest = (0..spans.len()).min_by(|&a, &b| spans[a].gain_bits.total_cmp(&spans[b].gain_bits));
            let Some(weakest) = weakest else { break };
            spans.remove(weakest);
            packed = join(&spans);
        }
        let used = fit_tokens(packed.as_bytes(), query.budget_tokens).1;
        (spans, packed, used)
    }
}

impl Extend<SpanRecord> for SpanIndex {
    fn extend<I: IntoIterator<Item = SpanRecord>>(&mut self, records: I) {
        for r in records {
            self.push(r);
        }
    }
}

impl FromIterator<SpanRecord> for SpanIndex {
    fn from_iter<I: IntoIterator<Item = SpanRecord>>(records: I) -> Self {
        let mut index = Self::new();
        index.extend(records);
        index
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn index() -> SpanIndex {
        [
            SpanRecord::new("ops", "Deploys run on Friday. The staging port is 9317."),
            SpanRecord::new("ja", "本番環境は東京リージョンにあります。キャッシュは毎晩消します。"),
            SpanRecord::new("wide", "ＡＰＩキーは ﾊﾞｯｸｱｯﾌﾟ 先に保管します。"),
        ]
        .into_iter()
        .collect()
    }

    #[test]
    fn spans_are_byte_exact() {
        let ix = index();
        for q in ["What is the staging port?", "本番環境のリージョンはどこ？", "apiキー バックアップ"]
        {
            let pack = ix.search(&SpanQuery::new(q, 200));
            assert_ne!(pack.coverage.verdict, Verdict::Abstain, "{q}: {:?}", pack.coverage);
            assert!(!pack.spans.is_empty(), "{q}");
            for s in &pack.spans {
                let record = ix.record(s.record_index).unwrap();
                assert_eq!(s.text, record.text[s.bytes.clone()]);
            }
        }
    }

    #[test]
    fn unknown_names_abstain() {
        let ix = index();
        for q in ["staging port of Zyxq_9000x", "staging port getFooBarBaz", "本番環境のクーベルネティス"]
        {
            let pack = ix.search(&SpanQuery::new(q, 200));
            assert_eq!(pack.coverage.verdict, Verdict::Abstain, "{q}");
            assert!(pack.spans.is_empty() && pack.packed.is_empty() && pack.total_tokens == 0);
        }
    }

    #[test]
    fn budget_is_exact() {
        let ix = index();
        for budget in 0..60 {
            let pack = ix.search(&SpanQuery::new("staging port Friday 本番環境 キャッシュ", budget));
            assert!(pack.total_tokens <= budget);
            assert_eq!(fit_tokens(pack.packed.as_bytes(), u32::MAX).1, pack.total_tokens, "{budget}");
        }
    }

    #[test]
    fn dated_queries_match_record_days() {
        let mut ix = index();
        let mut r = SpanRecord::new("log", "Yesterday we rotated the certificates.");
        r.day = Some(20_000);
        ix.push(r);
        let mut q = SpanQuery::new("what did we do 10 days ago?", 100);
        q.as_of = Some(20_010);
        let pack = ix.search(&q);
        assert!(pack.spans.iter().any(|s| s.record_id == "log" && s.rendered.ends_with("[2024-10-04]")), "{pack:?}");
        assert!(pack.spans.iter().all(|s| !s.text.contains('[')));
    }

    #[test]
    fn text_past_the_query_limit_is_ignored() {
        let ix = index();
        let long = format!("{}Zyxq_9000x クーベルネティス", "staging port ".repeat(40));
        let pack = ix.search(&SpanQuery::new(long, 200));
        assert_ne!(pack.coverage.verdict, Verdict::Abstain, "{:?}", pack.coverage);
        assert!(pack.coverage.missing.is_empty(), "{:?}", pack.coverage.missing);
    }

    #[test]
    fn huge_corpora_keep_the_cutoff_reachable() {
        assert!(chance_cut(usize::MAX) <= 0.95);
        let mut ix = index();
        ix.model.chars = usize::MAX;
        let pack = ix.search(&SpanQuery::new("staging port", 200));
        assert_ne!(pack.coverage.verdict, Verdict::Abstain, "{:?}", pack.coverage);
    }

    #[test]
    fn large_corpus_search_and_abstention() {
        let mut ix = SpanIndex::new();
        for i in 0..500 {
            let text = if i == 317 {
                "Service zephyr_gateway listens on port 19443 and rotates keys every Tuesday.".to_string()
            } else {
                format!(
                    "Cluster node-{i} runs routine health checks across region-east and reports normal latency for workload alpha."
                )
            };
            ix.push(SpanRecord::new(format!("doc-{i}"), text));
        }

        let pack = ix.search(&SpanQuery::new("zephyr_gateway port", 200));
        assert_ne!(pack.coverage.verdict, Verdict::Abstain, "{:?}", pack.coverage);
        assert!(pack.spans.iter().any(|s| s.record_id == "doc-317"));
        for s in &pack.spans {
            assert_eq!(s.text, ix.record(s.record_index).unwrap().text[s.bytes.clone()]);
        }
        assert!(pack.total_tokens <= 200);

        let absent = ix.search(&SpanQuery::new("zephyr_gateway port Qxwv_9876z", 200));
        assert_eq!(absent.coverage.verdict, Verdict::Abstain);
        assert!(absent.spans.is_empty() && absent.packed.is_empty() && absent.total_tokens == 0);

        assert_eq!(ix.longest_known("zephyr_gateway"), "zephyr_gateway".len());
        assert!(ix.longest_known("Qxwv_9876z") < 3);
    }

    #[test]
    fn terms_in_every_record_still_match() {
        let ix: SpanIndex = (0..8)
            .map(|i| SpanRecord::new(format!("r{i}"), format!("Gateway number {i} reports to the console.")))
            .collect();
        let pack = ix.search(&SpanQuery::new("gateway", 200));
        assert_ne!(pack.coverage.verdict, Verdict::Abstain, "{:?}", pack.coverage);
        assert!(!pack.spans.is_empty());
    }

    #[test]
    fn a_missing_key_word_is_never_grounded() {
        let ix = index();
        let pack = ix.search(&SpanQuery::new("staging port password", 200));
        assert_ne!(pack.coverage.verdict, Verdict::Grounded, "{:?}", pack.coverage);
        let pack = ix.search(&SpanQuery::new("What is the staging port?", 200));
        assert_eq!(pack.coverage.verdict, Verdict::Grounded, "{:?}", pack.coverage);
    }

    #[test]
    fn long_identifier_does_not_falsely_abstain() {
        let prefix = "alpha_beta_gamma_delta_epsilon_zeta_eta_theta_iota_kappa_lambda_";
        let known = format!("{prefix}tail_one");
        let query_id = format!("{prefix}{}", "x".repeat(50));
        assert!(query_id.len() > 106);
        let fillers: Vec<String> = (0..40).map(|i| format!("metric_{i}")).collect();
        let corpus = format!("service {known} runs on port 8080 {}", fillers.join(" "));
        let ix: SpanIndex = [
            SpanRecord::new("r0", corpus),
            SpanRecord::new("r1", "unrelated background chatter about gardening and weather"),
        ]
        .into_iter()
        .collect();
        let q = format!("service {} {query_id}", fillers.join(" "));
        let pack = ix.search(&SpanQuery::new(q, 400));
        assert!(!ix.contains_chars(&Folded::new(&query_id).chars));
        assert_eq!(ix.longest_known_chars(&Folded::new(&query_id).chars), 64);
        assert_ne!(pack.coverage.verdict, Verdict::Abstain, "{:?}", pack.coverage);
    }

    #[test]
    fn incremental_add_respects_budget_across_many_spans() {
        let ix: SpanIndex = (0..60)
            .map(|i| SpanRecord::new(format!("r{i}"), format!("gateway node_{i} reports status ok.")))
            .collect();
        let mut q = SpanQuery::new("gateway status ok", 120);
        q.max_spans = 60;
        let pack = ix.search(&q);
        assert!(!pack.spans.is_empty());
        assert!(pack.total_tokens <= 120);
        assert_eq!(fit_tokens(pack.packed.as_bytes(), 120), (pack.packed.len(), pack.total_tokens));
    }

    #[test]
    fn alphabet_counts_bmp_and_supplementary_planes_once() {
        let mut a = Alphabet::default();
        for c in "abΔ漢カ🎉🎊𠮷".chars() {
            a.insert(c);
        }
        a.insert('a');
        a.insert('🎉');
        a.insert('𠮷');
        assert_eq!(a.len(), 8);
        for c in "abΔ漢カ🎉🎊𠮷".chars() {
            assert!(a.contains(c), "{c}");
        }
        assert!(!a.contains('z') && !a.contains('🚀'));
        let empty = Alphabet::default();
        assert_eq!(empty.len(), 0);
        assert!(!empty.contains('a') && !empty.contains('🎉'));
    }

    /// `bits` priced by the flat tables must equal a plain-HashMap model.
    #[test]
    fn model_bits_match_a_hashmap_reference() {
        let texts = [
            "ASCII text with repeated words and repeated words",
            "日本語のテキストです。東京と大阪。",
            "🎉 emoji 🎊 mix 🚀 with 絵文字 and 🎉 again 🎉",
            "",
            "mixed 混在 αβγ テスト test",
            "aaaa",
        ];
        for text in texts {
            let mut m = SurprisalModel::default();
            let mut totals: HashMap<u128, u32> = HashMap::new();
            let mut grams: HashMap<u128, u32> = HashMap::new();
            let mut alphabet: HashSet<char> = HashSet::new();
            let chars: Vec<char> = text.chars().flat_map(char::to_lowercase).collect();
            for (i, &c) in chars.iter().enumerate() {
                alphabet.insert(c);
                let cu = c as u128;
                let mut ctx = 0u128;
                for order in 0..=i.min(3) {
                    if order > 0 {
                        ctx |= (chars[i - order] as u128) << (21 * (order - 1));
                    }
                    *totals.entry((ctx << 3) | order as u128).or_default() += 1;
                    *grams.entry((((ctx << 21) | cu) << 3) | (order + 1) as u128).or_default() += 1;
                }
            }
            m.learn(&chars);
            assert_eq!(m.alphabet.len(), alphabet.len());
            let v = alphabet.len() as f64 + 1.0;
            for i in 0..chars.len() {
                let want = (0..=i.min(3)).rev().find_map(|order| {
                    totals
                        .get(&key(&chars[i - order..i]))
                        .map(|&total| -((grams.get(&key(&chars[i - order..=i])).copied().unwrap_or(0) as f64 + SMOOTHING)
                            / (total as f64 + SMOOTHING * v))
                            .log2())
                });
                let want = want.unwrap_or(v.log2());
                assert_eq!(m.bits(&chars, i), want, "{text} at {i}");
            }
        }
    }

    #[test]
    fn emoji_and_empty_inputs_stay_byte_exact() {
        let mut ix = index();
        ix.push(SpanRecord::new("emoji", "The 🎉 gateway party starts at nine 🎊 tonight."));
        ix.push(SpanRecord::new("blank", ""));
        let pack = ix.search(&SpanQuery::new("gateway party tonight", 200));
        assert_ne!(pack.coverage.verdict, Verdict::Abstain, "{:?}", pack.coverage);
        assert!(pack.spans.iter().any(|s| s.record_id == "emoji"));
        for s in &pack.spans {
            let record = ix.record(s.record_index).unwrap();
            assert_eq!(s.text, record.text[s.bytes.clone()]);
        }
        let none = ix.search(&SpanQuery::new("", 100));
        assert_eq!(none.coverage.verdict, Verdict::Abstain);
        assert!(none.spans.is_empty() && none.packed.is_empty());
        let pack = ix.search(&SpanQuery::new("本番環境のリージョンはどこ？", 200));
        assert_ne!(pack.coverage.verdict, Verdict::Abstain, "{:?}", pack.coverage);
        for s in &pack.spans {
            let record = ix.record(s.record_index).unwrap();
            assert_eq!(s.text, record.text[s.bytes.clone()]);
        }
    }
}
