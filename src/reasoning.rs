//! Query-time reasoning over a [`FactStore`]: matching, chaining, operators and premises.
//!
//! Nothing here reads a clock; "now" is the newest date in the data.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::facts::{
    content_words, find_dates, is_negated, kanji_bigram_key, normalize_text, script_of, slot_key, word_key, Fact,
    FactId, FactStore, LexCache, Script, TrustTier, EN_STOP, JA_STOP,
};
use crate::lex::Lexer;
use crate::lex::fit_tokens;
use crate::phonetic::{extract_phonetic_keys, phonetic_skeleton};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReasoningConfig {
    pub lexical_weight: f64,
    /// Kept below `lexical_weight` so an exact hit outranks a sound-alike.
    pub phonetic_weight: f64,
    /// Score multiplier per chain hop.
    pub chain_decay: f64,
    /// Share of query content terms the evidence must cover.
    pub min_coverage: f64,
    /// Facts in one chain, the seed included.
    pub max_hops: usize,
    pub max_evidence: usize,
    pub max_tokens: u32,
    pub half_life_days: f64,
    pub recency_weight: f64,
    /// Earlier values shown per state chain.
    pub max_history: usize,
    /// Cuts off planned dates in "latest"; `None` uses the newest recording day matched.
    pub today: Option<i32>,
}

impl Default for ReasoningConfig {
    fn default() -> Self {
        Self {
            lexical_weight: 1.0,
            phonetic_weight: 0.65,
            chain_decay: 0.5,
            min_coverage: 0.34,
            max_hops: 3,
            max_evidence: 8,
            max_tokens: 256,
            half_life_days: 180.0,
            recency_weight: 0.5,
            max_history: 2,
            today: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EpistemicMode {
    /// Memory has nothing to add.
    Silent,
    Intrinsic,
    /// The entity is known but the asked attribute is not.
    KnownUnknownBoundary,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AbstainReason {
    NoMatch,
    MissingAttribute { entity: String, attribute: String },
    LowCoverage,
    /// An operator query negates or compares, which the operators cannot express.
    UnsupportedConstraint,
}

#[derive(Clone, Debug)]
struct QueryTerm {
    script: Script,
    key: u64,
    surface: String,
    skeleton: Option<String>,
}

/// Matches a query against text by content words only.
#[derive(Clone, Debug)]
pub struct QueryContentMatcher {
    terms: Vec<QueryTerm>,
    /// Skeletons of adjacent ASCII words with the two term positions.
    compounds: Vec<(String, usize, usize)>,
    lexer: LexCache,
}

/// Facts matching one query term in id order, flagged when matched only by sound.
type TermHits = Vec<(FactId, bool)>;

impl QueryContentMatcher {
    pub fn new(query: &str) -> Self {
        let lexer = LexCache::default();
        let mut out = lexer.with(|l| Self::parse(query, l));
        out.lexer = lexer;
        out
    }

    /// Parses with a shared stem cache; `lexer` supplies it.
    fn parse(query: &str, lexer: &mut Lexer) -> Self {
        let low = normalize_text(query).to_lowercase();
        let mut terms: Vec<QueryTerm> = Vec::new();
        let mut compounds = Vec::new();
        let mut prev: Option<(usize, &str)> = None;
        for (script, surface) in content_words(&low) {
            let key = word_key(lexer, script, surface);
            let at = terms.iter().position(|t| t.key == key).unwrap_or_else(|| {
                let skeleton = (script != Script::Kanji).then(|| phonetic_skeleton(surface)).flatten();
                terms.push(QueryTerm { script, key, surface: surface.to_string(), skeleton });
                terms.len() - 1
            });
            if script == Script::Ascii {
                if let Some((before, word)) = prev {
                    compounds.extend(phonetic_skeleton(&format!("{word} {surface}")).map(|k| (k, before, at)));
                }
                prev = Some((at, surface));
            } else {
                prev = None;
            }
        }
        Self { terms, compounds, lexer: LexCache::default() }
    }

    pub fn len(&self) -> usize {
        self.terms.len()
    }

    pub fn is_empty(&self) -> bool {
        self.terms.is_empty()
    }

    /// Returns `(term position, matched only by sound)` for each term found in `text`.
    pub fn matched(&self, text: &str) -> BTreeMap<usize, bool> {
        let low = normalize_text(text).to_lowercase();
        let words: Vec<(Script, &str)> = content_words(&low).collect();
        let keys: Vec<u64> = self.lexer.with(|l| words.iter().map(|&(s, w)| word_key(l, s, w)).collect());
        // Sound only bridges scripts: same-script words must match exactly.
        let sounds = |script: Script, join: &str| -> BTreeSet<String> {
            let surface: Vec<&str> = words.iter().filter(|w| w.0 == script).map(|w| w.1).collect();
            extract_phonetic_keys(&surface.join(join)).into_iter().collect()
        };
        let (ascii, kana) = (sounds(Script::Ascii, " "), sounds(Script::Kana, "・"));
        let mut out = BTreeMap::new();
        for (i, t) in self.terms.iter().enumerate() {
            let compound = t.script == Script::Kanji && t.surface.chars().count() > 1;
            let exact = words.iter().zip(&keys).any(|(&(script, word), &key)| {
                script == t.script && (key == t.key || (compound && word.contains(&t.surface)))
            });
            let other = if t.script == Script::Ascii { &kana } else { &ascii };
            if exact {
                out.insert(i, false);
            } else if t.skeleton.as_ref().is_some_and(|k| other.contains(k)) {
                out.insert(i, true);
            }
        }
        for (k, a, b) in &self.compounds {
            if kana.contains(k) {
                out.entry(*a).or_insert(true);
                out.entry(*b).or_insert(true);
            }
        }
        out
    }

    pub fn matches(&self, text: &str) -> bool {
        !self.matched(text).is_empty()
    }

    pub fn coverage(&self, text: &str) -> f64 {
        self.matched(text).len() as f64 / self.terms.len().max(1) as f64
    }

    fn has_key(&self, key: u64) -> bool {
        self.terms.iter().any(|t| t.key == key)
    }

    /// Word keys and sound postings that [`Self::hits`] reads.
    pub(crate) fn posting_keys(&self, phonetic: bool) -> (Vec<u64>, Vec<(Script, String)>) {
        let words = self
            .terms
            .iter()
            .map(|t| match t.surface.char_indices().nth(2) {
                _ if t.script != Script::Kanji || t.surface.chars().count() < 2 => t.key,
                Some((end, _)) => kanji_bigram_key(&t.surface[..end]),
                None => kanji_bigram_key(&t.surface),
            })
            .collect();
        let mut sounds = Vec::new();
        if phonetic {
            for t in &self.terms {
                let other = if t.script == Script::Ascii { Script::Kana } else { Script::Ascii };
                sounds.extend(t.skeleton.clone().map(|k| (other, k)));
            }
            sounds.extend(self.compounds.iter().map(|c| (Script::Kana, c.0.clone())));
        }
        (words, sounds)
    }

    /// The indexed equivalent of running [`Self::matched`] over every active fact.
    fn hits(&self, store: &FactStore, phonetic: bool) -> Vec<TermHits> {
        let active = |ids: &[FactId], sound: bool| -> TermHits {
            ids.iter().filter(|&&id| store.is_active(id)).map(|&id| (id, sound)).collect()
        };
        let mut out: Vec<TermHits> = self
            .terms
            .iter()
            .map(|t| {
                let chars = t.surface.chars().count();
                let mut hits = if t.script == Script::Kanji && chars > 1 {
                    // A kanji term also matches inside a longer compound.
                    let head: usize = t.surface.chars().take(2).map(char::len_utf8).sum();
                    let mut hits = active(store.word_ids(kanji_bigram_key(&t.surface[..head])), false);
                    if chars > 2 {
                        hits.retain(|&(id, _)| {
                            store.get(id).is_some_and(|f| {
                                content_words(&f.normalized).any(|w| w.0 == Script::Kanji && w.1.contains(&t.surface))
                            })
                        });
                    }
                    hits
                } else {
                    active(store.word_ids(t.key), false)
                };
                if let Some(k) = t.skeleton.as_deref().filter(|_| phonetic) {
                    let other = if t.script == Script::Ascii { Script::Kana } else { Script::Ascii };
                    hits.extend(active(store.sound_ids(other, k), true));
                }
                hits
            })
            .collect();
        for (k, a, b) in self.compounds.iter().filter(|_| phonetic) {
            let hits = active(store.sound_ids(Script::Kana, k), true);
            out[*a].extend_from_slice(&hits);
            out[*b].extend(hits);
        }
        for hits in &mut out {
            // Exact entries sort first, so they survive deduplication.
            hits.sort_unstable();
            hits.dedup_by_key(|h| h.0);
        }
        out
    }
}

/// Returns the fact whose validity starts last; undated facts are ignored.
pub fn latest_by_date<'a>(facts: &[&'a Fact]) -> Option<&'a Fact> {
    facts.iter().copied().filter(|f| f.validity.from.is_some()).max_by_key(|f| (f.validity.from, f.recorded_at, f.id))
}

pub fn earliest_by_date<'a>(facts: &[&'a Fact]) -> Option<&'a Fact> {
    facts.iter().copied().filter(|f| f.validity.from.is_some()).min_by_key(|f| (f.validity.from, f.recorded_at, f.id))
}

/// Days between the validity starts of two facts.
pub fn day_span(a: &Fact, b: &Fact) -> Option<i32> {
    Some(a.validity.from?.checked_sub(b.validity.from?)?.saturating_abs())
}

const UNITS: &[(&str, &str)] = &[
    ("円", "yen"), ("yen", "yen"), ("ドル", "dollars"), ("dollars", "dollars"), ("dollar", "dollars"), ("usd", "dollars"),
    ("km", "km"), ("キロ", "km"), ("kg", "kg"), ("時間", "hours"), ("hours", "hours"), ("hour", "hours"),
    ("minutes", "minutes"), ("分", "minutes"), ("items", "items"), ("個", "items"), ("points", "points"), ("点", "points"),
];

/// Numbers with a known unit, dates excluded.
fn quantities(text: &str) -> Vec<(f64, &'static str)> {
    let mut clean = normalize_text(text).to_lowercase();
    for d in find_dates(&clean, 0).iter().rev() {
        clean.replace_range(d.start..d.end, " ");
    }
    let mut out = Vec::new();
    let mut at = 0;
    // A hyphen after a word, number or unit is a range or a name, not a sign.
    let unsigned = |s: &str| -> Option<usize> {
        let head = s.strip_suffix(['-', '−'])?;
        let joined = head.ends_with(|c: char| c.is_ascii_alphanumeric() || c == '-')
            || UNITS.iter().any(|u| head.ends_with(u.0));
        (!joined).then_some(head.len())
    };
    while let Some(start) = clean[at..].find(|c: char| c.is_ascii_digit()).map(|i| i + at) {
        let rest = &clean[start..];
        let len = rest.find(|c: char| !c.is_ascii_digit() && c != '.').unwrap_or(rest.len());
        at = start + len;
        let Ok(n) = rest[..len].trim_end_matches('.').parse::<f64>() else { continue };
        let mut before = &clean[..start];
        let mut negative = unsigned(before).map(|end| before = &before[..end]).is_some();
        let prefix = match before.chars().next_back() {
            Some('$') => Some("dollars"),
            Some('¥') => Some("yen"),
            _ => None,
        };
        if let Some(symbol) = before.chars().next_back().filter(|_| prefix.is_some()) {
            negative |= unsigned(&before[..before.len() - symbol.len_utf8()]).is_some();
        }
        let n = if negative { -n } else { n };
        let mut tail = clean[at..].trim_start();
        let mut n = n;
        for (word, scale) in [("thousand", 1e3), ("million", 1e6), ("billion", 1e9)] {
            if let Some(after) = tail.strip_prefix(word).filter(|r| !r.starts_with(|c: char| c.is_ascii_alphanumeric())) {
                (n, tail) = (n * scale, after.trim_start());
                break;
            }
        }
        let suffix = UNITS.iter().find(|(u, _)| {
            tail.strip_prefix(u).is_some_and(|after| !u.is_ascii() || !after.starts_with(|c: char| c.is_ascii_alphanumeric()))
        });
        if let Some(unit) = prefix.or(suffix.map(|u| u.1)) {
            out.push((n, unit));
        }
    }
    out
}

/// Sums every unit present, most frequent first; needs at least two quantities.
fn unit_sums(texts: &[&str]) -> Vec<(f64, &'static str)> {
    let mut by_unit: BTreeMap<&'static str, (usize, f64)> = BTreeMap::new();
    for (n, unit) in texts.iter().flat_map(|t| quantities(t)) {
        let e = by_unit.entry(unit).or_default();
        e.0 += 1;
        e.1 += n;
    }
    if by_unit.values().map(|v| v.0).sum::<usize>() < 2 || by_unit.values().any(|v| !v.1.is_finite()) {
        return Vec::new();
    }
    let mut out: Vec<_> = by_unit.into_iter().collect();
    out.sort_by_key(|x| std::cmp::Reverse(x.1 .0));
    out.into_iter().map(|(unit, (_, sum))| (sum, unit)).collect()
}

/// Sums the unit that occurs most often, if it occurs at least twice.
pub fn unit_sum(texts: &[&str]) -> Option<(f64, &'static str)> {
    let mut by_unit: BTreeMap<&'static str, (usize, f64)> = BTreeMap::new();
    for (n, unit) in texts.iter().flat_map(|t| quantities(t)) {
        let e = by_unit.entry(unit).or_default();
        e.0 += 1;
        e.1 += n;
    }
    let (unit, (count, sum)) = by_unit.into_iter().max_by_key(|x| x.1 .0)?;
    (count > 1 && sum.is_finite()).then_some((sum, unit))
}

/// Returns the units a sum query asks about; `None` means any.
fn asked_units(query: &str) -> Option<Vec<&'static str>> {
    const MONEY: [&str; 10] =
        ["cost", "costs", "price", "spent", "spend", "paid", "expense", "expenses", "fee", "fees"];
    let q = normalize_text(query).to_lowercase();
    let words = cue_words(&q);
    let named: Vec<&str> =
        UNITS.iter().filter(|u| u.0.is_ascii() && words.contains(&u.0)).map(|u| u.1).collect();
    if !named.is_empty() {
        return Some(named);
    }
    let money = words.iter().any(|w| MONEY.contains(w))
        || ["金額", "費用", "料金", "値段", "代"].iter().any(|w| q.contains(w));
    money.then(|| vec!["yen", "dollars"])
}

/// Counts values that differ after normalization.
pub fn distinct_count(values: &[&str]) -> usize {
    values.iter().map(|v| normalize_text(v).to_lowercase()).filter(|v| !v.is_empty()).collect::<BTreeSet<_>>().len()
}

/// Splits a coordinated request such as `A and B` or `AとB`.
pub fn coordinated_pair(query: &str) -> Option<(String, String)> {
    let clean = normalize_text(query);
    if let Some((left, right)) = clean.split_once('と') {
        let a: Vec<char> = left.chars().rev().take_while(|&c| script_of(c).is_some()).collect();
        let a: String = a.into_iter().rev().collect();
        let b: String = right.chars().take_while(|&c| script_of(c).is_some()).collect();
        return (!a.is_empty() && !b.is_empty()).then_some((a, b));
    }
    let (left, right) = clean.split_once(" and ")?;
    let word = |w: &str| w.trim_matches(|c: char| !c.is_alphanumeric()).to_string();
    let a = word(left.split_whitespace().next_back()?);
    let b = right.split_whitespace().map(word).find(|w| !EN_STOP.contains(&w.to_lowercase().as_str()))?;
    (!a.is_empty() && !b.is_empty()).then_some((a, b))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Operator {
    Latest,
    Earliest,
    Span,
    Sum,
    Count,
}

fn cue_words(q: &str) -> Vec<&str> {
    q.split(|c: char| !c.is_alphanumeric() && c != '\'').filter(|w| !w.is_empty()).collect()
}

fn has_phrase(words: &[&str], phrase: &str) -> bool {
    let want: Vec<&str> = phrase.split(' ').collect();
    words.windows(want.len()).any(|w| w == want)
}

fn operator(query: &str) -> Option<Operator> {
    const SPANS: [&str; 7] = [
        "days between",
        "how many days from",
        "how many days since",
        "how many days passed",
        "how many days elapsed",
        "how long between",
        "number of days between",
    ];
    // "first name" and the like name a thing, not an order.
    const NOT_ORDINAL: [&str; 8] = ["name", "names", "class", "aid", "floor", "half", "quarter", "priority"];
    let q = normalize_text(query).to_lowercase();
    let words = cue_words(&q);
    let word = |w: &str| words.contains(&w);
    let phrase = |p: &str| has_phrase(&words, p);
    let has = |s: &str| q.contains(s);
    let ja_span = has("何日経") || has("何日間") && (has("と") || has("から") || has("まで"));
    let first = words
        .iter()
        .enumerate()
        .any(|(i, &w)| w == "first" && words.get(i + 1).is_none_or(|n| !NOT_ORDINAL.contains(n)));
    if SPANS.iter().any(|p| phrase(p)) || ja_span {
        Some(Operator::Span)
    } else if phrase("how many days") || has("何日間") {
        None
    } else if word("total") || word("sum") || has("合計") {
        Some(Operator::Sum)
    } else if phrase("how many") || has("何個") || has("いくつ") || has("何件") {
        Some(Operator::Count)
    } else if word("latest") || phrase("most recent") || has("最新") || has("直近") {
        Some(Operator::Latest)
    } else if word("earliest") || first || has("最初") || has("最古") {
        Some(Operator::Earliest)
    } else {
        None
    }
}

/// Reports whether a query negates or bounds what it asks for.
fn unsupported(query: &str) -> bool {
    const WORDS: [&str; 8] = ["over", "under", "above", "below", "except", "excluding", "without", "exceeding"];
    const PHRASES: [&str; 6] = ["more than", "less than", "fewer than", "greater than", "at least", "at most"];
    const JA: [&str; 8] = ["以外", "以上", "未満", "以下", "より多", "より少", "超え", "超過"];
    let q = normalize_text(query).to_lowercase();
    let words = cue_words(&q);
    is_negated(q.trim_end_matches(['?', ' ']))
        || words.iter().any(|w| WORDS.contains(w))
        || PHRASES.iter().any(|p| has_phrase(&words, p))
        || JA.iter().any(|w| q.contains(w))
}

/// Words naming the measure or a generic head noun, which restrict nothing.
const GENERIC: [&str; 52] = [
    "cost", "costs", "price", "prices", "amount", "spent", "spend", "spending", "paid", "pay", "expense", "expenses",
    "fee", "fees", "number", "value", "money", "event", "events", "entry", "entries", "record", "records", "people",
    "person", "persons", "places", "place", "city", "cities", "thing", "things", "item", "items", "different",
    "unique", "distinct", "happened", "happen", "occurred", "occur", "currently", "current", "now", "ever",
    "times", "upcoming", "planned", "scheduled", "next", "long", "elapsed",
];

/// Strips operator and measure affixes from a kanji compound.
fn kanji_core(word: &str) -> &str {
    const HEAD: [&str; 6] = ["合計", "最新", "最初", "最古", "直近", "総"];
    const TAIL: [&str; 14] =
        ["合計", "金額", "総額", "費用", "料金", "値段", "件数", "個数", "日間", "出来事", "代", "件", "数", "額"];
    let mut s = word;
    loop {
        let next = HEAD.iter().find_map(|h| s.strip_prefix(h)).or_else(|| TAIL.iter().find_map(|t| s.strip_suffix(t)));
        match next {
            Some(n) => s = n,
            None => return s,
        }
    }
}

fn is_generic(script: Script, surface: &str) -> bool {
    match script {
        Script::Ascii => GENERIC.contains(&surface) || UNITS.iter().any(|u| u.0 == surface),
        Script::Kana => ["イベント", "コスト", "レコード"].contains(&surface) || UNITS.iter().any(|u| u.0 == surface),
        Script::Kanji => kanji_core(surface).is_empty(),
    }
}

/// What a fact must mention before an operator may use it.
struct Restriction<'a> {
    all: Vec<usize>,
    /// Kanji cores matched as substrings.
    cores: Vec<&'a str>,
    /// Coordinated names, of which one suffices.
    any: Vec<usize>,
}

impl<'a> Restriction<'a> {
    fn new(matcher: &'a QueryContentMatcher, query: &str) -> Self {
        let pair = coordinated_pair(query).map(|(a, b)| [a.to_lowercase(), b.to_lowercase()]);
        let mut out = Self { all: Vec::new(), cores: Vec::new(), any: Vec::new() };
        for (i, t) in matcher.terms.iter().enumerate() {
            if is_generic(t.script, &t.surface) {
                continue;
            }
            if pair.as_ref().is_some_and(|p| p.contains(&t.surface)) {
                out.any.push(i);
            } else if t.script == Script::Kanji && kanji_core(&t.surface) != t.surface {
                out.cores.push(kanji_core(&t.surface));
            } else {
                out.all.push(i);
            }
        }
        out
    }

    fn admits(&self, hits: &[TermHits], f: &Fact) -> bool {
        let has = |i: &usize| hits[*i].binary_search_by_key(&f.id, |h| h.0).is_ok();
        self.all.iter().all(has)
            && self.cores.iter().all(|c| f.normalized.contains(c))
            && (self.any.is_empty() || self.any.iter().any(has))
    }
}

/// A queried person or thing that no fact mentions.
fn unknown_name(matcher: &QueryContentMatcher, hits: &[TermHits], query: &str) -> bool {
    let clean = normalize_text(query);
    let words = cue_words(&clean);
    let missing = |low: &str| {
        matcher.terms.iter().zip(hits).any(|(t, h)| t.surface == low && h.is_empty())
    };
    let english = words.windows(2).any(|w| {
        ["does", "did", "is", "was", "has"].iter().any(|v| w[0].eq_ignore_ascii_case(v))
            && w[1].starts_with(char::is_uppercase)
            && missing(&w[1].to_lowercase())
    });
    english
        || matcher.terms.iter().zip(hits).any(|(t, h)| {
            h.is_empty()
                && t.script != Script::Ascii
                && ["さん", "氏", "くん", "ちゃん", "はどこ"].iter().any(|s| clean.contains(&format!("{}{s}", t.surface)))
        })
}

/// Returns `(entity, attribute)` for `X's Y`, `the Y of X` or `XのY`.
fn possessed(query: &str) -> Option<(String, String)> {
    let clean = normalize_text(query);
    let q = clean.trim_end_matches(['?', '.', '。']);
    if q.contains('の') {
        let run = |c: &char| script_of(*c).is_some();
        // The last の with a word on both sides wins; a sentence-final なの has none.
        return q.rmatch_indices('の').find_map(|(at, no)| {
            let x: Vec<char> = q[..at].chars().rev().take_while(run).collect();
            let x: String = x.into_iter().rev().collect();
            let y: String = q[at + no.len()..].chars().take_while(run).collect();
            (!x.is_empty() && !y.is_empty() && !JA_STOP.contains(&x.as_str())).then_some((x, y))
        });
    }
    let attribute = |s: &str| -> String {
        let stop = ["is", "was", "are", "and", "or", "in", "when", "where", "if", "for", "to"];
        let words = s.split_whitespace().take_while(|w| !stop.contains(w));
        words.take(3).collect::<Vec<_>>().join(" ").trim_end_matches([',', '!']).to_string()
    };
    let (x, y) = if let Some((left, right)) = q.split_once("'s ") {
        let content = |w: &&str| !EN_STOP.contains(&w.to_lowercase().as_str());
        let mut name: Vec<&str> =
            left.split_whitespace().rev().take_while(|w| w.starts_with(char::is_uppercase) && content(w)).collect();
        name.reverse();
        if name.is_empty() {
            // Without capitals only the adjacent word is safely part of the name.
            let last = left.split_whitespace().next_back();
            name.extend(last.filter(|w| content(w) && !["let", "here"].contains(w)));
        }
        (name.join(" "), attribute(right))
    } else {
        let (left, right) = q.split_once(" of ")?;
        let head = left.rsplit_once("the ").map(|x| x.1)?;
        let entity = right.strip_prefix("the ").unwrap_or(right);
        (attribute(entity), head.trim().to_string())
    };
    (!x.is_empty() && !y.is_empty()).then_some((x, y))
}

/// Removes retrieval annotations so only declarative prose remains.
fn strip_markers(text: &str) -> String {
    let mut s = text.to_string();
    let mut spans = |open: &str, close: &str, is_marker: &dyn Fn(&str) -> bool| {
        let mut from = 0;
        while let Some(start) = s[from..].find(open).map(|i| i + from) {
            let Some(len) = s[start + open.len()..].find(close) else { break };
            let end = start + open.len() + len + close.len();
            if is_marker(&s[start + open.len()..end - close.len()]) {
                s.replace_range(start..end, "");
                from = start;
            } else {
                from = start + open.len();
            }
        }
    };
    spans("<|", "|>", &|_| true);
    spans("[", "]", &|inner| {
        let tag = inner.split([' ', ':']).next().unwrap_or("");
        tag.len() > 2 && tag.bytes().all(|b| b.is_ascii_uppercase() || b == b'_')
    });
    spans("(", ")", &|inner| {
        let low = inner.to_ascii_lowercase();
        low.starts_with("supersedes") || low.starts_with("superseded")
    });
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Joins whole lines while they fit, returning the text and its token count.
fn fit_lines(lines: impl IntoIterator<Item = String>, budget: u32) -> (String, u32) {
    let mut text = String::new();
    let mut used = 0;
    for line in lines.into_iter().filter(|l| !l.is_empty()) {
        let end = text.len();
        if end > 0 {
            text.push('\n');
        }
        text.push_str(&line);
        let (len, tokens) = fit_tokens(text.as_bytes(), budget);
        if len == text.len() {
            used = tokens;
        } else {
            text.truncate(end);
        }
    }
    (text, used)
}

/// Returns `(premise, passthrough, tokens)`; `Silent` costs nothing.
pub fn render_intrinsic_premise(mode: EpistemicMode, lines: &[&str], max_tokens: u32) -> (String, bool, u32) {
    if mode == EpistemicMode::Silent {
        return (String::new(), true, 0);
    }
    let (text, tokens) = fit_lines(lines.iter().map(|l| strip_markers(l)), max_tokens);
    let passthrough = text.is_empty();
    (text, passthrough, tokens)
}

#[derive(Clone, Debug, PartialEq)]
pub struct Reasoning {
    pub mode: EpistemicMode,
    pub abstain: Option<AbstainReason>,
    /// Supporting facts, best first.
    pub evidence: Vec<FactId>,
    /// Result of a symbolic operator, when the query asked for one.
    pub answer: Option<String>,
    pub premise: String,
    pub passthrough: bool,
    pub tokens: u32,
}

fn silent(reason: AbstainReason) -> Reasoning {
    Reasoning {
        mode: EpistemicMode::Silent,
        abstain: Some(reason),
        evidence: Vec::new(),
        answer: None,
        premise: String::new(),
        passthrough: true,
        tokens: 0,
    }
}

/// Follows object-to-subject links from `seed`, never backwards.
fn chain<'a>(store: &'a FactStore, seed: &'a Fact, hops: usize) -> Vec<(usize, &'a Fact)> {
    let mut out: Vec<(usize, &Fact)> = Vec::new();
    let mut frontier = vec![seed];
    let mut seen = BTreeSet::from([seed.id]);
    for hop in 1..hops {
        let mut next = Vec::new();
        for f in frontier {
            let Some(object) = f.object.as_deref() else { continue };
            let key = slot_key(object, "is").subject;
            for &id in store.subject_ids(&key) {
                if store.is_active(id) && seen.insert(id) {
                    let Some(g) = store.get(id) else { continue };
                    out.push((hop, g));
                    next.push(g);
                }
            }
        }
        frontier = next;
    }
    out
}

fn number(n: f64) -> String {
    if n.fract() == 0.0 {
        format!("{n:.0}")
    } else {
        format!("{n}")
    }
}

/// Returns the `k` best scores, ties by id.
fn top(scores: &HashMap<FactId, f64>, k: usize) -> Vec<(FactId, f64)> {
    let order = |a: &(FactId, f64), b: &(FactId, f64)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
    let mut v: Vec<(FactId, f64)> = scores.iter().map(|(&i, &s)| (i, s)).collect();
    if k < v.len() {
        v.select_nth_unstable_by(k, order);
        v.truncate(k);
    }
    v.sort_unstable_by(order);
    v
}

/// Ids matching every term.
fn covering(hits: &[TermHits]) -> Vec<FactId> {
    let Some((first, rest)) = hits.split_first() else {
        return Vec::new();
    };
    let has = |h: &TermHits, id: FactId| h.binary_search_by_key(&id, |x| x.0).is_ok();
    first.iter().map(|h| h.0).filter(|&id| rest.iter().all(|h| has(h, id))).collect()
}

/// Narrows operator input to the facts mentioning a subject the query names in full.
fn about_named<'a>(store: &FactStore, matcher: &QueryContentMatcher, facts: Vec<&'a Fact>) -> Vec<&'a Fact> {
    let subjects: BTreeSet<&str> = facts.iter().filter_map(|f| Some(f.slot_key.as_ref()?.subject.as_str())).collect();
    let named: Vec<Vec<u64>> = store.lexer().with(|l| {
        subjects
            .iter()
            .filter_map(|s| {
                let keys: Vec<u64> = content_words(s).map(|(script, w)| word_key(l, script, w)).collect();
                let all = !keys.is_empty() && keys.iter().all(|&k| matcher.has_key(k));
                all.then_some(keys)
            })
            .collect()
    });
    if named.is_empty() {
        return facts;
    }
    let mentions = |f: &Fact| named.iter().any(|keys| keys.iter().all(|&k| store.word_ids(k).binary_search(&f.id).is_ok()));
    facts.into_iter().filter(|f| mentions(f)).collect()
}

/// Facts whose object the query states after the predicate's preposition ("located in X").
fn anchored<'a>(query: &str, facts: &[&'a Fact]) -> Vec<&'a Fact> {
    let low = normalize_text(query).to_lowercase();
    // Many facts share one object, so each (predicate, object) is checked once.
    let mut seen: HashMap<(&str, &str), bool> = HashMap::new();
    let check = |predicate: &str, object: &str| {
        let cue = predicate.rsplit(' ').next().unwrap_or("");
        if !["in", "at", "to", "on", "of"].contains(&cue) {
            return false;
        }
        let phrase = format!("{cue} {}", slot_key(object, "x").subject);
        low.match_indices(&phrase).any(|(at, _)| {
            !low[..at].ends_with(|c: char| c.is_ascii_alphanumeric())
                && !low[at + phrase.len()..].starts_with(|c: char| c.is_ascii_alphanumeric())
        })
    };
    let mut stated = |f: &'a Fact| {
        let (Some(k), Some(object)) = (f.slot_key.as_ref(), f.object.as_deref()) else {
            return false;
        };
        *seen.entry((&k.predicate, object)).or_insert_with(|| check(&k.predicate, object))
    };
    facts.iter().copied().filter(|&f| stated(f)).collect()
}

/// Counts distinct values, or their holders, over facts given best first.
fn count(store: &FactStore, matcher: &QueryContentMatcher, query: &str, ranked: Vec<&Fact>) -> Option<usize> {
    let stated = anchored(query, &ranked);
    let is_stated = !stated.is_empty();
    let pool = if is_stated { stated } else { about_named(store, matcher, ranked) };
    let predicate = &pool.iter().find_map(|f| f.slot_key.as_ref())?.predicate;
    let mut same: Vec<&Fact> =
        pool.iter().copied().filter(|f| f.slot_key.as_ref().is_some_and(|k| &k.predicate == predicate)).collect();
    if is_stated {
        // "How many depots are in X" counts only depots when other kinds are in X too.
        let kind: Vec<&Fact> = store.lexer().with(|l| {
            let mut named = |s: &str| content_words(s).any(|(script, w)| matcher.has_key(word_key(l, script, w)));
            same.iter().copied().filter(|f| f.slot_key.as_ref().is_some_and(|k| named(&k.subject))).collect()
        });
        if !kind.is_empty() {
            same = kind;
        }
    }
    let values: Vec<&str> = same.iter().filter_map(|f| f.object.as_deref()).collect();
    let subjects: Vec<&str> = same.iter().filter_map(|f| Some(f.slot_key.as_ref()?.subject.as_str())).collect();
    let n = distinct_count(&values);
    // When the query names the one shared value, it is asking who has it.
    let holders = n == 1 && values.first().is_some_and(|v| matcher.matches(v));
    Some(if holders { distinct_count(&subjects) } else { n })
}

/// Every string [`reason`] matches against the store for `query`.
pub(crate) fn probe_strings(query: &str) -> Vec<String> {
    let mut out = vec![query.to_string()];
    out.extend(coordinated_pair(query).into_iter().flat_map(|(a, b)| [a, b]));
    out.extend(possessed(query).map(|p| p.0));
    out
}

/// Answers `query` from live facts, or abstains.
pub fn reason(store: &FactStore, query: &str, config: &ReasoningConfig) -> Reasoning {
    let matcher = store.lexer().with(|l| QueryContentMatcher::parse(query, l));
    if matcher.is_empty() {
        return silent(AbstainReason::NoMatch);
    }
    let phonetic = config.phonetic_weight > 0.0;
    let operation = operator(query);
    if operation.is_some() && unsupported(query) {
        return silent(AbstainReason::UnsupportedConstraint);
    }
    let hits = matcher.hits(store, phonetic);
    if hits.iter().all(Vec::is_empty) || unknown_name(&matcher, &hits, query) {
        return silent(AbstainReason::NoMatch);
    }
    let live = store.active_len() as f64;
    let mut scores: HashMap<FactId, f64> = HashMap::new();
    for term in hits.iter().filter(|t| !t.is_empty()) {
        let idf = (1.0 + live / term.len() as f64).ln();
        for &(id, sound) in term {
            *scores.entry(id).or_default() += idf * if sound { config.phonetic_weight } else { config.lexical_weight };
        }
    }
    for (&id, score) in &mut scores {
        *score *= 1.0 + 0.05 * store.effective_tier(id).unwrap_or(TrustTier::ColdArchive) as u8 as f64;
    }
    let mut matched: Vec<FactId> = scores.keys().copied().collect();
    matched.sort_unstable();
    // Captured before chaining so operators never see linked context.
    let operation = operation.map(|op| {
        let ranked = if op == Operator::Count { top(&scores, usize::MAX) } else { Vec::new() };
        (op, ranked)
    });
    for (id, score) in top(&scores, config.max_evidence) {
        let Some(seed) = store.get(id) else { continue };
        for (hop, f) in chain(store, seed, config.max_hops) {
            let linked = score * config.chain_decay.powi(hop as i32);
            let s = scores.entry(f.id).or_default();
            *s = s.max(linked);
        }
    }
    let mut evidence: Vec<&Fact> = top(&scores, config.max_evidence).into_iter().filter_map(|x| store.get(x.0)).collect();

    // A coordinated request needs support for both sides.
    if let Some((a, b)) = coordinated_pair(query) {
        for side in [a, b] {
            let m = store.lexer().with(|l| QueryContentMatcher::parse(&side, l));
            let found = m.hits(store, phonetic);
            let matches = |id: FactId| found.iter().any(|term| term.binary_search_by_key(&id, |h| h.0).is_ok());
            if !evidence.iter().any(|f| matches(f.id)) {
                evidence.extend(matched.iter().find(|&&id| matches(id)).and_then(|&id| store.get(id)));
            }
        }
    }
    let has = |term: &TermHits, id: FactId| term.binary_search_by_key(&id, |h| h.0).is_ok();

    let mut boundary = None;
    if let Some((entity, attribute)) = possessed(query) {
        let who = store.lexer().with(|l| QueryContentMatcher::parse(&entity, l));
        let what = QueryContentMatcher::new(&attribute);
        let about: Vec<&Fact> = covering(&who.hits(store, phonetic)).into_iter().filter_map(|id| store.get(id)).collect();
        if about.is_empty() && !who.is_empty() {
            return silent(AbstainReason::NoMatch);
        }
        // Only the entity's own facts and what they chain to may answer for it.
        let mut own: BTreeSet<FactId> = about.iter().map(|f| f.id).collect();
        for &f in &about {
            own.extend(chain(store, f, config.max_hops).iter().map(|x| x.1.id));
        }
        if !about.is_empty() {
            if coordinated_pair(query).is_none() {
                evidence.retain(|f| own.contains(&f.id));
                if evidence.is_empty() {
                    evidence.extend(about.iter().take(config.max_evidence));
                }
            }
            let measure = operation.is_some() && what.terms.iter().all(|t| is_generic(t.script, &t.surface));
            let answered = own.iter().filter_map(|&id| store.get(id)).any(|f| what.matches(&f.text));
            if !what.is_empty() && !measure && !answered {
                boundary = Some((entity, attribute, about));
            }
        }
    }
    let covered = hits.iter().filter(|term| evidence.iter().any(|f| has(term, f.id))).count();

    if let Some((entity, attribute, about)) = boundary {
        let note = if attribute.is_ascii() {
            format!("No matching attribute found in recorded facts: {attribute} of {entity}.")
        } else {
            format!("記録された事実に該当する属性はありません: {entity}の{attribute}。")
        };
        let known = about.iter().take(config.max_evidence);
        let lines: Vec<&str> = std::iter::once(note.as_str()).chain(known.clone().map(|f| f.text.as_str())).collect();
        let (premise, passthrough, tokens) =
            render_intrinsic_premise(EpistemicMode::KnownUnknownBoundary, &lines, config.max_tokens);
        return Reasoning {
            mode: EpistemicMode::KnownUnknownBoundary,
            abstain: Some(AbstainReason::MissingAttribute { entity, attribute }),
            evidence: known.map(|f| f.id).collect(),
            answer: None,
            premise,
            passthrough,
            tokens,
        };
    }
    if (covered as f64) < config.min_coverage * matcher.len() as f64 {
        return silent(AbstainReason::LowCoverage);
    }

    let japanese = !query.is_ascii();
    // Operators see every direct match, not just the displayed evidence.
    let restriction = Restriction::new(&matcher, query);
    let answer = operation.and_then(|(op, ranked)| {
        // Negated statements assert nothing to count or add.
        let affirmed = |f: &&Fact| !(f.negated && matches!(op, Operator::Count | Operator::Sum));
        let usable = |f: &&Fact| restriction.admits(&hits, f) && affirmed(f);
        if op == Operator::Count {
            let ranked: Vec<&Fact> = ranked.iter().filter_map(|x| store.get(x.0)).filter(usable).collect();
            let n = count(store, &matcher, query, ranked)?;
            return Some(if japanese { format!("{n}件です。") } else { format!("The count is {n}.") });
        }
        let all = matched.iter().filter_map(|&id| store.get(id)).filter(usable).collect();
        let direct = about_named(store, &matcher, all);
        match op {
            Operator::Latest => {
                let today = config.today.or_else(|| direct.iter().map(|f| f.recorded_at).max())?;
                let low = normalize_text(query).to_lowercase();
                let planned = ["next", "upcoming", "planned", "scheduled", "future", "予定", "今後"]
                    .iter()
                    .any(|w| low.contains(w));
                let past: Vec<&Fact> =
                    direct.iter().copied().filter(|f| planned || f.validity.from.is_none_or(|d| d <= today)).collect();
                latest_by_date(&past).map(|f| f.text.clone())
            }
            Operator::Earliest => earliest_by_date(&direct).map(|f| f.text.clone()),
            Operator::Span => {
                if direct.iter().filter(|f| f.validity.from.is_some()).count() < 2 {
                    return None;
                }
                let days = day_span(earliest_by_date(&direct)?, latest_by_date(&direct)?)?;
                Some(if japanese { format!("{days}日間です。") } else { format!("The span is {days} days.") })
            }
            Operator::Sum => {
                // The same claim recorded twice is one amount.
                let claims: BTreeSet<&str> =
                    direct.iter().map(|f| f.normalized.trim_end_matches(['.', '。', '!', ' '])).collect();
                let texts: Vec<&str> = claims.into_iter().collect();
                let wanted = asked_units(query);
                let sums: Vec<String> = unit_sums(&texts)
                    .into_iter()
                    .filter(|x| wanted.as_ref().is_none_or(|w| w.contains(&x.1)))
                    .map(|(sum, unit)| {
                        let sum = number(sum);
                        if japanese {
                            let unit = UNITS.iter().find(|u| u.1 == unit && !u.0.is_ascii()).map_or(unit, |u| u.0);
                            format!("{sum}{unit}")
                        } else {
                            format!("{sum} {unit}")
                        }
                    })
                    .collect();
                let sums = (!sums.is_empty()).then(|| sums.join("; "))?;
                Some(if japanese { format!("合計は{sums}です。") } else { format!("The total is {sums}.") })
            }
            Operator::Count => None,
        }
    });

    let lines: Vec<&str> =
        answer.as_deref().into_iter().chain(evidence.iter().map(|f| f.text.as_str()).filter(|t| Some(*t) != answer.as_deref())).collect();
    let (premise, passthrough, tokens) = render_intrinsic_premise(EpistemicMode::Intrinsic, &lines, config.max_tokens);
    Reasoning {
        mode: EpistemicMode::Intrinsic,
        abstain: None,
        evidence: evidence.iter().map(|f| f.id).collect(),
        answer,
        premise,
        passthrough,
        tokens,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Slot {
    Location,
    Occupation,
    Education,
    Relationship,
    FamilyPets,
    Preference,
    Possession,
    Event,
}

impl Slot {
    /// Whether a newer value replaces the older one rather than joining it.
    pub fn is_exclusive(self) -> bool {
        matches!(self, Self::Location | Self::Occupation | Self::Education | Self::Relationship)
    }

    /// Classifies a statement by cue words.
    pub fn classify(text: &str) -> Slot {
        const CUES: [(Slot, &[&str]); 7] = [
            (Slot::Location, &["lives in", "lived in", "moved to", "relocated", "住んで", "引っ越", "在住"]),
            (Slot::Occupation, &["works", "worked", "job", "hired", "promoted", "joined", "勤め", "働", "転職", "就職"]),
            (Slot::Education, &["studies", "studied", "university", "school", "degree", "graduat*", "大学", "卒業", "入学"]),
            (Slot::Relationship, &["married", "dating", "engaged", "divorced", "partner", "結婚", "離婚", "交際"]),
            (Slot::FamilyPets, &["daughter", "son", "sister", "brother", "dog", "cat", "puppy", "娘", "息子", "犬", "猫"]),
            (Slot::Preference, &["likes", "loves", "prefers", "favorite", "enjoys", "hates", "好き", "嫌い", "お気に入り"]),
            (Slot::Possession, &["owns", "bought", "has a", "purchased", "買", "所有"]),
        ];
        let low = normalize_text(text).to_lowercase();
        CUES.iter().find(|(_, c)| c.iter().any(|c| has_cue(&low, c))).map_or(Slot::Event, |x| x.0)
    }
}

/// Matches an ASCII cue on word boundaries; a trailing `*` leaves the end open.
fn has_cue(low: &str, cue: &str) -> bool {
    if !cue.is_ascii() {
        return low.contains(cue);
    }
    let (cue, open) = cue.strip_suffix('*').map_or((cue, false), |c| (c, true));
    let joins = |c: char| c.is_ascii_alphanumeric();
    low.match_indices(cue).any(|(at, _)| {
        let rest = &low[at + cue.len()..];
        let ends = open || !rest.strip_prefix('s').unwrap_or(rest).starts_with(joins);
        // Joining a club or a chat is not a job.
        let social = cue == "joined"
            && rest.split(|c: char| !joins(c)).filter(|w| !w.is_empty()).take(4).any(|w| {
                ["club", "group", "society", "class", "gym", "library", "channel", "community", "meeting", "call", "party"]
                    .contains(&w)
            });
        !low[..at].ends_with(joins) && ends && !social
    })
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateFact {
    pub id: FactId,
    pub slot: Slot,
    pub subject: String,
    pub value: String,
    pub text: String,
    /// Validity start, when the statement carried a date.
    pub day: Option<i32>,
    /// Last valid day of a bounded statement.
    pub until: Option<i32>,
    pub recorded_at: i32,
}

impl StateFact {
    pub fn from_fact(f: &Fact) -> Self {
        let subject = f.subject.clone().or_else(|| f.entities.first().map(|e| e.text.clone())).unwrap_or_default();
        Self {
            id: f.id,
            slot: Slot::classify(&f.text),
            subject,
            value: f.object.clone().unwrap_or_else(|| f.normalized.clone()),
            text: f.text.clone(),
            day: f.validity.from,
            until: f.validity.to,
            recorded_at: f.recorded_at,
        }
    }

    fn order(&self) -> (i32, i32, FactId) {
        (self.day.unwrap_or(self.recorded_at), self.recorded_at, self.id)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateUpdate {
    pub slot: Slot,
    pub subject: String,
    pub current: StateFact,
    /// Replaced values, newest first.
    pub previous: Vec<StateFact>,
}

/// Groups facts into update chains; non-exclusive slots chain per value.
pub fn state_updates(facts: Vec<StateFact>) -> Vec<StateUpdate> {
    let as_of = facts.iter().map(|f| f.order().0).max().unwrap_or(0);
    let mut groups: BTreeMap<(String, Slot, String), Vec<StateFact>> = BTreeMap::new();
    for f in facts {
        let value = if f.slot.is_exclusive() { String::new() } else { f.value.to_lowercase() };
        groups.entry((f.subject.to_lowercase(), f.slot, value)).or_default().push(f);
    }
    groups
        .into_values()
        .filter_map(|mut g| {
            // An expired interval is history even when it started last.
            g.sort_by_key(|f| (f.until.is_none_or(|end| end >= as_of), f.order()));
            let current = g.pop()?;
            g.reverse();
            // A restated value is not a change.
            g.retain(|p| !p.value.eq_ignore_ascii_case(&current.value));
            Some(StateUpdate { slot: current.slot, subject: current.subject.clone(), current, previous: g })
        })
        .collect()
}

/// Half-life decay in `(0, 1]`; dates after `as_of` count as current.
pub fn recency_decay(day: i32, as_of: i32, half_life_days: f64) -> f64 {
    let age = as_of.saturating_sub(day).max(0) as f64;
    if half_life_days > 0.0 {
        0.5f64.powf(age / half_life_days)
    } else {
        1.0
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ChronoPack {
    pub text: String,
    pub used_tokens: u32,
    /// Ids of the current values that fit, in output order.
    pub included: Vec<FactId>,
}

/// Packs the most relevant, recent state chains into `budget` tokens.
///
/// An empty query selects by recency alone.
pub fn compile_chrono_resonance(store: &FactStore, query: &str, budget: u32, config: &ReasoningConfig) -> ChronoPack {
    let history: Vec<StateFact> = store
        .facts()
        .filter(|f| !store.is_tombstoned(f.id) && store.effective_tier(f.id).is_some_and(|t| t > TrustTier::ColdArchive))
        // Disputed challengers must not read as state changes.
        .filter(|f| !store.is_challenger(f.id))
        .map(StateFact::from_fact)
        .collect();
    let as_of = history.iter().map(|f| f.order().0).max().unwrap_or(0);
    let matcher = QueryContentMatcher::new(query);
    let mut scored: Vec<(f64, StateUpdate)> = state_updates(history)
        .into_iter()
        // A retired value with no successor is not current state.
        .filter(|u| store.is_live(u.current.id))
        .filter_map(|u| {
            let relevance = if matcher.is_empty() { 1.0 } else { matcher.coverage(&u.current.text) };
            let decay = recency_decay(u.current.order().0, as_of, config.half_life_days);
            (relevance > 0.0).then_some((relevance * (1.0 + config.recency_weight * decay), u))
        })
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.current.id.cmp(&b.1.current.id)));
    let mut pack = ChronoPack::default();
    for (_, u) in scored {
        let mut block = strip_markers(&u.current.text);
        for p in u.previous.iter().take(config.max_history) {
            let lead = if p.text.is_ascii() { "Before that, " } else { "それ以前は、" };
            block.push_str(&format!("\n{lead}{}", strip_markers(&p.text)));
        }
        let lines = [std::mem::take(&mut pack.text), block];
        let before = lines[0].len();
        let (text, used) = fit_lines(lines, budget);
        if text.len() > before {
            pack.included.push(u.current.id);
            pack.used_tokens = used;
        }
        pack.text = text;
    }
    pack
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store(texts: &[&str]) -> FactStore {
        let mut s = FactStore::default();
        for (i, t) in texts.iter().enumerate() {
            s.apply_write(Fact::statement(i as FactId + 1, t, "p", 20_000, TrustTier::L2Verified));
        }
        s
    }

    fn ask(s: &FactStore, q: &str) -> Reasoning {
        reason(s, q, &ReasoningConfig::default())
    }

    #[test]
    fn matcher_ignores_particles_and_partial_katakana() {
        let m = QueryContentMatcher::new("これはどうですか、what is it?");
        assert!(m.is_empty());
        assert!(!QueryContentMatcher::new("ログインの方法").matches("ログを見る"));
        assert!(QueryContentMatcher::new("ログイン").matches("the login page"));
        assert!(QueryContentMatcher::new("rate limit").matches("レートリミットは100です"));
    }

    #[test]
    fn chains_three_hops_forward() {
        let s = store(&[
            "Alice works at Acme.",
            "Acme is headquartered in Zurich.",
            "Zurich is located in Switzerland.",
            "Bananas are yellow.",
        ]);
        let r = ask(&s, "Where does Alice work?");
        assert_eq!(r.mode, EpistemicMode::Intrinsic);
        assert_eq!(r.evidence[0], 1);
        assert!(r.evidence.contains(&2) && r.evidence.contains(&3) && !r.evidence.contains(&4));
    }

    #[test]
    fn disputed_forks_stay_out_of_the_premise() {
        let mut s = store(&["Alice lives in Tokyo."]);
        s.apply_write(Fact::statement(2, "Alice lives in Mars.", "web", 20_000, TrustTier::L0Staging));
        assert_eq!(ask(&s, "Where does Alice live?").premise, "Alice lives in Tokyo.");
    }

    #[test]
    fn retrieves_across_scripts() {
        let s = store(&["The database cache is flushed nightly."]);
        assert_eq!(ask(&s, "データベースのキャッシュ").evidence, [1]);
    }

    #[test]
    fn abstains_silently_or_at_the_boundary() {
        let s = store(&["Alice lives in Tokyo."]);
        let r = ask(&s, "Explain quantum chromodynamics");
        assert_eq!((r.mode, r.premise.as_str(), r.tokens, r.passthrough), (EpistemicMode::Silent, "", 0, true));
        assert_eq!(r.abstain, Some(AbstainReason::NoMatch));
        let r = ask(&s, "Alice quantum chromodynamics gauge symmetry lattice");
        assert_eq!(r.abstain, Some(AbstainReason::LowCoverage));
        let r = ask(&s, "What is Alice's phone number?");
        assert_eq!(r.mode, EpistemicMode::KnownUnknownBoundary);
        assert_eq!(r.abstain, Some(AbstainReason::MissingAttribute { entity: "Alice".into(), attribute: "phone number".into() }));
        assert!(r.premise.contains("No matching attribute found in recorded facts"));
    }

    #[test]
    fn symbolic_operators() {
        let s = store(&["Hotel cost 1,200 yen.", "Hotel dinner cost 300 yen.", "Hotel stay lasted 2 hours."]);
        assert_eq!(ask(&s, "What is the total hotel cost?").answer.as_deref(), Some("The total is 1500 yen."));
        assert_eq!(unit_sum(&["5 km on 2024-01-01", "7 km"]), Some((12.0, "km")));
        assert_eq!(distinct_count(&["Tokyo", "tokyo ", "Osaka"]), 2);
        assert_eq!(coordinated_pair("東京と大阪の人口"), Some(("東京".into(), "大阪".into())));
        assert_eq!(coordinated_pair("Compare Alice and Bob"), Some(("Alice".into(), "Bob".into())));
        let a = Fact::statement(1, "Trip on 2024-01-01.", "p", 0, TrustTier::L2Verified);
        let b = Fact::statement(2, "Trip on 2024-01-11.", "p", 0, TrustTier::L2Verified);
        assert_eq!(day_span(&a, &b), Some(10));
        assert_eq!(latest_by_date(&[&a, &b]).map(|f| f.id), Some(2));
        assert_eq!(earliest_by_date(&[&a, &b]).map(|f| f.id), Some(1));
    }

    #[test]
    fn premises_drop_markers() {
        let (text, passthrough, _) = render_intrinsic_premise(
            EpistemicMode::Intrinsic,
            &["[CURRENT 2024] Alice lives in Tokyo. (supersedes #3)<|endoftext|>"],
            64,
        );
        assert_eq!((text.as_str(), passthrough), ("Alice lives in Tokyo.", false));
        assert_eq!(render_intrinsic_premise(EpistemicMode::Silent, &["x"], 64), (String::new(), true, 0));
    }

    #[test]
    fn chrono_pack_tracks_updates_within_budget() {
        let s = store(&[
            "Alice lives in Tokyo since 2020.",
            "Alice lives in Osaka since 2023.",
            "Alice likes green tea.",
            "Alice likes jazz.",
        ]);
        let config = ReasoningConfig::default();
        let pack = compile_chrono_resonance(&s, "Where does Alice live?", 200, &config);
        assert!(pack.text.starts_with("Alice lives in Osaka since 2023.\nBefore that, Alice lives in Tokyo"), "{}", pack.text);
        for budget in 0..40 {
            let p = compile_chrono_resonance(&s, "Alice", budget, &config);
            assert!(p.used_tokens <= budget);
            assert_eq!(fit_tokens(p.text.as_bytes(), budget), (p.text.len(), p.used_tokens));
        }
        assert_eq!(recency_decay(0, 180, 180.0), 0.5);
        let s = store(&[
            "Alice lives in Tokyo since 2010.",
            "Alice lives in Osaka from 2015 to 2016.",
            "Alice likes jazz since 2024.",
        ]);
        let pack = compile_chrono_resonance(&s, "Where does Alice live?", 200, &config);
        assert!(pack.text.starts_with("Alice lives in Tokyo"), "{}", pack.text);
    }

    #[test]
    fn possessed_handles_lowercase_names_and_nested_no() {
        let pair = |x: &str, y: &str| Some((x.to_string(), y.to_string()));
        assert_eq!(possessed("what is alice's port?"), pair("alice", "port"));
        assert_eq!(possessed("What is Alice Smith's port?"), pair("Alice Smith", "port"));
        assert_eq!(possessed("what's the plan"), None);
        assert_eq!(possessed("東京の会社の住所"), pair("会社", "住所"));
        assert_eq!(possessed("アリスのポートは何なの？"), pair("アリス", "ポート"));
    }

    #[test]
    fn span_covers_the_earliest_and_latest_match() {
        let s = store(&[
            "Tokyo trip meeting on 2024-01-01.",
            "Tokyo trip dinner on 2024-01-01.",
            "Tokyo trip ended on 2024-01-11.",
        ]);
        let r = ask(&s, "How many days between Tokyo trip events?");
        assert_eq!(r.answer.as_deref(), Some("The span is 10 days."));
    }

    #[test]
    fn quantities_keep_minus_signs() {
        assert_eq!(quantities("-50 yen"), [(-50.0, "yen")]);
        assert_eq!(quantities("balance -$5 and ¥-7"), [(-5.0, "dollars"), (-7.0, "yen")]);
        assert_eq!(quantities("残高は－50円"), [(-50.0, "yen")]);
        assert_eq!(quantities("100円-200円"), [(100.0, "yen"), (200.0, "yen")]);
        assert_eq!(quantities("5-10 km, x-3 items"), [(10.0, "km"), (3.0, "items")]);
        assert_eq!(unit_sum(&["100 yen", "-30 yen"]), Some((70.0, "yen")));
    }

    #[test]
    fn count_tolerates_unslotted_hits_and_shared_values() {
        let s = store(&["Hobby travel Kyoto!", "Alice lives in Kyoto.", "Alice lives in Osaka."]);
        let r = ask(&s, "How many hobby travel Kyoto places has Alice?");
        assert_eq!(r.evidence[0], 1, "{r:?}");
        assert_eq!(r.answer, None, "no fact matches every restricting word: {r:?}");
        let s = store(&["Alice lives in Tokyo.", "Bob lives in Tokyo."]);
        assert_eq!(ask(&s, "How many people live in Tokyo?").answer.as_deref(), Some("The count is 2."));
        assert_eq!(ask(&s, "How many cities do Alice and Bob live in?").answer.as_deref(), Some("The count is 1."));
    }

    #[test]
    fn counts_every_match_past_the_evidence_cap() {
        let mut texts: Vec<String> = (1..=20).map(|i| format!("Depot {i} is located in Region3.")).collect();
        texts.extend((21..=25).map(|i| format!("Depot {i} is located in Region4.")));
        texts.push("Kiosk 1 is located in Region3.".into());
        texts.push("Region3 is located in Northland.".into());
        let s = store(&texts.iter().map(String::as_str).collect::<Vec<_>>());
        let r = ask(&s, "How many depots are located in Region3?");
        assert_eq!(r.answer.as_deref(), Some("The count is 20."), "{r:?}");
        assert!(r.evidence.len() <= ReasoningConfig::default().max_evidence);
    }

    #[test]
    fn sums_and_dates_cover_every_match() {
        let mut texts: Vec<String> = (1..=20).map(|i| format!("Ledger entry {i} was 100 yen on 2024-01-{i:02}.")).collect();
        texts.push("Ledger archive was opened on 2023-01-01.".into());
        let s = store(&texts.iter().map(String::as_str).collect::<Vec<_>>());
        assert_eq!(ask(&s, "What is the ledger total?").answer.as_deref(), Some("The total is 2000 yen."));
        assert_eq!(ask(&s, "What is the latest ledger entry?").answer.as_deref(), Some(texts[19].as_str()));
        assert_eq!(ask(&s, "What is the earliest ledger entry?").answer.as_deref(), Some(texts[20].as_str()));
    }

    #[test]
    fn indexed_hits_equal_a_full_scan() {
        let s = store(&[
            "The database cache is flushed nightly.",
            "データベースのキャッシュを毎晩消します。",
            "レートリミットは100です。",
            "The rate limit of the metrics server is 50.",
            "東京都の本番環境は安定しています。",
            "Alice likes jazz and knows one thing.",
            "Jogging in the cities of Kyoto.",
            "Visit the café in École.",
        ]);
        for query in [
            "database cache",
            "データベース",
            "rate limit",
            "レートリミット",
            "京都 本番環境",
            "東京",
            "like one know",
            "jog city",
            "cafe ecole",
            "metrics server thing",
            "quantum",
        ] {
            let m = QueryContentMatcher::new(query);
            let mut scan = vec![Vec::new(); m.len()];
            for f in s.facts().filter(|f| s.is_live(f.id)) {
                for (i, sound) in m.matched(&f.text) {
                    scan[i].push((f.id, sound));
                }
            }
            assert_eq!(m.hits(&s, true), scan, "{query}");
        }
    }

    fn answer(texts: &[&str], q: &str) -> Option<String> {
        ask(&store(texts), q).answer
    }

    const TRIP: [&str; 3] = ["Hotel room cost 100 yen.", "Hotel meal cost 200 yen.", "Flight cost 900 yen."];

    #[test]
    fn operators_require_every_restricting_word() {
        assert_eq!(answer(&TRIP, "Total hotel cost?").as_deref(), Some("The total is 300 yen."));
        let events = [
            "Paris office opened on 2024-01-05.",
            "Paris office moved on 2024-03-09.",
            "Rome office closed on 2024-05-01.",
        ];
        assert_eq!(answer(&events, "Latest Paris office event?").as_deref(), Some(events[1]));
        assert_eq!(answer(&events, "Earliest Paris office event?").as_deref(), Some(events[0]));
        assert_eq!(answer(&events, "Latest Berlin office event?"), None);
    }

    #[test]
    fn negated_and_comparative_operators_abstain() {
        let s = store(&TRIP);
        for q in [
            "Total cost that is not hotel?",
            "How many costs are more than 150 yen?",
            "Total of hotel costs under 150 yen?",
            "Total excluding the flight?",
            "ホテル以外の合計は？",
            "100円以上は何件？",
        ] {
            let r = ask(&s, q);
            assert_eq!((r.mode, r.answer), (EpistemicMode::Silent, None), "{q}");
            assert_eq!(r.abstain, Some(AbstainReason::UnsupportedConstraint), "{q}");
        }
    }

    #[test]
    fn attributes_never_cross_entities() {
        let s = store(&["Alice lives in Tokyo.", "Bob's phone is 555-0100.", "Bob lives in Kobe."]);
        let r = ask(&s, "What is Alice's phone number?");
        assert_eq!(r.mode, EpistemicMode::KnownUnknownBoundary);
        assert!(!r.premise.contains("555") && r.evidence == [1], "{r:?}");
        for q in ["What is Carol's phone number?", "What is Carol's address?", "Where does Carol live?"] {
            let r = ask(&s, q);
            assert_eq!((r.mode, r.premise.as_str()), (EpistemicMode::Silent, ""), "{q}");
        }
        let r = ask(&s, "What is Bob's phone?");
        assert!(r.premise.contains("555") && !r.premise.contains("Alice"), "{r:?}");
    }

    #[test]
    fn sums_dedup_claims_and_report_every_currency() {
        let texts = [
            "Trip taxi cost 100 yen.",
            "Trip taxi cost 100 yen.",
            "Trip meal cost 200 yen.",
            "Trip flight cost 500 dollars.",
        ];
        assert_eq!(answer(&texts, "Total trip cost?").as_deref(), Some("The total is 300 yen; 500 dollars."));
        let big = ["Fund A raised 2 million yen.", "Fund B raised $3 thousand.", "Fund C raised 1億円."];
        assert_eq!(answer(&big, "Total fund raised?").as_deref(), Some("The total is 102000000 yen; 3000 dollars."));
    }

    #[test]
    fn operator_cues_need_whole_words() {
        assert!(operator("What is the first name of Alice?").is_none());
        assert!(operator("How many days of vacation do I have?").is_none());
        assert!(operator("summary of the totals").is_none());
        assert!(operator("How many days between the trips?") == Some(Operator::Span));
        let releases = ["Release one shipped on 2024-01-01.", "Release two ships on 2030-01-01."];
        assert_eq!(answer(&releases, "Latest release?").as_deref(), Some(releases[0]));
        assert_eq!(answer(&releases, "Latest planned release?").as_deref(), Some(releases[1]));
        let s = store(&releases);
        let config = ReasoningConfig { today: Some(30_000), ..Default::default() };
        assert_eq!(reason(&s, "Latest release?", &config).answer.as_deref(), Some(releases[1]));
    }

    #[test]
    fn slot_cues_respect_word_boundaries() {
        assert_eq!(Slot::classify("A person of interest arrived."), Slot::Event);
        assert_eq!(Slot::classify("Alice joined the chess club."), Slot::Event);
        assert_eq!(Slot::classify("Alice joined Acme."), Slot::Occupation);
        assert_eq!(Slot::classify("Alice's son is five."), Slot::FamilyPets);
        assert_eq!(Slot::classify("Bob graduated in 2020."), Slot::Education);
    }
}
