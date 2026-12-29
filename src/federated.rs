//! Multi-shard retrieval over a shared blackboard, plus fact-set diff and merge.

use crate::facts::{content_words, Script};
use crate::json::Json;
use crate::lex::{fit_tokens, Lexer};
use std::collections::{BTreeMap, BTreeSet, HashSet};

const MAX_WAVES: usize = 5;
const MAX_SYMBOLS: usize = 64;

/// A source of ranked facts; `search` returns hits best first.
pub trait ShardSource {
    fn name(&self) -> &str;
    fn domain(&self) -> &str;
    fn search(&self, query: &str, top_k: usize) -> Vec<ShardHit>;
}

#[derive(Clone, Debug, PartialEq)]
pub struct ShardRecord {
    pub id: u64,
    pub text: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ShardHit {
    pub id: u64,
    pub text: String,
    /// Relevance; below 2, or with one shared word, only a shared identifier wakes the shard.
    pub score: f32,
}

/// An in-memory shard ranked by distinct matched terms.
#[derive(Clone, Debug, Default)]
pub struct ShardEntry {
    pub name: String,
    pub domain: String,
    pub records: Vec<ShardRecord>,
}

impl ShardSource for ShardEntry {
    fn name(&self) -> &str {
        &self.name
    }

    fn domain(&self) -> &str {
        &self.domain
    }

    fn search(&self, query: &str, top_k: usize) -> Vec<ShardHit> {
        let mut lexer = Lexer::new();
        let wanted: HashSet<u64> = lexer.terms(query.as_bytes()).iter().map(|t| t.hash).collect();
        let mut hits: Vec<ShardHit> = self
            .records
            .iter()
            .filter_map(|r| {
                let have: HashSet<u64> = lexer.terms(r.text.as_bytes()).iter().map(|t| t.hash).collect();
                let score = wanted.intersection(&have).count() as f32;
                (score > 0.0).then(|| ShardHit { id: r.id, text: r.text.clone(), score })
            })
            .collect();
        hits.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.id.cmp(&b.id)));
        hits.truncate(top_k);
        hits
    }
}

/// An owned set of shards.
#[derive(Default)]
pub struct FederatedMount {
    pub shards: Vec<Box<dyn ShardSource>>,
}

impl FederatedMount {
    pub fn mount(&mut self, shard: impl ShardSource + 'static) {
        self.shards.push(Box::new(shard));
    }

    pub fn pack(&self, query: &str, anchors: &[String], budget_tokens: u32, top_k: usize) -> StigmergyResult {
        let shards: Vec<&dyn ShardSource> = self.shards.iter().map(|s| s.as_ref()).collect();
        stigmergic_pack(&shards, query, anchors, budget_tokens, top_k, MAX_WAVES)
    }
}

fn is_structured(s: &str) -> bool {
    s.len() >= 3
        && s.bytes().any(|b| b.is_ascii_alphabetic())
        && (s.contains(['_', '-', '.', ':', '/'])
            || s.bytes().any(|b| b.is_ascii_digit())
            || s.bytes().skip(1).any(|b| b.is_ascii_uppercase()) && s.bytes().any(|b| b.is_ascii_lowercase()))
}

/// Finds `symbol` not embedded in a longer ASCII identifier.
fn contains_symbol(text: &str, symbol: &str) -> bool {
    // Only ASCII joins: Japanese particles attach directly to identifiers.
    let joins = |c: char| c.is_ascii_alphanumeric() || c == '_';
    text.match_indices(symbol)
        .any(|(at, _)| !text[..at].ends_with(joins) && !text[at + symbol.len()..].starts_with(joins))
}

/// Counts the distinct content words of `query` found in `text`.
fn shared_words(lexer: &mut Lexer, query: &str, text: &str) -> usize {
    let (query, text) = (query.to_lowercase(), text.to_lowercase());
    let stems: HashSet<u64> =
        content_words(&text).filter(|w| w.0 == Script::Ascii).filter_map(|w| lexer.hash(w.1)).collect();
    let found: BTreeSet<&str> = content_words(&query)
        // One unspaced word is one word, however many bigrams it holds.
        .filter(|&(script, w)| match script {
            Script::Ascii => lexer.hash(w).is_some_and(|h| stems.contains(&h)),
            _ => text.contains(w),
        })
        .map(|w| w.1)
        .collect();
    found.len()
}

/// Extracts identifiers, callees and right-hand-side entities from a fact.
pub fn extract_blackboard_symbols(text: &str) -> Vec<String> {
    let mut out: Vec<String> = vec![];
    let mut push = |s: &str| {
        let s = s.trim_matches(|c: char| !c.is_alphanumeric() && c != '_');
        if s.len() >= 3 && out.len() < MAX_SYMBOLS && !out.iter().any(|x| x == s) {
            out.push(s.to_string());
        }
    };
    let word = |c: char| c.is_ascii_alphanumeric() || "_-.:/".contains(c);
    let mut rest = text;
    while let Some(start) = rest.find(word) {
        let tail = &rest[start..];
        let end = tail.find(|c| !word(c)).unwrap_or(tail.len());
        let token = tail[..end].trim_end_matches(['.', ':', '-', '/']);
        if is_structured(token) || tail[end..].starts_with('(') {
            push(token);
        }
        rest = &tail[end..];
    }
    for line in text.lines() {
        for mark in ["->", "=>", "=", "→", " is ", " uses ", " calls ", " depends on "] {
            if let Some((_, rhs)) = line.split_once(mark) {
                let rhs = rhs.trim_start_matches([' ', '=', '"', '\'', '`']);
                let value = rhs.split(|c: char| c.is_whitespace() || ",;()\"'`。、".contains(c)).next().unwrap_or("");
                if is_structured(value) || value.starts_with(|c: char| c.is_uppercase()) {
                    push(value);
                }
            }
        }
    }
    out
}

#[derive(Clone, Debug, PartialEq)]
pub struct ActivatedShard {
    pub shard: String,
    /// One-based wave that woke the shard.
    pub wave: usize,
    pub top_score: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PackedHit {
    pub shard: String,
    pub domain: String,
    pub wave: usize,
    pub hit: ShardHit,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct StigmergyResult {
    /// True when no shard matched and nothing should be injected.
    pub passthrough: bool,
    pub waves_fired: usize,
    pub activated_shards: Vec<ActivatedShard>,
    pub hits: Vec<PackedHit>,
    /// Packed fact lines, unlabeled.
    pub intrinsic_premise: String,
    pub total_tokens: u32,
}

/// Wakes shards in up to five waves, sharing symbols from earlier hits.
pub fn stigmergic_pack(
    shards: &[&dyn ShardSource],
    query: &str,
    anchors: &[String],
    budget_tokens: u32,
    top_k: usize,
    max_waves: usize,
) -> StigmergyResult {
    let mut out = StigmergyResult::default();
    let mut awake = vec![false; shards.len()];
    let asked = extract_blackboard_symbols(query);
    let mut board: Vec<String> = anchors.to_vec();
    let mut found: Vec<PackedHit> = vec![];
    let mut lexer = Lexer::new();
    for wave in 1..=max_waves.clamp(1, MAX_WAVES) {
        let probe = std::iter::once(query).chain(board.iter().map(String::as_str)).collect::<Vec<_>>().join(" ");
        let mut posted = vec![];
        let mut woke = false;
        for (i, shard) in shards.iter().enumerate() {
            if awake[i] {
                continue;
            }
            let hits = shard.search(&probe, top_k);
            let Some(top) = hits.first().map(|h| h.score) else { continue };
            // A lone shared word is noise; require two terms or a shared identifier.
            let shares = |s: &String| is_structured(s) && hits.iter().any(|h| contains_symbol(&h.text, s));
            let shared = board.iter().any(shares) || asked.iter().any(shares);
            // Later waves must be connected through the blackboard, not the bare query.
            let related = wave == 1 && top >= 2.0 && hits.iter().any(|h| shared_words(&mut lexer, query, &h.text) >= 2);
            if !(shared || related) {
                continue;
            }
            (awake[i], woke) = (true, true);
            out.activated_shards.push(ActivatedShard { shard: shard.name().into(), wave, top_score: top });
            for hit in hits {
                posted.extend(extract_blackboard_symbols(&hit.text));
                found.push(PackedHit { shard: shard.name().into(), domain: shard.domain().into(), wave, hit });
            }
        }
        if !woke {
            break;
        }
        out.waves_fired = wave;
        for s in posted {
            if board.len() < MAX_SYMBOLS && !board.contains(&s) {
                board.push(s);
            }
        }
    }
    found.sort_by(|a, b| a.wave.cmp(&b.wave).then(b.hit.score.total_cmp(&a.hit.score)));
    let mut seen = HashSet::new();
    let mut used_tokens = 0u32;
    let mut exact = true;
    for f in found {
        if !seen.insert(f.hit.text.clone()) {
            continue;
        }
        let (line_len, line_tokens) = fit_tokens(f.hit.text.as_bytes(), budget_tokens);
        if line_len != f.hit.text.len() {
            continue;
        }
        if out.intrinsic_premise.is_empty() {
            out.intrinsic_premise.push_str(&f.hit.text);
            used_tokens = line_tokens;
            out.hits.push(f);
            exact = true;
            continue;
        }
        // Account for '\n' conservatively; check exact tokenization near budget.
        let est = used_tokens.saturating_add(1).saturating_add(line_tokens);
        if est.saturating_add(2) <= budget_tokens {
            out.intrinsic_premise.push('\n');
            out.intrinsic_premise.push_str(&f.hit.text);
            used_tokens = est;
            out.hits.push(f);
            exact = false;
        } else {
            let next = format!("{}\n{}", out.intrinsic_premise, f.hit.text);
            let (n, used) = fit_tokens(next.as_bytes(), budget_tokens);
            if n == next.len() {
                out.intrinsic_premise = next;
                used_tokens = used;
                out.hits.push(f);
                exact = true;
            }
        }
    }
    if !exact {
        let (n, used) = fit_tokens(out.intrinsic_premise.as_bytes(), budget_tokens);
        if n == out.intrinsic_premise.len() {
            used_tokens = used;
        } else {
            while !out.hits.is_empty() {
                out.hits.pop();
                out.intrinsic_premise = out.hits.iter().map(|h| h.hit.text.as_str()).collect::<Vec<_>>().join("\n");
                let (n, used) = fit_tokens(out.intrinsic_premise.as_bytes(), budget_tokens);
                if n == out.intrinsic_premise.len() {
                    used_tokens = used;
                    break;
                }
            }
        }
    }
    out.total_tokens = used_tokens;
    out.passthrough = out.hits.is_empty() || out.total_tokens == 0;
    out
}

/// One fact as seen by a peer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FactSnapshot {
    pub id: u64,
    pub slot_key: String,
    pub text: String,
    /// Higher is more trusted.
    pub trust_tier: u8,
    pub valid_from: Option<i32>,
    pub superseded: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EpistemicDiff {
    pub added: Vec<FactSnapshot>,
    pub removed: Vec<FactSnapshot>,
    /// `(left, right)` pairs sharing an id.
    pub modified: Vec<(FactSnapshot, FactSnapshot)>,
    pub unchanged_count: usize,
}

/// Compares two fact sets by id.
pub fn epistemic_diff(left: &[FactSnapshot], right: &[FactSnapshot]) -> EpistemicDiff {
    let index = |s: &[FactSnapshot]| s.iter().map(|f| (f.id, f.clone())).collect::<BTreeMap<_, _>>();
    let (mut l, r) = (index(left), index(right));
    let mut out = EpistemicDiff::default();
    for (id, after) in r {
        match l.remove(&id) {
            None => out.added.push(after),
            Some(before) if before == after => out.unchanged_count += 1,
            Some(before) => out.modified.push((before, after)),
        }
    }
    out.removed = l.into_values().collect();
    out
}

pub const DISPUTED_BY: &str = "DISPUTED_BY";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MergeDispute {
    pub slot_key: String,
    /// Empty when that side removed the slot.
    pub left: Vec<FactSnapshot>,
    pub right: Vec<FactSnapshot>,
    pub relation: &'static str,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EpistemicMerge {
    pub merged: Vec<FactSnapshot>,
    pub disputes: Vec<MergeDispute>,
}

fn by_slot(set: &[FactSnapshot]) -> BTreeMap<&str, Vec<FactSnapshot>> {
    let mut out: BTreeMap<&str, Vec<FactSnapshot>> = BTreeMap::new();
    for f in set {
        out.entry(&f.slot_key).or_default().push(f.clone());
    }
    for v in out.values_mut() {
        v.sort_by(|a, b| (a.id, &a.text).cmp(&(b.id, &b.text)));
    }
    out
}

/// Keeps one copy per text, preferring the more trusted, then the earlier.
fn dedup_text(facts: Vec<FactSnapshot>) -> Vec<FactSnapshot> {
    let mut out: Vec<FactSnapshot> = vec![];
    for f in facts {
        match out.iter_mut().find(|x| x.text == f.text) {
            Some(x) if f.trust_tier > x.trust_tier => *x = f,
            Some(_) => {}
            None => out.push(f),
        }
    }
    out
}

/// Merges a multi-fact slot by id, so trust only settles edits to one fact.
///
/// Returns the merged facts and each side of any unsettled edit.
fn merge_facts(base: &[FactSnapshot], left: &[FactSnapshot], right: &[FactSnapshot]) -> [Vec<FactSnapshot>; 3] {
    let find = |v: &[FactSnapshot], id: u64| v.iter().find(|f| f.id == id).cloned();
    let ids: BTreeSet<u64> = base.iter().chain(left).chain(right).map(|f| f.id).collect();
    let [mut merged, mut ours, mut theirs] = [vec![], vec![], vec![]];
    for id in ids {
        let (b, l, r) = (find(base, id), find(left, id), find(right, id));
        if l == r || r == b {
            merged.extend(l);
        } else if l == b {
            merged.extend(r);
        } else {
            let tier = |f: &Option<FactSnapshot>| f.as_ref().map(|f| f.trust_tier);
            match (tier(&l), tier(&r)) {
                (Some(x), Some(y)) if x > y => merged.extend(l),
                (Some(x), Some(y)) if y > x => merged.extend(r),
                _ => {
                    ours.extend(l.clone());
                    theirs.extend(r.clone());
                    merged.extend(l);
                    merged.extend(r);
                }
            }
        }
    }
    [dedup_text(merged), ours, theirs]
}

/// Three-way merge by slot; unresolved divergence keeps both sides.
pub fn epistemic_merge(base: &[FactSnapshot], left: &[FactSnapshot], right: &[FactSnapshot]) -> EpistemicMerge {
    let (b, l, r) = (by_slot(base), by_slot(left), by_slot(right));
    let keys: BTreeSet<&str> = b.keys().chain(l.keys()).chain(r.keys()).copied().collect();
    let content = |v: &[FactSnapshot]| {
        let mut c: Vec<_> = v.iter().map(|f| (f.text.clone(), f.trust_tier, f.valid_from, f.superseded)).collect();
        c.sort();
        c
    };
    let trust = |v: &[FactSnapshot]| v.iter().map(|f| f.trust_tier).max();
    let mut out = EpistemicMerge::default();
    for key in keys {
        let side = |m: &BTreeMap<&str, Vec<FactSnapshot>>| m.get(key).cloned().unwrap_or_default();
        let (bv, lv, rv) = (side(&b), side(&l), side(&r));
        let (bc, lc, rc) = (content(&bv), content(&lv), content(&rv));
        if lc == rc || rc == bc {
            out.merged.extend(lv);
        } else if lc == bc {
            out.merged.extend(rv);
        } else if bv.len().max(lv.len()).max(rv.len()) > 1 {
            let [merged, left, right] = merge_facts(&bv, &lv, &rv);
            out.merged.extend(merged);
            if !left.is_empty() || !right.is_empty() {
                out.disputes.push(MergeDispute { slot_key: key.into(), left, right, relation: DISPUTED_BY });
            }
        } else {
            match (trust(&lv), trust(&rv)) {
                (Some(x), Some(y)) if x > y => out.merged.extend(lv),
                (Some(x), Some(y)) if y > x => out.merged.extend(rv),
                _ => {
                    out.merged.extend(lv.iter().cloned());
                    out.merged.extend(rv.iter().filter(|f| !lv.iter().any(|l| l.text == f.text)).cloned());
                    out.disputes.push(MergeDispute {
                        slot_key: key.into(),
                        left: lv,
                        right: rv,
                        relation: DISPUTED_BY,
                    });
                }
            }
        }
    }
    out
}

/// State one agent passes to another.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PeerHandoff {
    pub from: String,
    pub to: String,
    pub summary: String,
    pub fact_ids: Vec<u64>,
    pub open_disputes: Vec<String>,
}

impl PeerHandoff {
    /// Serializes with fact ids as strings to survive 53-bit JSON readers.
    pub fn to_json(&self) -> Json {
        let list = |v: Vec<String>| Json::Arr(v.into_iter().map(Json::Str).collect());
        crate::obj! {
            "from" => self.from.clone(),
            "to" => self.to.clone(),
            "summary" => self.summary.clone(),
            "fact_ids" => list(self.fact_ids.iter().map(u64::to_string).collect()),
            "open_disputes" => list(self.open_disputes.clone()),
        }
    }

    pub fn from_json(j: &Json) -> Option<Self> {
        let text = |k: &str| j.get(k)?.str().map(String::from);
        let list = |k: &str| match j.get(k)? {
            Json::Arr(a) => a.iter().map(|x| x.str().map(String::from)).collect::<Option<Vec<_>>>(),
            _ => None,
        };
        Some(Self {
            from: text("from")?,
            to: text("to")?,
            summary: text("summary")?,
            fact_ids: list("fact_ids")?.iter().map(|s| s.parse().ok()).collect::<Option<_>>()?,
            open_disputes: list("open_disputes")?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shard(name: &str, id: u64, text: &str) -> ShardEntry {
        ShardEntry { name: name.into(), domain: "d".into(), records: vec![ShardRecord { id, text: text.into() }] }
    }

    #[test]
    fn waves_wake_dormant_shards() {
        let a = shard("api", 1, "checkout service calls pay_gateway for card payments");
        let b = shard("pay", 2, "pay_gateway = pay-gw-02");
        let c = shard("ops", 3, "pay-gw-02 timeout is 3000ms");
        let d = shard("hr", 4, "lunch is at noon");
        let shards: [&dyn ShardSource; 4] = [&a, &b, &c, &d];
        let r = stigmergic_pack(&shards, "checkout card payments", &[], 200, 3, 5);
        let waves: Vec<_> = r.activated_shards.iter().map(|s| (s.shard.as_str(), s.wave)).collect();
        assert_eq!(waves, [("api", 1), ("pay", 2), ("ops", 3)]);
        assert!(!r.passthrough && r.waves_fired == 3 && r.intrinsic_premise.contains("3000ms"));
        assert!(r.total_tokens <= 200);
        let none = stigmergic_pack(&shards, "quantum chromodynamics", &[], 200, 3, 5);
        assert!(none.passthrough && none.waves_fired == 0 && none.hits.is_empty());
    }

    fn fact(id: u64, slot: &str, text: &str) -> FactSnapshot {
        FactSnapshot {
            id,
            slot_key: slot.into(),
            text: text.into(),
            trust_tier: 2,
            valid_from: None,
            superseded: false,
        }
    }

    #[test]
    fn diff_by_id() {
        let left = [fact(1, "a", "x"), fact(2, "b", "y"), fact(3, "c", "z")];
        let d = epistemic_diff(&left, &[fact(1, "a", "x"), fact(2, "b", "Y"), fact(4, "d", "w")]);
        assert_eq!((d.added[0].id, d.removed[0].id, d.modified.len(), d.unchanged_count), (4, 3, 1, 1));
    }

    #[test]
    fn merge_records_disputes() {
        let base = [fact(1, "port", "80"), fact(2, "host", "a")];
        let left = [fact(1, "port", "81"), fact(2, "host", "a")];
        let right = [fact(1, "port", "82"), fact(2, "host", "b")];
        let m = epistemic_merge(&base, &left, &right);
        assert_eq!(m.disputes.len(), 1);
        assert_eq!((m.disputes[0].slot_key.as_str(), m.disputes[0].relation), ("port", DISPUTED_BY));
        assert!(m.merged.iter().any(|f| f.text == "b") && m.merged.len() == 3);
        let h = PeerHandoff { from: "a".into(), fact_ids: vec![u64::MAX], ..Default::default() };
        assert_eq!(PeerHandoff::from_json(&Json::parse(&h.to_json().to_string()).unwrap()), Some(h));
    }

    #[test]
    fn symbols_match_whole_tokens_only() {
        assert!(!contains_symbol("rev2 and v2_beta", "v2"));
        assert!(contains_symbol("rev2 uses (v2).", "v2"));
        assert!(contains_symbol("pay-gw-02のタイムアウト", "pay-gw-02"));
        let a = shard("api", 1, "checkout service calls api_v2");
        let b = shard("other", 2, "xapi_v2x notes");
        let shards: [&dyn ShardSource; 2] = [&a, &b];
        let r = stigmergic_pack(&shards, "checkout service api_v2", &[], 200, 3, 5);
        assert_eq!(r.activated_shards.len(), 1);
    }

    #[test]
    fn equal_trust_disputes_do_not_duplicate_text() {
        let m = epistemic_merge(&[fact(1, "p", "80")], &[fact(2, "p", "81")], &[fact(3, "p", "81")]);
        assert_eq!(m.merged.len(), 1);
        let left = [fact(1, "p", "80"), fact(2, "p", "81")];
        let right = [fact(1, "p", "80"), fact(3, "p", "81")];
        let m = epistemic_merge(&[fact(1, "p", "80")], &left, &right);
        assert_eq!(m.merged.iter().filter(|f| f.text == "81").count(), 1);
    }

    #[test]
    fn higher_trust_does_not_wipe_unrelated_facts() {
        let base = [fact(1, "likes", "tea"), fact(2, "likes", "jazz")];
        let mut left = base.clone();
        left[0].trust_tier = 4;
        let golf = FactSnapshot { trust_tier: 1, ..fact(3, "likes", "golf") };
        let right = [base[0].clone(), base[1].clone(), golf];
        let m = epistemic_merge(&base, &left, &right);
        let got: Vec<_> = m.merged.iter().map(|f| (f.text.as_str(), f.trust_tier)).collect();
        assert_eq!(got, [("tea", 4), ("jazz", 2), ("golf", 1)]);
        assert!(m.disputes.is_empty());
    }

    #[test]
    fn one_japanese_word_is_not_two_matches() {
        let a = shard("ops", 1, "本番環境の手順です");
        let shards: [&dyn ShardSource; 1] = [&a];
        let r = stigmergic_pack(&shards, "本番環境", &[], 200, 3, 5);
        assert!(r.passthrough && r.hits.is_empty(), "{r:?}");
        let r = stigmergic_pack(&shards, "本番環境の手順", &[], 200, 3, 5);
        assert!(!r.passthrough && r.hits.len() == 1, "{r:?}");
    }

    #[test]
    fn nothing_packed_is_a_passthrough() {
        let a = shard("api", 1, "checkout service handles card payments");
        let shards: [&dyn ShardSource; 1] = [&a];
        let r = stigmergic_pack(&shards, "checkout card payments", &[], 0, 3, 5);
        assert!(r.passthrough && r.total_tokens == 0 && r.hits.is_empty());
    }

    #[test]
    fn incremental_packing_reports_exact_tokens_within_budget() {
        let records = (0..40)
            .map(|i| ShardRecord { id: i, text: format!("checkout service handles card payment item_{i} via api_v2") })
            .collect();
        let s = ShardEntry { name: "api".into(), domain: "d".into(), records };
        let shards: [&dyn ShardSource; 1] = [&s];
        for budget in [15, 60, 120, 400] {
            let r = stigmergic_pack(&shards, "checkout service api_v2", &[], budget, 40, 2);
            let (n, exact) = fit_tokens(r.intrinsic_premise.as_bytes(), budget);
            assert_eq!(n, r.intrinsic_premise.len(), "budget {budget}");
            assert_eq!(r.total_tokens, exact, "budget {budget}");
            assert!(r.total_tokens <= budget);
        }
    }
}
