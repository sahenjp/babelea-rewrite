//! Query pipeline: BM25 accumulation, seed expansion, rescoring and budgeted packing.

use crate::index::{Doc, Segment, TF_MAX, TURN};
use crate::kernel::{Acc, CHUNK};
use crate::lex::{fit_tokens, fit_tokens_memo, Lexer};
use crate::text::{self, Cues, Window};
use std::collections::BinaryHeap;

/// Weights of the passages one and two places away in the same session.
const NEAR: (f32, f32) = (0.25, 0.15);
/// Passages rescored per query.
const POOL: usize = 200;
/// Best passages whose rare terms expand the query, and how much of each is read.
const SEEDS: usize = 8;
const SEED_BYTES: usize = 512;
/// Weight, term count and score cap of the expansion.
const EXPAND: f32 = 0.45;
const EXPAND_TERMS: usize = 48;
const EXPAND_CAP: f32 = 1.6;
/// Weight of a session's three best passages.
const SESSION: f32 = 0.24;
/// Score for falling inside a date window: days wide, wider, and just outside a narrow one.
const DATE: (f32, f32, f32) = (2.5, 1.0, 1.2);
/// Weight of query terms not yet covered, and what remains of it after each hit.
const COVER: (f32, f32) = (1.6, 0.2);
/// Exponent discounting passages that take more of the budget.
const THRIFT: f32 = 0.25;
/// Share of the budget held back, as a divisor.
const RESERVE: u32 = 20;
/// Match weight, in rarest terms, that satisfies any `Options::min_match`.
const ENOUGH: f32 = 6.0;
/// Distinct query terms used; later ones are ignored.
const TERMS: usize = 32;
/// Slots scanned between threshold updates; small steps raise the threshold early.
const STEP: usize = 1024;

/// A segment plus the slots deleted from it.
#[derive(Clone, Copy)]
pub struct View<'a> {
    pub seg: &'a Segment,
    pub dead: &'a [u32],
}

#[derive(Clone, Copy, Debug)]
pub struct Options<'n> {
    /// Token budget for the whole pack.
    pub budget: u32,
    /// Longest excerpt taken from one passage, in tokens.
    pub excerpt: u32,
    /// Day that relative dates in the query refer to.
    pub today: Option<i32>,
    /// One name per pair of views; when set, excerpts are labelled with their source.
    pub names: &'n [&'n str],
    /// Drops passages that match less than this share of the query, by term weight.
    /// A long query is satisfied by a fixed amount of matching.
    pub min_match: f32,
}

impl Default for Options<'_> {
    fn default() -> Self {
        Self { budget: 500, excerpt: 160, today: None, names: &[], min_match: 0.0 }
    }
}

/// One packed excerpt.
#[derive(Clone, Debug)]
pub struct Hit<'a> {
    pub view: usize,
    pub doc: &'a Doc,
    pub session: &'a str,
    pub score: f32,
    pub text: &'a str,
    /// Source prefix, such as `[notes/a.md:12] `; empty unless requested.
    pub label: String,
}

#[derive(Default, Debug)]
pub struct Pack<'a> {
    pub hits: Vec<Hit<'a>>,
    /// Tokens of the labelled excerpts joined by newlines.
    pub tokens: u32,
}

impl Pack<'_> {
    pub fn text(&self) -> String {
        self.hits.iter().map(|h| format!("{}{}", h.label, h.text)).collect::<Vec<_>>().join("\n")
    }
}

/// Names a passage's store, file and line, or the id and day of a note.
fn label(store: &str, session: &str, d: &Doc) -> String {
    if d.flags & TURN == 0 {
        let sep = if store.is_empty() { "" } else { "/" };
        return format!("[{store}{sep}{session}:{}] ", d.line);
    }
    let (y, m, day) = text::civil(d.day);
    let sep = if store.is_empty() { "" } else { " " };
    format!("[{store}{sep}#{} {y}-{m:02}-{day:02}] ", d.id)
}

/// A query term and its inverse document frequency; 0 when the term is unknown.
#[derive(Clone, Copy)]
struct Query {
    hash: u64,
    idf: f32,
}

struct Cand {
    view: u32,
    slot: u32,
    score: f32,
    thrift: f32,
    /// Bit `i` is set when the passage contains query term `i`.
    matched: u32,
}

/// Lane of an accumulator as `(score, view, slot)`.
type Lane = (u16, u32, u32);

/// Hash-to-weight sums that count each term once per seed.
#[derive(Default)]
struct Found {
    table: Vec<u32>,
    touched: Vec<u32>,
    items: Vec<(u64, f32, u32)>,
}

impl Found {
    fn clear(&mut self) {
        let cap = (SEEDS * SEED_BYTES * 2).next_power_of_two();
        if self.table.len() != cap {
            self.table.clear();
            self.table.resize(cap, 0);
        } else {
            // Zero only touched buckets instead of memsetting the entire 32 KiB table.
            for &idx in &self.touched {
                self.table[idx as usize] = 0;
            }
        }
        self.touched.clear();
        self.items.clear();
    }

    /// Ignores new terms once the table is half full.
    #[inline]
    fn add(&mut self, hash: u64, w: f32, seed: u32) {
        let mask = self.table.len() - 1;
        let mut i = (hash >> 8) as usize & mask;
        while self.table[i] != 0 {
            let it = &mut self.items[self.table[i] as usize - 1];
            if it.0 == hash {
                if it.2 != seed {
                    (it.1, it.2) = (it.1 + w, seed);
                }
                return;
            }
            i = (i + 1) & mask;
        }
        if self.items.len() * 2 < self.table.len() {
            self.items.push((hash, w, seed));
            self.table[i] = self.items.len() as u32;
            self.touched.push(i as u32);
        }
    }
}

/// Orders by saturated value, then by earlier candidate.
fn heap_key(value: f32, i: usize) -> u64 {
    let scaled = (f64::from(value) * 1e6).clamp(0.0, f64::from(u32::MAX));
    (scaled as u64) << 32 | u64::from(u32::MAX - i as u32)
}

/// Reusable query state; create one per thread.
#[derive(Default)]
pub struct Searcher {
    lx: Lexer,
    base: Vec<Acc>,
    /// All zero between uses.
    extra: Vec<Acc>,
    raw: Vec<u32>,
    top_best: Vec<Lane>,
    top_scores: Vec<u16>,
    found: Found,
    /// Query-term matches `(start, end, term)` in the passage being excerpted.
    spots: Vec<(usize, usize, usize)>,
    /// Per-byte cached token steps for overlapping excerpt windows.
    memo: Vec<u16>,
    /// Conservative score threshold carried from `expand()` into the smoothed scan.
    floor: u16,
}

fn idf(n: f32, df: u32) -> f32 {
    (1.0 + (n - df as f32 + 0.5) / (df as f32 + 0.5)).ln()
}

fn role_hashes() -> [u64; 2] {
    static ROLES: std::sync::OnceLock<[u64; 2]> = std::sync::OnceLock::new();
    *ROLES.get_or_init(|| {
        let mut lx = Lexer::new();
        [lx.hash("user").unwrap(), lx.hash("assistant").unwrap()]
    })
}

/// How well a passage's speaker fits the query, as a score multiplier.
struct Speakers {
    /// The one known speaker the query names.
    target: Option<u64>,
    /// Hashes of "user" and "assistant" when the memory holds such a dialogue.
    roles: Option<[u64; 2]>,
    cues: Cues,
}

impl Speakers {
    fn new(views: &[View], query: &str, order: &[u64]) -> Self {
        let roles = role_hashes();
        let mut owned: Vec<u64>;
        let known: &[u64] = if views.len() == 1 || (views.len() == 2 && views[1].seg.speakers().is_empty()) {
            views[0].seg.speakers()
        } else {
            owned = views.iter().flat_map(|v| v.seg.speakers()).copied().collect();
            owned.sort_unstable();
            owned.dedup();
            &owned
        };
        let mut named = known.iter().filter(|s| !roles.contains(s) && order.contains(s));
        let target = match (named.next(), named.next()) {
            (Some(&t), None) if known.len() > 1 => Some(t),
            _ => None,
        };
        let chat = roles.iter().all(|r| known.contains(r));
        Self { target, roles: chat.then_some(roles), cues: text::cues(query) }
    }

    /// `strong` marks a passage that matches the query on its own words.
    #[inline]
    fn fit(&self, v: &View, d: &Doc, strong: bool) -> f32 {
        let who = v.seg.speakers().get((d.speaker as usize).wrapping_sub(1)).copied();
        let Cues { first_person: me, asks_assistant: you } = self.cues;
        match (self.target, self.roles) {
            (Some(t), _) if who == Some(t) => 1.5,
            (Some(_), _) if strong => 0.9,
            (Some(_), _) => 0.65,
            (None, Some([user, _])) if who == Some(user) && me && !you => 1.65,
            (None, Some([_, asst])) if who == Some(asst) && you => 1.2,
            (None, Some([_, asst])) if who == Some(asst) && me => 0.4,
            _ => 1.0,
        }
    }
}

/// Retains the `k` largest lanes in place, breaking ties toward earlier entries.
fn shrink_lanes(best: &mut Vec<Lane>, scores: &mut Vec<u16>, k: usize) -> u16 {
    scores.clear();
    scores.extend(best.iter().map(|b| b.0));
    let kth = *scores.select_nth_unstable_by(k - 1, |a, b| b.cmp(a)).1;
    let mut ties = k - scores[..k].iter().filter(|&&s| s > kth).count();
    best.retain(|b| {
        let tie = b.0 == kth && ties > 0;
        ties -= tie as usize;
        b.0 > kth || tie
    });
    kth
}

/// Fills `best` with the `k` largest smoothed lanes over all views, in slot order; ties go to earlier slots.
#[allow(clippy::too_many_arguments)]
fn top_into(
    accs: &[Acc],
    views: &[View],
    near: (f32, f32),
    k: usize,
    init_theta: u16,
    raw: &mut Vec<u32>,
    best: &mut Vec<Lane>,
    scores: &mut Vec<u16>,
) {
    let q16 = |w: f32| (w * 65536.0) as u16;
    best.clear();
    if k == 0 {
        return;
    }
    if best.capacity() < 4 * k {
        best.reserve(4 * k - best.capacity());
    }
    let mut theta = init_theta;
    let (w1, w2) = (q16(near.0), q16(near.1));
    let flat = w1 == 0 && w2 == 0;
    for (vi, (acc, view)) in accs.iter().zip(views).enumerate() {
        let slots = view.seg.slots();
        let docs = view.seg.docs();
        let no_dead = view.dead.is_empty();
        for start in (0..slots).step_by(STEP) {
            raw.clear();
            acc.scan(start, STEP.min(slots - start), w1, w2, theta, raw);
            if no_dead {
                if flat {
                    // Unsmoothed positive lanes came from live postings, avoiding random `docs` loads.
                    for &x in raw.iter() {
                        let slot = start as u32 + (x & 0xffff);
                        best.push(((x >> 16) as u16, vi as u32, slot));
                    }
                } else {
                    for &x in raw.iter() {
                        let slot = start as u32 + (x & 0xffff);
                        // Non-zero base lanes are never gap slots; only check `docs` for smoothed zeros.
                        if acc.get(slot as usize) > 0 || docs[slot as usize].text_len > 0 {
                            best.push(((x >> 16) as u16, vi as u32, slot));
                        }
                    }
                }
            } else {
                for &x in raw.iter() {
                    let slot = start as u32 + (x & 0xffff);
                    if (acc.get(slot as usize) > 0 || docs[slot as usize].text_len > 0)
                        && view.dead.binary_search(&slot).is_err()
                    {
                        best.push(((x >> 16) as u16, vi as u32, slot));
                    }
                }
            }
            if best.len() > 4 * k {
                theta = shrink_lanes(best, scores, k);
            }
        }
    }
    if best.len() > k {
        shrink_lanes(best, scores, k);
    }
}

#[cfg(test)]
fn top(accs: &[Acc], views: &[View], near: (f32, f32), k: usize, raw: &mut Vec<u32>) -> Vec<Lane> {
    let (mut best, mut scores) = (Vec::new(), Vec::new());
    top_into(accs, views, near, k, 0, raw, &mut best, &mut scores);
    best
}

impl Searcher {
    pub fn new() -> Self {
        Self::default()
    }

    /// Retrieves passages for `query` and packs excerpts within the budget.
    ///
    /// `View::dead` must be sorted.
    pub fn search<'a>(&mut self, views: &[View<'a>], query: &str, opt: &Options) -> Pack<'a> {
        self.floor = 0;
        let order: Vec<u64> = self.lx.terms(query.as_bytes()).iter().map(|t| t.hash).collect();
        let n = views.iter().map(|v| v.seg.len()).sum::<usize>() as f32;
        if order.is_empty() || n == 0.0 {
            return Pack::default();
        }
        let speakers = Speakers::new(views, query, &order);
        let window = opt.today.and_then(|d| text::date_window(query, d));
        let nviews = views.len();
        let mut terms: Vec<Query> = Vec::with_capacity(order.len().min(TERMS));
        // Cached `(df, posting_off)` per `(view, term)` avoids repeating dictionary probes.
        let mut term_entries: Vec<Option<(u32, u32)>> = Vec::with_capacity(nviews * order.len().min(TERMS));
        for &hash in &order {
            if terms.len() < TERMS && !terms.iter().any(|q| q.hash == hash) {
                let mut f = 0u32;
                for v in views {
                    let e = v.seg.lookup_entry(hash);
                    if let Some((df, _)) = e {
                        f += df;
                    }
                    term_entries.push(e);
                }
                terms.push(Query { hash, idf: if f > 0 { idf(n, f) } else { 0.0 } });
            }
        }

        // Fixed-point scale at which even the largest possible smoothed sum fits a u16 lane.
        let most = terms.iter().map(|q| q.idf).sum::<f32>() * TF_MAX + EXPAND_CAP;
        let scale = (60_000.0 / (most * (1.0 + 2.0 * (NEAR.0 + NEAR.1)))).min(4000.0);
        let lane = |w: f32| (w * TF_MAX * scale * 256.0 / 255.0) as u16;
        let count = nviews.max(self.base.len());
        self.base.resize_with(count, Acc::default);
        self.extra.resize_with(count, Acc::default);
        let base_weight_sum: u32 = terms.iter().map(|q| lane(q.idf) as u32).sum();
        let base_safe = base_weight_sum <= u16::MAX as u32;
        for (vi, v) in views.iter().enumerate() {
            self.base[vi].reset(v.seg.slots());
            self.extra[vi].ensure(v.seg.slots());
            for (ti, q) in terms.iter().enumerate() {
                let w = lane(q.idf);
                if w == 0 {
                    continue;
                }
                if let Some((df, off)) = term_entries[ti * nviews + vi] {
                    for b in v.seg.postings_at(df, off) {
                        if base_safe {
                            self.base[vi].accumulate_unchecked(b.chunk, b.docs, b.imps, w);
                        } else {
                            self.base[vi].accumulate(b.chunk, b.docs, b.imps, w);
                        }
                    }
                }
            }
            v.dead.iter().for_each(|&s| self.base[vi].clear_slot(s as usize));
        }
        let expansion = self.expand(views, &terms, &speakers, n);
        let exp_weight_sum: u32 = expansion.iter().map(|(q, _)| lane(q.idf) as u32).sum();
        let exp_safe = exp_weight_sum <= u16::MAX as u32;
        const POST_PREFETCH: usize = 4;
        for (vi, v) in views.iter().enumerate() {
            if nviews == 1 {
                for ei in 0..expansion.len() {
                    if let Some(&(_, Some((_, off)))) = expansion.get(ei + POST_PREFETCH) {
                        v.seg.prefetch_post(off);
                    }
                    let (q, single_entry) = expansion[ei];
                    let w = lane(q.idf);
                    if w == 0 {
                        continue;
                    }
                    if let Some((df, off)) = single_entry {
                        for b in v.seg.postings_at(df, off) {
                            if exp_safe {
                                self.extra[vi].accumulate_unchecked(b.chunk, b.docs, b.imps, w);
                            } else {
                                self.extra[vi].accumulate(b.chunk, b.docs, b.imps, w);
                            }
                        }
                    }
                }
            } else {
                for &(q, _) in &expansion {
                    let w = lane(q.idf);
                    if w == 0 {
                        continue;
                    }
                    if let Some((df, off)) = v.seg.lookup_entry(q.hash) {
                        for b in v.seg.postings_at(df, off) {
                            if exp_safe {
                                self.extra[vi].accumulate_unchecked(b.chunk, b.docs, b.imps, w);
                            } else {
                                self.extra[vi].accumulate(b.chunk, b.docs, b.imps, w);
                            }
                        }
                    }
                }
            }
            v.dead.iter().for_each(|&s| self.extra[vi].clear_slot(s as usize));
            self.base[vi].add_capped(&mut self.extra[vi], (EXPAND_CAP * scale) as u16);
        }

        top_into(&self.base, views, NEAR, POOL, self.floor, &mut self.raw, &mut self.top_best, &mut self.top_scores);
        let max_len = 4 * opt.excerpt.clamp(4, 1 << 20);
        let inv_scale = 1.0 / scale;
        let mut cands: Vec<Cand> = self
            .top_best
            .iter()
            .filter_map(|&(s, view, slot)| {
                let len = views[view as usize].seg.docs()[slot as usize].text_len;
                if len == 0 {
                    return None;
                }
                // `THRIFT` is 0.25, so `x^-0.25 == 1 / sqrt(sqrt(x))`.
                let clamped = len.clamp(16, max_len) as f32;
                let thrift = if THRIFT == 0.25 { 1.0 / clamped.sqrt().sqrt() } else { clamped.powf(-THRIFT) };
                Some(Cand { view, slot, score: s as f32 * inv_scale, thrift, matched: 0 })
            })
            .collect();
        self.match_terms(views, &terms, &term_entries, &mut cands);
        self.rescore(views, &speakers, window, scale, &mut cands);
        if opt.min_match > 0.0 {
            // An unknown term weighs as much as the rarest known one.
            let weight = |q: &Query| if q.idf > 0.0 { q.idf } else { idf(n, 1) };
            let all: f32 = terms.iter().map(weight).sum();
            let need = (opt.min_match * all).min(ENOUGH * idf(n, 1));
            cands.retain(|c| (0..terms.len()).map(|i| (c.matched >> i & 1) as f32 * terms[i].idf).sum::<f32>() >= need);
        }
        self.pack(views, &terms, &cands, opt)
    }

    /// Weighs rare terms of the best passages, which lead to related passages.
    fn expand(&mut self, views: &[View], terms: &[Query], speakers: &Speakers, n: f32) -> Vec<(Query, Option<(u32, u32)>)> {
        top_into(&self.base, views, (0.0, 0.0), POOL, 0, &mut self.raw, &mut self.top_best, &mut self.top_scores);
        // Expansion and non-negative smoothing never lower scores, so `min - 1` is exact for strict `> theta`.
        self.floor = if self.top_best.len() == POOL {
            self.top_best.iter().map(|b| b.0).min().unwrap_or(0).saturating_sub(1)
        } else {
            0
        };
        if self.top_best.len() > 4 * SEEDS {
            shrink_lanes(&mut self.top_best, &mut self.top_scores, 4 * SEEDS);
        }
        let mut seeds: Vec<(f32, u32, u32)> = self
            .top_best
            .iter()
            .map(|&(s, vi, slot)| {
                let v = &views[vi as usize];
                (s as f32 * speakers.fit(v, &v.seg.docs()[slot as usize], true), vi, slot)
            })
            .collect();
        seeds.sort_by(|a, b| b.0.total_cmp(&a.0));
        seeds.truncate(SEEDS);
        if seeds.is_empty() {
            return vec![];
        }
        let avg = views.iter().map(|v| v.seg.total_len()).sum::<u64>() as f32 / n;
        self.found.clear();
        for (i, &(s, vi, slot)) in seeds.iter().enumerate() {
            let seg = views[vi as usize].seg;
            let body = seg.text(&seg.docs()[slot as usize]);
            let ts = self.lx.terms(&body[..body.len().min(SEED_BYTES)]);
            let w = (s / seeds[0].0).max(0.15) * (avg / ts.len().max(1) as f32).min(1.0).sqrt();
            ts.iter().for_each(|t| self.found.add(t.hash, w, i as u32));
        }
        let rare = 2..=(n * 0.06).clamp(7.0, 56.0) as u32;
        let items = &self.found.items;
        let mut out: Vec<(Query, Option<(u32, u32)>)> = Vec::with_capacity(EXPAND_TERMS * 2);
        const PREFETCH_AHEAD: usize = 8;
        if views.len() == 1 {
            let seg = views[0].seg;
            for idx in 0..items.len() {
                if idx + PREFETCH_AHEAD < items.len() {
                    seg.prefetch_dict(items[idx + PREFETCH_AHEAD].0);
                }
                let (hash, w, _) = items[idx];
                if !terms.iter().any(|q| q.hash == hash) {
                    if let Some((f, off)) = seg.lookup_entry(hash) {
                        if rare.contains(&f) {
                            out.push((Query { hash, idf: EXPAND * w * idf(n, f) / (f as f32).sqrt() }, Some((f, off))));
                        }
                    }
                }
            }
        } else {
            for idx in 0..items.len() {
                if idx + PREFETCH_AHEAD < items.len() {
                    let h = items[idx + PREFETCH_AHEAD].0;
                    for v in views {
                        v.seg.prefetch_dict(h);
                    }
                }
                let (hash, w, _) = items[idx];
                if !terms.iter().any(|q| q.hash == hash) {
                    let f: u32 = views.iter().filter_map(|v| v.seg.lookup_entry(hash)).map(|x| x.0).sum();
                    if rare.contains(&f) {
                        out.push((Query { hash, idf: EXPAND * w * idf(n, f) / (f as f32).sqrt() }, None));
                    }
                }
            }
        }
        let cmp = |a: &(Query, Option<(u32, u32)>), b: &(Query, Option<(u32, u32)>)| {
            b.0.idf.total_cmp(&a.0.idf).then(a.0.hash.cmp(&b.0.hash))
        };
        if out.len() > EXPAND_TERMS {
            out.select_nth_unstable_by(EXPAND_TERMS, cmp);
            out.truncate(EXPAND_TERMS);
        }
        out.sort_unstable_by(cmp);
        out
    }

    /// Fills `matched`. Candidates are in slot order, and `extra` serves as a slot map.
    fn match_terms(&mut self, views: &[View], terms: &[Query], entries: &[Option<(u32, u32)>], cands: &mut [Cand]) {
        let nviews = views.len();
        let chunk_of = |c: &Cand| (c.view as usize, c.slot as usize / CHUNK);
        for group in cands.chunk_by_mut(|a, b| chunk_of(a) == chunk_of(b)) {
            let (view, chunk) = chunk_of(&group[0]);
            let map = self.extra[view].scratch_chunk_mut(chunk);
            for (i, c) in group.iter().enumerate() {
                map[c.slot as usize % CHUNK] = i as u16 + 1;
            }
            for i in 0..terms.len() {
                let Some((df, off)) = entries[i * nviews + view] else { continue };
                let Some(b) = views[view].seg.postings_at(df, off).find(|b| b.chunk == chunk) else {
                    continue;
                };
                if b.docs.len() < 32 * group.len() {
                    for &d in b.docs {
                        // Damaged postings can hit lanes that are not candidates.
                        if let Some(c) = group.get_mut((map[d as usize] as usize).wrapping_sub(1)) {
                            c.matched |= 1 << i;
                        }
                    }
                } else {
                    for c in group.iter_mut() {
                        c.matched |= (b.docs.binary_search(&(c.slot as u16)).is_ok() as u32) << i;
                    }
                }
            }
            for c in group.iter() {
                map[c.slot as usize % CHUNK] = 0;
            }
        }
    }

    /// Adds session and date evidence, then weighs by speaker.
    fn rescore(&self, views: &[View], speakers: &Speakers, window: Option<Window>, scale: f32, cands: &mut [Cand]) {
        let mut last = (u32::MAX, u32::MAX, 0.0f32);
        for c in cands {
            let v = &views[c.view as usize];
            let d = &v.seg.docs()[c.slot as usize];
            let acc = &self.base[c.view as usize];
            if (last.0, last.1) != (c.view, d.sess) {
                let mut t = [0u16; 3];
                for &x in acc.slice(v.seg.session_slots(d.sess)) {
                    if x > t[2] {
                        t[2] = x;
                        t.sort_unstable_by(|a, b| b.cmp(a));
                    }
                }
                let found = t.iter().filter(|&&x| x > 0).count().max(1);
                last = (c.view, d.sess, t.iter().map(|&x| x as f32).sum::<f32>() / found as f32 / scale);
            }
            c.score += SESSION * last.2;
            if let Some(w) = window {
                if (w.from..=w.to).contains(&d.day) {
                    c.score += if w.narrow { DATE.0 } else { DATE.1 };
                } else if w.narrow && (w.from.saturating_sub(5)..=w.to.saturating_add(5)).contains(&d.day) {
                    c.score += DATE.2;
                }
            }
            c.score *= speakers.fit(v, d, acc.get(c.slot as usize) as f32 > 0.5 * scale);
        }
    }

    /// Greedy selection by score plus the value of query terms not yet covered.
    fn pack<'a>(&mut self, views: &[View<'a>], terms: &[Query], cands: &[Cand], opt: &Options) -> Pack<'a> {
        let bits = |m: u32| (0..terms.len()).filter(move |i| m >> i & 1 != 0);
        let mut left: Vec<f32> = terms.iter().map(|q| q.idf * COVER.0).collect();
        // Coverage only shrinks, so a stale key is an upper bound and lazy greedy is exact.
        let key = |i: usize, left: &[f32]| {
            let c = &cands[i];
            let value = (c.score + bits(c.matched).map(|b| left[b]).sum::<f32>()) * c.thrift;
            heap_key(value, i)
        };
        let mut heap: BinaryHeap<u64> = (0..cands.len()).map(|i| key(i, &left)).collect();
        // Counts can run slightly low, so keep a small reserve.
        let budget = opt.budget - opt.budget.div_ceil(RESERVE);
        let (mut used, mut out) = (0u32, Pack::default());
        while let Some(k) = heap.pop() {
            let i = (u32::MAX - k as u32) as usize;
            let fresh = key(i, &left);
            if heap.peek().is_some_and(|&next| fresh < next) {
                heap.push(fresh);
                continue;
            }
            let c = &cands[i];
            let v = &views[c.view as usize];
            let doc = &v.seg.docs()[c.slot as usize];
            let session = v.seg.session_name(doc.sess);
            let label = opt.names.get(c.view as usize / 2).map_or(String::new(), |n| label(n, session, doc));
            let head = fit_tokens(label.as_bytes(), u32::MAX).1 + !out.hits.is_empty() as u32;
            let limit = opt.excerpt.min(budget.saturating_sub(used + head));
            if limit == 0 {
                break;
            }
            let (text, cost) = self.excerpt(v.seg.text(doc), terms, limit);
            if text.is_empty() {
                continue;
            }
            used += head + cost;
            out.hits.push(Hit { view: c.view as usize, doc, session, score: c.score, text, label });
            bits(c.matched).for_each(|b| left[b] *= COVER.1);
        }
        out.tokens = used;
        out
    }

    /// Returns the whole text if it fits, else the window with the most query-term weight.
    fn excerpt<'a>(&mut self, text: &'a [u8], terms: &[Query], limit: u32) -> (&'a str, u32) {
        let (fit, used) = fit_tokens(text, limit);
        let mut range = (0, fit, used);
        if fit < text.len() {
            let filter = terms.iter().fold(0u64, |f, q| f | 1 << (q.hash >> 58));
            self.spots.clear();
            for t in self.lx.terms(text) {
                if filter >> (t.hash >> 58) & 1 != 0 {
                    if let Some(i) = terms.iter().position(|q| q.hash == t.hash) {
                        self.spots.push((t.pos as usize, t.end as usize, i));
                    }
                }
            }
            // Precompute suffix upper-bound bitmasks so the scan stops once no later window can beat `best`.
            let n_spots = self.spots.len();
            let mut rem_mask = 0u32;
            let mut rem_sum = 0.0f32;
            let mut suffix_max = [0.0f32; 64];
            let use_stack = n_spots <= suffix_max.len();
            let mut heap_max = if use_stack { Vec::new() } else { vec![0.0f32; n_spots] };
            let upper: &mut [f32] = if use_stack { &mut suffix_max[..n_spots] } else { &mut heap_max };
            for i in (0..n_spots).rev() {
                let q = self.spots[i].2;
                if rem_mask >> q & 1 == 0 {
                    rem_mask |= 1 << q;
                    rem_sum += terms[q].idf;
                }
                upper[i] = rem_sum;
            }
            self.memo.clear();
            self.memo.resize(text.len(), 0);
            let mut best = 0.0;
            for (i, &(from, ..)) in self.spots.iter().enumerate() {
                if best >= upper[i] {
                    break;
                }
                let (len, used) = fit_tokens_memo(&text[from..], limit, &mut self.memo[from..]);
                let (mut seen, mut sum) = (0u32, 0.0);
                for &(_, _, q) in self.spots[i..].iter().take_while(|s| s.1 <= from + len) {
                    if seen >> q & 1 == 0 {
                        seen |= 1 << q;
                        sum += terms[q].idf;
                    }
                }
                if sum > best {
                    (best, range) = (sum, (from, from + len, used));
                }
                if from + len == text.len() {
                    break; // Later windows hold a subset of this one.
                }
            }
        }
        (std::str::from_utf8(&text[range.0..range.1]).unwrap_or(""), range.2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::{build, Input};
    use crate::sys::Bytes;

    fn seg(texts: &[(&str, i32, &str)]) -> Segment {
        let v: Vec<Input> = texts
            .iter()
            .enumerate()
            .map(|(i, t)| Input { id: i as u32, session: t.0, day: t.1, line: 0, text: t.2, turn: true, tier: 0 })
            .collect();
        Segment::open(Bytes::Owned(build(&v, 0, 0).into())).unwrap()
    }

    fn ids(s: &Segment, dead: &[u32], q: &str, opt: Options) -> Vec<u32> {
        let p = Searcher::new().search(&[View { seg: s, dead }], q, &opt);
        p.hits.iter().map(|h| h.doc.id).collect()
    }

    #[test]
    fn finds_english_and_japanese() {
        let s = seg(&[
            ("a", 0, "Prod moved to the Tokyo region in December."),
            ("b", 0, "The staging environment runs in Osaka."),
            ("c", 0, "本番環境は大阪リージョンで動いている。"),
            ("d", 0, "昼食はカレーだった。"),
        ]);
        let o = Options::default();
        assert_eq!(ids(&s, &[], "What region is prod in?", o)[0], 0);
        assert_eq!(ids(&s, &[], "本番はどこで動く？", o)[0], 2);
        assert!(ids(&s, &[], "zebra", o).is_empty());
        assert!(ids(&s, &[], "", o).is_empty());
        assert!(ids(&seg(&[]), &[], "anything", o).is_empty());
    }

    #[test]
    fn deleted_passages_stay_hidden() {
        let s = seg(&[("a", 0, "alpha one"), ("a", 0, "alpha two"), ("a", 0, "alpha three")]);
        let mut got = ids(&s, &[1], "alpha", Options::default());
        got.sort_unstable();
        assert_eq!(got, [0, 2]);
    }

    #[test]
    fn budget_holds_and_long_passages_are_cut_around_the_match() {
        let filler = "filler words here ".repeat(200);
        let long = format!("{filler}the vault password rotates weekly {filler}");
        let s = seg(&[("a", 0, &long), ("b", 0, "vault is a word")]);
        for budget in [0, 1, 7, 30, 200, u32::MAX] {
            let opt = Options { budget, excerpt: 20, ..Options::default() };
            let mut se = Searcher::new();
            let p = se.search(&[View { seg: &s, dead: &[] }], "vault password", &opt);
            assert!(p.tokens <= budget);
            if budget >= 30 {
                assert!(p.hits.iter().any(|h| h.text.contains("vault password")), "{budget}");
            }
        }
    }

    #[test]
    fn dates_and_speakers_steer_ranking() {
        let s = seg(&[
            ("a", 100, "Ann: I planted roses"),
            ("b", 200, "Bob: I planted roses"),
            ("c", 0, "Cy: nothing here"),
        ]);
        let at = |today| Options { today: Some(today), ..Options::default() };
        assert_eq!(ids(&s, &[], "who planted roses 5 days ago", at(105))[0], 0);
        assert_eq!(ids(&s, &[], "who planted roses 5 days ago", at(205))[0], 1);
        assert_eq!(ids(&s, &[], "What did Bob plant?", Options::default())[0], 1);
    }

    #[test]
    fn damaged_indexes_never_panic() {
        let v: Vec<String> = (0..12).map(|i| format!("Ann: apple pie number {i} with rare{} spice", i / 2)).collect();
        let inputs: Vec<Input> =
            v.iter().map(|t| Input { id: 1, session: "s", day: 9, line: 0, text: t, turn: true, tier: 0 }).collect();
        let good = build(&inputs, 0, 0);
        let mut se = Searcher::new();
        for i in 128..good.len() {
            for flip in [0xff, 0x01] {
                let mut b = good.clone();
                b[i] ^= flip;
                // Drop the payload checksum so the search still meets malformed legacy data.
                b[116] &= !1;
                let crc = crate::sys::crc32c(&b[..124]).to_le_bytes();
                b[124..128].copy_from_slice(&crc);
                let Ok(s) = Segment::open(Bytes::Owned(b.into())) else { continue };
                for q in ["apple pie spice", "rare3 number 4 Ann"] {
                    let opt = Options { excerpt: 6, names: &["x"], ..Options::default() };
                    se.search(&[View { seg: &s, dead: &[1] }], q, &opt);
                }
            }
        }
    }

    #[test]
    fn views_merge_and_repeat_queries_are_stable() {
        let (a, b) = (seg(&[("a", 0, "kernel scheduler notes")]), seg(&[("z", 0, "scheduler kernel bug")]));
        let views = [View { seg: &a, dead: &[] }, View { seg: &b, dead: &[] }];
        let mut se = Searcher::new();
        let run = |se: &mut Searcher| {
            let p = se.search(&views, "kernel scheduler", &Options::default());
            p.hits.iter().map(|h| (h.view, h.score.to_bits())).collect::<Vec<_>>()
        };
        let first = run(&mut se);
        assert_eq!(first.len(), 2);
        se.search(&views[..1], "notes", &Options::default());
        assert_eq!(run(&mut se), first);
    }

    #[test]
    fn top_keeps_the_best_in_slot_order() {
        let texts: Vec<String> = (0..3000).map(|i| format!("x{} {}", i, "word ".repeat(1 + i % 7))).collect();
        let v: Vec<(&str, i32, &str)> = texts.iter().map(|t| ("s", 0, t.as_str())).collect();
        let s = seg(&v);
        let mut acc = Acc::default();
        acc.reset(s.slots());
        acc.add_term(&s, Lexer::new().hash("word").unwrap(), 5000);
        let got = top(&[acc], &[View { seg: &s, dead: &[] }], (0.0, 0.0), 50, &mut vec![]);
        let all: Vec<u32> = (0..3000).filter(|i| i % 7 == 6).take(50).collect();
        assert_eq!(got.iter().map(|g| g.2).collect::<Vec<_>>(), all);
    }

    #[test]
    fn extreme_scores_saturate_the_heap_key() {
        let values = [-1.0, 0.0, 1.0, 4294.0, 4295.0, 8600.0, f32::MAX, f32::INFINITY];
        let keys: Vec<u64> = values.iter().map(|&v| heap_key(v, 7)).collect();
        assert!(keys.windows(2).all(|w| w[0] <= w[1]), "{keys:?}");
        assert!(heap_key(f32::MAX, 0) > heap_key(4294.0, 0));
        assert_eq!(u32::MAX - heap_key(f32::MAX, 7) as u32, 7);
    }

    #[test]
    fn top_zero_returns_empty() {
        let s = seg(&[("s", 0, "word")]);
        let mut acc = Acc::default();
        acc.reset(s.slots());
        acc.add_term(&s, Lexer::new().hash("word").unwrap(), 5000);
        let got = top(&[acc], &[View { seg: &s, dead: &[] }], (0.0, 0.0), 0, &mut vec![]);
        assert!(got.is_empty());
    }

    #[test]
    fn floor_and_memo_match_reference_on_ties_and_multi_view() {
        let pad = "filler context words here ".repeat(15);
        let mut texts_a = Vec::new();
        let mut texts_b = Vec::new();
        for i in 0..180 {
            let sess = if i % 2 == 0 { "s0" } else { "s1" };
            let txt = if i % 9 == 0 {
                format!("{pad}alpha beta shared token {pad} alpha gamma {i}")
            } else {
                "alpha beta shared token".to_string()
            };
            texts_a.push((sess, 100 + (i % 5), txt));
        }
        for i in 0..180 {
            let sess = if i % 3 == 0 { "t0" } else { "t1" };
            let txt = if i % 7 == 0 {
                format!("{pad}日本語のアルファ shared alpha beta {pad} beta delta {i}")
            } else {
                "alpha beta shared token".to_string()
            };
            texts_b.push((sess, 100 + (i % 4), txt));
        }
        let va: Vec<(&str, i32, &str)> = texts_a.iter().map(|t| (t.0, t.1, t.2.as_str())).collect();
        let vb: Vec<(&str, i32, &str)> = texts_b.iter().map(|t| (t.0, t.1, t.2.as_str())).collect();
        let sa = seg(&va);
        let sb = seg(&vb);
        let dead_a: Vec<u32> = (0..sa.slots() as u32).step_by(17).collect();
        let dead_b: Vec<u32> = (1..sb.slots() as u32).step_by(23).collect();
        let views = [View { seg: &sa, dead: &dead_a }, View { seg: &sb, dead: &dead_b }];
        let mut se = Searcher::new();
        // Verify floor > 0 is actually exercised, then compare against floor = 0 and un-memoized `fit_tokens`.
        for q in ["alpha beta", "alpha shared gamma", "alpha beta delta"] {
            let opt = Options { budget: 240, excerpt: 24, today: Some(102), names: &["m"], ..Options::default() };
            let got = se.search(&views, q, &opt);
            let floor_used = se.floor;
            assert!(floor_used > 0, "expected warm-start floor > 0 for {q}");
            let mut ref_best = Vec::new();
            let mut ref_scores = Vec::new();
            let mut ref_raw = Vec::new();
            top_into(&se.base, &views, NEAR, POOL, 0, &mut ref_raw, &mut ref_best, &mut ref_scores);
            assert_eq!(se.top_best, ref_best, "top_best mismatch for {q} (floor={floor_used})");
            for h in &got.hits {
                let text = views[h.view].seg.text(h.doc);
                let (fit, used) = fit_tokens(text, opt.excerpt);
                assert!(fit <= text.len());
                if h.text.len() < text.len() {
                    let mut ref_se = Searcher::new();
                    let terms: Vec<Query> = ref_se
                        .lx
                        .terms(q.as_bytes())
                        .iter()
                        .map(|t| Query { hash: t.hash, idf: 1.0 })
                        .collect();
                    let (memo_txt, memo_cost) = se.excerpt(text, &terms, opt.excerpt);
                    let mut unmemo_range = (0, fit, used);
                    if fit < text.len() {
                        let mut spots = Vec::new();
                        for t in ref_se.lx.terms(text) {
                            if let Some(idx) = terms.iter().position(|qq| qq.hash == t.hash) {
                                spots.push((t.pos as usize, t.end as usize, idx));
                            }
                        }
                        let mut best = 0.0f32;
                        for (i, &(from, ..)) in spots.iter().enumerate() {
                            let (len, u) = fit_tokens(&text[from..], opt.excerpt);
                            let (mut seen, mut sum) = (0u32, 0.0f32);
                            for &(_, _, idx) in spots[i..].iter().take_while(|s| s.1 <= from + len) {
                                if seen >> idx & 1 == 0 {
                                    seen |= 1 << idx;
                                    sum += terms[idx].idf;
                                }
                            }
                            if sum > best {
                                (best, unmemo_range) = (sum, (from, from + len, u));
                            }
                            if from + len == text.len() {
                                break;
                            }
                        }
                    }
                    assert_eq!(memo_txt, std::str::from_utf8(&text[unmemo_range.0..unmemo_range.1]).unwrap_or(""));
                    assert_eq!(memo_cost, unmemo_range.2);
                }
            }
            // Empty query resets `floor` to 0.
            let _ = se.search(&views, "", &opt);
            assert_eq!(se.floor, 0);
        }
    }
}
