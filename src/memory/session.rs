//! Session-scoped KV-monotonic packing, fleeting tail decay, and stream deltas.

use crate::lex::fit_tokens;
use std::collections::{HashMap, HashSet, VecDeque};

type FactKey = (String, u64);

const MAX_TRACKED_SESSIONS: usize = 256;
const MAX_SEEN_PER_SESSION: usize = 4096;
/// Cap on identifiers returned by a single `observe`, so a dense stream cannot
/// inflate one response.
const MAX_NEW_IDENTIFIERS: usize = 64;
/// Sidecar caps; hostile or oversized ledgers are rejected wholesale.
const MAX_SIDECAR_PREFIX_BYTES: usize = 1 << 20;
const MAX_SIDECAR_ENTRIES: usize = 1 << 16;
const MAX_SIDECAR_EXCERPTS: usize = 1 << 18;
const MAX_SIDECAR_KEY_BYTES: usize = 256;

/// One scored fact candidate presented to [`SessionPacker::pack_turn`].
#[derive(Clone, Debug, PartialEq)]
pub struct SessionCandidate {
    pub fact_id: u64,
    pub text: String,
    pub score: f32,
    pub version: u32,
}

/// Scored candidate tagged with its store mount name (`""` for the main store).
#[derive(Clone, Debug, PartialEq)]
pub struct SourcedCandidate {
    pub source: String,
    pub candidate: SessionCandidate,
}

impl SourcedCandidate {
    pub fn main(candidate: SessionCandidate) -> Self {
        Self { source: String::new(), candidate }
    }

    pub fn mounted(source: impl Into<String>, candidate: SessionCandidate) -> Self {
        Self { source: source.into(), candidate }
    }
}

/// Configuration for [`SessionPacker`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SessionConfig {
    pub budget_tokens: u32,
    pub delta_budget_tokens: u32,
    pub prefix_ratio: f32,
    pub anchor_hit_threshold: u32,
    pub emission_decay: f32,
    pub max_emission_cap: u32,
    pub kv_delta: bool,
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self {
            budget_tokens: 250,
            delta_budget_tokens: 64,
            prefix_ratio: 0.55,
            anchor_hit_threshold: 2,
            emission_decay: 0.65,
            max_emission_cap: 8,
            kv_delta: true,
        }
    }
}

/// Append-only override or retraction emitted in a KV-delta tail frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VersionPatch {
    /// Mount name owning `fact_id`; empty string denotes the main store.
    pub source: String,
    pub fact_id: u64,
    /// Version serials for an in-place bump, fact ids for a supersession.
    pub old_version: u64,
    pub new_version: u64,
    pub text: String,
    pub tokens: u32,
    pub retract: bool,
}

impl VersionPatch {
    pub fn rendered(&self) -> String {
        let prefix = self.source.as_str();
        if self.retract {
            format!("[RETRACT {prefix}#s{}]", self.fact_id)
        } else {
            format!("[PATCH {prefix}#s{}->#s{}] {}", self.old_version, self.new_version, self.text)
        }
    }
}

/// An emitted fact that stopped being current, with the `(id, text)` replacing it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Retirement {
    pub fact_id: u64,
    pub successor: Option<(u64, String)>,
}

/// Retirement tagged with its store mount name (`""` for the main store).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourcedRetirement {
    pub source: String,
    pub retirement: Retirement,
}

impl SourcedRetirement {
    pub fn main(retirement: Retirement) -> Self {
        Self { source: String::new(), retirement }
    }

    pub fn mounted(source: impl Into<String>, retirement: Retirement) -> Self {
        Self { source: source.into(), retirement }
    }
}

fn excerpt_hash(text: &str) -> u64 {
    crate::memory::fnv1a_64(text.trim().as_bytes())
}

/// Appends `line` if the joined frame still fits, returning its new token count.
fn push_within(lines: &mut Vec<String>, line: &str, budget: u32) -> Option<u32> {
    let next = if lines.is_empty() { line.to_string() } else { format!("{}\n{line}", lines.join("\n")) };
    let (cut, tokens) = fit_tokens(next.as_bytes(), budget);
    (cut == next.len() && tokens <= budget).then(|| {
        lines.push(line.to_string());
        tokens
    })
}

/// Per-turn packing output from [`SessionPacker::pack_turn`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TurnPack {
    pub turn: u32,
    pub kv_prefix_text: String,
    pub tail_delta_text: String,
    pub premise_text: String,
    pub pack_text: String,
    pub prefix_tokens: u32,
    pub delta_tokens: u32,
    pub total_tokens: u32,
    pub emitted_fact_ids: Vec<u64>,
    /// `(source, fact_id)` for each entry of `emitted_fact_ids`.
    pub emitted_keys: Vec<(String, u64)>,
    pub patches: Vec<VersionPatch>,
    pub passthrough: bool,
    /// Whether the resident prefix equals the previous turn's, byte for byte.
    pub prefix_byte_identical: bool,
}

/// Protected ledger preserving frozen Turn-1 prefix invariants.
#[derive(Clone, Debug, Default)]
pub struct KvLedger {
    pinned_prefix_bytes: Vec<u8>,
    pinned_prefix_tokens: u32,
    pinned_fact_ids: Vec<u64>,
    pinned_fact_keys: Vec<FactKey>,
    /// Excerpt hashes sent per `(source, fact_id)`; empty set means unknown.
    emitted: HashMap<FactKey, HashSet<u64>>,
    previous_prefix: Option<String>,
    fact_version_serials: HashMap<FactKey, u32>,
    turn_count: u32,
    hit_counts: HashMap<FactKey, u32>,
    emission_counts: HashMap<FactKey, u32>,
    manually_pinned: HashSet<FactKey>,
    resident_lines: HashMap<FactKey, String>,
    resident_order: Vec<FactKey>,
}

impl KvLedger {
    pub fn new() -> Self {
        Self::default()
    }

    /// Marks a main-store fact ID as pinned for resident prefix inclusion.
    pub fn pin_fact(&mut self, fact_id: u64) {
        self.pin_key("", fact_id);
    }

    /// Marks a `(source, fact_id)` key as pinned for resident prefix inclusion.
    pub fn pin_key(&mut self, source: &str, fact_id: u64) {
        self.manually_pinned.insert((source.to_string(), fact_id));
    }

    pub fn is_manually_pinned(&self, fact_id: u64) -> bool {
        self.is_key_pinned("", fact_id)
    }

    pub fn is_key_pinned(&self, source: &str, fact_id: u64) -> bool {
        self.manually_pinned.contains(&(source.to_string(), fact_id))
    }

    pub fn pinned_prefix_bytes(&self) -> &[u8] {
        &self.pinned_prefix_bytes
    }

    pub fn pinned_prefix_text(&self) -> String {
        String::from_utf8_lossy(&self.pinned_prefix_bytes).into_owned()
    }

    pub fn pinned_prefix_tokens(&self) -> u32 {
        self.pinned_prefix_tokens
    }

    pub fn pinned_fact_ids(&self) -> &[u64] {
        &self.pinned_fact_ids
    }

    pub fn pinned_fact_keys(&self) -> &[(String, u64)] {
        &self.pinned_fact_keys
    }

    pub fn fact_version(&self, fact_id: u64) -> Option<u32> {
        self.key_version("", fact_id)
    }

    pub fn key_version(&self, source: &str, fact_id: u64) -> Option<u32> {
        self.fact_version_serials.get(&(source.to_string(), fact_id)).copied()
    }

    pub fn turn_count(&self) -> u32 {
        self.turn_count
    }

    pub fn hit_count(&self, fact_id: u64) -> u32 {
        self.key_hit_count("", fact_id)
    }

    pub fn key_hit_count(&self, source: &str, fact_id: u64) -> u32 {
        self.hit_counts.get(&(source.to_string(), fact_id)).copied().unwrap_or(0)
    }

    pub fn emission_count(&self, fact_id: u64) -> u32 {
        self.key_emission_count("", fact_id)
    }

    pub fn key_emission_count(&self, source: &str, fact_id: u64) -> u32 {
        self.emission_counts.get(&(source.to_string(), fact_id)).copied().unwrap_or(0)
    }

    fn was_sent(&self, key: &FactKey, text: &str) -> bool {
        self.emitted.get(key).is_some_and(|seen| seen.is_empty() || seen.contains(&excerpt_hash(text)))
    }

    fn record(&mut self, key: FactKey, text: &str, version: u32) {
        self.emitted.entry(key.clone()).or_default().insert(excerpt_hash(text));
        self.fact_version_serials.insert(key.clone(), version);
        *self.hit_counts.entry(key.clone()).or_insert(0) += 1;
        *self.emission_counts.entry(key).or_insert(0) += 1;
    }

    fn forget(&mut self, key: &FactKey) {
        self.emitted.remove(key);
        self.fact_version_serials.remove(key);
        self.resident_lines.remove(key);
        self.resident_order.retain(|r| r != key);
    }

    /// Truncates the frozen prefix to whole lines that still fit `budget`.
    ///
    /// Pinned key lists describe which facts were resident; they only order later
    /// emissions, so they are left untouched when bytes are dropped.
    fn refit_prefix(&mut self, budget: u32) {
        if self.pinned_prefix_tokens <= budget {
            return;
        }
        let text = self.pinned_prefix_text();
        let mut kept = String::new();
        let mut tokens = 0;
        for line in text.lines() {
            let previous = kept.len();
            if !kept.is_empty() {
                kept.push('\n');
            }
            kept.push_str(line);
            let (cut, fitted) = fit_tokens(kept.as_bytes(), budget);
            if cut == kept.len() && fitted <= budget {
                tokens = fitted;
            } else {
                kept.truncate(previous);
                // Stop at the first line that exceeds budget to preserve a true prefix.
                break;
            }
        }
        self.pinned_prefix_bytes = kept.into_bytes();
        self.pinned_prefix_tokens = tokens;
    }

    fn resident_prefix_text(&self, budget: u32) -> (String, u32, HashSet<FactKey>) {
        let mut buf = String::new();
        let mut rendered = HashSet::new();
        let mut tokens = 0u32;
        for key in &self.resident_order {
            let Some(text) = self.resident_lines.get(key) else { continue };
            let prev_len = buf.len();
            if prev_len > 0 {
                buf.push('\n');
            }
            buf.push_str(text);
            let (cut, tok) = fit_tokens(buf.as_bytes(), budget);
            if cut == buf.len() && tok <= budget {
                rendered.insert(key.clone());
                tokens = tok;
            } else {
                buf.truncate(prev_len);
            }
        }
        (buf, tokens, rendered)
    }
}

/// Multi-turn packer supporting frozen KV-delta prefixes and fleeting tails.
#[derive(Clone, Debug)]
pub struct SessionPacker {
    config: SessionConfig,
    ledger: KvLedger,
}

impl SessionPacker {
    pub fn new(config: SessionConfig) -> Self {
        Self { config, ledger: KvLedger::new() }
    }

    pub(crate) fn snapshot(&self) -> crate::json::Json {
        use crate::json::Json;
        let main_ids = self.emitted_ids();
        let all_keys = self.emitted_keys();
        let mut excerpts: Vec<(u64, u64)> = self
            .ledger
            .emitted
            .iter()
            .filter(|((src, _), _)| src.is_empty())
            .flat_map(|((_, id), seen)| seen.iter().map(move |&h| (*id, h)))
            .collect();
        excerpts.sort_unstable();
        let excerpts = Json::Arr(
            excerpts
                .iter()
                .map(|&(id, h)| Json::Arr(vec![id.to_string().into(), h.to_string().into()]))
                .collect(),
        );
        let mut excerpt_keys: Vec<(&str, u64, u64)> = self
            .ledger
            .emitted
            .iter()
            .flat_map(|((src, id), seen)| seen.iter().map(move |&h| (src.as_str(), *id, h)))
            .collect();
        excerpt_keys.sort_unstable();
        let excerpt_keys = Json::Arr(
            excerpt_keys
                .iter()
                .map(|&(src, id, h)| Json::Arr(vec![src.into(), id.to_string().into(), h.to_string().into()]))
                .collect(),
        );
        let encode_ids = |v: &[u64]| Json::Arr(v.iter().map(|id| id.to_string().into()).collect());
        let encode_keys = |v: &[FactKey]| {
            Json::Arr(
                v.iter()
                    .map(|(src, id)| Json::Arr(vec![src.as_str().into(), id.to_string().into()]))
                    .collect(),
            )
        };
        let mut versions: Vec<(&str, u64, u32)> = self
            .ledger
            .fact_version_serials
            .iter()
            .map(|((src, id), &version)| (src.as_str(), *id, version))
            .collect();
        versions.sort_unstable();
        let versions = Json::Arr(
            versions
                .iter()
                .map(|&(src, id, version)| {
                    Json::Arr(vec![src.into(), id.to_string().into(), version.to_string().into()])
                })
                .collect(),
        );
        crate::obj! {
            "prefix" => self.ledger.pinned_prefix_text(),
            "pinned" => encode_ids(&self.ledger.pinned_fact_ids),
            "pinned_keys" => encode_keys(&self.ledger.pinned_fact_keys),
            "emitted" => encode_ids(&main_ids),
            "emitted_keys" => encode_keys(&all_keys),
            "excerpts" => excerpts,
            "excerpt_keys" => excerpt_keys,
            "versions" => versions,
            "turn" => self.ledger.turn_count as u64
        }
    }

    /// Restores a sidecar ledger, rejecting oversized or malformed input.
    pub(crate) fn restore(j: &crate::json::Json) -> Option<Self> {
        use crate::json::Json;
        let list = |key: &str, cap: usize| -> Option<&[Json]> {
            let rows = j.get(key)?.arr()?;
            (rows.len() <= cap).then_some(rows)
        };
        let ids = |key: &str| -> Option<Vec<u64>> {
            list(key, MAX_SIDECAR_ENTRIES)?.iter().map(Json::parse_fact_id).collect()
        };
        let keys = |key: &str| -> Option<Vec<FactKey>> {
            let mut out = Vec::new();
            for row in list(key, MAX_SIDECAR_ENTRIES)? {
                let row = row.arr().filter(|r| r.len() == 2)?;
                let source = row[0].str()?;
                if source.len() > MAX_SIDECAR_KEY_BYTES {
                    return None;
                }
                out.push((source.to_string(), row[1].parse_fact_id()?));
            }
            Some(out)
        };
        let pairs = |key: &str| -> Option<Vec<(FactKey, u64)>> {
            let mut out = Vec::new();
            for row in list(key, MAX_SIDECAR_ENTRIES)? {
                let row = row.arr().filter(|r| r.len() == 3)?;
                let source = row[0].str()?;
                if source.len() > MAX_SIDECAR_KEY_BYTES {
                    return None;
                }
                out.push(((source.to_string(), row[1].parse_fact_id()?), row[2].parse_fact_id()?));
            }
            Some(out)
        };

        let prefix = j.get("prefix")?.str()?;
        if prefix.len() > MAX_SIDECAR_PREFIX_BYTES {
            return None;
        }
        let mut packer = Self::new(SessionConfig::default());
        let ledger = &mut packer.ledger;
        ledger.pinned_prefix_bytes = prefix.as_bytes().to_vec();
        ledger.pinned_prefix_tokens = fit_tokens(&ledger.pinned_prefix_bytes, u32::MAX).1;
        ledger.pinned_fact_ids = ids("pinned")?;
        ledger.pinned_fact_keys = match j.get("pinned_keys") {
            Some(_) => keys("pinned_keys")?,
            None => ledger.pinned_fact_ids.iter().map(|&id| (String::new(), id)).collect(),
        };
        ledger.turn_count = j.get("turn")?.u32()?;
        let restored_keys = match j.get("emitted_keys") {
            Some(_) => keys("emitted_keys")?,
            None => ids("emitted").unwrap_or_default().into_iter().map(|id| (String::new(), id)).collect(),
        };
        for key in restored_keys {
            ledger.emitted.entry(key.clone()).or_default();
            ledger.fact_version_serials.entry(key).or_insert(1);
        }
        // Older sidecars carry no version serials; `1` above is the safe default.
        if j.get("versions").is_some() {
            for (key, version) in pairs("versions")? {
                ledger.fact_version_serials.insert(key, u32::try_from(version).ok()?);
            }
        }
        if let Some(rows) = j.get("excerpt_keys").and_then(Json::arr) {
            if rows.len() > MAX_SIDECAR_EXCERPTS {
                return None;
            }
            for row in rows {
                let row = row.arr().filter(|r| r.len() == 3)?;
                let source = row[0].str()?;
                if source.len() > MAX_SIDECAR_KEY_BYTES {
                    return None;
                }
                let key = (source.to_string(), row[1].parse_fact_id()?);
                ledger.emitted.entry(key).or_default().insert(row[2].parse_fact_id()?);
            }
        } else if let Some(rows) = j.get("excerpts").and_then(Json::arr) {
            // Older ledgers lack excerpt hashes and source tags.
            if rows.len() > MAX_SIDECAR_EXCERPTS {
                return None;
            }
            for row in rows {
                let row = row.arr().filter(|r| r.len() == 2)?;
                let key = (String::new(), row[0].parse_fact_id()?);
                ledger.emitted.entry(key).or_default().insert(row[1].parse_fact_id()?);
            }
        }
        ledger.previous_prefix = Some(ledger.pinned_prefix_text());
        Some(packer)
    }

    /// Returns all tracked `(source, fact_id)` keys, sorted and deduplicated.
    pub fn emitted_keys(&self) -> Vec<(String, u64)> {
        let mut keys: Vec<FactKey> = self
            .ledger
            .emitted
            .keys()
            .chain(self.ledger.resident_lines.keys())
            .cloned()
            .collect();
        keys.sort();
        keys.dedup();
        keys
    }

    /// Returns tracked main-store (`source == ""`) fact IDs, sorted and deduplicated.
    pub(crate) fn emitted_ids(&self) -> Vec<u64> {
        let mut ids: Vec<u64> = self
            .ledger
            .emitted
            .keys()
            .chain(self.ledger.resident_lines.keys())
            .filter(|(src, _)| src.is_empty())
            .map(|&(_, id)| id)
            .collect();
        ids.sort_unstable();
        ids.dedup();
        ids
    }

    pub(crate) fn configure(&mut self, config: SessionConfig) {
        self.config = config;
    }

    pub fn ledger(&self) -> &KvLedger {
        &self.ledger
    }

    pub fn pin_fact(&mut self, fact_id: u64) {
        self.ledger.pin_fact(fact_id);
    }

    pub fn pin_key(&mut self, source: &str, fact_id: u64) {
        self.ledger.pin_key(source, fact_id);
    }

    /// Packs one conversational turn and updates the session ledger.
    pub fn pack_turn(&mut self, query: &str, candidates: &[SessionCandidate]) -> TurnPack {
        self.pack_turn_with(query, candidates, &[])
    }

    /// Packs one turn, first retracting emitted facts that are no longer current.
    pub fn pack_turn_with(
        &mut self,
        query: &str,
        candidates: &[SessionCandidate],
        retired: &[Retirement],
    ) -> TurnPack {
        let sc: Vec<SourcedCandidate> = candidates.iter().cloned().map(SourcedCandidate::main).collect();
        let sr: Vec<SourcedRetirement> = retired.iter().cloned().map(SourcedRetirement::main).collect();
        self.pack_turn_sourced(query, &sc, &sr)
    }

    /// Packs one turn with explicit store mount names for candidates and retirements.
    pub fn pack_turn_sourced(
        &mut self,
        _query: &str,
        candidates: &[SourcedCandidate],
        retired: &[SourcedRetirement],
    ) -> TurnPack {
        self.ledger.turn_count = self.ledger.turn_count.saturating_add(1);
        let mut pack = if self.config.kv_delta {
            self.pack_kv_delta(candidates, retired)
        } else {
            // The full premise is resent, so eviction is the whole retraction.
            for r in retired {
                self.ledger.forget(&(r.source.clone(), r.retirement.fact_id));
            }
            self.pack_resident_and_tail(candidates)
        };
        pack.prefix_byte_identical = self.ledger.previous_prefix.as_ref() == Some(&pack.kv_prefix_text);
        self.ledger.previous_prefix = Some(pack.kv_prefix_text.clone());
        pack
    }

    /// Emits patches for retired facts; those over budget stay pending.
    fn retract(
        &mut self,
        retired: &[SourcedRetirement],
        lines: &mut Vec<String>,
        patches: &mut Vec<VersionPatch>,
        tokens: &mut u32,
    ) {
        let budget = self.config.delta_budget_tokens;
        for sr in retired {
            let r = &sr.retirement;
            let retraction = VersionPatch {
                source: sr.source.clone(),
                fact_id: r.fact_id,
                old_version: r.fact_id,
                new_version: r.fact_id,
                text: String::new(),
                tokens: 0,
                retract: true,
            };
            let replacement = r.successor.as_ref().map(|(new, text)| VersionPatch {
                new_version: *new,
                text: text.trim().to_string(),
                retract: false,
                ..retraction.clone()
            });
            // A replacement too long for the frame still has to retract the old fact.
            for mut patch in replacement.into_iter().chain([retraction.clone()]) {
                let line = patch.rendered();
                let Some(total) = push_within(lines, &line, budget) else { continue };
                patch.tokens = fit_tokens(line.as_bytes(), u32::MAX).1;
                *tokens = total;
                self.ledger.forget(&(sr.source.clone(), r.fact_id));
                if !patch.retract {
                    self.ledger.record((sr.source.clone(), patch.new_version), &patch.text, 1);
                }
                patches.push(patch);
                break;
            }
        }
    }

    fn pack_kv_delta(&mut self, candidates: &[SourcedCandidate], retired: &[SourcedRetirement]) -> TurnPack {
        let turn = self.ledger.turn_count;
        if turn == 1 {
            let mut ordered: Vec<&SourcedCandidate> = candidates
                .iter()
                .filter(|c| c.candidate.score > 0.0 && c.candidate.score.is_finite())
                .collect();
            ordered.sort_by(|a, b| {
                self.ledger
                    .is_key_pinned(&b.source, b.candidate.fact_id)
                    .cmp(&self.ledger.is_key_pinned(&a.source, a.candidate.fact_id))
                    .then_with(|| b.candidate.score.total_cmp(&a.candidate.score))
                    .then_with(|| a.source.cmp(&b.source))
                    .then_with(|| a.candidate.fact_id.cmp(&b.candidate.fact_id))
            });

            let mut prefix_text = String::new();
            let mut emitted = Vec::new();
            let mut keys = Vec::new();
            let mut pinned_keys = Vec::new();
            let mut pinned_main = Vec::new();
            let mut prefix_tokens = 0u32;
            for sc in ordered {
                let c = &sc.candidate;
                let text = c.text.trim();
                if text.is_empty() {
                    continue;
                }
                let prev_len = prefix_text.len();
                if prev_len > 0 {
                    prefix_text.push('\n');
                }
                prefix_text.push_str(text);
                let (cut, tok) = fit_tokens(prefix_text.as_bytes(), self.config.budget_tokens);
                if cut != prefix_text.len() || tok > self.config.budget_tokens {
                    prefix_text.truncate(prev_len);
                    continue;
                }
                emitted.push(c.fact_id);
                keys.push((sc.source.clone(), c.fact_id));
                if sc.source.is_empty() {
                    pinned_main.push(c.fact_id);
                }
                pinned_keys.push((sc.source.clone(), c.fact_id));
                prefix_tokens = tok;
                self.ledger.record((sc.source.clone(), c.fact_id), text, c.version);
            }

            // Freeze Turn-1 bytes permanently; Turn >= 2 never mutates this buffer.
            self.ledger.pinned_prefix_bytes = prefix_text.as_bytes().to_vec();
            self.ledger.pinned_prefix_tokens = prefix_tokens;
            self.ledger.pinned_fact_ids = pinned_main;
            self.ledger.pinned_fact_keys = pinned_keys;

            let passthrough = prefix_text.is_empty();
            return TurnPack {
                turn,
                kv_prefix_text: prefix_text.clone(),
                tail_delta_text: String::new(),
                premise_text: prefix_text.clone(),
                pack_text: prefix_text,
                prefix_tokens,
                delta_tokens: 0,
                total_tokens: prefix_tokens,
                emitted_fact_ids: emitted,
                emitted_keys: keys,
                patches: Vec::new(),
                passthrough,
                prefix_byte_identical: false,
            };
        }

        let mut lines = Vec::new();
        let mut patches = Vec::new();
        let mut delta_tokens = 0u32;
        // A budget that shrank below the frozen prefix must still bound it.
        self.ledger.refit_prefix(self.config.budget_tokens);
        self.retract(retired, &mut lines, &mut patches, &mut delta_tokens);
        let mut emitted: Vec<u64> = patches.iter().filter(|p| !p.retract).map(|p| p.new_version).collect();
        let mut keys: Vec<FactKey> =
            patches.iter().filter(|p| !p.retract).map(|p| (p.source.clone(), p.new_version)).collect();

        // Turn >= 2: emit only version patches and unseen excerpts within delta budget.
        type DeltaItem = (u8, bool, f32, String, u64, String, Option<VersionPatch>);
        let mut items: Vec<DeltaItem> = Vec::new();
        for sc in candidates {
            let c = &sc.candidate;
            if !c.score.is_finite() || c.score <= 0.0 {
                continue;
            }
            let text = c.text.trim();
            if text.is_empty()
                || retired.iter().any(|r| r.source == sc.source && r.retirement.fact_id == c.fact_id)
            {
                continue;
            }
            let key = (sc.source.clone(), c.fact_id);
            if let Some(&old_ver) = self.ledger.fact_version_serials.get(&key) {
                if c.version > old_ver {
                    let rendered = format!("[PATCH {}#s{old_ver}->#s{}] {text}", sc.source, c.version);
                    let tok = fit_tokens(rendered.as_bytes(), u32::MAX).1;
                    items.push((
                        0,
                        self.ledger.is_key_pinned(&sc.source, c.fact_id),
                        c.score,
                        sc.source.clone(),
                        c.fact_id,
                        rendered,
                        Some(VersionPatch {
                            source: sc.source.clone(),
                            fact_id: c.fact_id,
                            old_version: old_ver.into(),
                            new_version: c.version.into(),
                            text: text.to_string(),
                            tokens: tok,
                            retract: false,
                        }),
                    ));
                    continue;
                }
            }
            if !self.ledger.was_sent(&key, text) {
                items.push((
                    1,
                    self.ledger.is_key_pinned(&sc.source, c.fact_id),
                    c.score,
                    sc.source.clone(),
                    c.fact_id,
                    text.to_string(),
                    None,
                ));
            }
        }
        items.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| b.2.total_cmp(&a.2))
                .then_with(|| a.3.cmp(&b.3))
                .then_with(|| a.4.cmp(&b.4))
        });

        for (_, _, _, source, fact_id, rendered, patch) in items {
            let Some(tok) = push_within(&mut lines, &rendered, self.config.delta_budget_tokens) else {
                continue;
            };
            delta_tokens = tok;
            emitted.push(fact_id);
            keys.push((source.clone(), fact_id));
            let Some(sc) = candidates.iter().find(|sc| sc.source == source && sc.candidate.fact_id == fact_id) else {
                continue;
            };
            self.ledger.record((source, fact_id), &sc.candidate.text, sc.candidate.version);
            patches.extend(patch);
        }

        let tail_delta_text = lines.join("\n");
        let kv_prefix_text = self.ledger.pinned_prefix_text();
        let passthrough = tail_delta_text.is_empty();
        TurnPack {
            turn,
            kv_prefix_text,
            tail_delta_text: tail_delta_text.clone(),
            premise_text: tail_delta_text.clone(),
            pack_text: tail_delta_text,
            prefix_tokens: self.ledger.pinned_prefix_tokens,
            delta_tokens,
            total_tokens: delta_tokens,
            emitted_fact_ids: emitted,
            emitted_keys: keys,
            patches,
            passthrough,
            prefix_byte_identical: false,
        }
    }

    fn pack_resident_and_tail(&mut self, candidates: &[SourcedCandidate]) -> TurnPack {
        let turn = self.ledger.turn_count;
        let matched: Vec<&SourcedCandidate> = candidates
            .iter()
            .filter(|sc| sc.candidate.score.is_finite() && sc.candidate.score > 0.0)
            .collect();

        let resident_budget = ((self.config.budget_tokens as f32) * self.config.prefix_ratio.clamp(0.0, 1.0))
            .round() as u32;

        if matched.is_empty() {
            // Preserve the internal resident prefix across unmatched turns.
            let (kv_prefix_text, prefix_tokens, _) = self.ledger.resident_prefix_text(resident_budget);
            return TurnPack {
                turn,
                kv_prefix_text,
                tail_delta_text: String::new(),
                premise_text: String::new(),
                pack_text: String::new(),
                prefix_tokens,
                delta_tokens: 0,
                total_tokens: 0,
                emitted_fact_ids: Vec::new(),
                emitted_keys: Vec::new(),
                patches: Vec::new(),
                passthrough: true,
                prefix_byte_identical: false,
            };
        }

        for sc in &matched {
            let c = &sc.candidate;
            let key = (sc.source.clone(), c.fact_id);
            let hit_count = {
                let hits = self.ledger.hit_counts.entry(key.clone()).or_insert(0);
                *hits = hits.saturating_add(1);
                *hits
            };
            let promote = self.ledger.is_key_pinned(&sc.source, c.fact_id)
                || hit_count >= self.config.anchor_hit_threshold;
            if promote && !self.ledger.resident_lines.contains_key(&key) {
                self.ledger.resident_lines.insert(key.clone(), c.text.trim().to_string());
                self.ledger.resident_order.push(key);
            } else if promote {
                self.ledger.resident_lines.insert(key, c.text.trim().to_string());
            }
        }

        // Exclude only facts actually rendered inside resident_prefix so oversized promotions stay visible in tail.
        let (resident_text, prefix_tokens, rendered_resident) = self.ledger.resident_prefix_text(resident_budget);

        let mut tail_cands: Vec<(&SourcedCandidate, f32)> = matched
            .iter()
            .filter(|sc| !rendered_resident.contains(&(sc.source.clone(), sc.candidate.fact_id)))
            .map(|&sc| {
                let em = self
                    .ledger
                    .key_emission_count(&sc.source, sc.candidate.fact_id)
                    .min(self.config.max_emission_cap) as i32;
                let weight = self.config.emission_decay.powi(em);
                (sc, sc.candidate.score * weight)
            })
            .collect();
        tail_cands.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| a.0.source.cmp(&b.0.source))
                .then_with(|| a.0.candidate.fact_id.cmp(&b.0.candidate.fact_id))
        });

        let mut tail_lines = Vec::new();
        let mut emitted = Vec::new();
        let mut keys = Vec::new();
        let mut total_tokens = prefix_tokens;
        for (sc, _) in tail_cands {
            let c = &sc.candidate;
            let text = c.text.trim();
            if text.is_empty() {
                continue;
            }
            let next_tail = if tail_lines.is_empty() {
                text.to_string()
            } else {
                format!("{}\n{text}", tail_lines.join("\n"))
            };
            let full = if resident_text.is_empty() {
                next_tail.clone()
            } else {
                format!("{resident_text}\n{next_tail}")
            };
            let (cut, tok) = fit_tokens(full.as_bytes(), self.config.budget_tokens);
            if cut != full.len() || tok > self.config.budget_tokens {
                continue;
            }
            tail_lines.push(text.to_string());
            emitted.push(c.fact_id);
            keys.push((sc.source.clone(), c.fact_id));
            total_tokens = tok;
            let key = (sc.source.clone(), c.fact_id);
            self.ledger.emitted.entry(key.clone()).or_default().insert(excerpt_hash(text));
            *self.ledger.emission_counts.entry(key).or_insert(0) += 1;
        }

        let tail_text = tail_lines.join("\n");
        let premise_text = if resident_text.is_empty() {
            tail_text.clone()
        } else if tail_text.is_empty() {
            resident_text.clone()
        } else {
            format!("{resident_text}\n{tail_text}")
        };
        let delta_tokens = if tail_text.is_empty() {
            0
        } else {
            fit_tokens(tail_text.as_bytes(), u32::MAX).1
        };
        let passthrough = premise_text.is_empty();

        TurnPack {
            turn,
            kv_prefix_text: resident_text,
            tail_delta_text: tail_text,
            premise_text: premise_text.clone(),
            pack_text: premise_text,
            prefix_tokens,
            delta_tokens,
            total_tokens,
            emitted_fact_ids: emitted,
            emitted_keys: keys,
            patches: Vec::new(),
            passthrough,
            prefix_byte_identical: false,
        }
    }
}

/// Output of [`PreconsciousTracker::observe`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PreconsciousDelta {
    pub triggered: bool,
    pub passthrough: bool,
    pub new_identifiers: Vec<String>,
    pub delta_premise: String,
    pub delta_tokens: u32,
}

#[derive(Clone, Debug, Default)]
struct SessionSeen {
    set: HashSet<String>,
    order: VecDeque<String>,
}

impl SessionSeen {
    fn insert(&mut self, id: String) -> bool {
        if self.set.contains(&id) {
            return false;
        }
        if self.order.len() >= MAX_SEEN_PER_SESSION {
            if let Some(oldest) = self.order.pop_front() {
                self.set.remove(&oldest);
            }
        }
        self.set.insert(id.clone());
        self.order.push_back(id);
        true
    }

    fn len(&self) -> usize {
        self.set.len()
    }
}

/// Pure deterministic tracker emitting newly surfaced identifiers per session.
#[derive(Clone, Debug)]
pub struct PreconsciousTracker {
    seen_by_session: HashMap<String, SessionSeen>,
    session_order: VecDeque<String>,
    max_delta_tokens: u32,
}

impl Default for PreconsciousTracker {
    fn default() -> Self {
        Self::new(64)
    }
}

impl PreconsciousTracker {
    pub fn new(max_delta_tokens: u32) -> Self {
        Self {
            seen_by_session: HashMap::new(),
            session_order: VecDeque::new(),
            max_delta_tokens,
        }
    }

    pub fn reset_session(&mut self, session_id: &str) {
        if self.seen_by_session.remove(session_id).is_some() {
            self.session_order.retain(|s| s != session_id);
        }
    }

    pub fn tracked_sessions(&self) -> usize {
        self.seen_by_session.len()
    }

    pub fn seen_count(&self, session_id: &str) -> usize {
        self.seen_by_session.get(session_id).map_or(0, SessionSeen::len)
    }

    /// Detects identifiers unseen in `session_id` and formats a bounded delta.
    pub fn observe(
        &mut self,
        session_id: &str,
        stream_text: &str,
        task_context: Option<&str>,
    ) -> PreconsciousDelta {
        let mut extracted = extract_identifiers(stream_text);
        if let Some(ctx) = task_context {
            for id in extract_identifiers(ctx) {
                if !extracted.contains(&id) {
                    extracted.push(id);
                }
            }
        }

        if !self.seen_by_session.contains_key(session_id) {
            if self.session_order.len() >= MAX_TRACKED_SESSIONS {
                if let Some(oldest) = self.session_order.pop_front() {
                    self.seen_by_session.remove(&oldest);
                }
            }
            self.session_order.push_back(session_id.to_string());
            self.seen_by_session.insert(session_id.to_string(), SessionSeen::default());
        }
        let Some(seen) = self.seen_by_session.get_mut(session_id) else {
            return PreconsciousDelta { passthrough: true, ..Default::default() };
        };
        let mut new_identifiers = Vec::new();
        for id in extracted {
            if new_identifiers.len() == MAX_NEW_IDENTIFIERS {
                // Leave the rest unseen; later turns report them.
                break;
            }
            if seen.insert(id.clone()) {
                new_identifiers.push(id);
            }
        }

        if new_identifiers.is_empty() {
            return PreconsciousDelta {
                triggered: false,
                passthrough: true,
                new_identifiers,
                delta_premise: String::new(),
                delta_tokens: 0,
            };
        }

        let joined = new_identifiers.join(" ");
        let (cut, delta_tokens) = fit_tokens(joined.as_bytes(), self.max_delta_tokens);
        let delta_premise = joined[..cut].trim_end().to_string();

        PreconsciousDelta {
            triggered: true,
            passthrough: false,
            new_identifiers,
            delta_premise,
            delta_tokens,
        }
    }
}

fn extract_identifiers(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let mut buf = String::new();
    let flush = |buf: &mut String, out: &mut Vec<String>, seen: &mut HashSet<String>| {
        let tok = buf.trim_matches(|c: char| matches!(c, '.' | ':' | '/' | '_'));
        if is_salient_identifier(tok) && seen.insert(tok.to_string()) {
            out.push(tok.to_string());
        }
        buf.clear();
    };

    for c in text.chars() {
        if c.is_ascii_alphanumeric() || matches!(c, '_' | ':' | '/' | '.') {
            buf.push(c);
        } else {
            flush(&mut buf, &mut out, &mut seen);
        }
    }
    flush(&mut buf, &mut out, &mut seen);
    out
}

fn is_salient_identifier(tok: &str) -> bool {
    if tok.len() < 3 {
        return false;
    }
    const STOP: &[&str] = &[
        "the", "and", "for", "with", "from", "that", "this", "not", "are", "was", "have",
        "let", "mut", "pub", "const", "struct", "enum", "impl", "return", "true", "false",
        "none", "some", "self", "crate", "use", "mod", "match", "else", "while", "loop",
    ];
    if STOP.contains(&tok.to_ascii_lowercase().as_str()) {
        return false;
    }
    let has_upper = tok.chars().any(|c| c.is_ascii_uppercase());
    let has_digit = tok.chars().any(|c| c.is_ascii_digit());
    let has_sep = tok.contains('_') || tok.contains(':') || tok.contains('/') || tok.contains('.');
    has_upper || has_digit || has_sep
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::Json;

    fn cand(id: u64, text: &str, score: f32, version: u32) -> SessionCandidate {
        SessionCandidate { fact_id: id, text: text.into(), score, version }
    }

    #[test]
    fn kv_delta_turn1_prefix_is_immutable_and_emits_patch() {
        let cfg = SessionConfig { budget_tokens: 80, delta_budget_tokens: 32, kv_delta: true, ..Default::default() };
        let mut packer = SessionPacker::new(cfg);

        let t1 = packer.pack_turn("init", &[
            cand(1, "api_port is 8080", 2.0, 1),
            cand(2, "cache_ttl is 60s", 1.5, 1),
        ]);
        assert_eq!(t1.turn, 1);
        assert_eq!(t1.pack_text, t1.kv_prefix_text);
        assert!(t1.tail_delta_text.is_empty());
        let frozen = packer.ledger().pinned_prefix_bytes().to_vec();

        // Turn 2: unchanged facts emit empty delta; prefix stays byte-identical.
        let t2 = packer.pack_turn("same", &[
            cand(1, "api_port is 8080", 2.0, 1),
            cand(2, "cache_ttl is 60s", 1.5, 1),
        ]);
        assert!(t2.passthrough);
        assert!(t2.tail_delta_text.is_empty());
        assert_eq!(packer.ledger().pinned_prefix_bytes(), frozen.as_slice());

        // Turn 3: version bump emits [PATCH #s1->#s2] and unseen fact without altering prefix.
        let t3 = packer.pack_turn("update", &[
            cand(1, "api_port is 9090", 2.0, 2),
            cand(3, "region is ap-northeast-1", 1.2, 1),
        ]);
        assert!(!t3.passthrough);
        assert_eq!(t3.pack_text, t3.tail_delta_text);
        assert!(t3.tail_delta_text.contains("[PATCH #s1->#s2]"));
        assert_eq!(t3.patches.len(), 1);
        assert!(t3.delta_tokens <= cfg.delta_budget_tokens);
        assert_eq!(packer.ledger().pinned_prefix_bytes(), frozen.as_slice());
        assert_eq!(t3.kv_prefix_text, t1.kv_prefix_text);
    }

    #[test]
    fn kv_delta_respects_delta_budget_cap() {
        let cfg = SessionConfig { budget_tokens: 60, delta_budget_tokens: 14, kv_delta: true, ..Default::default() };
        let mut packer = SessionPacker::new(cfg);
        packer.pack_turn("t1", &[cand(1, "seed fact alpha", 1.0, 1)]);
        let t2 = packer.pack_turn("t2", &[
            cand(2, "first long unseen delta statement with extra words", 2.0, 1),
            cand(3, "second long unseen delta statement with extra words", 1.9, 1),
            cand(4, "third short fact", 1.5, 1),
        ]);
        let actual = fit_tokens(t2.tail_delta_text.as_bytes(), u32::MAX).1;
        assert_eq!(t2.delta_tokens, actual);
        assert!(t2.delta_tokens <= cfg.delta_budget_tokens);
    }

    #[test]
    fn kv_delta_patches_retired_facts_once() {
        let mut packer = SessionPacker::new(SessionConfig::default());
        packer.pack_turn("t1", &[cand(1, "api_port is 8080", 2.0, 1), cand(2, "ttl is 60s", 1.0, 1)]);
        let retired = [
            Retirement { fact_id: 1, successor: Some((3, "api_port is 9090".into())) },
            Retirement { fact_id: 2, successor: None },
        ];
        let t2 = packer.pack_turn_with("t2", &[cand(3, "api_port is 9090", 2.0, 1)], &retired);
        assert_eq!(t2.tail_delta_text, "[PATCH #s1->#s3] api_port is 9090\n[RETRACT #s2]");
        assert_eq!((t2.patches.len(), t2.emitted_fact_ids.as_slice()), (2, &[3u64][..]));
        assert!(t2.prefix_byte_identical);
        assert_eq!(packer.emitted_ids(), [3]);
    }

    #[test]
    fn kv_delta_emits_a_new_excerpt_of_a_sent_fact() {
        let mut packer = SessionPacker::new(SessionConfig::default());
        packer.pack_turn("t1", &[cand(1, "the first excerpt", 1.0, 1)]);
        let t2 = packer.pack_turn("t2", &[cand(1, "a second excerpt", 1.0, 1)]);
        assert_eq!(t2.tail_delta_text, "a second excerpt");
        assert!(t2.patches.is_empty());
        let restored = &mut SessionPacker::restore(&packer.snapshot()).unwrap();
        let t3 = restored.pack_turn("t3", &[cand(1, "the first excerpt", 1.0, 1), cand(1, "a second excerpt", 1.0, 1)]);
        assert!(t3.passthrough);
    }

    #[test]
    fn non_kv_delta_promotes_anchors_and_preserves_on_passthrough() {
        let cfg = SessionConfig {
            budget_tokens: 60,
            prefix_ratio: 0.55,
            anchor_hit_threshold: 2,
            kv_delta: false,
            ..Default::default()
        };
        let mut packer = SessionPacker::new(cfg);
        packer.pack_turn("t1", &[cand(10, "anchor fact one", 2.0, 1)]);
        let t2 = packer.pack_turn("t2", &[cand(10, "anchor fact one", 2.0, 1)]);
        assert!(t2.kv_prefix_text.contains("anchor fact one"));

        let t3 = packer.pack_turn("unmatched", &[]);
        assert!(t3.passthrough);
        assert!(t3.premise_text.is_empty());
        assert!(t3.pack_text.is_empty());
        assert_eq!(t3.total_tokens, 0);
        assert!(t3.kv_prefix_text.contains("anchor fact one"));
    }

    #[test]
    fn preconscious_tracker_deduplicates_per_session() {
        let mut tracker = PreconsciousTracker::new(32);
        let d1 = tracker.observe("s1", "calling getUserById in src/user.rs", None);
        assert!(d1.triggered);
        assert!(!d1.passthrough);
        assert!(d1.new_identifiers.iter().any(|s| s == "getUserById"));

        let d2 = tracker.observe("s1", "still calling getUserById in src/user.rs", None);
        assert!(!d2.triggered);
        assert!(d2.passthrough);
        assert!(d2.new_identifiers.is_empty());

        let d3 = tracker.observe("s2", "calling getUserById", Some("error E0382"));
        assert!(d3.triggered);
        assert!(d3.new_identifiers.iter().any(|s| s == "E0382"));
    }

    #[test]
    fn non_kv_delta_keeps_promoted_fact_that_exceeds_resident_budget() {
        let cfg = SessionConfig {
            budget_tokens: 250,
            prefix_ratio: 0.55,
            anchor_hit_threshold: 2,
            kv_delta: false,
            ..Default::default()
        };
        let mut long_fact = String::from("critical_anchor_marker");
        let mut n = 0usize;
        while fit_tokens(long_fact.as_bytes(), u32::MAX).1 < 145 {
            long_fact.push_str(&format!(" detail{n}"));
            n += 1;
        }
        let toks = fit_tokens(long_fact.as_bytes(), u32::MAX).1;
        assert!(toks > 138 && toks <= 250, "expected 139..=250 tokens, got {toks}");

        let mut packer = SessionPacker::new(cfg);
        for turn in 1..=3 {
            let pack = packer.pack_turn("anchor", &[cand(42, &long_fact, 2.0, 1)]);
            assert!(!pack.passthrough, "turn {turn} unexpectedly passed through");
            assert!(
                pack.pack_text.contains("critical_anchor_marker"),
                "turn {turn} dropped promoted oversized fact"
            );
            assert!(pack.kv_prefix_text.is_empty(), "oversized fact must not appear in resident prefix");
            assert!(pack.tail_delta_text.contains("critical_anchor_marker"));
        }
    }

    #[test]
    fn mounted_fact_keys_and_retirement_are_isolated_from_main_store() {
        let cfg = SessionConfig {
            budget_tokens: 80,
            delta_budget_tokens: 48,
            kv_delta: true,
            ..Default::default()
        };
        let mut packer = SessionPacker::new(cfg);
        let t1 = packer.pack_turn_sourced(
            "init",
            &[
                SourcedCandidate::main(cand(1, "main api_port is 8080", 2.0, 1)),
                SourcedCandidate::mounted("docs", cand(1, "docs api_port is 9090", 1.5, 1)),
            ],
            &[],
        );
        assert_eq!(t1.turn, 1);
        assert_eq!(
            packer.emitted_keys(),
            vec![("".to_string(), 1), ("docs".to_string(), 1)]
        );
        assert_eq!(packer.emitted_ids(), vec![1]);

        let snap = packer.snapshot();
        let mut restored = SessionPacker::restore(&snap).unwrap();
        restored.configure(cfg);
        assert_eq!(
            restored.emitted_keys(),
            vec![("".to_string(), 1), ("docs".to_string(), 1)]
        );

        let retired = [SourcedRetirement::mounted(
            "docs",
            Retirement { fact_id: 1, successor: None },
        )];
        let t2 = restored.pack_turn_sourced("retire", &[], &retired);
        assert_eq!(t2.tail_delta_text, "[RETRACT docs#s1]");
        assert_eq!(t2.patches.len(), 1);
        assert_eq!(t2.patches[0].source, "docs");
        assert_eq!(restored.emitted_keys(), vec![("".to_string(), 1)]);
        assert_eq!(restored.emitted_ids(), vec![1]);
    }

    #[test]
    fn preconscious_tracker_bounds_sessions_and_identifiers() {
        let mut tracker = PreconsciousTracker::new(64);
        for i in 0..(MAX_TRACKED_SESSIONS + 40) {
            tracker.observe(&format!("sess-{i}"), "sharedSymbolName", None);
        }
        assert_eq!(tracker.tracked_sessions(), MAX_TRACKED_SESSIONS);
        // Earliest session was evicted, so observing the same symbol triggers again.
        assert_eq!(tracker.seen_count("sess-0"), 0);
        let re = tracker.observe("sess-0", "sharedSymbolName", None);
        assert!(re.triggered);

        let mut single = PreconsciousTracker::new(64);
        for i in 0..(MAX_SEEN_PER_SESSION + 100) {
            single.observe("s1", &format!("Sym_{i}"), None);
        }
        assert_eq!(single.seen_count("s1"), MAX_SEEN_PER_SESSION);
        let evicted = single.observe("s1", "Sym_0", None);
        assert!(evicted.triggered);
        assert_eq!(evicted.new_identifiers, vec!["Sym_0".to_string()]);
    }

    #[test]
    fn observe_caps_identifiers_per_call() {
        let mut tracker = PreconsciousTracker::new(4096);
        let stream: String = (0..200).map(|i| format!("Sym_{i} ")).collect();
        let first = tracker.observe("s1", &stream, None);
        assert!(first.triggered);
        assert_eq!(first.new_identifiers.len(), MAX_NEW_IDENTIFIERS);
        // Deferred identifiers arrive on later calls instead of being dropped.
        let second = tracker.observe("s1", &stream, None);
        assert_eq!(second.new_identifiers.len(), MAX_NEW_IDENTIFIERS);
        assert_ne!(first.new_identifiers[0], second.new_identifiers[0]);
    }

    #[test]
    fn restore_keeps_version_serials() {
        let cfg = SessionConfig { budget_tokens: 200, delta_budget_tokens: 64, ..Default::default() };
        let mut packer = SessionPacker::new(cfg);
        packer.pack_turn("t1", &[cand(1, "api_port is 8080", 2.0, 3)]);
        let mut restored = SessionPacker::restore(&packer.snapshot()).expect("sidecar round trip");
        restored.configure(cfg);
        assert_eq!(restored.ledger().fact_version(1), Some(3));

        // Replaying the same version must stay quiet; only a real bump patches.
        let same = restored.pack_turn("t2", &[cand(1, "api_port is 8080", 2.0, 3)]);
        assert!(same.patches.is_empty(), "{}", same.tail_delta_text);
        let bumped = restored.pack_turn("t3", &[cand(1, "api_port is 9090", 2.0, 4)]);
        assert!(bumped.tail_delta_text.contains("[PATCH #s3->#s4]"), "{}", bumped.tail_delta_text);
    }

    #[test]
    fn shrinking_the_budget_refits_the_frozen_prefix() {
        let wide = SessionConfig { budget_tokens: 240, delta_budget_tokens: 64, ..Default::default() };
        let mut packer = SessionPacker::new(wide);
        let facts = [
            cand(1, "api_port is 8080", 3.0, 1),
            cand(2, "cache_ttl is 60s", 2.0, 1),
            cand(3, "region is ap-northeast-1", 1.0, 1),
        ];
        let t1 = packer.pack_turn("t1", &facts);
        let frozen = t1.kv_prefix_text.clone();
        let shrink = (t1.prefix_tokens / 2).max(1);
        assert!(shrink < t1.prefix_tokens, "prefix of {} tokens cannot shrink", t1.prefix_tokens);

        packer.configure(SessionConfig { budget_tokens: shrink, delta_budget_tokens: 8, ..wide });
        let t2 = packer.pack_turn("t2", &facts);
        assert!(t2.prefix_tokens <= shrink, "{} > {shrink}", t2.prefix_tokens);
        assert!(frozen.starts_with(&t2.kv_prefix_text));
        assert!(t2.kv_prefix_text.len() < frozen.len());
        assert!(!t2.prefix_byte_identical);
    }

    #[test]
    fn refit_prefix_stops_at_first_non_fitting_line() {
        let wide = SessionConfig { budget_tokens: 400, delta_budget_tokens: 64, ..Default::default() };
        let mut packer = SessionPacker::new(wide);
        let facts = [
            cand(1, "short_a is 1", 3.0, 1),
            cand(2, &"long_middle_entry ".repeat(20), 2.0, 1),
            cand(3, "short_c is 3", 1.0, 1),
        ];
        let t1 = packer.pack_turn("t1", &facts);
        let frozen = t1.kv_prefix_text.clone();
        let line1 = frozen.lines().next().unwrap();
        let line3 = frozen.lines().last().unwrap();
        let budget = fit_tokens(format!("{line1}\n{line3}").as_bytes(), u32::MAX).1;
        assert!(budget < t1.prefix_tokens);

        packer.configure(SessionConfig { budget_tokens: budget, delta_budget_tokens: 8, ..wide });
        let t2 = packer.pack_turn("t2", &facts);
        assert!(frozen.starts_with(&t2.kv_prefix_text), "refit broke prefix: {:?}", t2.kv_prefix_text);
        assert_eq!(t2.kv_prefix_text, line1);
    }

    #[test]
    fn restore_rejects_hostile_sidecars() {
        let valid = SessionPacker::new(SessionConfig::default()).snapshot();
        assert!(SessionPacker::restore(&valid).is_some());

        let oversized = format!(
            r#"{{"prefix":"{}","pinned":[],"turn":1}}"#,
            "x".repeat(MAX_SIDECAR_PREFIX_BYTES + 1)
        );
        assert!(SessionPacker::restore(&Json::parse(&oversized).unwrap()).is_none());

        let crowded = format!(
            r#"{{"prefix":"","pinned":[{}],"turn":1}}"#,
            vec!["\"1\""; MAX_SIDECAR_ENTRIES + 1].join(",")
        );
        assert!(SessionPacker::restore(&Json::parse(&crowded).unwrap()).is_none());

        let long_key = format!(
            r#"{{"prefix":"","pinned":["1"],"pinned_keys":[["{}","1"]],"turn":1}}"#,
            "m".repeat(MAX_SIDECAR_KEY_BYTES + 1)
        );
        assert!(SessionPacker::restore(&Json::parse(&long_key).unwrap()).is_none());

        let bad_version = r#"{"prefix":"","pinned":["1"],"versions":[["","1","4294967296"]],"turn":1}"#;
        assert!(SessionPacker::restore(&Json::parse(bad_version).unwrap()).is_none());

        let excerpts = format!(
            r#"{{"prefix":"","pinned":[],"excerpts":[{}],"turn":1}}"#,
            vec!["[\"1\",\"1\"]"; MAX_SIDECAR_EXCERPTS + 1].join(",")
        );
        assert!(SessionPacker::restore(&Json::parse(&excerpts).unwrap()).is_none());
    }

    #[test]
    fn restore_accepts_legacy_sidecars() {
        let legacy = r#"{"prefix":"api_port is 8080","pinned":["1"],"emitted":["1"],"excerpts":[["1","7"]],"turn":2}"#;
        let restored = SessionPacker::restore(&Json::parse(legacy).expect("valid legacy sidecar"))
            .expect("legacy sidecar");
        assert_eq!(restored.emitted_keys(), vec![(String::new(), 1)]);
        assert_eq!(restored.ledger().key_version("", 1), Some(1));
        assert_eq!(restored.ledger().pinned_prefix_tokens(), fit_tokens(b"api_port is 8080", u32::MAX).1);
    }
}
