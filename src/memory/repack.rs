//! Checkpoint repack queries, modal packing, CHASE DP, and reflex matching.

use crate::lex::{fit_tokens, Lexer};
use std::collections::HashSet;
use std::str::FromStr;

/// Hard maximum hop depth for [`ChaseDp`].
pub const MAX_CHASE_HOPS: usize = 3;

/// Reason a checkpoint repack was triggered.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CheckpointKind {
    #[default]
    StageBoundary,
    TurnBoundary,
    OnError,
}

impl CheckpointKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::StageBoundary => "stage_boundary",
            Self::TurnBoundary => "turn_boundary",
            Self::OnError => "on_error",
        }
    }
}

impl FromStr for CheckpointKind {
    type Err = std::convert::Infallible;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Ok(match s.trim().to_ascii_lowercase().as_str() {
            "turn_boundary" | "turnboundary" | "turn" => Self::TurnBoundary,
            "on_error" | "onerror" | "error" => Self::OnError,
            _ => Self::StageBoundary,
        })
    }
}

/// Builds a deterministic repack query from request, extracted state keys, and next task.
pub fn build_repack_query(
    original_request: &str,
    state_texts: &[String],
    next_task: &str,
    _checkpoint: CheckpointKind,
) -> String {
    let mut parts = Vec::new();
    let req = original_request.trim();
    if !req.is_empty() {
        parts.push(req.to_string());
    }
    let mut seen = HashSet::new();
    let mut keys = Vec::new();
    for state in state_texts {
        for key in extract_identifier_keys(state) {
            if seen.insert(key.clone()) {
                keys.push(key);
            }
        }
    }
    if !keys.is_empty() {
        parts.push(keys.join(" "));
    }
    let next = next_task.trim();
    if !next.is_empty() {
        parts.push(next.to_string());
    }
    parts.join(" ")
}

fn extract_identifier_keys(text: &str) -> Vec<String> {
    let mut keys = Vec::new();
    let mut buf = String::new();
    let flush = |buf: &mut String, out: &mut Vec<String>| {
        if buf.len() >= 3 {
            let has_signal = buf.contains('_')
                || buf.chars().any(|c| c.is_ascii_uppercase())
                || buf.chars().any(|c| c.is_ascii_digit());
            if has_signal {
                out.push(buf.clone());
            }
        }
        buf.clear();
    };
    for c in text.chars() {
        if c.is_ascii_alphanumeric() || c == '_' {
            buf.push(c);
        } else {
            flush(&mut buf, &mut keys);
        }
    }
    flush(&mut buf, &mut keys);
    keys
}

/// Query temporal/comparative modality detected across EN, JA, and ZH cues.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum QueryModality {
    #[default]
    Current,
    AsOf(i32),
    Diff,
    Aggregate,
}

/// Classifies `query` into [`QueryModality`] using lexical cues.
pub fn classify_query_modality(query: &str) -> QueryModality {
    let q = query.trim().to_lowercase();
    if q.is_empty() {
        return QueryModality::Current;
    }
    let years = extract_years(&q);

    const DIFF_CUES: &[&str] = &[
        "diff ", "difference", "compare", "comparison", " vs ", " vs.", "versus",
        "changed", "change ", "change?", "changes ", "before and after", "transition",
        "evolution", "migrated", "superseded", "history of", "old vs new",
        "差分", "違い", "比較", "変更", "変わっ", "変遷", "推移", "履歴",
        "差异", "区别", "比较", "对比", "变化", "变更", "演变", "历史",
    ];
    if DIFF_CUES.iter().any(|c| q.contains(c)) || years.len() >= 2 {
        return QueryModality::Diff;
    }

    const AGG_CUES: &[&str] = &[
        "how many", "total", "sum of", "average", "mean ", "median", "count of",
        "list all", "all active", "across all", "summarize", "summary of", "breakdown",
        "合計", "総数", "総計", "平均", "一覧", "すべて", "全て", "いくつ", "何件", "件数", "集計", "内訳",
        "总计", "合计", "总数", "平均", "所有", "全部", "多少个", "汇总", "统计", "列表",
    ];
    if AGG_CUES.iter().any(|c| q.contains(c)) {
        return QueryModality::Aggregate;
    }

    if let Some(&year) = years.first() {
        if q.contains("before ") || q.contains("prior to ") || q.contains("より前") || q.contains("之前") {
            return QueryModality::AsOf(year - 1);
        }
        const AS_OF_CUES: &[&str] = &[
            "as of", "in ", "during ", "at the end of", "back in", "circa", "on ",
            "時点", "当時", "年現在", "年の", "年における", "において", "年",
            "截至", "当时", "年时", "年的", "在",
        ];
        if AS_OF_CUES.iter().any(|c| q.contains(c)) {
            return QueryModality::AsOf(year);
        }
    }

    QueryModality::Current
}

fn extract_years(s: &str) -> Vec<i32> {
    let mut years = Vec::new();
    let bytes = s.as_bytes();
    let mut i = 0;
    while i + 4 <= bytes.len() {
        let is_start = i == 0 || !bytes[i - 1].is_ascii_digit();
        let is_end = i + 4 == bytes.len() || !bytes[i + 4].is_ascii_digit();
        if is_start && is_end && bytes[i..i + 4].iter().all(u8::is_ascii_digit) {
            if let Ok(y) = s[i..i + 4].parse::<i32>() {
                if (1900..=2100).contains(&y) && !years.contains(&y) {
                    years.push(y);
                }
            }
            i += 4;
            continue;
        }
        i += 1;
    }
    years
}

/// Candidate item consumed by [`ModalPacker`].
#[derive(Clone, Debug, PartialEq)]
pub struct ModalCandidate {
    pub id: u64,
    pub text: String,
    pub source_id: u32,
    pub relevance: f32,
    pub facility_id: u32,
}

/// Weights and budget controlling [`ModalPacker`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModalConfig {
    pub budget_tokens: u32,
    pub w_relevance: f32,
    pub w_coverage: f32,
    pub w_facility: f32,
    pub facility_gamma: f32,
    pub w_diversity: f32,
}

impl Default for ModalConfig {
    fn default() -> Self {
        Self {
            budget_tokens: 250,
            w_relevance: 1.0,
            w_coverage: 1.5,
            w_facility: 1.0,
            facility_gamma: 0.5,
            w_diversity: 0.6,
        }
    }
}

/// Packing result returned by [`ModalPacker::pack`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ModalPackResult {
    pub selected_ids: Vec<u64>,
    pub pack_text: String,
    pub total_tokens: u32,
    pub objective_score: f32,
    pub modality: QueryModality,
}


/// Submodular packer balancing relevance, coverage, facility saturation, and diversity.
#[derive(Clone, Copy, Debug)]
pub struct ModalPacker {
    config: ModalConfig,
}

impl Default for ModalPacker {
    fn default() -> Self {
        Self::new(ModalConfig::default())
    }
}

impl ModalPacker {
    pub fn new(config: ModalConfig) -> Self {
        Self { config }
    }

    /// Selects the best subset within `budget_tokens` using greedy plus pair fallback.
    pub fn pack(&self, query: &str, candidates: &[ModalCandidate]) -> ModalPackResult {
        let modality = classify_query_modality(query);
        if self.config.budget_tokens == 0 || candidates.is_empty() {
            return ModalPackResult { modality, ..Default::default() };
        }

        let mut lexer = Lexer::new();
        let q_terms: HashSet<u64> = lexer.terms(query.as_bytes()).iter().map(|t| t.hash).collect();

        let prepared: Vec<(usize, Vec<u64>, u32)> = candidates
            .iter()
            .enumerate()
            .filter_map(|(idx, c)| {
                let text = c.text.trim();
                if text.is_empty() || !c.relevance.is_finite() {
                    return None;
                }
                let (cut, tok) = fit_tokens(text.as_bytes(), self.config.budget_tokens);
                if cut != text.len() || tok == 0 || tok > self.config.budget_tokens {
                    return None;
                }
                let matched: Vec<u64> = lexer
                    .terms(text.as_bytes())
                    .iter()
                    .map(|t| t.hash)
                    .filter(|h| q_terms.contains(h))
                    .collect::<HashSet<_>>()
                    .into_iter()
                    .collect();
                Some((idx, matched, tok))
            })
            .collect();

        if prepared.is_empty() {
            return ModalPackResult { modality, ..Default::default() };
        }

        // 1. Greedy cost-benefit selection.
        let mut best_set = self.greedy_select(candidates, &prepared);
        let mut best_score = self.objective(candidates, &prepared, &best_set);

        // 2. Singleton fallback.
        for i in 0..prepared.len() {
            let s = self.objective(candidates, &prepared, &[i]);
            if s > best_score {
                best_score = s;
                best_set = vec![i];
            }
        }

        // 3. Pair fallback (bounded to top 32 by relevance to keep runtime tiny).
        let mut top_idx: Vec<usize> = (0..prepared.len()).collect();
        top_idx.sort_by(|&a, &b| {
            candidates[prepared[b].0]
                .relevance
                .total_cmp(&candidates[prepared[a].0].relevance)
        });
        top_idx.truncate(32);
        for (ai, &i) in top_idx.iter().enumerate() {
            for &j in &top_idx[ai + 1..] {
                let text = format!(
                    "{}\n{}",
                    candidates[prepared[i].0].text.trim(),
                    candidates[prepared[j].0].text.trim()
                );
                let (cut, tok) = fit_tokens(text.as_bytes(), self.config.budget_tokens);
                if cut == text.len() && tok <= self.config.budget_tokens {
                    let s = self.objective(candidates, &prepared, &[i, j]);
                    if s > best_score {
                        best_score = s;
                        best_set = vec![i, j];
                    }
                }
            }
        }

        let selected_ids: Vec<u64> = best_set.iter().map(|&i| candidates[prepared[i].0].id).collect();
        let pack_text = best_set
            .iter()
            .map(|&i| candidates[prepared[i].0].text.trim())
            .collect::<Vec<_>>()
            .join("\n");
        let total_tokens = fit_tokens(pack_text.as_bytes(), u32::MAX).1;

        ModalPackResult { selected_ids, pack_text, total_tokens, objective_score: best_score, modality }
    }

    fn greedy_select(
        &self,
        candidates: &[ModalCandidate],
        prepared: &[(usize, Vec<u64>, u32)],
    ) -> Vec<usize> {
        let mut selected = Vec::new();
        let mut chosen = vec![false; prepared.len()];
        let mut cur_score = 0.0f32;
        let mut lines: Vec<&str> = Vec::new();

        loop {
            let mut best: Option<(usize, f32, f32)> = None;
            for i in 0..prepared.len() {
                if chosen[i] {
                    continue;
                }
                let text = candidates[prepared[i].0].text.trim();
                let next_text = if lines.is_empty() {
                    text.to_string()
                } else {
                    format!("{}\n{text}", lines.join("\n"))
                };
                let (cut, tok) = fit_tokens(next_text.as_bytes(), self.config.budget_tokens);
                if cut != next_text.len() || tok > self.config.budget_tokens {
                    continue;
                }
                selected.push(i);
                let new_score = self.objective(candidates, prepared, &selected);
                selected.pop();
                let gain = new_score - cur_score;
                let ratio = gain / prepared[i].2.max(1) as f32;
                if gain > 0.0 && best.is_none_or(|b| ratio > b.1) {
                    best = Some((i, ratio, new_score));
                }
            }
            let Some((pick, _, new_score)) = best else { break };
            chosen[pick] = true;
            selected.push(pick);
            lines.push(candidates[prepared[pick].0].text.trim());
            cur_score = new_score;
        }
        selected
    }

    fn objective(
        &self,
        candidates: &[ModalCandidate],
        prepared: &[(usize, Vec<u64>, u32)],
        subset: &[usize],
    ) -> f32 {
        let mut rel = 0.0f32;
        let mut covered = HashSet::new();
        let mut fac_counts: std::collections::HashMap<u32, i32> = std::collections::HashMap::new();
        let mut src_counts: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();

        for &i in subset {
            let (cand_idx, ref matched, _) = prepared[i];
            let c = &candidates[cand_idx];
            rel += c.relevance.max(0.0);
            for &h in matched {
                covered.insert(h);
            }
            *fac_counts.entry(c.facility_id).or_insert(0) += 1;
            *src_counts.entry(c.source_id).or_insert(0) += 1;
        }

        let gamma = self.config.facility_gamma.clamp(0.0, 0.9999);
        let fac: f32 = fac_counts.values().map(|&k| 1.0 - gamma.powi(k)).sum();
        let div: f32 = src_counts.values().map(|&k| (k as f32).sqrt()).sum();

        self.config.w_relevance * rel
            + self.config.w_coverage * covered.len() as f32
            + self.config.w_facility * fac
            + self.config.w_diversity * div
    }
}

/// Directed weighted edge for [`ChaseDp`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChaseEdge {
    pub src: u32,
    pub dst: u32,
    pub fact_id: u64,
    pub psi: f64,
}

/// Lexicographic bottleneck path cost `(max psi, sum psi, hops)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PathCost {
    pub bottleneck: f64,
    pub sum: f64,
    pub hops: u8,
}

impl PathCost {
    fn dominates(self, other: Self) -> bool {
        self.bottleneck <= other.bottleneck && self.sum <= other.sum && self.hops <= other.hops
    }

    fn extend(self, psi: f64) -> Self {
        Self { bottleneck: self.bottleneck.max(psi), sum: self.sum + psi, hops: self.hops + 1 }
    }
}

/// Reachable node result returned by [`ChaseDp::search`].
#[derive(Clone, Debug, PartialEq)]
pub struct ChaseResult {
    pub node: u32,
    pub cost: PathCost,
    pub fact_ids: Vec<u64>,
}

/// Computes the split-conformal quantile via integer-ppm rank arithmetic.
///
/// Uses `rank = ceil((n + 1) * (1 - alpha_ppm / 1_000_000))` in `u128`.
pub fn split_conformal_quantile(scores: &[f64], alpha_ppm: u32) -> f64 {
    if alpha_ppm == 0 {
        return f64::INFINITY;
    }
    if alpha_ppm >= 1_000_000 {
        return 0.0;
    }
    let mut clean: Vec<f64> = scores
        .iter()
        .copied()
        .filter(|s| s.is_finite())
        .map(|s| s.max(0.0))
        .collect();
    let n = clean.len();
    if n == 0 {
        return f64::INFINITY;
    }
    let rank = ((n as u128 + 1) * (1_000_000u128 - alpha_ppm as u128)).div_ceil(1_000_000u128);
    if rank > n as u128 {
        return f64::INFINITY;
    }
    let idx = (rank - 1) as usize;
    let (_, &mut val, _) = clean.select_nth_unstable_by(idx, f64::total_cmp);
    val
}

/// CSR graph running <= 3 hop Pareto bottleneck DP with optional conformal pruning.
#[derive(Clone, Debug, Default)]
pub struct ChaseDp {
    row_offsets: Vec<usize>,
    edges: Vec<ChaseEdge>,
}

impl ChaseDp {
    pub fn from_edges(num_nodes: usize, raw_edges: &[ChaseEdge]) -> Self {
        let mut buckets: Vec<Vec<ChaseEdge>> = vec![Vec::new(); num_nodes];
        for &e in raw_edges {
            if (e.src as usize) >= num_nodes || (e.dst as usize) >= num_nodes || !e.psi.is_finite() {
                continue;
            }
            let mut edge = e;
            edge.psi = edge.psi.max(0.0);
            buckets[e.src as usize].push(edge);
        }
        let mut row_offsets = Vec::with_capacity(num_nodes + 1);
        let mut edges = Vec::with_capacity(raw_edges.len());
        row_offsets.push(0);
        for row in &mut buckets {
            row.sort_unstable_by(|a, b| {
                a.psi.total_cmp(&b.psi).then_with(|| a.dst.cmp(&b.dst)).then_with(|| a.fact_id.cmp(&b.fact_id))
            });
            edges.extend_from_slice(row);
            row_offsets.push(edges.len());
        }
        Self { row_offsets, edges }
    }

    fn neighbors(&self, node: u32) -> &[ChaseEdge] {
        let idx = node as usize;
        if idx + 1 >= self.row_offsets.len() {
            return &[];
        }
        &self.edges[self.row_offsets[idx]..self.row_offsets[idx + 1]]
    }

    /// Runs Pareto bottleneck DP from `seeds`, capped at [`MAX_CHASE_HOPS`].
    pub fn search(&self, seeds: &[u32], max_hops: usize, q_threshold: f64) -> Vec<ChaseResult> {
        let num_nodes = self.row_offsets.len().saturating_sub(1);
        let cap_hops = max_hops.min(MAX_CHASE_HOPS);
        if num_nodes == 0 || seeds.is_empty() || cap_hops == 0 || q_threshold.is_nan() {
            return Vec::new();
        }

        let mut frontiers: Vec<Vec<PathCost>> = vec![Vec::new(); num_nodes];
        let mut best_for_node: Vec<Option<ChaseResult>> = vec![None; num_nodes];
        let mut queue: Vec<(u32, PathCost, Vec<u64>, [u32; MAX_CHASE_HOPS + 1])> = Vec::new();

        for &seed in seeds {
            if (seed as usize) >= num_nodes {
                continue;
            }
            let cost = PathCost { bottleneck: 0.0, sum: 0.0, hops: 0 };
            if insert_pareto(&mut frontiers[seed as usize], cost) {
                let mut visited = [u32::MAX; MAX_CHASE_HOPS + 1];
                visited[0] = seed;
                queue.push((seed, cost, Vec::new(), visited));
            }
        }

        let mut head = 0usize;
        while head < queue.len() {
            let (node, cost, facts, visited) = queue[head].clone();
            head += 1;
            if cost.hops as usize >= cap_hops {
                continue;
            }
            for &edge in self.neighbors(node) {
                // Neighbors are sorted ascending by `psi`; fail closed on NaN values.
                if edge.psi.is_nan() || q_threshold.is_nan() || edge.psi > q_threshold {
                    break;
                }
                if visited[..=cost.hops as usize].contains(&edge.dst) {
                    continue;
                }
                let next_cost = cost.extend(edge.psi);
                if !insert_pareto(&mut frontiers[edge.dst as usize], next_cost) {
                    continue;
                }
                let mut next_facts = facts.clone();
                next_facts.push(edge.fact_id);
                let mut next_visited = visited;
                next_visited[next_cost.hops as usize] = edge.dst;

                let replace = best_for_node[edge.dst as usize].as_ref().is_none_or(|cur| {
                    (next_cost.bottleneck, next_cost.sum) < (cur.cost.bottleneck, cur.cost.sum)
                });
                if replace {
                    best_for_node[edge.dst as usize] = Some(ChaseResult {
                        node: edge.dst,
                        cost: next_cost,
                        fact_ids: next_facts.clone(),
                    });
                }
                queue.push((edge.dst, next_cost, next_facts, next_visited));
            }
        }

        let mut results: Vec<ChaseResult> = best_for_node.into_iter().flatten().collect();
        if results.is_empty() {
            // Hit@1 fallback when conformal cutoff pruned every outgoing edge.
            if let Some(edge) = seeds
                .iter()
                .filter_map(|&s| self.neighbors(s).first().copied())
                .min_by(|a, b| a.psi.total_cmp(&b.psi).then_with(|| a.dst.cmp(&b.dst)))
            {
                results.push(ChaseResult {
                    node: edge.dst,
                    cost: PathCost { bottleneck: edge.psi, sum: edge.psi, hops: 1 },
                    fact_ids: vec![edge.fact_id],
                });
            }
        }
        results.sort_by(|a, b| {
            a.cost
                .bottleneck
                .total_cmp(&b.cost.bottleneck)
                .then_with(|| a.cost.sum.total_cmp(&b.cost.sum))
                .then_with(|| a.node.cmp(&b.node))
        });
        results
    }
}

fn insert_pareto(frontier: &mut Vec<PathCost>, cand: PathCost) -> bool {
    if frontier.iter().any(|&p| p.dominates(cand)) {
        return false;
    }
    frontier.retain(|&p| !cand.dominates(p));
    frontier.push(cand);
    true
}

/// Trust tier required before [`ReflexMatcher`] allows a zero-token answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TrustTier {
    Untrusted = 0,
    Unverified = 1,
    Corroborated = 2,
    Verified = 3,
}

impl TrustTier {
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Untrusted,
            1 => Self::Unverified,
            2 => Self::Corroborated,
            _ => Self::Verified,
        }
    }

    pub fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Candidate fact evaluated by [`ReflexMatcher`].
#[derive(Clone, Debug, PartialEq)]
pub struct ReflexCandidate {
    pub fact_id: u64,
    pub score: f32,
    pub trust_tier: TrustTier,
    pub disputed: bool,
    pub superseded: bool,
    pub multi_hop: bool,
    pub attribute: String,
    pub value: String,
}

/// Thresholds controlling [`ReflexMatcher`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReflexConfig {
    pub min_trust_tier: TrustTier,
    pub min_top_score: f32,
    pub min_score_gap: f32,
}

impl Default for ReflexConfig {
    fn default() -> Self {
        Self { min_trust_tier: TrustTier::Verified, min_top_score: 0.5, min_score_gap: 0.75 }
    }
}

/// Direct zero-token answer payload emitted by [`ReflexMatcher`].
#[derive(Clone, Debug, PartialEq)]
pub struct ReflexAnswer {
    pub fact_id: u64,
    pub value: String,
    pub score_gap: f32,
    pub trust_tier: TrustTier,
}

/// Outcome of [`ReflexMatcher::match_query`].
#[derive(Clone, Debug, PartialEq)]
pub enum ReflexDecision {
    Direct(ReflexAnswer),
    Fallback,
}

/// Zero-token short-circuit matcher for undisputed single-attribute queries.
#[derive(Clone, Copy, Debug)]
pub struct ReflexMatcher {
    config: ReflexConfig,
}

impl Default for ReflexMatcher {
    fn default() -> Self {
        Self::new(ReflexConfig::default())
    }
}

impl ReflexMatcher {
    pub fn new(config: ReflexConfig) -> Self {
        Self { config }
    }

    /// Returns [`ReflexDecision::Direct`] iff one trusted undisputed candidate leads clearly.
    pub fn match_query(&self, query: &str, candidates: &[ReflexCandidate]) -> ReflexDecision {
        if query.trim().is_empty() || candidates.is_empty() {
            return ReflexDecision::Fallback;
        }
        let modality = classify_query_modality(query);
        if matches!(modality, QueryModality::Diff | QueryModality::Aggregate) {
            return ReflexDecision::Fallback;
        }
        let low = query.to_lowercase();
        if [" and ", " & ", " both "].iter().any(|c| low.contains(c)) {
            return ReflexDecision::Fallback;
        }

        let mut active: Vec<&ReflexCandidate> = candidates
            .iter()
            .filter(|c| c.score.is_finite() && !(matches!(modality, QueryModality::Current) && c.superseded))
            .collect();
        if active.is_empty() {
            return ReflexDecision::Fallback;
        }
        active.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.fact_id.cmp(&b.fact_id)));

        let top = active[0];
        if top.disputed
            || top.multi_hop
            || top.superseded
            || top.trust_tier < self.config.min_trust_tier
            || top.score < self.config.min_top_score
        {
            return ReflexDecision::Fallback;
        }
        let gap = active.get(1).map_or(f32::INFINITY, |second| top.score - second.score);
        if gap < self.config.min_score_gap {
            return ReflexDecision::Fallback;
        }

        ReflexDecision::Direct(ReflexAnswer {
            fact_id: top.fact_id,
            value: top.value.clone(),
            score_gap: gap,
            trust_tier: top.trust_tier,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_and_build_repack_query_are_deterministic() {
        assert_eq!("on_error".parse::<CheckpointKind>().unwrap(), CheckpointKind::OnError);
        assert_eq!("turn".parse::<CheckpointKind>().unwrap(), CheckpointKind::TurnBoundary);
        assert_eq!("unknown".parse::<CheckpointKind>().unwrap(), CheckpointKind::StageBoundary);

        let states = vec![
            "failed in handle_auth retry_limit=3".to_string(),
            "duplicate handle_auth error E0382".to_string(),
        ];
        let q = build_repack_query("fix login", &states, "verify tests", CheckpointKind::OnError);
        assert_eq!(q, "fix login handle_auth retry_limit E0382 verify tests");
    }

    #[test]
    fn modality_detects_en_ja_zh_cues() {
        assert_eq!(classify_query_modality("current database port"), QueryModality::Current);
        assert_eq!(classify_query_modality("CEO as of 2024"), QueryModality::AsOf(2024));
        assert_eq!(classify_query_modality("2024年より前の設定"), QueryModality::AsOf(2023));
        assert_eq!(classify_query_modality("compare 2023 vs 2025"), QueryModality::Diff);
        assert_eq!(classify_query_modality("変更の差分を教えて"), QueryModality::Diff);
        assert_eq!(classify_query_modality("对比两个版本"), QueryModality::Diff);
        assert_eq!(classify_query_modality("how many total services"), QueryModality::Aggregate);
        assert_eq!(classify_query_modality("すべての件数"), QueryModality::Aggregate);
        assert_eq!(classify_query_modality("汇总所有记录"), QueryModality::Aggregate);
    }

    #[test]
    fn modal_packer_respects_budget_and_rewards_diversity() {
        let packer = ModalPacker::new(ModalConfig { budget_tokens: 24, ..Default::default() });
        let cands = vec![
            ModalCandidate { id: 1, text: "alpha server port 8080".into(), source_id: 1, relevance: 1.0, facility_id: 1 },
            ModalCandidate { id: 2, text: "alpha server port 8080 mirror".into(), source_id: 1, relevance: 0.9, facility_id: 1 },
            ModalCandidate { id: 3, text: "beta cache ttl 60s".into(), source_id: 2, relevance: 0.95, facility_id: 2 },
        ];
        let res = packer.pack("alpha cache", &cands);
        assert!(res.total_tokens <= 24);
        assert_eq!(fit_tokens(res.pack_text.as_bytes(), u32::MAX).1, res.total_tokens);
        assert!(res.selected_ids.contains(&1) && res.selected_ids.contains(&3));
    }

    #[test]
    fn chase_dp_prunes_by_conformal_quantile_and_enforces_hops() {
        let cal = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0];
        let q = split_conformal_quantile(&cal, 200_000);
        // ceil((10 + 1) * 0.8) = ceil(8.8) = 9 -> 9th element = 0.9.
        assert!((q - 0.9).abs() < 1e-12);
        assert_eq!(split_conformal_quantile(&cal, 0), f64::INFINITY);
        assert_eq!(split_conformal_quantile(&cal, 1_000_000), 0.0);

        let edges = vec![
            ChaseEdge { src: 0, dst: 1, fact_id: 10, psi: 0.2 },
            ChaseEdge { src: 1, dst: 2, fact_id: 11, psi: 0.3 },
            ChaseEdge { src: 2, dst: 3, fact_id: 12, psi: 0.4 },
            ChaseEdge { src: 3, dst: 4, fact_id: 13, psi: 0.1 },
            ChaseEdge { src: 0, dst: 5, fact_id: 14, psi: 0.95 },
        ];
        let dp = ChaseDp::from_edges(6, &edges);
        let hits = dp.search(&[0], 5, q);
        let nodes: Vec<u32> = hits.iter().map(|h| h.node).collect();
        // Node 4 is 4 hops away (capped at 3); node 5 exceeds q=0.9.
        assert!(nodes.contains(&1) && nodes.contains(&2) && nodes.contains(&3));
        assert!(!nodes.contains(&4));
        assert!(!nodes.contains(&5));
    }

    #[test]
    fn reflex_matcher_gates_on_trust_dispute_and_gap() {
        let matcher = ReflexMatcher::default();
        let good = ReflexCandidate {
            fact_id: 1,
            score: 2.0,
            trust_tier: TrustTier::Verified,
            disputed: false,
            superseded: false,
            multi_hop: false,
            attribute: "port".into(),
            value: "8080".into(),
        };
        let runner = ReflexCandidate {
            fact_id: 2,
            score: 1.1,
            trust_tier: TrustTier::Verified,
            disputed: false,
            superseded: false,
            multi_hop: false,
            attribute: "port".into(),
            value: "9090".into(),
        };
        assert!(matches!(matcher.match_query("what is the api port?", &[good.clone(), runner]), ReflexDecision::Direct(_)));

        let too_close = ReflexCandidate {
            fact_id: 3,
            score: 1.5,
            trust_tier: TrustTier::Verified,
            disputed: false,
            superseded: false,
            multi_hop: false,
            attribute: "port".into(),
            value: "9090".into(),
        };
        assert_eq!(matcher.match_query("what is the api port?", &[good.clone(), too_close]), ReflexDecision::Fallback);

        let disputed = ReflexCandidate { disputed: true, ..good.clone() };
        assert_eq!(matcher.match_query("what is the api port?", &[disputed]), ReflexDecision::Fallback);

        let low_tier = ReflexCandidate { trust_tier: TrustTier::Corroborated, ..good.clone() };
        assert_eq!(matcher.match_query("what is the api port?", &[low_tier]), ReflexDecision::Fallback);

        assert_eq!(matcher.match_query("compare api port and host", &[good]), ReflexDecision::Fallback);
    }

    #[test]
    fn path_cost_dominance_respects_hops() {
        let long_path = PathCost { bottleneck: 0.4, sum: 0.4, hops: 3 };
        let short_path = PathCost { bottleneck: 0.5, sum: 0.5, hops: 1 };
        assert!(!long_path.dominates(short_path));
        assert!(!short_path.dominates(long_path));

        let equal_short = PathCost { bottleneck: 0.4, sum: 0.4, hops: 1 };
        assert!(equal_short.dominates(long_path));
        assert!(!long_path.dominates(equal_short));

        let mut frontier = vec![short_path];
        assert!(insert_pareto(&mut frontier, long_path));
        assert_eq!(frontier.len(), 2);
    }

    #[test]
    fn chase_dp_fails_closed_on_nan_threshold() {
        let edges = vec![
            ChaseEdge { src: 0, dst: 1, fact_id: 1, psi: 0.1 },
            ChaseEdge { src: 1, dst: 2, fact_id: 2, psi: 0.2 },
        ];
        let dp = ChaseDp::from_edges(3, &edges);
        assert!(dp.search(&[0], 3, f64::NAN).is_empty());
    }

    #[test]
    fn modal_packer_filters_non_finite_relevance() {
        let packer = ModalPacker::new(ModalConfig { budget_tokens: 32, ..Default::default() });
        let cands = vec![
            ModalCandidate { id: 1, text: "alpha nan item".into(), source_id: 1, relevance: f32::NAN, facility_id: 1 },
            ModalCandidate { id: 2, text: "alpha inf item".into(), source_id: 2, relevance: f32::INFINITY, facility_id: 2 },
            ModalCandidate { id: 3, text: "alpha finite item".into(), source_id: 3, relevance: 1.0, facility_id: 3 },
        ];
        let res = packer.pack("alpha", &cands);
        assert_eq!(res.selected_ids, vec![3]);
        assert!(res.objective_score.is_finite());
    }
}
