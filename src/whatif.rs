//! Counterfactual consistency over interval and difference constraints.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::facts::is_multi_valued;

pub const MAX_ATOMS: usize = 256;
pub const MAX_EDGES: usize = 8192;

/// Allen's thirteen interval relations, read as `a REL b`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AllenRel {
    Before,
    After,
    Meets,
    MetBy,
    Overlaps,
    OverlappedBy,
    Starts,
    StartedBy,
    During,
    Contains,
    Finishes,
    FinishedBy,
    Equals,
}

/// One constraint; interval variables are `<label>.start` and `<label>.end`.
///
/// Intervals are identified by `(entity, label)`; a reference to a label shared
/// by several entities constrains each of them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AtomKind {
    Interval {
        entity: String,
        label: String,
        start: i64,
        end: i64,
    },
    /// `x - y <= max_diff`.
    DiffConstraint {
        x: String,
        y: String,
        max_diff: i64,
        label: String,
    },
    Equality {
        slot: String,
        value: String,
        label: String,
    },
    /// `a` and `b` name interval labels.
    AllenRelation {
        a: String,
        b: String,
        rel: AllenRel,
        label: String,
    },
}

impl AtomKind {
    pub fn label(&self) -> &str {
        match self {
            Self::Interval { label, .. }
            | Self::DiffConstraint { label, .. }
            | Self::Equality { label, .. }
            | Self::AllenRelation { label, .. } => label,
        }
    }
}

/// Satisfiability, with a minimal unsatisfiable core when unsatisfiable.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MucTrace {
    pub sat: bool,
    pub muc_indices: Vec<usize>,
    pub muc_labels: Vec<String>,
    pub explanation: String,
}

/// An edge `from -> to` of weight `w` encodes `to - from <= w`.
struct Edge {
    from: usize,
    to: usize,
    w: i128,
    atom: usize,
}

/// Fixed bitset over atom indices `0..MAX_ATOMS`.
#[derive(Clone, Copy)]
struct AtomSet([u64; 4]);

impl AtomSet {
    fn empty() -> Self {
        Self([0; 4])
    }

    fn all(len: usize) -> Self {
        let mut set = Self::empty();
        for i in 0..len {
            set.insert(i);
        }
        set
    }

    #[inline]
    fn contains(self, i: usize) -> bool {
        (self.0[i / 64] >> (i % 64)) & 1 != 0
    }

    #[inline]
    fn insert(&mut self, i: usize) {
        self.0[i / 64] |= 1u64 << (i % 64);
    }

    #[inline]
    fn remove(&mut self, i: usize) {
        self.0[i / 64] &= !(1u64 << (i % 64));
    }
}

/// Variable fixed at time zero.
const ORIGIN: &str = "";

/// Variable stems of the intervals carrying each label.
type Stems<'a> = BTreeMap<&'a str, BTreeSet<String>>;

fn intern(nodes: &mut HashMap<String, usize>, name: &str) -> usize {
    if let Some(&id) = nodes.get(name) {
        return id;
    }
    let id = nodes.len();
    nodes.insert(name.to_string(), id);
    id
}

fn interval_stems(atoms: &[AtomKind]) -> Stems<'_> {
    let mut entities: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for atom in atoms {
        if let AtomKind::Interval { entity, label, .. } = atom {
            entities.entry(label).or_default().insert(entity);
        }
    }
    entities
        .into_iter()
        .map(|(label, owners)| {
            let shared = owners.len() > 1;
            let stem = |e: &&str| if shared { format!("{e}\0{label}") } else { label.to_string() };
            (label, owners.iter().map(stem).collect())
        })
        .collect()
}

fn compile(
    i: usize,
    atom: &AtomKind,
    stems: &Stems,
    nodes: &mut HashMap<String, usize>,
    out: &mut Vec<Edge>,
) -> Result<(), String> {
    let resolve = |label: &str| -> Vec<String> {
        stems.get(label).map_or_else(|| vec![label.to_string()], |s| s.iter().cloned().collect())
    };
    let variables = |name: &str| -> Vec<String> {
        match name.rsplit_once('.') {
            Some((label, end @ ("start" | "end"))) => resolve(label).iter().map(|s| format!("{s}.{end}")).collect(),
            _ => vec![name.to_string()],
        }
    };
    // `x - y <= w`.
    let mut le = |x: &str, y: &str, w: i128| -> Result<(), String> {
        if out.len() >= MAX_EDGES {
            return Err(format!("edge limit of {MAX_EDGES} exceeded"));
        }
        let from = intern(nodes, y);
        let to = intern(nodes, x);
        out.push(Edge { from, to, w, atom: i });
        Ok(())
    };
    match atom {
        AtomKind::Interval { entity, label, start, end } => {
            let own = format!("{entity}\0{label}");
            let stem = if stems.get(label.as_str()).is_some_and(|s| s.contains(&own)) { &own } else { label };
            let (s, e) = (format!("{stem}.start"), format!("{stem}.end"));
            le(&s, ORIGIN, *start as i128)?;
            le(ORIGIN, &s, -(*start as i128))?;
            le(&e, ORIGIN, *end as i128)?;
            le(ORIGIN, &e, -(*end as i128))?;
            le(&s, &e, 0)?;
        }
        AtomKind::DiffConstraint { x, y, max_diff, .. } => {
            for x in variables(x) {
                for y in variables(y) {
                    le(&x, &y, *max_diff as i128)?;
                }
            }
        }
        AtomKind::Equality { .. } => {}
        AtomKind::AllenRelation { a, b, rel, .. } => {
            use AllenRel::*;
            let (a, b, rel) = match rel {
                After => (b, a, Before),
                MetBy => (b, a, Meets),
                OverlappedBy => (b, a, Overlaps),
                StartedBy => (b, a, Starts),
                Contains => (b, a, During),
                FinishedBy => (b, a, Finishes),
                r => (a, b, *r),
            };
            let (left, right) = (resolve(a), resolve(b));
            for (i, a) in left.iter().enumerate() {
                for (j, b) in right.iter().enumerate() {
                    // A label related to itself means each interval with itself.
                    if left == right && i != j {
                        continue;
                    }
                    let (s, e) = (format!("{a}.start"), format!("{a}.end"));
                    let (t, f) = (format!("{b}.start"), format!("{b}.end"));
                    // Allen relations are defined for proper intervals only.
                    le(&s, &e, -1)?;
                    le(&t, &f, -1)?;
                    let mut lt = vec![];
                    let mut eq = vec![];
                    match rel {
                        Before => lt.push((&e, &t)),
                        Meets => eq.push((&e, &t)),
                        Overlaps => lt.extend([(&s, &t), (&t, &e), (&e, &f)]),
                        Starts => {
                            eq.push((&s, &t));
                            lt.push((&e, &f));
                        }
                        During => lt.extend([(&t, &s), (&e, &f)]),
                        Finishes => {
                            eq.push((&e, &f));
                            lt.push((&t, &s));
                        }
                        _ => eq.extend([(&s, &t), (&e, &f)]),
                    }
                    for (x, y) in lt {
                        le(x, y, -1)?;
                    }
                    for (x, y) in eq {
                        le(x, y, 0)?;
                        le(y, x, 0)?;
                    }
                }
            }
        }
    }
    Ok(())
}

/// Bellman-Ford from a virtual source; returns the atoms of a negative cycle.
fn negative_cycle(edges: &[Edge], n_nodes: usize, keep: AtomSet) -> Option<Vec<usize>> {
    // Keep only the tightest active edge per `(u, v)`; insertion order keeps cycles deterministic.
    let mut index: HashMap<(usize, usize), usize> = HashMap::new();
    let mut list: Vec<(usize, usize, i128, usize)> = Vec::new();
    for e in edges {
        if !keep.contains(e.atom) {
            continue;
        }
        match index.get(&(e.from, e.to)) {
            Some(&at) => {
                if e.w < list[at].2 {
                    list[at] = (e.from, e.to, e.w, e.atom);
                }
            }
            None => {
                index.insert((e.from, e.to), list.len());
                list.push((e.from, e.to, e.w, e.atom));
            }
        }
    }
    if list.is_empty() {
        return None;
    }
    let mut dist = vec![0i128; n_nodes];
    let mut pred: Vec<Option<(usize, usize)>> = vec![None; n_nodes];
    let mut last = None;
    for _ in 0..n_nodes {
        last = None;
        for &(u, v, w, atom) in &list {
            if dist[u] + w < dist[v] {
                dist[v] = dist[u] + w;
                pred[v] = Some((u, atom));
                last = Some(v);
            }
        }
        last?;
    }
    let mut at = last?;
    for _ in 0..n_nodes {
        at = pred[at]?.0;
    }
    let (start, mut atoms) = (at, vec![]);
    loop {
        let (u, atom) = pred[at]?;
        atoms.push(atom);
        at = u;
        if at == start {
            break;
        }
    }
    atoms.sort_unstable();
    atoms.dedup();
    Some(atoms)
}

/// Bounded solver over at most `MAX_ATOMS` atoms.
#[derive(Clone, Debug, Default)]
pub struct UnsatEngine {
    atoms: Vec<AtomKind>,
}

impl UnsatEngine {
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds an atom and returns its index.
    pub fn add(&mut self, atom: AtomKind) -> Result<usize, String> {
        if self.atoms.len() >= MAX_ATOMS {
            return Err(format!("atom limit of {MAX_ATOMS} exceeded"));
        }
        self.atoms.push(atom);
        Ok(self.atoms.len() - 1)
    }

    /// Returns some unsatisfiable subset of `keep`, if `keep` is unsatisfiable.
    fn conflict(&self, keep: AtomSet, edges: &[Edge], n_nodes: usize) -> Option<Vec<usize>> {
        let mut slots: HashMap<&str, (&str, usize)> = HashMap::new();
        for (i, atom) in self.atoms.iter().enumerate().filter(|(i, _)| keep.contains(*i)) {
            if let AtomKind::Equality { slot, value, .. } = atom {
                // Slots read `subject:predicate`; multi-valued predicates never conflict.
                if slot.rsplit_once(':').is_some_and(|(_, predicate)| is_multi_valued(predicate)) {
                    continue;
                }
                let &mut (v, j) = slots.entry(slot).or_insert((value, i));
                if v != value {
                    return Some(vec![j, i]);
                }
            }
        }
        negative_cycle(edges, n_nodes, keep)
    }

    /// Checks consistency and minimizes a core by deletion, failing if `MAX_EDGES` is exceeded.
    pub fn try_check(&self) -> Result<MucTrace, String> {
        let mut edges = vec![];
        let mut nodes = HashMap::new();
        let stems = interval_stems(&self.atoms);
        for (i, a) in self.atoms.iter().enumerate() {
            compile(i, a, &stems, &mut nodes, &mut edges)?;
        }
        let n_nodes = nodes.len();
        let all = AtomSet::all(self.atoms.len());
        let Some(core) = self.conflict(all, &edges, n_nodes) else {
            return Ok(MucTrace { sat: true, explanation: "consistent".into(), ..Default::default() });
        };
        let mut keep = AtomSet::empty();
        for &i in &core {
            keep.insert(i);
        }
        for i in core {
            keep.remove(i);
            if self.conflict(keep, &edges, n_nodes).is_none() {
                keep.insert(i);
            }
        }
        let muc_indices: Vec<usize> = (0..self.atoms.len()).filter(|&i| keep.contains(i)).collect();
        let muc_labels: Vec<String> = muc_indices.iter().map(|&i| self.atoms[i].label().to_string()).collect();
        let explanation = format!("these constraints cannot hold together: {}", muc_labels.join(", "));
        Ok(MucTrace { sat: false, muc_indices, muc_labels, explanation })
    }

    /// Checks consistency and minimizes a core by deletion.
    pub fn check(&self) -> MucTrace {
        self.try_check().unwrap_or_else(|e| MucTrace { sat: false, explanation: e, ..Default::default() })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WhatIfFact {
    pub id: u64,
    pub atom: AtomKind,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WhatIfReport {
    pub base: MucTrace,
    /// Base facts plus hypotheticals; core indices run over that concatenation.
    pub combined: MucTrace,
    pub conflicting_base_ids: Vec<u64>,
    pub conflicting_hypothetical_ids: Vec<u64>,
    /// Set when the input was rejected; neither trace is then meaningful.
    pub error: Option<String>,
}

/// Checks the base facts alone and together with the hypotheticals.
pub fn what_if_evaluate(base_facts: &[WhatIfFact], hypotheticals: &[WhatIfFact]) -> WhatIfReport {
    let mut report = WhatIfReport::default();
    let mut engine = UnsatEngine::new();
    for (i, f) in base_facts.iter().chain(hypotheticals).enumerate() {
        if i == base_facts.len() {
            report.base = match engine.try_check() {
                Ok(t) => t,
                Err(e) => return WhatIfReport { error: Some(e), ..Default::default() },
            };
        }
        if let Err(e) = engine.add(f.atom.clone()) {
            return WhatIfReport { error: Some(e), ..Default::default() };
        }
    }
    report.combined = match engine.try_check() {
        Ok(t) => t,
        Err(e) => return WhatIfReport { error: Some(e), ..Default::default() },
    };
    if hypotheticals.is_empty() {
        report.base = report.combined.clone();
    }
    for &i in &report.combined.muc_indices {
        match base_facts.get(i) {
            Some(f) => report.conflicting_base_ids.push(f.id),
            None => report.conflicting_hypothetical_ids.push(hypotheticals[i - base_facts.len()].id),
        }
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;

    fn iv(label: &str, start: i64, end: i64) -> AtomKind {
        AtomKind::Interval { entity: "e".into(), label: label.into(), start, end }
    }

    fn allen(a: &str, b: &str, rel: AllenRel, label: &str) -> AtomKind {
        AtomKind::AllenRelation { a: a.into(), b: b.into(), rel, label: label.into() }
    }

    fn check(atoms: Vec<AtomKind>) -> MucTrace {
        let mut e = UnsatEngine::new();
        for a in atoms {
            e.add(a).unwrap();
        }
        e.check()
    }

    #[test]
    fn consistent_intervals() {
        assert!(check(vec![iv("a", 0, 5), iv("b", 6, 9), allen("a", "b", AllenRel::Before, "r")]).sat);
    }

    #[test]
    fn every_allen_relation_matches_its_intervals() {
        use AllenRel::*;
        let cases = [
            (Before, (0, 1), (2, 3)),
            (After, (2, 3), (0, 1)),
            (Meets, (0, 1), (1, 3)),
            (MetBy, (1, 3), (0, 1)),
            (Overlaps, (0, 2), (1, 3)),
            (OverlappedBy, (1, 3), (0, 2)),
            (Starts, (0, 1), (0, 3)),
            (StartedBy, (0, 3), (0, 1)),
            (During, (1, 2), (0, 3)),
            (Contains, (0, 3), (1, 2)),
            (Finishes, (2, 3), (0, 3)),
            (FinishedBy, (0, 3), (2, 3)),
            (Equals, (0, 3), (0, 3)),
        ];
        for (rel, a, b) in cases {
            for (other, ..) in cases {
                let t = check(vec![iv("a", a.0, a.1), iv("b", b.0, b.1), allen("a", "b", other, "r")]);
                assert_eq!(t.sat, rel == other, "{rel:?} vs {other:?}");
            }
        }
    }

    #[test]
    fn minimal_cores() {
        let atoms = vec![iv("a", 0, 5), iv("noise", 1, 2), iv("b", 6, 9), allen("a", "b", AllenRel::After, "r")];
        let t = check(atoms);
        assert!(!t.sat);
        assert!(t.muc_indices.contains(&3) && !t.muc_indices.contains(&1) && t.muc_indices.len() <= 3, "{t:?}");
        let cycle = |x: &str, y: &str, l: &str| AtomKind::DiffConstraint {
            x: x.into(),
            y: y.into(),
            max_diff: -1,
            label: l.into(),
        };
        let t = check(vec![cycle("p", "q", "1"), cycle("u", "v", "x"), cycle("q", "r", "2"), cycle("r", "p", "3")]);
        assert_eq!(t.muc_labels, ["1", "2", "3"]);
    }

    #[test]
    fn slot_contradiction_and_cap() {
        let eq = |v: &str, l: &str| AtomKind::Equality { slot: "port".into(), value: v.into(), label: l.into() };
        let base = [WhatIfFact { id: 7, atom: eq("80", "old") }];
        let r = what_if_evaluate(&base, &[WhatIfFact { id: 9, atom: eq("81", "new") }]);
        assert!(r.base.sat && !r.combined.sat);
        assert_eq!((r.conflicting_base_ids, r.conflicting_hypothetical_ids), (vec![7], vec![9]));
        let many = vec![WhatIfFact { id: 1, atom: eq("a", "l") }; MAX_ATOMS + 1];
        assert!(what_if_evaluate(&many, &[]).error.is_some());
        assert!(what_if_evaluate(&many[..MAX_ATOMS], &[]).error.is_none());
    }

    #[test]
    fn intervals_sharing_a_label_do_not_alias() {
        let job = |who: &str, start, end| AtomKind::Interval { entity: who.into(), label: "job".into(), start, end };
        let two = vec![job("alice", 0, 5), job("bob", 10, 20)];
        assert!(check(two.clone()).sat);
        // A label reference constrains every interval carrying it.
        let by = |max| AtomKind::DiffConstraint { x: "job.end".into(), y: "".into(), max_diff: max, label: "d".into() };
        assert!(check([two.clone(), vec![by(20)]].concat()).sat);
        assert_eq!(check([two.clone(), vec![by(9)]].concat()).muc_indices, [1, 2]);
        let review = [iv("review", 30, 40), allen("job", "review", AllenRel::Before, "r")];
        assert!(check([two, review.to_vec()].concat()).sat);
        assert!(!check(vec![job("alice", 0, 5), job("alice", 10, 20)]).sat);
    }

    #[test]
    fn multi_valued_slots_do_not_contradict() {
        let eq = |slot: &str, value: &str| AtomKind::Equality { slot: slot.into(), value: value.into(), label: value.into() };
        assert!(check(vec![eq("alice:uses", "vim"), eq("alice:uses", "git")]).sat);
        assert!(check(vec![eq("cache::get:calls load", "a"), eq("cache::get:calls load", "b")]).sat);
        assert!(!check(vec![eq("alice:lives in", "kobe"), eq("alice:lives in", "nara")]).sat);
    }

    #[test]
    fn edge_limit_fails_early() {
        let mut base: Vec<WhatIfFact> = (0..128)
            .map(|i| WhatIfFact {
                id: i,
                atom: AtomKind::Interval { entity: format!("e{i}"), label: "job".into(), start: 0, end: 1 },
            })
            .collect();
        base.push(WhatIfFact {
            id: 200,
            atom: AtomKind::DiffConstraint { x: "job.start".into(), y: "job.end".into(), max_diff: 0, label: "d".into() },
        });
        let r = what_if_evaluate(&base, &[]);
        assert!(r.error.as_deref().is_some_and(|e| e.contains("edge limit")), "{r:?}");
        let mut e = UnsatEngine::new();
        for f in &base {
            e.add(f.atom.clone()).unwrap();
        }
        assert!(e.try_check().is_err());
        let trace = e.check();
        assert!(!trace.sat && trace.explanation.contains("edge limit"));
    }

    #[test]
    fn parallel_edges_use_minimum_weight_for_muc() {
        let diff = |x: &str, y: &str, max_diff: i64, label: &str| AtomKind::DiffConstraint {
            x: x.into(),
            y: y.into(),
            max_diff,
            label: label.into(),
        };
        let t = check(vec![diff("a", "b", 5, "loose"), diff("a", "b", -1, "tight"), diff("b", "a", 0, "back")]);
        assert!(!t.sat);
        assert_eq!(t.muc_labels, ["tight", "back"]);
    }
}
