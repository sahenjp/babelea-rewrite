//! Counterfactual consistency over interval and difference constraints.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::facts::is_multi_valued;

pub const MAX_ATOMS: usize = 256;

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
    from: String,
    to: String,
    w: i128,
    atom: usize,
}

/// Variable fixed at time zero.
const ORIGIN: &str = "";

/// Variable stems of the intervals carrying each label.
type Stems<'a> = BTreeMap<&'a str, BTreeSet<String>>;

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

fn compile(i: usize, atom: &AtomKind, stems: &Stems, out: &mut Vec<Edge>) {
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
    let mut le = |x: &str, y: &str, w: i128| out.push(Edge { from: y.into(), to: x.into(), w, atom: i });
    match atom {
        AtomKind::Interval { entity, label, start, end } => {
            let own = format!("{entity}\0{label}");
            let stem = if stems.get(label.as_str()).is_some_and(|s| s.contains(&own)) { &own } else { label };
            let (s, e) = (format!("{stem}.start"), format!("{stem}.end"));
            le(&s, ORIGIN, *start as i128);
            le(ORIGIN, &s, -(*start as i128));
            le(&e, ORIGIN, *end as i128);
            le(ORIGIN, &e, -(*end as i128));
            le(&s, &e, 0);
        }
        AtomKind::DiffConstraint { x, y, max_diff, .. } => {
            for x in variables(x) {
                for y in variables(y) {
                    le(&x, &y, *max_diff as i128);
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
                    le(&s, &e, -1);
                    le(&t, &f, -1);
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
                        le(x, y, -1);
                    }
                    for (x, y) in eq {
                        le(x, y, 0);
                        le(y, x, 0);
                    }
                }
            }
        }
    }
}

/// Bellman-Ford from a virtual source; returns the atoms of a negative cycle.
fn negative_cycle(edges: &[&Edge]) -> Option<Vec<usize>> {
    let mut ids: HashMap<&str, usize> = HashMap::new();
    let mut id = |name| {
        let n = ids.len();
        *ids.entry(name).or_insert(n)
    };
    let list: Vec<(usize, usize, i128, usize)> =
        edges.iter().map(|e| (id(e.from.as_str()), id(e.to.as_str()), e.w, e.atom)).collect();
    let n = ids.len();
    let mut dist = vec![0i128; n];
    let mut pred: Vec<Option<(usize, usize)>> = vec![None; n];
    let mut last = None;
    for _ in 0..n {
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
    for _ in 0..n {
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
    fn conflict(&self, keep: &HashSet<usize>, edges: &[Edge]) -> Option<Vec<usize>> {
        let mut slots: HashMap<&str, (&str, usize)> = HashMap::new();
        for (i, atom) in self.atoms.iter().enumerate().filter(|(i, _)| keep.contains(i)) {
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
        let live: Vec<&Edge> = edges.iter().filter(|e| keep.contains(&e.atom)).collect();
        negative_cycle(&live)
    }

    /// Checks consistency and minimizes a core by deletion.
    pub fn check(&self) -> MucTrace {
        let mut edges = vec![];
        let stems = interval_stems(&self.atoms);
        for (i, a) in self.atoms.iter().enumerate() {
            compile(i, a, &stems, &mut edges);
        }
        let all: HashSet<usize> = (0..self.atoms.len()).collect();
        let Some(core) = self.conflict(&all, &edges) else {
            return MucTrace { sat: true, explanation: "consistent".into(), ..Default::default() };
        };
        let mut keep: HashSet<usize> = core.iter().copied().collect();
        for i in core {
            keep.remove(&i);
            if self.conflict(&keep, &edges).is_none() {
                keep.insert(i);
            }
        }
        let mut muc_indices: Vec<usize> = keep.into_iter().collect();
        muc_indices.sort_unstable();
        let muc_labels: Vec<String> = muc_indices.iter().map(|&i| self.atoms[i].label().to_string()).collect();
        let explanation = format!("these constraints cannot hold together: {}", muc_labels.join(", "));
        MucTrace { sat: false, muc_indices, muc_labels, explanation }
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
            report.base = engine.check();
        }
        if let Err(e) = engine.add(f.atom.clone()) {
            return WhatIfReport { error: Some(e), ..Default::default() };
        }
    }
    report.combined = engine.check();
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
}
