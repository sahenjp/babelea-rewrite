use super::{usage, walk, Args, MAX_FILE, USAGE};
use bab::engine::{BabeleaEngine, EngineConfig, QueryOptions};
use bab::facts::{atomize_code, atomize_prose, Fact, FactStore, TrustTier, DERIVED_BIT};
use bab::federated::{epistemic_diff, epistemic_merge, FactSnapshot};
use bab::serve::Memory;
use bab::spanmdl::{SpanIndex, SpanQuery, SpanRecord};
use bab::store::Store;
use std::collections::{BTreeMap, HashMap};
use std::hash::{DefaultHasher, Hash, Hasher};
use bab::whatif::{what_if_evaluate, AtomKind, WhatIfFact};
use bab::{hook, json::Json, obj, text};
use std::io::{BufRead, Error, Read, Result, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::OnceLock;

fn engine(path: &str, create: bool) -> Result<BabeleaEngine> {
    BabeleaEngine::new(Memory::new(Store::open(Path::new(path), create)?, vec![]), EngineConfig::default())
}

fn unescape(s: &str) -> String {
    let mut chars = s.chars();
    let mut out = String::new();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('n') => out.push('\n'),
            Some('r') => out.push('\r'),
            Some('t') => out.push('\t'),
            Some('\\') => out.push('\\'),
            Some(c) => {
                out.push('\\');
                out.push(c)
            }
            None => out.push('\\'),
        }
    }
    out
}

fn read_rows(path: &Path, pack: &str) -> Result<Vec<(u32, Fact)>> {
    let body = std::fs::read_to_string(path)?;
    let day = text::today();
    let tier = TrustTier::L1Corroborated;
    let ext = path.extension().and_then(|v| v.to_str()).unwrap_or("");
    let mut rows = vec![];
    if matches!(ext, "bfacts" | "tsv") {
        for (i, line) in body.lines().enumerate() {
            if line.trim().is_empty() || line.starts_with('#') {
                continue;
            }
            let cols: Vec<_> = line.split('\t').map(unescape).collect();
            let (name, title, statement) = match cols.as_slice() {
                [name, title, _, _, statement, ..] => (name, title, statement),
                [name, title, statement] => (name, title, statement),
                [title, statement] => (&String::new(), title, statement),
                _ => return Err(usage(format!("invalid TSV line {}", i + 1))),
            };
            if statement.trim().is_empty() {
                return Err(usage(format!("empty statement on line {}", i + 1)));
            }
            let f =
                Fact::statement(0, statement, if name.is_empty() { pack } else { name }, day, tier).with_title(title);
            rows.push((i as u32 + 1, f));
        }
    } else {
        let code = atomize_code(&bab::sys::slash_path(path), &body);
        if code.is_empty() {
            for (i, line) in body.lines().enumerate() {
                rows.extend(
                    atomize_prose(line).into_iter().map(|s| (i as u32 + 1, Fact::statement(0, &s, pack, day, tier))),
                );
            }
        } else {
            rows.extend(code.into_iter().map(|c| (c.line, Fact::code(0, &c, pack, day, tier))));
        }
    }
    Ok(rows)
}

/// Facts with their source line.
type Rows = Vec<(u32, Fact)>;

fn read_entry(root: &Path, path: &Path) -> Result<Rows> {
    let rel = path.strip_prefix(root).unwrap_or(path);
    let skipped = |c: std::path::Component| {
        matches!(c.as_os_str().to_str(), Some("target" | "node_modules" | "vendor" | "dist"))
    };
    if rel.components().any(skipped) || path.metadata()?.len() > MAX_FILE {
        return Ok(vec![]);
    }
    match read_rows(path, &bab::sys::slash_path(rel)) {
        Err(e) if e.kind() == std::io::ErrorKind::InvalidData => Ok(vec![]),
        rows => rows,
    }
}

/// Reads files on several threads, keeping their order.
fn read_tree(root: &Path, files: &[PathBuf]) -> Result<Rows> {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(8));
    let next = AtomicUsize::new(0);
    let done: Vec<OnceLock<Result<Rows>>> = files.iter().map(|_| OnceLock::new()).collect();
    std::thread::scope(|scope| {
        for _ in 0..threads.min(files.len()) {
            scope.spawn(|| loop {
                let i = next.fetch_add(1, Relaxed);
                let Some(path) = files.get(i) else { break };
                let _ = done[i].set(read_entry(root, path));
            });
        }
    });
    let mut rows = vec![];
    for slot in done {
        rows.extend(slot.into_inner().expect("every file was read")?);
    }
    Ok(rows)
}

fn compile(a: &Args, sync: bool) -> Result<()> {
    let input = Path::new(a.at(0, "input")?);
    let path = a.at(1, "output store")?;
    let mut rows = vec![];
    if sync {
        let mut exts = a.all("ext").flat_map(|v| v.split(',')).map(|v| v.trim_start_matches('.')).collect::<Vec<_>>();
        if exts.is_empty() {
            exts.extend(["rs", "py", "ts", "tsx", "js", "jsx", "go", "txt", "md", "rst", "toml", "yaml", "yml"])
        }
        let mut files = vec![];
        walk(input, &exts, &mut files)?;
        rows = read_tree(input, &files)?;
    } else {
        rows = read_rows(input, a.option("pack").unwrap_or("default"))?
    }
    let mut e = engine(path, true)?;
    e.rebuild(rows)?;
    let s = &e.memory.main;
    say!("facts compiled: {}\noutput: {path} ({} bytes)", s.len(), s.disk_bytes().0);
    Ok(())
}

fn inspect(a: &Args) -> Result<()> {
    let path = a.at(0, "store")?;
    let mut e = BabeleaEngine::new(a.memory(false)?, EngineConfig::default())?;
    let (entities, packs) = e.summary()?;
    let s = &e.memory.main;
    let [base, delta] = s.views();
    let (index, log) = s.disk_bytes();
    say!("file: {path}\nsegment: BABSEG v1\ngeneration: {}\nbase_facts: {}\ndelta_facts: {}\nnum_facts: {}\nnum_entities: {}\nindex_bytes: {index}\nlog_bytes: {log}\ndisk_bytes: {}\nfacets: {packs:?}",base.seg.gen(),base.seg.len(),delta.seg.len(),s.len(),entities,index+log);
    Ok(())
}

fn smoke(a: &Args, e: &mut BabeleaEngine, opt: &QueryOptions) -> Result<()> {
    let raw = std::fs::read_to_string(a.at(1, "cases")?)?;
    let (mut pass, mut total) = (0, 0);
    for (line_no, line) in raw.lines().enumerate() {
        if line.trim().is_empty() || line.trim_start().starts_with('#') {
            continue;
        }
        total += 1;
        let mut test = || -> Result<()> {
            let row = Json::parse(line).ok_or_else(|| usage("invalid JSON"))?;
            let get = |k| row.get(k).and_then(Json::str);
            let query = get("query").ok_or_else(|| usage("missing query"))?;
            let top = match get("mode").unwrap_or("query") {
                "query" => e.query(query, opt)?.into_iter().next().map(|h| h.text),
                "stigmergy" => e
                    .stigmergy(query, opt, row.get("max_waves").and_then(Json::u32).unwrap_or(3) as usize)?
                    .hits
                    .into_iter()
                    .next()
                    .map(|h| h.hit.text),
                _ => return Err(usage("unsupported mode")),
            };
            let expected = get("expect_top_contains").or_else(|| get("expect_contains"));
            let forbidden = get("forbid_top_contains");
            let passthrough = row.get("expect_passthrough").and_then(Json::bool);
            if expected.is_none() && forbidden.is_none() && passthrough.is_none() {
                return Err(usage("no assertions specified"));
            }
            let text = top.as_deref().unwrap_or("");
            if expected.is_some_and(|s| !text.contains(s))
                || forbidden.is_some_and(|s| text.contains(s))
                || passthrough.is_some_and(|b| b != top.is_none())
            {
                return Err(Error::other(format!(
                    "{query:?} top={text:?} expected={expected:?} forbidden={forbidden:?} passthrough={passthrough:?}"
                )));
            }
            Ok(())
        };
        match test() {
            Ok(()) => pass += 1,
            Err(err) => eprintln!("FAIL line {}: {err}", line_no + 1),
        }
    }
    if total == 0 || pass != total {
        return Err(Error::other(format!("eval-smoke: FAIL ({pass}/{total})")));
    }
    say!("eval-smoke: PASS ({pass}/{total})");
    Ok(())
}

fn retrieve(a: &Args, cmd: &str) -> Result<()> {
    let mut e = BabeleaEngine::new(a.memory(false)?, EngineConfig::default())?;
    let budget = a.number("budget")?.unwrap_or(256);
    let top = a.number("top-k")?.unwrap_or(16).min(4096);
    if cmd == "eval-smoke" {
        return smoke(a, &mut e, &QueryOptions { budget, top_k: top as usize, ..Default::default() });
    }
    let mut ask = |q: &str, row: &Json| {
        let setting = |k: &str, default: Json| row.get(k).cloned().unwrap_or(default);
        let reason = setting("reason", a.has("reason").into());
        let multihop = setting("multihop", (a.has("multihop") || reason.bool() == Some(true)).into());
        e.call(
            "babelea_query",
            &obj! {
                "query"=>q, "budget_tokens"=>setting("budget_tokens",setting("budget",(budget as u64).into())),
                "top_k"=>setting("top_k",(top as u64).into()),"facet"=>setting("facet",Json::Null),
                "reason"=>reason, "multihop"=>multihop, "dedup"=>setting("dedup",a.has("dedup").into())
            },
        )
    };
    if cmd == "pipe" {
        let mut stdout = std::io::stdout().lock();
        for (i, line) in std::io::stdin().lock().lines().enumerate() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            if line.trim_start().starts_with('{') {
                let row = Json::parse(&line).ok_or_else(|| usage(format!("invalid JSON on line {}", i + 1)))?;
                let q = row.get("query").and_then(Json::str).ok_or_else(|| usage("missing query"))?;
                let (body, r) = ask(q, &row)?;
                let data = obj! {
                    "id"=>row.get("id").cloned().unwrap_or_else(||i.to_string().into()),"query"=>q,
                    "passthrough"=>body.is_empty(),"pack"=>body,"tokens"=>r.get("total_tokens").cloned().unwrap_or(Json::Null),
                    "hits"=>r.get("hits").and_then(Json::arr).map_or(0,|h|h.len() as u64),
                    "abstain"=>r.get("abstain").cloned().unwrap_or(Json::Null),
                    "synthesized"=>r.get("best_synthesis").cloned().unwrap_or(Json::Null)
                };
                writeln!(stdout, "{data}")?;
            } else {
                let (body, _) = ask(line.trim(), &Json::Null)?;
                writeln!(stdout, "{body}")?;
            }
            stdout.flush()?;
        }
    } else {
        let (body, r) = ask(a.at(1, "query")?, &Json::Null)?;
        let count = r.get("hits").and_then(Json::arr).map_or(0, <[Json]>::len);
        say!("hits: {count}, packed: {count}\npack_tokens: {} (budget {budget})", r.get("total_tokens").unwrap());
        if a.has("reason") {
            say!(
                "passthrough: {}\nreasoning_abstain: {}",
                r.get("passthrough").unwrap(),
                r.get("abstain").unwrap()
            );
            if let Some(s) = r.get("best_synthesis").and_then(Json::str) {
                say!("synthesized: {s}");
            }
        }
        if a.has("show-pack") {
            say!("pack text:\n{body}");
        }
    }
    Ok(())
}

fn slot(f: &Fact) -> String {
    f.slot_key
        .as_ref()
        .map(|k| format!("{}:{}", k.subject, k.predicate))
        .unwrap_or_else(|| format!("{}:{}", f.source_pack, f.id))
}

fn snapshot(facts: &FactStore) -> Vec<FactSnapshot> {
    facts
        .facts()
        .filter(|f| f.id & DERIVED_BIT == 0 && facts.is_live(f.id))
        .map(|f| FactSnapshot {
            id: f.id,
            slot_key: slot(f),
            text: f.text.clone(),
            trust_tier: f.trust_tier as u8,
            valid_from: f.validity.from,
            superseded: false,
        })
        .collect()
}

fn hypothetical(f: &Fact) -> WhatIfFact {
    WhatIfFact {
        id: f.id,
        atom: AtomKind::Equality {
            slot: slot(f),
            value: f.object.as_ref().unwrap_or(&f.text).to_lowercase(),
            label: f.text.clone(),
        },
    }
}

/// Facts keyed by content, so renumbering between stores is not a change.
fn content_snapshot(facts: &FactStore) -> Vec<FactSnapshot> {
    let mut seen: HashMap<u64, u64> = HashMap::new();
    let mut out = snapshot(facts);
    for f in &mut out {
        // A fact with no slot is known by its text alone.
        if facts.get(f.id).is_some_and(|x| x.slot_key.is_none()) {
            f.slot_key = f.text.clone();
        }
        let mut h = DefaultHasher::new();
        (&f.slot_key, &f.text).hash(&mut h);
        let key = h.finish();
        let copy = seen.entry(key).or_insert(0);
        (key, *copy).hash(&mut h);
        *copy += 1;
        f.id = h.finish();
    }
    out
}

/// Pairs a removed and an added fact that alone hold one slot.
fn modifications(removed: &mut Vec<FactSnapshot>, added: &mut Vec<FactSnapshot>) -> Vec<(FactSnapshot, FactSnapshot)> {
    let count = |v: &[FactSnapshot]| {
        let mut n = BTreeMap::new();
        v.iter().for_each(|f| *n.entry(f.slot_key.clone()).or_insert(0) += 1);
        n
    };
    let (old, new) = (count(removed), count(added));
    let mut out = vec![];
    removed.retain(|r| {
        if old.get(&r.slot_key) != Some(&1) || new.get(&r.slot_key) != Some(&1) {
            return true;
        }
        let at = added.iter().position(|a| a.slot_key == r.slot_key).expect("counted above");
        out.push((r.clone(), added.remove(at)));
        false
    });
    out
}

fn what_if(a: &Args) -> Result<()> {
    let mut e = engine(a.at(0, "store")?, false)?;
    a.at(1, "hypothetical fact")?;
    let facts = e.facts()?;
    let base = facts
        .facts()
        .filter(|f| facts.is_live(f.id) && !facts.is_challenger(f.id) && f.id & DERIVED_BIT == 0)
        .map(hypothetical)
        .collect::<Vec<_>>();
    let changes = a.pos[1..]
        .iter()
        .enumerate()
        .map(|(i, s)| {
            hypothetical(&Fact::statement(
                DERIVED_BIT + i as u64,
                s,
                "what-if",
                text::today(),
                TrustTier::L1Corroborated,
            ))
        })
        .collect::<Vec<_>>();
    let r = what_if_evaluate(&base, &changes);
    if let Some(err) = r.error {
        return Err(Error::other(err));
    }
    say!(
        "what-if: {}\nMucTrace: {:?}\n{}",
        if r.combined.sat { "SAT" } else { "UNSAT" },
        r.combined.muc_labels,
        r.combined.explanation
    );
    Ok(())
}

pub(super) fn hook_command(mode: &str, argv: impl Iterator<Item = String>) -> Result<()> {
    let allowed: &[&str] = if mode == "prefetch" {
        &["session", "budget", "delta-budget", "no-kv-delta", "json", "mount", "wal"]
    } else {
        &["session", "pack", "trust-tier", "wal"]
    };
    let a = Args::parse(argv, allowed)?;
    a.max(2)?;
    let (body, sid) = if let Some(s) = a.pos.get(1) {
        (s.clone(), None)
    } else {
        let mut raw = String::new();
        std::io::stdin().read_to_string(&mut raw)?;
        hook::payload(&raw)
    };
    let session = a.option("session").or(sid.as_deref()).unwrap_or("default");
    let mut e = BabeleaEngine::new(a.memory(true)?, EngineConfig::default())?;
    if body.trim().is_empty() {
        return Ok(());
    }
    if mode == "prefetch" {
        let r = hook::prefetch(
            &mut e,
            session,
            &body,
            a.number("budget")?.unwrap_or(256),
            a.number("delta-budget")?.unwrap_or(64),
            !a.has("no-kv-delta"),
        )?;
        if a.has("json") {
            say!("{r}");
        } else if let Some(text) = r.get("text").and_then(Json::str).filter(|s| !s.is_empty()) {
            say!("{text}");
        }
    } else {
        let n = hook::ingest(
            &mut e,
            session,
            &body,
            a.option("pack").unwrap_or("hook"),
            a.option("trust-tier").unwrap_or("L0Staging"),
        )?;
        e.compact()?;
        say!("ingested: {n}");
    }
    Ok(())
}

pub(super) fn run(cmd: &str, argv: impl Iterator<Item = String>) -> Result<()> {
    let options: &[&str] = match cmd {
        "init" | "diff" | "merge" | "what-if" => &[],
        "inspect" => &["wal"],
        "export" => &["pack"],
        "sync" => &["ext"],
        "run" => &["budget", "show-pack"],
        "query-pack" | "eval-smoke" | "pipe" => {
            &["budget", "top-k", "reason", "multihop", "dedup", "mount", "show-pack", "wal"]
        }
        "web-search" | "web-sync" => &["rustxng", "budget", "ttl", "cache-dir", "json"],
        "sigma-bench" => &["seed"],
        _ => return Err(usage(format!("unknown command '{cmd}'\n\n{USAGE}"))),
    };
    let a = Args::parse(argv, options)?;
    a.max(match cmd {
        "sigma-bench" => 0,
        "init" | "inspect" | "pipe" | "web-search" | "web-sync" => 1,
        "merge" => 4,
        "what-if" => usize::MAX,
        _ => 2,
    })?;
    match cmd {
        "init" => {
            let path = a.at(0, "store")?;
            let mut store = Store::open(Path::new(path), true)?;
            let exists = store.disk_bytes() != (0, 0);
            if !Path::new(path).exists() {
                store.compact_now()?
            }
            say!("babelea init: {path} ({})", if exists { "already_exists" } else { "created" });
        }
        "run" => {
            let input = a.at(0, "file")?;
            let rows = read_rows(Path::new(input), input)?;
            let index = rows
                .into_iter()
                .enumerate()
                .map(|(i, (_, f))| SpanRecord::new(i.to_string(), f.text))
                .collect::<SpanIndex>();
            let budget = a.number("budget")?.unwrap_or(256);
            let r = index.search(&SpanQuery::new(a.at(1, "query")?, budget));
            say!(
                "facts: {}\npack facts: {}\npack tokens: {} (budget {budget})",
                index.len(),
                r.spans.len(),
                r.total_tokens
            );
            if a.has("show-pack") {
                say!("pack text:\n{}", r.packed);
            }
        }
        "export" | "sync" => return compile(&a, cmd == "sync"),
        "inspect" => return inspect(&a),
        "query-pack" | "eval-smoke" | "pipe" => return retrieve(&a, cmd),
        "diff" => {
            let mut d = epistemic_diff(
                &content_snapshot(engine(a.at(0, "left")?, false)?.facts()?),
                &content_snapshot(engine(a.at(1, "right")?, false)?.facts()?),
            );
            d.modified.extend(modifications(&mut d.removed, &mut d.added));
            say!(
                "added: {} removed: {} modified: {} unchanged: {}",
                d.added.len(),
                d.removed.len(),
                d.modified.len(),
                d.unchanged_count
            );
            for f in d.removed {
                say!("- {}", f.text);
            }
            for f in d.added {
                say!("+ {}", f.text);
            }
            for (l, r) in d.modified {
                say!("~ {} -> {}", l.text, r.text);
            }
        }
        "merge" => {
            let mut base = engine(a.at(0, "base")?, false)?;
            let mut left = engine(a.at(1, "left")?, false)?;
            let mut right = engine(a.at(2, "right")?, false)?;
            let (left, right) = (left.facts()?, right.facts()?);
            let m = epistemic_merge(&snapshot(base.facts()?), &snapshot(left), &snapshot(right));
            let mut e = engine(a.at(3, "output")?, true)?;
            let rows = m
                .merged
                .iter()
                .enumerate()
                .map(|(i, f)| {
                    let source = [left, right]
                        .into_iter()
                        .filter_map(|facts| facts.get(f.id))
                        .find(|row| {
                            row.text == f.text
                                && row.trust_tier as u8 == f.trust_tier
                                && row.validity.from == f.valid_from
                        })
                        .ok_or_else(|| Error::other("merged fact has no source"))?;
                    Ok((i as u32 + 1, source.clone()))
                })
                .collect::<Result<Vec<_>>>()?;
            e.rebuild(rows)?;
            say!("merged: {} disputes: {}", m.merged.len(), m.disputes.len());
            for d in m.disputes {
                say!("{} {}", d.relation, d.slot_key);
            }
        }
        "what-if" => return what_if(&a),
        "web-search" | "web-sync" => {
            let args = obj! {"query"=>a.at(0,"query")?,"rustxng_url"=>a.option("rustxng").unwrap_or("http://127.0.0.1:29483"),"budget_tokens"=>a.number("budget")?.unwrap_or(500) as u64,"ttl_secs"=>a.number("ttl")?.unwrap_or(900) as u64,"force_refresh"=>cmd=="web-sync"};
            let r = bab::serve::web_search(Path::new(a.option("cache-dir").unwrap_or(".babelea-web")), &args)?;
            if a.has("json") {
                say!("{r}");
            } else {
                say!("{}", r.get("pack_text").unwrap().str().unwrap());
            }
        }
        "sigma-bench" => {
            let seed = a
                .option("seed")
                .map(|s| s.strip_prefix("0x").map_or_else(|| s.parse(), |s| u64::from_str_radix(s, 16)))
                .transpose()
                .map_err(|_| usage("invalid seed"))?
                .unwrap_or(0x516a2026);
            let r = bab::proof::sigma_bench(seed);
            say!(
                "{}\nseed: {seed} overall_score: {:.4} all_passed: {}",
                r.markdown_table, r.overall_score, r.all_passed
            );
            if !r.all_passed {
                return Err(Error::other("sigma-bench failed"));
            }
        }
        _ => unreachable!(),
    }
    Ok(())
}
