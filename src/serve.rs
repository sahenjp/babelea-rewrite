//! MCP server over stdio: one JSON-RPC message per line.

use crate::engine::{
    facts_stamp, has_metadata, load_facts, passage_id, BabeleaEngine, EngineConfig, EngineState, Snapshot, Stamp,
};
use crate::facts::{advisory_quarantine, FactFilter, FactStore};
use crate::json::Json;
use crate::obj;
use crate::search::{Options, Pack, Searcher, View};
use crate::store::{same_file, sidecar, store_files, Store};
mod dispatch;
mod schema;
mod sigma;
use std::io::{BufRead, Result, Write};

/// A read-only store searched together with the main one.
pub struct Mount {
    pub name: String,
    pub store: Store,
}

#[derive(PartialEq)]
struct FilterKey {
    revisions: Vec<(u64, u64, u64, u64)>,
    /// The main sidecar, then each mount's.
    sidecars: Vec<Stamp>,
    facet: Option<String>,
}

/// What decides which passages of a store a query may see.
#[derive(Clone, Copy)]
pub(crate) enum Visible<'a> {
    Store(&'a FactStore),
    /// Header-only; it cannot filter by facet.
    Filter(&'a FactFilter),
}

impl Visible<'_> {
    fn shows(self, id: u64, facet: Option<&str>, mount: &str) -> bool {
        match self {
            Self::Filter(filter) => !filter.is_hidden(id),
            Self::Store(facts) => {
                facts.is_live(id)
                    && !facts.is_challenger(id)
                    && facet.is_none_or(|f| f == mount || facts.get(id).is_some_and(|r| r.source_pack == f))
            }
        }
    }
}

/// Slots of the passages in `view` that `visible` does not show.
fn unseen<'a>(
    view: View<'a>,
    visible: Visible<'a>,
    facet: Option<&'a str>,
    mount: &'a str,
) -> impl Iterator<Item = u32> + 'a {
    view.seg.docs().iter().enumerate().filter(|(_, d)| d.text_len > 0).filter_map(move |(i, doc)| {
        let id = passage_id(doc.id, view.seg.session_name(doc.sess), doc.line, view.seg.text(doc));
        (!visible.shows(id, facet, mount)).then_some(i as u32)
    })
}

/// The main store with its mounts.
pub struct Memory {
    pub main: Store,
    pub mounts: Vec<Mount>,
    runtime: Option<EngineState>,
    searcher: Searcher,
    /// Slots left out of the current query, per view.
    hidden: Vec<Vec<u32>>,
    filter_key: Option<FilterKey>,
}

impl Memory {
    pub fn new(main: Store, mounts: Vec<Mount>) -> Self {
        Self { main, mounts, runtime: None, searcher: Searcher::new(), hidden: vec![], filter_key: None }
    }

    pub(crate) fn refresh(&mut self) -> Result<()> {
        self.main.refresh()?;
        self.mounts.iter_mut().try_for_each(|m| m.store.refresh())
    }

    /// Searches all stores after picking up changes from other processes.
    pub fn query(&mut self, q: &str, opt: &Options, labels: bool) -> Result<Pack<'_>> {
        self.run("", q, opt, labels)
    }

    /// Like [`Memory::query`] with labels, but leaves out notes of `session`.
    pub fn query_outside(&mut self, session: &str, q: &str, opt: &Options) -> Result<Pack<'_>> {
        self.run(session, q, opt, true)
    }

    /// Searches without leaking quarantined, disputed or retired passages.
    fn run(&mut self, session: &str, q: &str, opt: &Options, labels: bool) -> Result<Pack<'_>> {
        self.refresh()?;
        self.filter_key = None;
        let mut hidden = vec![];
        // Views with no trust metadata, where only quarantine applies and hits are checked alone.
        let mut unvetted = vec![];
        for store in std::iter::once(&self.main).chain(self.mounts.iter().map(|m| &m.store)) {
            let lazy = !has_metadata(store)?;
            let snapshot = if lazy { None } else { Snapshot::open(store)? };
            let loaded = if !lazy && snapshot.is_none() { Some(load_facts(store)?) } else { None };
            let visible = match (&snapshot, &loaded) {
                (Some(s), _) => Some(Visible::Filter(&s.filter)),
                (None, facts) => facts.as_ref().map(Visible::Store),
            };
            for view in store.views() {
                let mut slots = view.dead.to_vec();
                if !session.is_empty() {
                    slots.extend(view.seg.slots_named(session));
                }
                if let Some(visible) = visible {
                    slots.extend(unseen(view, visible, None, ""));
                }
                slots.sort_unstable();
                slots.dedup();
                hidden.push(slots);
                unvetted.push(lazy);
            }
        }
        self.hidden = hidden;
        if unvetted.iter().all(|&u| !u) {
            return Ok(self.search(q, opt, labels).0);
        }
        loop {
            let (pack, views) = self.search(q, opt, labels);
            let quarantined: Vec<(usize, u32)> = pack
                .hits
                .iter()
                .filter(|h| unvetted[h.view])
                .filter(|h| advisory_quarantine(&String::from_utf8_lossy(views[h.view].seg.text(h.doc))).is_some())
                .map(|h| {
                    let docs = views[h.view].seg.docs();
                    let slot = docs.iter().position(|d| std::ptr::eq(d, h.doc)).expect("a hit is in its view");
                    (h.view, slot as u32)
                })
                .collect();
            if quarantined.is_empty() {
                break;
            }
            for (view, slot) in quarantined {
                if let Err(at) = self.hidden[view].binary_search(&slot) {
                    self.hidden[view].insert(at, slot);
                }
            }
        }
        Ok(self.search(q, opt, labels).0)
    }

    pub(crate) fn query_filtered(
        &mut self,
        q: &str,
        opt: &Options,
        facet: Option<&str>,
        main: Visible<'_>,
        facts_file: Stamp,
    ) -> Result<(Pack<'_>, Vec<View<'_>>)> {
        let stores = std::iter::once(&self.main).chain(self.mounts.iter().map(|m| &m.store));
        let mut sidecars = vec![facts_file];
        for m in &self.mounts {
            sidecars.push(facts_stamp(m.store.path())?);
        }
        let key = FilterKey {
            revisions: stores.clone().map(Store::revision).collect(),
            sidecars,
            facet: facet.map(str::to_owned),
        };
        // Slot positions change on compaction, even when the live IDs do not.
        if self.filter_key.as_ref() != Some(&key) {
            let mut hidden = vec![];
            for (index, store) in stores.enumerate() {
                let name = if index == 0 { "" } else { self.mounts[index - 1].name.as_str() };
                let snapshot = if index > 0 && facet.is_none() { Snapshot::open(store)? } else { None };
                let loaded = if index > 0 && snapshot.is_none() { Some(load_facts(store)?) } else { None };
                let visible = match (&snapshot, &loaded) {
                    (Some(s), _) => Visible::Filter(&s.filter),
                    (None, Some(facts)) => Visible::Store(facts),
                    (None, None) => main,
                };
                for view in store.views() {
                    let mut slots = view.dead.to_vec();
                    slots.extend(unseen(view, visible, facet, name));
                    slots.sort_unstable();
                    slots.dedup();
                    hidden.push(slots);
                }
            }
            self.hidden = hidden;
            self.filter_key = Some(key);
        }
        Ok(self.search(q, opt, true))
    }

    fn search(&mut self, q: &str, opt: &Options, labels: bool) -> (Pack<'_>, Vec<View<'_>>) {
        let mut views: Vec<View> =
            std::iter::once(&self.main).chain(self.mounts.iter().map(|m| &m.store)).flat_map(Store::views).collect();
        views.iter_mut().zip(&self.hidden).for_each(|(v, h)| v.dead = h);
        let names: Vec<&str> = std::iter::once("").chain(self.mounts.iter().map(|m| m.name.as_str())).collect();
        let pack = self.searcher.search(&views, q, &Options { names: if labels { &names } else { &[] }, ..*opt });
        (pack, views)
    }
}

pub fn configure(mem: &mut Memory, config: EngineConfig, tombstone_path: Option<std::path::PathBuf>) -> Result<()> {
    let mut runtime = EngineState::open(mem, config)?;
    // A server refuses damaged sidecars at startup rather than mid-session.
    runtime.ensure(&mem.main)?;
    runtime.refresh_turns(&mem.main)?;
    if let Some(path) = tombstone_path {
        check_tombstone_path(&mem.main, &path)?;
        let retired = match std::fs::read_to_string(&path) {
            Ok(raw) if !raw.trim().is_empty() => {
                let Some(Json::Arr(ids)) = Json::parse(&raw) else {
                    return Err(dispatch::bad("invalid tombstone file"));
                };
                ids.iter().map(dispatch::fact_id).collect::<Result<Vec<_>>>()?
            }
            Ok(_) => vec![],
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => vec![],
            Err(e) => return Err(e),
        };
        runtime.tombstone_path = Some(path);
        let mut engine = BabeleaEngine { memory: &mut *mem, state: runtime };
        for id in retired {
            if engine.state.facts().is_live(id) {
                engine.tombstone(id)?;
            }
        }
        runtime = engine.state;
    }
    mem.runtime = Some(runtime);
    Ok(())
}

/// Rejects tombstone paths that could overwrite store files.
fn check_tombstone_path(store: &Store, path: &std::path::Path) -> Result<()> {
    let mut files = store_files(store.path());
    files.push(store.wal_path().to_owned());
    files.push(sidecar(store.path(), ".log"));
    // Log resets write through these temporary names.
    files.push(sidecar(store.path(), ".log.tmp"));
    files.push(sidecar(store.wal_path(), ".tmp"));
    for written in [path.to_owned(), sidecar(path, ".tmp")] {
        for file in &files {
            if same_file(&written, file)? {
                return Err(dispatch::bad("tombstone path conflicts with store files"));
            }
        }
    }
    Ok(())
}

fn call(mem: &mut Memory, name: &str, args: &Json) -> Result<(String, Json)> {
    let state = match mem.runtime.take() {
        Some(s) => s,
        None => EngineState::open(mem, EngineConfig::default())?,
    };
    let mut engine = BabeleaEngine { memory: mem, state };
    let result = engine.call(name, args);
    engine.memory.runtime = Some(engine.state);
    result
}

/// One line per store.
pub fn stats(mem: &mut Memory) -> Result<String> {
    let mut out = vec![];
    let mounts = mem.mounts.iter_mut().map(|m| (m.name.as_str(), &mut m.store));
    for (name, s) in std::iter::once(("main", &mut mem.main)).chain(mounts) {
        s.refresh()?;
        let (index, log) = s.disk_bytes();
        out.push(format!("{name}: {} passages, index {index} bytes, log {log} bytes", s.len()));
    }
    Ok(out.join("\n"))
}

/// Answers one message or batch; notifications get no reply.
pub fn handle(mem: &mut Memory, line: &str) -> Option<Json> {
    match Json::parse(line) {
        None => error(Json::Null, "-32700", "parse error"),
        Some(Json::Arr(batch)) if batch.is_empty() => error(Json::Null, "-32600", "invalid request"),
        Some(Json::Arr(batch)) => {
            let replies: Vec<Json> = batch.into_iter().filter_map(|req| answer(mem, req)).collect();
            (!replies.is_empty()).then_some(Json::Arr(replies))
        }
        Some(req) => answer(mem, req),
    }
}

fn error(id: Json, code: &str, msg: &str) -> Option<Json> {
    let e = obj! { "code" => Json::Num(code.into()), "message" => msg };
    Some(obj! { "jsonrpc" => "2.0", "id" => id, "error" => e })
}

fn answer(mem: &mut Memory, req: Json) -> Option<Json> {
    if !matches!(req, Json::Obj(_)) {
        return error(Json::Null, "-32600", "invalid request");
    }
    let id = req.get("id").cloned();
    if req.get("jsonrpc").is_some_and(|v| v.str() != Some("2.0"))
        || matches!(id, Some(Json::Bool(_) | Json::Arr(_) | Json::Obj(_)))
    {
        return error(Json::Null, "-32600", "invalid request");
    }
    let Some(method) = req.get("method").and_then(Json::str) else {
        // A bare result is a reply to a request this server never sends.
        return if req.get("result").is_some() {
            None
        } else {
            error(id.unwrap_or(Json::Null), "-32600", "invalid request")
        };
    };
    let id = id?;
    let params = req.get("params").cloned().unwrap_or(Json::Null);
    let result = match method {
        "initialize" => {
            let asked = params.get("protocolVersion").and_then(Json::str).unwrap_or("");
            let known = ["2024-11-05", "2025-03-26", "2025-06-18"];
            obj! {
                "protocolVersion" => if known.contains(&asked) { asked } else { known[2] },
                "capabilities" => obj! { "tools" => obj! {} },
                "serverInfo" => obj! { "name" => "babelea", "version" => env!("CARGO_PKG_VERSION") },
            }
        }
        "ping" => obj! {},
        "tools/list" => obj! { "tools" => schema::tools() },
        "tools/call" => {
            let name = params.get("name").and_then(Json::str).unwrap_or("");
            let empty = obj! {};
            let out = call(mem, name, params.get("arguments").unwrap_or(&empty));
            let content = |text: String| Json::Arr(vec![obj! {"type"=>"text","text"=>text}]);
            match out {
                Ok((text, data)) => obj! {"content"=>content(text),"structuredContent"=>data,"isError"=>false},
                Err(e) => obj! {"content"=>content(e.to_string()),"isError"=>true},
            }
        }
        _ => return error(id, "-32601", "method not found"),
    };
    Some(obj! { "jsonrpc" => "2.0", "id" => id, "result" => result })
}

/// Serves until the input closes.
pub fn serve(mem: &mut Memory, mut input: impl BufRead, mut output: impl Write) -> Result<()> {
    let mut line = vec![];
    while input.read_until(b'\n', &mut line)? > 0 {
        let text = String::from_utf8_lossy(&line);
        if !text.trim().is_empty() {
            if let Some(reply) = handle(mem, &text) {
                writeln!(output, "{reply}")?;
                output.flush()?;
            }
        }
        line.clear();
    }
    Ok(())
}

pub fn web_search(root: &std::path::Path, args: &Json) -> Result<Json> {
    sigma::web_result(root, std::path::Path::new("."), &dispatch::Args(args))
}
