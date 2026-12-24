//! MCP server over stdio: one JSON-RPC message per line.

use crate::json::Json;
use crate::obj;
use crate::search::{Options, Pack, Searcher, View};
use crate::store::Store;
use crate::text;
use std::io::{BufRead, Result, Write};

/// A read-only store searched together with the main one.
pub struct Mount {
    pub name: String,
    pub store: Store,
}

/// The main store with its mounts.
pub struct Memory {
    pub main: Store,
    pub mounts: Vec<Mount>,
    searcher: Searcher,
    /// Slots left out of the current query, per view.
    hidden: Vec<Vec<u32>>,
}

impl Memory {
    pub fn new(main: Store, mounts: Vec<Mount>) -> Self {
        Self { main, mounts, searcher: Searcher::new(), hidden: vec![] }
    }

    fn refresh(&mut self) -> Result<()> {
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

    fn run(&mut self, session: &str, q: &str, opt: &Options, labels: bool) -> Result<Pack<'_>> {
        self.refresh()?;
        let mut views: Vec<View> =
            std::iter::once(&self.main).chain(self.mounts.iter().map(|m| &m.store)).flat_map(|s| s.views()).collect();
        if !session.is_empty() {
            let hide = |v: &View| {
                let mut slots: Vec<u32> = v.dead.iter().copied().chain(v.seg.slots_named(session)).collect();
                slots.sort_unstable();
                slots
            };
            self.hidden = views.iter().map(hide).collect();
            views.iter_mut().zip(&self.hidden).for_each(|(v, h)| v.dead = h);
        }
        let names: Vec<&str> = std::iter::once("").chain(self.mounts.iter().map(|m| m.name.as_str())).collect();
        Ok(self.searcher.search(&views, q, &Options { names: if labels { &names } else { &[] }, ..*opt }))
    }
}

const LIMIT: u32 = 131_072;

fn tools() -> Json {
    let text = |d: &str| obj! { "type" => "string", "description" => d };
    let int = |d: &str| obj! { "type" => "integer", "description" => d };
    let tool = |name: &str, about: &str, props: Json, required: &[&str]| {
        obj! {
            "name" => name,
            "description" => about,
            "inputSchema" => obj! {
                "type" => "object",
                "properties" => props,
                "required" => Json::Arr(required.iter().map(|&r| r.into()).collect()),
            },
        }
    };
    Json::Arr(vec![
        tool(
            "babelea_query",
            "Search memory and return the most relevant passages within a token budget. Each passage starts with \
             its source: [file:line], or [#id date] for a saved note. Empty when nothing matches.",
            obj! {
                "query" => text("What to look for, in English or Japanese. Relative dates such as 'last week' work."),
                "budget_tokens" => int("Token budget for the reply (default 500)."),
                "excerpt_tokens" => int("Longest excerpt per passage (default 160)."),
            },
            &["query"],
        ),
        tool(
            "babelea_upsert",
            "Save a self-contained note to memory. Returns its id.",
            obj! {
                "text" => text("The note. An optional 'Name: ' prefix records who said it."),
                "session" => text("Groups consecutive notes, such as the turns of one conversation."),
                "supersede_fact_id" => text("Id of an outdated note that this one replaces."),
            },
            &["text"],
        ),
        tool("babelea_tombstone", "Delete a saved note.", obj! { "fact_id" => text("Id of the note.") }, &["fact_id"]),
        tool("babelea_stats", "Count passages and bytes per store.", obj! {}, &[]),
    ])
}

fn call(mem: &mut Memory, name: &str, args: &Json) -> std::result::Result<String, String> {
    let fail = |e: std::io::Error| e.to_string();
    let need = |k: &str| args.get(k).and_then(Json::str).ok_or(format!("missing string argument '{k}'"));
    let number = |k: &str, default: u32| match args.get(k) {
        None | Some(Json::Null) => Ok(default),
        Some(v) => v.u32().map(|n| n.min(LIMIT)).ok_or(format!("'{k}' must be a non-negative integer")),
    };
    let id = |k: &str| match args.get(k) {
        None | Some(Json::Null) => Ok(None),
        Some(v) => v.u32().map(Some).ok_or(format!("'{k}' is not a note id")),
    };
    match name {
        "babelea_query" => {
            let opt = Options {
                budget: number("budget_tokens", 500)?,
                excerpt: number("excerpt_tokens", 160)?,
                today: Some(text::today()),
                ..Options::default()
            };
            mem.query(need("query")?, &opt, true).map(|p| p.text()).map_err(fail)
        }
        "babelea_upsert" => {
            let session = args.get("session").or(args.get("pack")).and_then(Json::str).unwrap_or("");
            let id = mem.main.add(session, text::today(), need("text")?, id("supersede_fact_id")?).map_err(fail)?;
            Ok(format!("saved #{id}"))
        }
        "babelea_tombstone" => {
            let id = id("fact_id")?.ok_or("missing argument 'fact_id'")?;
            let found = mem.main.delete(id).map_err(fail)?;
            if found { Ok(format!("deleted #{id}")) } else { Err(format!("no note #{id}")) }
        }
        "babelea_stats" => stats(mem).map_err(fail),
        _ => Err(format!("unknown tool '{name}'")),
    }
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

/// Answers one message; notifications get no reply.
pub fn handle(mem: &mut Memory, line: &str) -> Option<Json> {
    let error = |id: Json, code: &str, msg: &str| {
        let e = obj! { "code" => Json::Num(code.into()), "message" => msg };
        Some(obj! { "jsonrpc" => "2.0", "id" => id, "error" => e })
    };
    let Some(req) = Json::parse(line) else { return error(Json::Null, "-32700", "parse error") };
    let id = req.get("id").cloned();
    let Some(method) = req.get("method").and_then(Json::str) else {
        // A bare result is a reply to a request this server never sends.
        return if req.get("result").is_some() { None } else { error(id.unwrap_or(Json::Null), "-32600", "invalid request") };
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
        "tools/list" => obj! { "tools" => tools() },
        "tools/call" => {
            let name = params.get("name").and_then(Json::str).unwrap_or("");
            let empty = obj! {};
            let out = call(mem, name, params.get("arguments").unwrap_or(&empty));
            let failed = out.is_err();
            let body = obj! { "type" => "text", "text" => out.unwrap_or_else(|e| e) };
            obj! { "content" => Json::Arr(vec![body]), "isError" => failed }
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
