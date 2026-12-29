/// `println!` that reports a closed pipe as an error instead of panicking.
macro_rules! say {
    ($($arg:tt)*) => {
        writeln!(std::io::stdout(), $($arg)*)?
    };
}

mod commands;
use bab::engine::{has_sidecars, BabeleaEngine, EngineConfig};
use bab::facts::{Fact, TrustTier};
use bab::hook;
use bab::index::Input;
use bab::json::Json;
use bab::search::Options;
use bab::serve::{serve, stats, Memory, Mount};
use bab::store::Store;
use bab::sys::{file_mtime_secs, local_day, slash_path};
use bab::text;
use std::io::{Error, ErrorKind, Read, Result, Write};
use std::path::{Path, PathBuf};

const USAGE: &str = "\
bab - token-budget memory for LLM agents

  bab build <store> <file|dir>... [--ext md,txt]     index text files, replacing the store
  bab add   <store> <text|-> [--session S] [--replace ID]
  bab rm    <store> <id>
  (add, rm, import, query, stats, hook, inspect and query-pack also take --wal FILE)
  bab import <store> <file.jsonl|->                  add notes, one JSON object per line
  bab query <store> <query> [--budget N] [--excerpt N] [--plain] [--mount NAME=STORE]...
  bab serve <store> [--mount [domain:]name=FILE]... [--no-phonetic]
            [--phonetic-weight F] [--stigmergy-max-waves N] [--auto-compact N]
            [--wal FILE] [--tombstone FILE]
  bab hook  <store> [--budget N] [--mount NAME=STORE]...    Claude Code hook, event on stdin
  bab stats <store> [--mount NAME=STORE]...

  babelea init <store>
  babelea run <file> <query> [--budget N] [--show-pack]
  babelea export <input> <store> [--pack NAME]
  babelea inspect <store>
  babelea query-pack <store> <query> [--top-k N] [--budget N] [--reason]
                     [--multihop] [--dedup] [--show-pack] [--mount NAME=STORE]...
  babelea sync <dir> <store> [--ext rs,py,ts,js,go,md,txt]
  babelea eval-smoke <store> <cases.jsonl> [--mount NAME=STORE] [--budget N] [--top-k N]
  babelea pipe <store> [--budget N] [--top-k N] [--reason]
  babelea diff <left> <right>
  babelea merge <base> <left> <right> <out>
  babelea what-if <store> <hypothetical_fact>...
  babelea web-search|web-sync <query> [--rustxng URL] [--budget N] [--ttl N] [--cache-dir DIR]
  babelea sigma-bench [--seed N]
  babelea hook prefetch <store> [query] [--session S] [--budget N] [--delta-budget N]
                        [--no-kv-delta] [--json] [--mount NAME=STORE]...
  babelea hook ingest <store> [text] [--session S] [--pack NAME] [--trust-tier TIER]
";

/// Files larger than this are data, not notes or source code.
const MAX_FILE: u64 = 8 << 20;
/// Largest text read from a file or pipe; bigger input fails instead of OOMing.
const MAX_INPUT: usize = 64 << 20;

fn usage(msg: impl Into<String>) -> Error {
    Error::new(ErrorKind::InvalidInput, msg.into())
}

/// Reads text refusing input past the cap, so a stray pipe cannot exhaust memory.
fn read_input(r: impl Read) -> Result<String> {
    let mut body = String::new();
    r.take(MAX_INPUT as u64 + 1).read_to_string(&mut body)?;
    if body.len() > MAX_INPUT {
        return Err(usage("input over 64 MiB"));
    }
    Ok(body)
}

/// Positional arguments and `--name value` options.
struct Args {
    pos: Vec<String>,
    opts: Vec<(String, String)>,
}

impl Args {
    fn parse(argv: impl Iterator<Item = String>, allowed: &[&str]) -> Result<Self> {
        let (mut pos, mut opts, mut it) = (vec![], vec![], argv);
        while let Some(a) = it.next() {
            match a.strip_prefix("--") {
                Some("") => pos.extend(it.by_ref()),
                Some(
                    n @ ("plain" | "show-pack" | "reason" | "multihop" | "dedup" | "json" | "no-kv-delta"
                    | "no-phonetic"),
                ) if allowed.contains(&n) => opts.push((n.into(), String::new())),
                Some(n) if allowed.contains(&n) => {
                    opts.push((n.into(), it.next().ok_or_else(|| usage(format!("--{n} needs a value")))?));
                }
                Some(n) => return Err(usage(format!("unknown option --{n}"))),
                None => pos.push(a),
            }
        }
        Ok(Self { pos, opts })
    }

    fn all<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a str> {
        self.opts.iter().filter(move |o| o.0 == name).map(|o| o.1.as_str())
    }

    fn number(&self, name: &str) -> Result<Option<u32>> {
        let v = self.all(name).last();
        v.map(|v| v.parse().map_err(|_| usage(format!("--{name} needs a number")))).transpose()
    }

    fn at(&self, i: usize, what: &str) -> Result<&str> {
        self.pos.get(i).map(String::as_str).ok_or_else(|| usage(format!("missing {what}")))
    }

    /// Rejects positional arguments past the first `n`.
    fn max(&self, n: usize) -> Result<()> {
        self.pos.get(n).map_or(Ok(()), |extra| Err(usage(format!("unexpected argument '{extra}'"))))
    }

    fn option(&self, key: &str) -> Option<&str> {
        self.opts.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
    }
    fn has(&self, key: &str) -> bool {
        self.option(key).is_some()
    }

    fn memory(&self, create: bool) -> Result<Memory> {
        let mount = |m: &str| {
            let (name, path) = m.split_once('=').ok_or_else(|| usage("--mount needs NAME=STORE"))?;
            Ok(Mount { name: name.into(), store: Store::open(Path::new(path), false)? })
        };
        let mounts = self.all("mount").map(mount).collect::<Result<_>>()?;
        let path = Path::new(self.at(0, "store")?);
        let main = match self.option("wal") {
            Some(p) => Store::open_with_log(path, create, Path::new(p))?,
            None => Store::open(path, create)?,
        };
        Ok(Memory::new(main, mounts))
    }
}

/// Collects regular files below `path`, skipping hidden entries and symlinks.
fn walk(path: &Path, exts: &[&str], out: &mut Vec<PathBuf>) -> Result<()> {
    let mut entries: Vec<_> = std::fs::read_dir(path)?.collect::<Result<_>>()?;
    entries.sort_by_key(|e| e.file_name());
    for e in entries {
        let (kind, p) = (e.file_type()?, e.path());
        if e.file_name().as_encoded_bytes().starts_with(b".") {
            continue;
        }
        let ext = p.extension().and_then(|x| x.to_str()).unwrap_or("");
        if kind.is_dir() {
            walk(&p, exts, out)?;
        } else if kind.is_file() && (exts.is_empty() || exts.contains(&ext)) {
            out.push(p);
        }
    }
    Ok(())
}

/// Day in the file name (`2026-12-25.md`), else the modification day.
fn day_of(path: &Path, meta: &std::fs::Metadata) -> i32 {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    text::iso_day(name).unwrap_or_else(|| local_day(file_mtime_secs(meta)))
}

fn build(args: &Args) -> Result<()> {
    let start = std::time::Instant::now();
    let store = Path::new(args.at(0, "store")?);
    args.at(1, "file or directory")?;
    let exts: Vec<&str> = args.all("ext").flat_map(|e| e.split(',')).map(|e| e.trim_start_matches('.')).collect();
    let (mut files, mut skipped) = (vec![], 0);
    for root in &args.pos[1..] {
        let root = Path::new(root);
        let mut found = vec![];
        if root.is_dir() {
            walk(root, &exts, &mut found)?;
        } else {
            found.push(root.to_owned());
        }
        for p in found {
            let at = |e: Error| Error::new(e.kind(), format!("{}: {e}", p.display()));
            let meta = std::fs::metadata(&p).map_err(at)?;
            let body =
                if meta.len() > MAX_FILE { None } else { String::from_utf8(std::fs::read(&p).map_err(at)?).ok() };
            let Some(body) = body.filter(|b| !b.contains('\0')) else {
                skipped += 1;
                continue;
            };
            // With several roots, relative names could collide, so keep the paths as given.
            let short = p.strip_prefix(root).ok().filter(|r| args.pos.len() == 2 && !r.as_os_str().is_empty());
            let name = short.unwrap_or(&p);
            files.push((slash_path(name), day_of(&p, &meta), body));
        }
    }
    let passages = files.iter().flat_map(|(name, day, body)| {
        text::passages(body).into_iter().map(move |(line, text)| (name.as_str(), *day, line, text))
    });
    let inputs: Vec<Input> =
        passages.map(|(session, day, line, text)| Input { id: 0, session, day, line, text, turn: false, tier: 0 }).collect();
    let mut s = Store::open(store, true)?;
    // A mistyped extension list must not empty an index.
    if !exts.is_empty() && files.is_empty() && !s.is_empty() {
        return Err(usage(format!("--ext {} matched no files; {} left as it was", exts.join(","), store.display())));
    }
    s.rebuild(&inputs)?;
    say!(
        "{} passages from {} files ({} skipped as binary or over 8 MiB), {:.1} KiB, {} ms",
        s.len(),
        files.len(),
        skipped,
        s.disk_bytes().0 as f64 / 1024.0,
        start.elapsed().as_millis()
    );
    Ok(())
}

/// Reads `(session, day, text)` rows, checking every line before any is stored.
fn parse_notes(lines: &str) -> Result<Vec<(String, i32, String)>> {
    let rows = lines.lines().enumerate().filter(|(_, l)| !l.trim().is_empty());
    rows.map(|(i, l)| {
        let bad = |what: &str| usage(format!("line {}: {what}", i + 1));
        let row = Json::parse(l).ok_or_else(|| bad("not JSON"))?;
        let get = |k: &str| row.get(k).and_then(Json::str);
        let day = match get("date") {
            Some(d) => text::iso_day(d).ok_or_else(|| bad("date must be YYYY-MM-DD"))?,
            None => text::today(),
        };
        let body = get("text").filter(|t| !t.trim().is_empty()).ok_or_else(|| bad("missing text"))?;
        let session = get("session").unwrap_or("");
        Store::check_note(session, body).map_err(|e| bad(&e.to_string()))?;
        Ok((session.into(), day, body.into()))
    })
    .collect()
}

/// Replaces a note under the trust rules that bind the MCP tools.
fn replace_note(store: Store, session: &str, body: &str, old: u64) -> Result<u64> {
    let mut engine = BabeleaEngine::new(Memory::new(store, vec![]), EngineConfig::default())?;
    let pack = if session.is_empty() { "cli" } else { session };
    // A replacement typed at the command line counts as corroborated.
    let fact = Fact::statement(0, body, pack, text::today(), TrustTier::L1Corroborated);
    Ok(engine.replace(fact, session, old)?.id)
}

fn remove(mut mem: Memory, id: u64) -> Result<()> {
    if has_sidecars(mem.main.path())? {
        // Facts and linked turns must not outlive the passage.
        return BabeleaEngine::new(mem, EngineConfig::default())?.tombstone(id);
    }
    let found = match u32::try_from(id) {
        Ok(id) => mem.main.delete(id)?,
        Err(_) => false,
    };
    found.then_some(()).ok_or_else(|| Error::new(ErrorKind::NotFound, format!("no passage #{id}")))
}

fn run() -> Result<()> {
    let mut argv = std::env::args().skip(1).peekable();
    let cmd = argv.next().unwrap_or_default();
    match cmd.as_str() {
        "build" => build(&Args::parse(argv, &["ext"])?),
        "add" => {
            let a = Args::parse(argv, &["session", "replace", "wal"])?;
            a.max(2)?;
            let mut body = a.at(1, "text")?.to_string();
            if body == "-" {
                body.clear();
                body = read_input(std::io::stdin())?;
            }
            let replace = a.number("replace")?;
            let mut store = a.memory(true)?.main;
            let session = a.all("session").last().unwrap_or("");
            let id = match replace {
                None => store.add(session, text::today(), &body, None)?.into(),
                Some(old) => replace_note(store, session, &body, old.into())?,
            };
            say!("#{id}");
            Ok(())
        }
        "import" => {
            let a = Args::parse(argv, &["wal"])?;
            a.max(2)?;
            let source = a.at(1, "file")?;
            let lines = if source == "-" {
                read_input(std::io::stdin())?
            } else {
                let file = std::fs::File::open(source).map_err(|e| Error::new(e.kind(), format!("{source}: {e}")))?;
                read_input(file)?
            };
            let rows = parse_notes(&lines)?;
            a.memory(true)?.main.add_many(&rows)?;
            say!("{} notes", rows.len());
            Ok(())
        }
        "rm" => {
            let a = Args::parse(argv, &["wal"])?;
            a.max(2)?;
            let id = a.at(1, "id")?.trim_start_matches('#').parse().map_err(|_| usage("id must be a number"))?;
            remove(a.memory(false)?, id)
        }
        "query" => {
            let a = Args::parse(argv, &["budget", "excerpt", "plain", "mount", "wal"])?;
            a.max(2)?;
            let mut mem = a.memory(false)?;
            let d = Options::default();
            let opt = Options {
                budget: a.number("budget")?.unwrap_or(d.budget),
                excerpt: a.number("excerpt")?.unwrap_or(d.excerpt),
                today: Some(text::today()),
                ..d
            };
            let pack = mem.query(a.at(1, "query")?, &opt, a.all("plain").next().is_none())?;
            if !pack.hits.is_empty() {
                say!("{}", pack.text());
            }
            Ok(())
        }
        "hook" if matches!(argv.peek().map(String::as_str), Some("prefetch" | "ingest")) => {
            commands::hook_command(&argv.next().unwrap(), argv)
        }
        "hook" => {
            let a = Args::parse(argv, &["budget", "mount", "wal"])?;
            a.max(1)?;
            let raw = read_input(std::io::stdin())?;
            let event = Json::parse(&raw).ok_or_else(|| usage("stdin is not a JSON hook event"))?;
            if let Some(out) = hook::handle(&mut a.memory(true)?, &event, a.number("budget")?.unwrap_or(256))? {
                say!("{out}");
            }
            Ok(())
        }
        "serve" => {
            let a = Args::parse(
                argv,
                &[
                    "mount",
                    "no-phonetic",
                    "phonetic-weight",
                    "stigmergy-max-waves",
                    "auto-compact",
                    "wal",
                    "tombstone",
                ],
            )?;
            a.max(1)?;
            let mut mem = a.memory(true)?;
            let weight = a
                .option("phonetic-weight")
                .unwrap_or("0.65")
                .parse::<f32>()
                .ok()
                .filter(|v| v.is_finite() && *v >= 0.)
                .ok_or_else(|| usage("invalid --phonetic-weight"))?;
            let config = bab::engine::EngineConfig {
                phonetic_enabled: !a.has("no-phonetic"),
                phonetic_weight: weight,
                stigmergy_max_waves: a.number("stigmergy-max-waves")?.unwrap_or(3).clamp(1, 5) as usize,
                auto_compact: a.number("auto-compact")?.map(|n| n as usize),
                ..Default::default()
            };
            bab::serve::configure(&mut mem, config, a.option("tombstone").map(PathBuf::from))?;
            serve(&mut mem, std::io::stdin().lock(), std::io::stdout().lock())
        }
        "stats" => {
            let a = Args::parse(argv, &["mount", "wal"])?;
            a.max(1)?;
            say!("{}", stats(&mut a.memory(false)?)?);
            Ok(())
        }
        "-V" | "--version" => {
            say!("bab {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        "" | "-h" | "--help" | "help" => {
            write!(std::io::stdout(), "{USAGE}")?;
            Ok(())
        }
        other => commands::run(other, argv),
    }
}

fn main() {
    if let Err(e) = run() {
        if e.kind() == ErrorKind::BrokenPipe {
            return;
        }
        let _ = writeln!(std::io::stderr(), "bab: {e}");
        std::process::exit(if e.kind() == ErrorKind::InvalidInput { 2 } else { 1 });
    }
}
