use bab::hook;
use bab::index::Input;
use bab::json::Json;
use bab::search::Options;
use bab::serve::{serve, stats, Memory, Mount};
use bab::store::Store;
use bab::sys::local_day;
use bab::text;
use std::io::{Error, ErrorKind, Read, Result};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

const USAGE: &str = "\
bab - token-budget memory for LLM agents

  bab build <store> <file|dir>... [--ext md,txt]     index text files, replacing the store
  bab add   <store> <text|-> [--session S] [--replace ID]
  bab rm    <store> <id>
  bab import <store> <file.jsonl|->                  add notes, one JSON object per line
  bab query <store> <query> [--budget N] [--excerpt N] [--plain] [--mount NAME=STORE]...
  bab serve <store> [--mount NAME=STORE]...          MCP server on stdio
  bab hook  <store> [--budget N] [--mount NAME=STORE]...    Claude Code hook, event on stdin
  bab stats <store> [--mount NAME=STORE]...
";

/// Files larger than this are data, not notes or source code.
const MAX_FILE: u64 = 8 << 20;

fn usage(msg: impl Into<String>) -> Error {
    Error::new(ErrorKind::InvalidInput, msg.into())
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
                Some("plain") if allowed.contains(&"plain") => opts.push(("plain".into(), String::new())),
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

    fn memory(&self, create: bool) -> Result<Memory> {
        let mount = |m: &str| {
            let (name, path) = m.split_once('=').ok_or_else(|| usage("--mount needs NAME=STORE"))?;
            Ok(Mount { name: name.into(), store: Store::open(Path::new(path), false)? })
        };
        let mounts = self.all("mount").map(mount).collect::<Result<_>>()?;
        Ok(Memory::new(Store::open(Path::new(self.at(0, "store")?), create)?, mounts))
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
    text::iso_day(name).unwrap_or_else(|| local_day(meta.mtime()))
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
            let body = if meta.len() > MAX_FILE { None } else { String::from_utf8(std::fs::read(&p).map_err(at)?).ok() };
            let Some(body) = body.filter(|b| !b.contains('\0')) else {
                skipped += 1;
                continue;
            };
            // With several roots, relative names could collide, so keep the paths as given.
            let short = p.strip_prefix(root).ok().filter(|r| args.pos.len() == 2 && !r.as_os_str().is_empty());
            let name = short.unwrap_or(&p);
            files.push((name.to_string_lossy().into_owned(), day_of(&p, &meta), body));
        }
    }
    let passages = files.iter().flat_map(|(name, day, body)| {
        text::passages(body).into_iter().map(move |(line, text)| (name.as_str(), *day, line, text))
    });
    let inputs: Vec<Input> =
        passages.map(|(session, day, line, text)| Input { id: 0, session, day, line, text, turn: false }).collect();
    let mut s = Store::open(store, true)?;
    s.rebuild(&inputs)?;
    println!(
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
        Ok((get("session").unwrap_or("").into(), day, body.into()))
    })
    .collect()
}

fn run() -> Result<()> {
    let mut argv = std::env::args().skip(1);
    let cmd = argv.next().unwrap_or_default();
    match cmd.as_str() {
        "build" => build(&Args::parse(argv, &["ext"])?),
        "add" => {
            let a = Args::parse(argv, &["session", "replace"])?;
            let mut body = a.at(1, "text")?.to_string();
            if body == "-" {
                body.clear();
                std::io::stdin().read_to_string(&mut body)?;
            }
            let mut s = Store::open(Path::new(a.at(0, "store")?), true)?;
            let id = s.add(a.all("session").last().unwrap_or(""), text::today(), &body, a.number("replace")?)?;
            println!("#{id}");
            Ok(())
        }
        "import" => {
            let a = Args::parse(argv, &[])?;
            let source = a.at(1, "file")?;
            let mut lines = String::new();
            if source == "-" {
                std::io::stdin().read_to_string(&mut lines)?;
            } else {
                lines = std::fs::read_to_string(source).map_err(|e| Error::new(e.kind(), format!("{source}: {e}")))?;
            }
            let rows = parse_notes(&lines)?;
            let mut s = Store::open(Path::new(a.at(0, "store")?), true)?;
            for (session, day, body) in &rows {
                s.add(session, *day, body, None)?;
            }
            println!("{} notes", rows.len());
            Ok(())
        }
        "rm" => {
            let a = Args::parse(argv, &[])?;
            let id = a.at(1, "id")?.trim_start_matches('#').parse().map_err(|_| usage("id must be a number"))?;
            let found = Store::open(Path::new(a.at(0, "store")?), false)?.delete(id)?;
            found.then_some(()).ok_or_else(|| Error::new(ErrorKind::NotFound, format!("no passage #{id}")))
        }
        "query" => {
            let a = Args::parse(argv, &["budget", "excerpt", "plain", "mount"])?;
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
                println!("{}", pack.text());
            }
            Ok(())
        }
        "hook" => {
            let a = Args::parse(argv, &["budget", "mount"])?;
            let mut raw = String::new();
            std::io::stdin().read_to_string(&mut raw)?;
            let event = Json::parse(&raw).ok_or_else(|| usage("stdin is not a JSON hook event"))?;
            if let Some(out) = hook::handle(&mut a.memory(true)?, &event, a.number("budget")?.unwrap_or(256))? {
                println!("{out}");
            }
            Ok(())
        }
        "serve" => {
            let mut mem = Args::parse(argv, &["mount"])?.memory(true)?;
            serve(&mut mem, std::io::stdin().lock(), std::io::stdout().lock())
        }
        "stats" => {
            println!("{}", stats(&mut Args::parse(argv, &["mount"])?.memory(false)?)?);
            Ok(())
        }
        "-V" | "--version" => {
            println!("bab {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        "" | "-h" | "--help" | "help" => {
            print!("{USAGE}");
            Ok(())
        }
        other => Err(usage(format!("unknown command '{other}'\n\n{USAGE}"))),
    }
}

fn main() {
    if let Err(e) = run() {
        if e.kind() == ErrorKind::BrokenPipe {
            return;
        }
        eprintln!("bab: {e}");
        std::process::exit(if e.kind() == ErrorKind::InvalidInput { 2 } else { 1 });
    }
}
