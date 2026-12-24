//! Runs Babelea's `MemoryIndex` on the same data as examples/eval.rs.
//!
//! Copy to `examples/` in a Babelea checkout and build with `--features tiktoken`.

use babelea::memory::{MemoryConfig, MemoryIndex};
use babelea::tokenizer::{O200kTokenizer, Tokenizer};
use std::{io::Write, sync::atomic::{AtomicUsize, Ordering::*}, sync::Mutex, time::Instant};

// Usage: upstream <data.c> <out.tsv> <max_excerpt_tokens> <threads>
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let threads: usize = a[4].parse().unwrap();
    let cfg = MemoryConfig { budget_tokens: 500, max_excerpt_tokens: a[3].parse().unwrap(), ..Default::default() };
    let tok = O200kTokenizer::new();
    let data = std::fs::read_to_string(&a[1]).unwrap();
    let (mut corp, mut qn): (Vec<(usize, Vec<&str>)>, usize) = (vec![], 0);
    for l in data.lines() {
        if l.starts_with("C\t") { corp.push((qn, vec![])); continue }
        qn += l.starts_with("Q\t") as usize;
        corp.last_mut().unwrap().1.push(l);
    }
    let (next, out, ing) = (AtomicUsize::new(0), Mutex::new(vec![]), Mutex::new((0f64, 0usize)));
    std::thread::scope(|s| for _ in 0..threads { s.spawn(|| loop {
        let i = next.fetch_add(1, Relaxed);
        if i >= corp.len() { break }
        let mut m = MemoryIndex::new();
        let (t, mut bytes) = (Instant::now(), 0);
        for l in &corp[i].1 {
            let p: Vec<&str> = l.splitn(5, '\t').collect();
            if p[0] == "T" { bytes += p[4].len(); m.add_turn(&tok, p[1], p[2], p[3].parse().unwrap(), p[4]); }
        }
        { let mut g = ing.lock().unwrap(); g.0 += t.elapsed().as_secs_f64(); g.1 += bytes; }
        let mut q = corp[i].0;
        for l in &corp[i].1 {
            let p: Vec<&str> = l.splitn(6, '\t').collect();
            if p[0] != "Q" { continue }
            let t = Instant::now();
            let r = m.retrieve_and_pack_at(&tok, p[5], p[2].parse().ok(), &cfg);
            let ns = t.elapsed().as_nanos();
            let ids: Vec<&str> = r.hits.iter().map(|h| h.turn_id.as_str()).collect();
            let text = tok.decode(&r.tokens).replace("<|endoftext|>", "\n").replace('\t', " ").replace('\n', "\\n");
            out.lock().unwrap().push(format!("{q}\t{ns}\t{}\t{text}", ids.join(",")));
            q += 1;
        }
    }); });
    let g = ing.into_inner().unwrap();
    eprintln!("ingest {:.1} MB/s per thread ({} bytes)", g.1 as f64 / 1e6 / g.0, g.1);
    let mut f = std::io::BufWriter::new(std::fs::File::create(&a[2]).unwrap());
    for l in out.into_inner().unwrap() { writeln!(f, "{l}").unwrap(); }
}
