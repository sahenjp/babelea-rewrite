//! Runs a retrieval dataset and writes `query index, ns, passage ids, pack text` per query.
//!
//! Usage: eval <data> <out> <excerpt tokens> <threads>
//! Data lines: `C id`, `T session turn day text`, `Q category day turns sessions question`.

use bab::index::{build, Input, Segment};
use bab::search::{Options, Searcher, View};
use bab::sys::Bytes;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::{io::Write, sync::Mutex, time::Instant};

fn usage() -> ! {
    eprintln!("usage: eval <data> <out> <excerpt tokens> <threads>");
    std::process::exit(2);
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 5 {
        usage();
    }
    let (Ok(excerpt), Ok(threads)) = (a[3].parse::<u32>(), a[4].parse::<usize>()) else {
        usage();
    };
    let data = std::fs::read_to_string(&a[1]).unwrap();
    // Index of the first query and the rows of each corpus.
    let mut sets: Vec<(usize, Vec<Vec<&str>>)> = vec![];
    let mut nq = 0;
    for l in data.lines() {
        let p: Vec<&str> = l.splitn(if l.starts_with('T') { 5 } else { 6 }, '\t').collect();
        if p[0] == "C" {
            sets.push((nq, vec![]));
        } else if let Some((_, rows)) = sets.last_mut() {
            nq += (p[0] == "Q") as usize;
            rows.push(p);
        }
    }
    let (next, out, ingest) = (AtomicUsize::new(0), Mutex::new(vec![]), Mutex::new((0f64, 0usize)));
    let work = || {
        let mut se = Searcher::new();
        while let Some((first, rows)) = sets.get(next.fetch_add(1, Relaxed)) {
            let turns: Vec<&Vec<&str>> = rows.iter().filter(|p| p[0] == "T").collect();
            let t = Instant::now();
            let inputs: Vec<Input> = turns
                .iter()
                .enumerate()
                .map(|(i, p)| Input { id: i as u32, session: p[1], day: p[3].parse().unwrap(), line: 0, text: p[4], turn: true, tier: 0 })
                .collect();
            let seg = Segment::open(Bytes::Owned(build(&inputs, 0, 0).into())).unwrap();
            {
                let mut g = ingest.lock().unwrap();
                g.0 += t.elapsed().as_secs_f64();
                g.1 += inputs.iter().map(|d| d.text.len()).sum::<usize>();
            }
            let views = [View { seg: &seg, dead: &[] }];
            for (i, p) in rows.iter().filter(|p| p[0] == "Q").enumerate() {
                let opt = Options { excerpt, today: p[2].parse().ok(), ..Default::default() };
                let t = Instant::now();
                let r = se.search(&views, p[5], &opt);
                let ns = t.elapsed().as_nanos();
                let ids: Vec<&str> = r.hits.iter().map(|h| turns[h.doc.id as usize][2]).collect();
                let line = format!("{}\t{ns}\t{}\t{}", first + i, ids.join(","), r.text().replace('\n', "\\n"));
                out.lock().unwrap().push(line);
            }
        }
    };
    std::thread::scope(|s| {
        for _ in 0..threads.max(1) {
            s.spawn(work);
        }
    });
    let g = ingest.into_inner().unwrap();
    eprintln!("ingest {:.0} MB/s per thread", g.1 as f64 / 1e6 / g.0);
    let mut rows = out.into_inner().unwrap();
    // Threads finish out of order; sort by query index for reproducible files.
    rows.sort_by_key(|line| {
        line.split('\t').next().and_then(|index| index.parse::<usize>().ok()).unwrap_or(usize::MAX)
    });
    let mut f = std::io::BufWriter::new(std::fs::File::create(&a[2]).unwrap());
    for l in rows {
        writeln!(f, "{l}").unwrap();
    }
}
