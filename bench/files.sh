#!/bin/bash
# Indexes a directory of Markdown with both engines, one thread each, and times one-shot queries.
# Usage: files.sh <bab> <babelea> <dir> <work dir> <query>          (needs hyperfine and jq)
set -eu
bab=$1 babelea=$2 dir=$3 work=$4 query=$5
export work
pin="taskset -c 2"
echo "corpus files=$(find "$dir" -name '*.md' | wc -l) bytes=$(find "$dir" -name '*.md' -exec cat {} + | wc -c)"
for round in 1 2 3; do
  hyperfine -N -w 0 -r 1 --export-json "$work/i.json" --prepare "rm -f $work/n.bab $work/n.bab.log" \
    "$pin $bab build $work/n.bab $dir --ext md" > "$work/log" 2>&1
  a=$(jq '(.results[0].summary.time_wall_clock.mean // .results[0].mean) * 1000 | round' "$work/i.json")
  hyperfine -N -w 0 -r 1 --export-json "$work/i.json" --prepare "rm -f $work/u.bpack $work/u.bsync" \
    "$pin $babelea sync $dir $work/u.bpack --manifest $work/u.bsync" > "$work/log" 2>&1
  b=$(jq '(.results[0].summary.time_wall_clock.mean // .results[0].mean) * 1000 | round' "$work/i.json")
  echo "index round=$round new_ms=$a babelea_ms=$b"
done
echo "size new_bytes=$(stat -c %s "$work/n.bab") babelea_bytes=$(stat -c %s "$work/u.bpack")"
hyperfine -N -w 5 -r 50 --export-json "$work/i.json" \
  "$pin $bab query $work/n.bab '$query' --budget 500" \
  "$pin $babelea query-pack $work/u.bpack '$query' --budget 500" > "$work/log" 2>&1
jq -r '.results | "query new_ms=\((.[0].summary.time_wall_clock.median // .[0].median) * 10000 | round / 10) babelea_ms=\((.[1].summary.time_wall_clock.median // .[1].median) * 10000 | round / 10)"' "$work/i.json"
