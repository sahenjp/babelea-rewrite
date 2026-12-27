#!/bin/bash
# Usage: files.sh <bab> <Markdown dir> <work dir> <query> (needs hyperfine and jq)
set -euo pipefail
bab=$1 dir=$2 work=$3 query=$4
mkdir -p "$work"
printf -v build '%q ' taskset -c 2 "$bab" build "$work/n.bab" "$dir" --ext md
printf -v search '%q ' taskset -c 2 "$bab" query "$work/n.bab" "$query" --budget 500
echo "corpus files=$(find "$dir" -name '*.md' | wc -l) bytes=$(find "$dir" -name '*.md' -exec cat {} + | wc -c)"
for round in 1 2 3; do
  rm -f "$work/n.bab" "$work/n.bab.log"
  hyperfine -N -w 0 -r 1 --export-json "$work/index-$round.json" \
    "$build" > "$work/log" 2>&1
  ms=$(jq '(.results[0].summary.time_wall_clock.mean // .results[0].mean) * 1000 | round' "$work/index-$round.json")
  echo "index round=$round bab_ms=$ms"
done
echo "size bab_bytes=$(stat -c %s "$work/n.bab")"
hyperfine -N -w 5 -r 50 --export-json "$work/query.json" \
  "$search" > "$work/log" 2>&1
jq -r '.results[0] | "query bab_ms=\((.summary.time_wall_clock.median // .median) * 10000 | round / 10)"' "$work/query.json"
