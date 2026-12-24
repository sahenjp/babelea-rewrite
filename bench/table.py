"""Print the README benchmark table from the raw lines of bench/run.sh.

Usage: table.py results.txt
"""

import re
import statistics
import sys

NAMES = {
    "squad": "SQuAD v1.1 dev",
    "ja": "JSQuAD 日本語",
    "lme": "LongMemEval-S",
    "loco": "LoCoMo",
}
ORDER = ["squad:160", "ja:160", "lme:160", "loco:160", "lme:8", "loco:8"]

runs = {}
for line in open(sys.argv[1]):
    m = re.match(r"(new|babelea) (\w+:\d+) n=(\d+) FULL=([\d.]+).* us p50=(\d+)", line)
    if m:
        runs.setdefault((m[1], m[2]), []).append((int(m[3]), float(m[4]), int(m[5])))

print("| データ | 抜粋の上限 | 回収率 Babelea → 本実装 | 検索時間 Babelea → 本実装 |")
print("|---|---|---|---|")
for job in ORDER:
    old, new = runs["babelea", job], runs["new", job]
    assert len(old) == len(new) >= 3, job
    # Retrieval is deterministic, so every run must agree.
    (full_old,), (full_new,) = ({r[1] for r in rows} for rows in (old, new))
    p50 = [statistics.median(r[2] for r in rows) for rows in (old, new)]
    data, cap = job.split(":")
    print(f"| {NAMES[data]}（{new[0][0]:,}問） | {cap} | {full_old}% → {full_new}% | {p50[0]:,} → {p50[1]:,} µs |")
