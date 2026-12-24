"""Score the output of examples/eval.rs or bench/upstream.rs.

Usage: score.py <data> <output>

FULL is the share of questions whose evidence passages were all packed, MEAN the average share
of evidence packed, SESSION the share with every evidence session present. Token counts use the
real o200k_base encoding, so this needs `tiktoken`.
"""

import sys

import tiktoken

questions, session, corpus = [], {}, -1
for line in open(sys.argv[1]):
    p = line.rstrip("\n").split("\t")
    if p[0] == "C":
        corpus += 1
    elif p[0] == "T":
        session[corpus, p[2]] = p[1]
    else:
        questions.append((corpus, list(filter(None, p[3].split(","))), list(filter(None, p[4].split(",")))))
rows = {}
for line in open(sys.argv[2]):
    p = line.rstrip("\n").split("\t")
    rows[int(p[0])] = p

encode = tiktoken.get_encoding("o200k_base").encode_ordinary
full, mean, sess, micros, tokens = [], [], [], [], []
for i, (c, turns, sessions) in enumerate(questions):
    _, ns, ids, text = rows[i]
    ids = set(filter(None, ids.split(",")))
    micros.append(int(ns) / 1000)
    tokens.append(len(encode(text.replace("\\n", "\n"))))
    if turns:
        hits = sum(t in ids for t in turns)
        full.append(hits == len(turns))
        mean.append(hits / len(turns))
    if sessions:
        sess.append(set(sessions) <= {session[c, x] for x in ids})

micros.sort()
n = len(micros)
print(
    f"n={len(full)} FULL={100 * sum(full) / len(full):.1f} MEAN={100 * sum(mean) / len(mean):.1f} "
    f"SESSION={100 * sum(sess) / len(sess):.1f} | us p50={micros[n // 2]:.0f} p95={micros[n * 95 // 100]:.0f} "
    f"p99={micros[n * 99 // 100]:.0f} | tokens mean={sum(tokens) / n:.0f} max={max(tokens)} "
    f"over500={sum(t > 500 for t in tokens)}/{n}"
)
