"""Convert a public dataset to the line format read by examples/eval.rs.

Usage: convert.py {locomo|longmemeval|squad} <input.json> <output>

locomo       https://github.com/snap-research/locomo  data/locomo10.json
longmemeval  https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned  longmemeval_s_cleaned.json
squad        SQuAD v1.1 dev, or JSQuAD v1.3 valid from https://github.com/yahoojapan/JGLUE
"""

import json
import re
import sys
from datetime import date, datetime

EPOCH = date(1970, 1, 1)


def clean(s):
    return re.sub(r"\s+", " ", s).strip()


def locomo(data, put):
    for conv in data:
        put("C", conv["sample_id"])
        talk, home = conv["conversation"], {}
        names = [k for k in talk if re.fullmatch(r"session_\d+", k)]
        for name in sorted(names, key=lambda k: int(k[8:])):
            d, m, y = re.search(r"(\d{1,2}) (\w+),? (\d{4})", talk[name + "_date_time"]).groups()
            day = (datetime.strptime(f"{d} {m} {y}", "%d %B %Y").date() - EPOCH).days
            for t in talk[name]:
                caption = f" [image: {t['blip_caption']}]" if t.get("blip_caption") else ""
                home[t["dia_id"]] = name
                put("T", name, t["dia_id"], day, f"{t['speaker']}: {clean(t['text'] + caption)}")
        for q in conv["qa"]:
            found = [f"D{a}:{b}" for e in q.get("evidence", []) for a, b in re.findall(r"D:?(\d+):0*(\d+)", e)]
            turns = [t for t in dict.fromkeys(found) if t in home]
            sessions = sorted({home[t] for t in turns})
            put("Q", q["category"], "-", ",".join(turns), ",".join(sessions), clean(q["question"]))


def longmemeval(data, put):
    def day(s):
        return (datetime.strptime(s[:10], "%Y/%m/%d").date() - EPOCH).days

    for i, q in enumerate(data):
        put("C", i)
        answerable, turns = not q["question_id"].endswith("_abs"), []
        for sid, when, session in zip(q["haystack_session_ids"], q["haystack_dates"], q["haystack_sessions"]):
            for j, t in enumerate(session):
                if t.get("has_answer") and answerable:
                    turns.append(f"{sid}_{j}")
                put("T", sid, f"{sid}_{j}", day(when), f"{t['role']}: {clean(t['content'])}")
        sessions = q["answer_session_ids"] if answerable else []
        put("Q", q["question_type"], day(q["question_date"]), ",".join(turns), ",".join(sessions), clean(q["question"]))


def squad(data, put):
    put("C", "squad")
    questions = []
    for a, article in enumerate(data["data"]):
        for b, p in enumerate(article["paragraphs"]):
            put("T", f"a{a}", f"p{a}_{b}", 20000, clean(p["context"].replace("[SEP]", " ")))
            for q in p["qas"]:
                if not q.get("is_impossible"):
                    questions.append(("Q", "qa", "-", f"p{a}_{b}", f"a{a}", clean(q["question"])))
    for q in questions:
        put(*q)


if __name__ == "__main__":
    kind, src, dst = sys.argv[1:]
    with open(src) as f, open(dst, "w") as out:
        convert = {"locomo": locomo, "longmemeval": longmemeval, "squad": squad}[kind]
        convert(json.load(f), lambda *cells: print(*cells, sep="\t", file=out))
