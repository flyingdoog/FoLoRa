"""LaMP-1, -3 and -7 (user-based split; public: lamp-benchmark.github.io) as chat records for train_personal.py, in the
way of make_lamp2.py: the MLSys paper's further public tasks (phone NPU vs GPU training of Qwen3.5-4B on the same data).

Prompt = the LaMP fine-tuning baseline's structure: the k profile items of the user most similar to the query (BM25,
pure Python) as examples, then the question's own input. Target = the gold output.
  LaMP-1 (citation identification, [1] or [2]): query = the paper title in the input; profile = the author's papers
         without the query paper itself (BM25 over title and abstract; the examples show the titles).
  LaMP-3 (product rating, 1-5): query = the review; profile = the user's reviews with their scores (examples truncated
         to EX_WORDS words; the input review to IN_WORDS words).
  LaMP-7 (tweet paraphrasing, generation): query = the tweet; profile = the user's tweets.
The question files are read as a stream (LaMP-3's training file is 3 GB), one object at a time.
Training records: a seeded shuffle of the training questions, taken until an estimated BUDGET tokens (characters / 3.6
plus the chat template), so that every task is one phone night like the LaMP-2 runs (1.2-1.3M tokens); a task smaller
than the budget is taken whole. Dev records: all of them. The exact token counts come from the tokenizer on the GPU
box (the trainer logs them too).
Outputs (out dir/LaMP_<t>): train_k{k}.jsonl, dev_k{k}.jsonl ({"messages": [...], "id": ...}), dev_gold.json,
stats_k{k}.json.
usage: python make_lamp_tasks.py <LaMP root with LaMP_1, LaMP_3, LaMP_7> <out root> [k=2] [--budget 1200000] [--tasks 1,3,7]"""
import json
import math
import os
import random
import re
import sys
from collections import Counter

argv = [a for a in sys.argv[1:]]
BUDGET = 1_200_000
TASKS = [1, 3, 7]
if "--budget" in argv:
    i = argv.index("--budget"); BUDGET = int(argv[i + 1]); del argv[i:i + 2]
if "--tasks" in argv:
    i = argv.index("--tasks"); TASKS = [int(t) for t in argv[i + 1].split(",")]; del argv[i:i + 2]
src, out = argv[0], argv[1]
K = int(argv[2]) if len(argv) > 2 else 2
EX_WORDS, IN_WORDS, SEED = 100, 300, 0
WORD = re.compile(r"[a-z0-9]+")


def words(t):
    return WORD.findall(t.lower())


def trunc(t, n):
    w = t.split()
    return t if len(w) <= n else " ".join(w[:n]) + " ..."


def bm25_top(query, docs, n, k1=1.2, b=0.75):
    """Indices of the n docs with the highest BM25 score for query (ties: earlier profile item first)."""
    if n <= 0 or not docs:
        return []
    dw = [words(d) for d in docs]
    N = len(dw)
    avg = sum(len(d) for d in dw) / max(N, 1) or 1.0
    df = Counter(w for d in dw for w in set(d))
    q = words(query)
    sc = []
    for i, d in enumerate(dw):
        tf = Counter(d)
        s = 0.0
        for w in q:
            if w in tf:
                idf = math.log(1 + (N - df[w] + 0.5) / (df[w] + 0.5))
                s += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(d) / avg))
        sc.append((-s, i))
    return [i for _, i in sorted(sc)[:n]]


def stream(path, chunk=1 << 24):
    """The objects of a JSON array file, one at a time."""
    dec = json.JSONDecoder()
    buf, pos, eof = "", 0, False
    with open(path, encoding="utf-8") as f:
        started = False
        while True:
            if not eof and len(buf) - pos < chunk:
                more = f.read(chunk)
                eof = more == ""
                buf = buf[pos:] + more
                pos = 0
            while pos < len(buf) and buf[pos] in " \t\r\n,":
                pos += 1
            if not started:
                if pos < len(buf) and buf[pos] == "[":
                    started, pos = True, pos + 1
                    continue
                if eof:
                    return
                continue
            if pos < len(buf) and buf[pos] == "]":
                return
            if pos >= len(buf):
                if eof:
                    return
                continue
            try:
                obj, end = dec.raw_decode(buf, pos)
            except json.JSONDecodeError:
                if eof:
                    raise
                more = f.read(chunk)
                eof = more == ""
                buf = buf[pos:] + more
                pos = 0
                continue
            yield obj
            pos = end


def golds(path):
    g = json.load(open(path, encoding="utf-8"))
    return {x["id"]: x["output"] for x in g["golds"]}


def rec_lamp1(x):
    inp = x["input"]
    m = re.search(r'title "(.*?)", which reference', inp, re.S)
    title = m.group(1) if m else inp
    # the profile usually holds the query paper itself: leave it out, so that both examples are other papers
    prof = [p for p in x["profile"] if p.get("title", "").strip().lower() != title.strip().lower()] or x["profile"]
    top = bm25_top(title, [f'{p.get("title", "")} {p.get("abstract", "")}' for p in prof], K)
    ex = "".join(f'Example {j + 1}. title: "{prof[i].get("title", "")}"\n' for j, i in enumerate(top))
    return f"Papers this author wrote:\n{ex}\n{inp}" if ex else inp


def rec_lamp3(x):
    inp = x["input"]
    head, _, review = inp.partition("review: ")
    review = trunc(review, IN_WORDS)
    prof = x["profile"]
    top = bm25_top(review, [p.get("text", "") for p in prof], K)
    ex = "".join(f'Example {j + 1}. review: {trunc(prof[i].get("text", ""), EX_WORDS)} score: {prof[i].get("score", "")}\n'
                 for j, i in enumerate(top))
    q = f"{head}review: {review}" if review else inp
    return f"Reviews this user wrote, with their scores:\n{ex}\n{q}" if ex else q


def rec_lamp7(x):
    inp = x["input"]
    tweet = inp.split(":", 1)[-1].strip()
    prof = x["profile"]
    top = bm25_top(tweet, [p.get("text", "") for p in prof], K)
    ex = "".join(f'Example {j + 1}. tweet: {prof[i].get("text", "")}\n' for j, i in enumerate(top))
    return f"Tweets this user wrote:\n{ex}\n{inp}" if ex else inp


BUILD = {1: rec_lamp1, 3: rec_lamp3, 7: rec_lamp7}


def build(t, split):
    d = os.path.join(src, f"LaMP_{t}", split)
    gold = golds(os.path.join(d, f"{split}_outputs.json"))
    recs = []
    for x in stream(os.path.join(d, f"{split}_questions.json")):
        user = BUILD[t](x)
        recs.append({"id": x["id"], "messages": [{"role": "user", "content": user},
                                                 {"role": "assistant", "content": str(gold[x["id"]])}]})
    return recs, gold


def est(r):
    return (len(r["messages"][0]["content"]) + len(r["messages"][1]["content"])) / 3.6 + 24


for t in TASKS:
    o = os.path.join(out, f"LaMP_{t}")
    os.makedirs(o, exist_ok=True)
    stats = {"task": f"LaMP_{t}", "k": K, "budget_tokens_est": BUDGET, "seed": SEED, "ex_words": EX_WORDS,
             "in_words": IN_WORDS}
    tr, _ = build(t, "train")
    order = list(range(len(tr)))
    random.Random(SEED).shuffle(order)
    take, tot = [], 0.0
    for i in order:
        if tot + est(tr[i]) > BUDGET:
            break
        take.append(i)
        tot += est(tr[i])
    sel = [tr[i] for i in take]
    with open(os.path.join(o, f"train_k{K}.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        for r in sel:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats["train"] = {"candidates": len(tr), "n": len(sel), "tokens_est": round(tot),
                      "labels": dict(Counter(r["messages"][1]["content"] for r in sel).most_common(8))}
    del tr
    dv, gold = build(t, "dev")
    with open(os.path.join(o, f"dev_k{K}.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        for r in dv:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump({k: str(v) for k, v in gold.items()}, open(os.path.join(o, "dev_gold.json"), "w", encoding="utf-8"), indent=0)
    stats["dev"] = {"n": len(dv), "tokens_est": round(sum(est(r) for r in dv)),
                    "labels": dict(Counter(r["messages"][1]["content"] for r in dv).most_common(8))}
    json.dump(stats, open(os.path.join(o, f"stats_k{K}.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps(stats, ensure_ascii=False)[:1500], flush=True)
