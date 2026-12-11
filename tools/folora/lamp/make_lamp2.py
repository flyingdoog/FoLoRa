"""LaMP-2 (personalized movie tagging, the "new" user-based split; public: lamp-benchmark.github.io) as chat records
for train_personal.py: the MLSys paper's public, reproducible quality check (phone NPU vs GPU training on the same data).

Prompt = the LaMP fine-tuning baseline (Salemi et al., 2023): the k profile items of the user most similar to the query
(BM25 over the movie descriptions, pure Python) as "description -> tag" examples, then the question's own input (the
instruction, the 15 tags, the description). Target = the gold tag. One dev input lacks the instruction (LaMP data
quirk, id in the stats): it is prepended there.
Outputs (out dir): train_k{k}.jsonl, dev_k{k}.jsonl ({"messages": [...], "id": ...}), dev_gold.json, stats_k{k}.json
with token counts under the given tokenizers.
usage: python make_lamp2.py <LaMP_2 dir> <out dir> <k> [tokenizer dir ...]"""
import json
import math
import os
import re
import sys
from collections import Counter

src, out, k = sys.argv[1], sys.argv[2], int(sys.argv[3])
toks = sys.argv[4:]
INSTR = ("Which tag does this movie relate to among the following tags? Just answer with the tag name without further "
         "explanation. tags: [sci-fi, based on a book, comedy, action, twist ending, dystopia, dark comedy, classic, "
         "psychology, fantasy, romance, thought-provoking, social commentary, violence, true story] description: ")
WORD = re.compile(r"[a-z0-9]+")


def words(t):
    return WORD.findall(t.lower())


def bm25_top(query, docs, n, k1=1.2, b=0.75):
    """Indices of the n docs with the highest BM25 score for query (ties: earlier profile item first)."""
    dw = [words(d) for d in docs]
    N = len(dw)
    avg = sum(len(d) for d in dw) / max(N, 1)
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


def build(split):
    qs = json.load(open(os.path.join(src, f"{split}_questions.json"), encoding="utf-8"))
    gold = {g["id"]: g["output"] for g in json.load(open(os.path.join(src, f"{split}_outputs.json"),
                                                          encoding="utf-8"))["golds"]}
    recs, fixed = [], []
    for x in qs:
        inp = x["input"]
        if not inp.startswith("Which tag does this movie relate to"):
            fixed.append(x["id"])
            inp = INSTR + inp
        desc = inp.split("description: ", 1)[-1]
        prof = x["profile"]
        top = bm25_top(desc, [p["description"] for p in prof], k) if k else []
        ex = "".join(f'Example {j + 1}. description: {prof[i]["description"]} tag: {prof[i]["tag"]}\n'
                     for j, i in enumerate(top))
        user = (f"Tags this user gave to movies they watched:\n{ex}\n{inp}" if ex else inp)
        recs.append({"id": x["id"], "messages": [{"role": "user", "content": user},
                                                 {"role": "assistant", "content": gold[x["id"]]}]})
    return recs, gold, fixed


os.makedirs(out, exist_ok=True)
stats = {"k": k}
for split in ("train", "dev"):
    recs, gold, fixed = build(split)
    with open(os.path.join(out, f"{split}_k{k}.jsonl"), "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if split == "dev":
        json.dump(gold, open(os.path.join(out, "dev_gold.json"), "w", encoding="utf-8"), indent=0)
    stats[split] = {"n": len(recs), "instruction_prepended": fixed,
                    "labels": dict(Counter(r["messages"][1]["content"] for r in recs).most_common())}
    for t in toks:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(t)
        n = []
        for r in recs:
            p = tok.apply_chat_template(r["messages"][:-1], tokenize=False, add_generation_prompt=True,
                                        enable_thinking=False)
            n.append(len(tok(p, add_special_tokens=False)["input_ids"])
                     + len(tok(r["messages"][1]["content"] + tok.eos_token, add_special_tokens=False)["input_ids"]))
        n.sort()
        stats[split][os.path.basename(t.rstrip("/\\"))] = {"tokens": sum(n), "median": n[len(n) // 2], "max": n[-1]}
json.dump(stats, open(os.path.join(out, f"stats_k{k}.json"), "w", encoding="utf-8"), indent=1)
print(json.dumps(stats, indent=1)[:3000])
