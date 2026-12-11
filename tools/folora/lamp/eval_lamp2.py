"""LaMP-2 dev evaluation (GPU): greedy tag for each dev prompt with the base model alone and with each given adapter;
accuracy and macro-F1 over the 15 tags (the LaMP metrics), per-item correctness, and exact McNemar tests between every
pair of systems (phone-trained vs GPU-trained adapters on the same data).
A prediction is the first line of the reply, lower-cased and stripped of quotes and a final period; it counts only if it
equals the gold tag (an answer outside the 15 tags is wrong).
usage: python eval_lamp2.py <base model> <dev_k*.jsonl> <dev_gold.json> <out.json> [name=adapter_dir ...] [--batch 32]"""
import itertools
import json
import math
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

args = [a for a in sys.argv[1:] if not a.startswith("--")]
BATCH = int(sys.argv[sys.argv.index("--batch") + 1]) if "--batch" in sys.argv else 32
if "--batch" in sys.argv:
    args.remove(str(BATCH))
base, dev, goldf, outf = args[:4]
systems = [("base", None)] + [tuple(a.split("=", 1)) for a in args[4:]]
TAGS = ["sci-fi", "based on a book", "comedy", "action", "twist ending", "dystopia", "dark comedy", "classic",
        "psychology", "fantasy", "romance", "thought-provoking", "social commentary", "violence", "true story"]
recs = [json.loads(l) for l in open(dev, encoding="utf-8")]
gold = json.load(open(goldf, encoding="utf-8"))
tok = AutoTokenizer.from_pretrained(base)
tok.padding_side = "left"
if tok.pad_token is None:  # Llama 3 ships without one; any id works for left padding (the attention mask hides it)
    tok.pad_token = tok.eos_token
prompts = [tok.apply_chat_template(r["messages"][:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
           for r in recs]


def norm(s):
    s = s.strip().split("\n")[0].strip().lower().strip("\"'`").rstrip(".").strip()
    return s


def macro_f1(pred, ref):
    f = []
    for t in TAGS:
        tp = sum(p == t and g == t for p, g in zip(pred, ref))
        fp = sum(p == t and g != t for p, g in zip(pred, ref))
        fn = sum(p != t and g == t for p, g in zip(pred, ref))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return sum(f) / len(f)


def mcnemar(a, b):
    """Exact two-sided McNemar on paired correctness lists: (b01, b10, p)."""
    b01 = sum((not x) and y for x, y in zip(a, b))
    b10 = sum(x and (not y) for x, y in zip(a, b))
    n = b01 + b10
    if n == 0:
        return b01, b10, 1.0
    k = min(b01, b10)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return b01, b10, p


model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, device_map="cuda")
res = {}
for name, ad in systems:
    m = model
    if ad:
        from peft import PeftModel
        m = PeftModel.from_pretrained(model, ad)
    m.eval()
    preds = []
    for i in range(0, len(prompts), BATCH):
        enc = tok(prompts[i:i + BATCH], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            o = m.generate(**enc, max_new_tokens=12, do_sample=False, pad_token_id=tok.pad_token_id)
        preds += [norm(tok.decode(x[enc["input_ids"].shape[1]:], skip_special_tokens=True)) for x in o]
    ref = [gold[r["id"]] for r in recs]
    ok = [p == g for p, g in zip(preds, ref)]
    res[name] = {"adapter": ad, "acc": sum(ok) / len(ok), "f1": macro_f1(preds, ref), "n": len(ok),
                 "outside_tags": sum(p not in TAGS for p in preds), "correct": ok, "pred": preds}
    print(f"{name}: acc {res[name]['acc']:.4f}, macro-F1 {res[name]['f1']:.4f}, outside the tag set "
          f"{res[name]['outside_tags']}", flush=True)
    if ad:
        model = m.unload()  # back to the bare base for the next adapter
pairs = {}
for a, b in itertools.combinations([n for n, _ in systems], 2):
    b01, b10, p = mcnemar(res[a]["correct"], res[b]["correct"])
    pairs[f"{a} vs {b}"] = {"only_b_right": b01, "only_a_right": b10, "p": p,
                            "same_outcome": sum(x == y for x, y in zip(res[a]["correct"], res[b]["correct"]))}
    print(f"{a} vs {b}: same outcome on {pairs[f'{a} vs {b}']['same_outcome']}/{len(recs)}, "
          f"only {a} right {b10}, only {b} right {b01}, McNemar p {p:.3f}")
json.dump({"systems": res, "pairs": pairs, "ids": [r["id"] for r in recs]}, open(outf, "w"), indent=0)
