"""LaMP-1, -3 and -7 dev evaluation (GPU), in the way of eval_lamp2.py: greedy output for each dev prompt with the base
model alone and with each given adapter, the LaMP metrics per task, and paired comparisons between every pair of systems
(phone-trained vs GPU-trained adapters on the same data).
  LaMP-1: the first "[1]" or "[2]" in the reply (a bare 1 or 2 also counts); accuracy and macro-F1 over the two labels;
          exact McNemar on correctness.
  LaMP-3: the first digit 1-5 in the reply; MAE and RMSE, an answer without a valid score scored as the valid score
          farthest from the gold one (counted as "invalid"); exact McNemar on exact matches; paired bootstrap of the MAE
          difference (2,000 resamples, seed 0).
  LaMP-7: the reply's first non-empty paragraph; ROUGE-1 and ROUGE-L F1 on lower-cased [a-z0-9]+ tokens (no stemming);
          paired bootstrap of the ROUGE-L difference.
usage: python eval_lamp_tasks.py <task 1|3|7> <base model> <dev_k*.jsonl> <dev_gold.json> <out.json> [name=adapter_dir ...]
       [--batch 32]"""
import itertools
import json
import math
import random
import re
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

args = [a for a in sys.argv[1:]]
BATCH = 32
if "--batch" in args:
    i = args.index("--batch"); BATCH = int(args[i + 1]); del args[i:i + 2]
task, base, dev, goldf, outf = int(args[0]), args[1], args[2], args[3], args[4]
systems = [("base", None)] + [tuple(a.split("=", 1)) for a in args[5:]]
MAX_NEW = {1: 8, 3: 4, 7: 64}[task]
recs = [json.loads(l) for l in open(dev, encoding="utf-8")]
gold = json.load(open(goldf, encoding="utf-8"))
ref = [str(gold[r["id"]]) for r in recs]
tok = AutoTokenizer.from_pretrained(base)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
prompts = [tok.apply_chat_template(r["messages"][:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
           for r in recs]
# stop at the end of the assistant turn: the trainer appends tok.eos_token (<|im_end|> for Qwen3.5) to every answer, but
# the downloaded checkpoint has no generation_config.json, so generate() would only stop at config.json's eos id and
# the adapters' replies ran on into a new "user" turn
STOP = sorted({i for t in (tok.eos_token, "<|im_end|>", "<|endoftext|>", "<|eot_id|>")
               if t and (i := tok.convert_tokens_to_ids(t)) is not None and tok.convert_ids_to_tokens(i) == t})
WORD = re.compile(r"[a-z0-9]+")


def parse(s):
    s = s.strip()
    if task == 1:
        m = re.search(r"\[([12])\]", s) or re.search(r"\b([12])\b", s)
        return f"[{m.group(1)}]" if m else None
    if task == 3:
        m = re.search(r"[1-5]", s)
        return m.group(0) if m else None
    return next((p.strip() for p in s.split("\n\n") if p.strip()), "")


def lcs(a, b):
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rouge(p, g):
    pt, gt = WORD.findall(p.lower()), WORD.findall(g.lower())
    if not pt or not gt:
        return 0.0, 0.0
    from collections import Counter
    ov = sum((Counter(pt) & Counter(gt)).values())
    r1 = 0.0 if ov == 0 else 2 * ov / (len(pt) + len(gt))
    l = lcs(pt, gt)
    rl = 0.0 if l == 0 else 2 * l / (len(pt) + len(gt))
    return r1, rl


def mcnemar(a, b):
    b01 = sum((not x) and y for x, y in zip(a, b))
    b10 = sum(x and (not y) for x, y in zip(a, b))
    n = b01 + b10
    if n == 0:
        return b01, b10, 1.0
    k = min(b01, b10)
    return b01, b10, min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def boot(a, b, n=2000, seed=0):
    """Mean of a - b and its 95% paired-bootstrap interval."""
    rnd = random.Random(seed)
    d = [x - y for x, y in zip(a, b)]
    N = len(d)
    ms = sorted(sum(d[rnd.randrange(N)] for _ in range(N)) / N for _ in range(n))
    return sum(d) / N, ms[int(0.025 * n)], ms[int(0.975 * n) - 1]


model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, device_map="cuda")
res = {}
for name, ad in systems:
    m = model
    if ad:
        from peft import PeftModel
        m = PeftModel.from_pretrained(model, ad)
    m.eval()
    raw = []
    for i in range(0, len(prompts), BATCH):
        enc = tok(prompts[i:i + BATCH], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            o = m.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=STOP)
        raw += [tok.decode(x[enc["input_ids"].shape[1]:], skip_special_tokens=True) for x in o]
    pred = [parse(s) for s in raw]
    r = {"adapter": ad, "n": len(pred), "pred": pred}
    if task == 1:
        ok = [p == g for p, g in zip(pred, ref)]
        f = []
        for lab in ("[1]", "[2]"):
            tp = sum(p == lab and g == lab for p, g in zip(pred, ref))
            fp = sum(p == lab and g != lab for p, g in zip(pred, ref))
            fn = sum(p != lab and g == lab for p, g in zip(pred, ref))
            f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
        r.update(acc=sum(ok) / len(ok), f1=sum(f) / 2, invalid=sum(p is None for p in pred), correct=ok)
        print(f"{name}: acc {r['acc']:.4f}, macro-F1 {r['f1']:.4f}, invalid {r['invalid']}", flush=True)
    elif task == 3:
        err = []
        for p, g in zip(pred, ref):
            gi = int(g)
            err.append(abs(int(p) - gi) if p is not None else max(gi - 1, 5 - gi))
        ok = [p == g for p, g in zip(pred, ref)]
        r.update(mae=sum(err) / len(err), rmse=math.sqrt(sum(e * e for e in err) / len(err)), exact=sum(ok) / len(ok),
                 invalid=sum(p is None for p in pred), correct=ok, abs_err=err)
        print(f"{name}: MAE {r['mae']:.4f}, RMSE {r['rmse']:.4f}, exact {r['exact']:.4f}, invalid {r['invalid']}", flush=True)
    else:
        sc = [rouge(p, g) for p, g in zip(pred, ref)]
        r.update(rouge1=sum(s[0] for s in sc) / len(sc), rougeL=sum(s[1] for s in sc) / len(sc),
                 r1=[s[0] for s in sc], rl=[s[1] for s in sc])
        print(f"{name}: ROUGE-1 {r['rouge1']:.4f}, ROUGE-L {r['rougeL']:.4f}", flush=True)
    res[name] = r
    if ad:
        model = m.unload()
pairs = {}
for a, b in itertools.combinations([n for n, _ in systems], 2):
    q = {}
    if task in (1, 3):
        b01, b10, p = mcnemar(res[a]["correct"], res[b]["correct"])
        q.update(only_a_right=b10, only_b_right=b01, mcnemar_p=p)
    if task == 3:
        q["mae_diff"] = boot(res[a]["abs_err"], res[b]["abs_err"])
    if task == 7:
        q["rougeL_diff"] = boot(res[a]["rl"], res[b]["rl"])
    pairs[f"{a} vs {b}"] = q
    print(f"{a} vs {b}: {json.dumps(q)}", flush=True)
json.dump({"task": task, "systems": res, "pairs": pairs, "ids": [r["id"] for r in recs]}, open(outf, "w"), indent=0)
