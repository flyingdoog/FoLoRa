"""Merge the phone adapters' LaMP evaluation from the replacement GPU box (base, p1 = 13T, p2 = P2) with the saved
evaluation of the base model and the GPU references (base, gpu0, gpu1; LaMP-7 also P2's 10-18 run as "phone").
Checks that the new box reproduces the saved base predictions (and, for LaMP-7, P2's), then prints each system's metrics
and the paired comparisons in the way of eval_lamp_tasks.py (exact McNemar; paired bootstrap, 2,000 resamples, seed 0).
usage: python lt_merge.py <task> <saved eval json> <new eval json> <out json>"""
import itertools, json, math, random, sys

task, oldf, newf, outf = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
old, new = json.load(open(oldf)), json.load(open(newf))
assert old["ids"] == new["ids"], "different dev records"


def mcnemar(a, b):
    b01 = sum((not x) and y for x, y in zip(a, b))
    b10 = sum(x and (not y) for x, y in zip(a, b))
    n = b01 + b10
    if n == 0:
        return b01, b10, 1.0
    k = min(b01, b10)
    return b01, b10, min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def boot(a, b, n=2000, seed=0):
    rnd = random.Random(seed)
    d = [x - y for x, y in zip(a, b)]
    N = len(d)
    ms = sorted(sum(d[rnd.randrange(N)] for _ in range(N)) / N for _ in range(n))
    return sum(d) / N, ms[int(0.025 * n)], ms[int(0.975 * n) - 1]


checks = {}
for a, b in [("base", "base")] + ([("phone", "p2")] if "phone" in old["systems"] else []):
    po, pn = old["systems"][a]["pred"], new["systems"][b]["pred"]
    checks[f"saved {a} vs new {b}"] = sum(x != y for x, y in zip(po, pn))
    print(f"saved {a} vs new {b}: {checks[f'saved {a} vs new {b}']} of {len(po)} predictions differ")
sysm = {"base": old["systems"]["base"], "gpu0": old["systems"]["gpu0"], "gpu1": old["systems"]["gpu1"],
        "p1": new["systems"]["p1"], "p2": new["systems"]["p2"]}
for n, r in sysm.items():
    if task == 1:
        print(f"{n}: acc {r['acc']:.4f}, macro-F1 {r['f1']:.4f}, invalid {r['invalid']}")
    elif task == 3:
        print(f"{n}: MAE {r['mae']:.4f}, RMSE {r['rmse']:.4f}, exact {r['exact']:.4f}, invalid {r['invalid']}")
    else:
        print(f"{n}: ROUGE-1 {r['rouge1']:.4f}, ROUGE-L {r['rougeL']:.4f}")
pairs = {}
for a, b in itertools.combinations(list(sysm), 2):
    q = {}
    if task in (1, 3):
        b01, b10, p = mcnemar(sysm[a]["correct"], sysm[b]["correct"])
        q.update(only_a_right=b10, only_b_right=b01, mcnemar_p=p)
    if task == 3:
        q["mae_diff"] = boot(sysm[a]["abs_err"], sysm[b]["abs_err"])
    if task == 7:
        q["rougeL_diff"] = boot(sysm[a]["rl"], sysm[b]["rl"])
    pairs[f"{a} vs {b}"] = q
    print(f"{a} vs {b}: {json.dumps(q)}")
json.dump({"task": task, "checks": checks, "systems": sysm, "pairs": pairs, "ids": old["ids"]}, open(outf, "w"), indent=0)
