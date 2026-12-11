"""Phone LaMP runs against the GPU references: steps, tokens, hours (sum of step times), tok/s, and the mean |loss
difference| per step to each GPU dropout seed, between the seeds, and between the two phones.
usage: python lt_compare.py <task> <phone run dir> [<phone run dir 2>]   (run dirs hold steps.jsonl)"""
import json, os, sys

H = os.path.dirname(os.path.abspath(__file__))
G = os.path.join(H, "..", "reference", "gpu")


def load(path):
    rows = [json.loads(l) for l in open(os.path.join(path, "steps.jsonl")) if l.strip()]
    by = {}
    for r in rows:  # a resumed run logs a {"resume": ...} line and may log a step twice: keep the last
        if "step" in r:
            by[r["step"]] = r
    return [by[k] for k in sorted(by)]


def gap(a, b):
    n = min(len(a), len(b))
    d = [abs(a[i]["loss"] - b[i]["loss"]) for i in range(n)]
    same = next((i for i in range(n) if a[i]["loss"] != b[i]["loss"]), n)
    return sum(d) / n, max(d), same


t = sys.argv[1]
g0, g1 = (load(os.path.join(G, f"LaMP_{t}-Qwen3.5-4B-r{s}")) for s in (0, 1))
print(f"LaMP-{t}: GPU seeds mean |d| {gap(g0, g1)[0]:.4f} (max {gap(g0, g1)[1]:.4f})")
ph = []
for p in sys.argv[2:]:
    r = load(p)
    ph.append(r)
    sec = sum(x["sec"] for x in r)
    tok = sum(x["tokens"] for x in r)
    a0, a1 = gap(r, g0), gap(r, g1)
    lo = sum(1 for i in range(min(len(r), len(g0), len(g1)))
             if min(g0[i]["loss"], g1[i]["loss"]) <= r[i]["loss"] <= max(g0[i]["loss"], g1[i]["loss"]))
    print(f"  {p}: {len(r)} steps, {tok:,} tokens, {sec / 3600:.2f} h, {tok / sec:.1f} tok/s; "
          f"|d| to seed 0 / 1 {a0[0]:.4f} / {a1[0]:.4f}; between the seeds {100 * lo / len(r):.1f}%")
if len(ph) == 2:
    m, mx, same = gap(ph[0], ph[1])
    print(f"  phone 1 vs phone 2: mean |d| {m:.4f} (max {mx:.4f}); bitwise equal for the first {same} steps")
