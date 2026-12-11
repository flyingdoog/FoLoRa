"""N6a: tests of the fused LoRA op (lib/lora_op.cpp through lora_op.py), LORA_FUSED.md. Synthetic tensors only.
usage (5090: CPU only, OMP_NUM_THREADS=8; the phone: the same file with the aarch64 library, see LORA_FUSED.md):
  test_lora_op.py unit   [--quick]  forward / backward vs an fp64 reference, fp32 and bf16 inputs, the model's shapes
                                    x M in {1, 7, 33, 744, 2048} plus odd shapes and ranks (padding paths)
  test_lora_op.py mask              the keep mask: bitwise vs lora_op.keep_mask_ref, keep rate, correlations
  test_lora_op.py det               repeated calls, and 1 / 2 / 3 / 8 threads: bitwise equal
  test_lora_op.py peft              PEFT end to end (a small model, LoRA on three Linear layers): loss and every LoRA
                                    gradient vs a reference, with and without non-reentrant checkpointing (the
                                    recompute reproduces the forward bitwise), ChunkedDropout, fallbacks
  test_lora_op.py bench  [--M 744] [--reps 5]   one forward and one backward of the 248 projections' LoRA branch:
                                    fused op vs PEFT's bf16-autocast path (nn.Dropout, and ChunkedDropout(8) without
                                    the fp32 cast, i.e. --fast-dropout 8 --fast-lora-cast)
  test_lora_op.py digest [--out f.json | --compare f.json]   SHA-1 of the op's outputs on hash-generated inputs: the
                                    phone's build must give the x86 build's numbers bitwise
  test_lora_op.py split             lora_h then lora_y (lora_fwd in two halves) against lora_fwd: bitwise
  test_lora_op.py all               unit, mask, det, peft
common: --lib <understudy_ops_*.so> (default lora_op.lib_path()), --threads N (default 8), --json <results file>
"""
import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lora_op as L  # noqa: E402

F64, F32, BF16 = torch.float64, torch.float32, torch.bfloat16
S, P, R = 2.0, 0.05, 16  # the trainer's scaling (alpha 32 / r 16), LoRA dropout and rank
# (K, N) of Qwen3.5-4B's 248 LoRA-wrapped projections -> (count, names)
SHAPES = {(2560, 8192): (32, "in_proj_qkv x24, q_proj x8"), (2560, 4096): (24, "in_proj_z"),
          (2560, 32): (48, "in_proj_a x24, in_proj_b x24"), (4096, 2560): (32, "out_proj x24, o_proj x8"),
          (2560, 1024): (16, "k_proj x8, v_proj x8"), (2560, 9216): (64, "gate_proj x32, up_proj x32"),
          (9216, 2560): (32, "down_proj")}
MS = (1, 7, 33, 744, 2048)
# odd shapes: (M, K, N, r) for the padding paths (r != 16 / 32, K % 8, N % 4, tails of every pass)
ODD = [(9, 100, 37, 8), (3, 37, 5, 1), (17, 64, 72, 32), (65, 2560, 1024, 20), (70, 516, 260, 16),
       (66, 1027, 1029, 16), (130, 96, 8, 4), (64, 8, 64, 16), (1, 5, 3, 3)]
TOL32 = 1e-5  # max |op - ref| / max |ref| for fp32 outputs
TOLBF = 2.0 ** -8  # the same for bf16 outputs (one bf16 rounding)
ULPBF = 1.0  # bf16 outputs: largest distance from the fp64 value in bf16 ulps (|ref| >= 2^-10 max |ref|)


def ops():
    return L.ops()


def inv_f32(p):
    return float(torch.tensor(1.0 / (1.0 - p), dtype=F32))


def reference(x, A, B, base, dy, s, p, seed):
    """fp64 truth of the op from its inputs (the same mask and the same fp32 1 / (1 - p))."""
    M, K = x.shape
    keep = L.keep_mask_ref(M, K, p, seed)
    inv = inv_f32(p)
    xm = x.double() * keep
    h = (xm @ A.double().T) * inv
    out = {"h": h, "y": base.double() + s * (h @ B.double().T)}
    if dy is not None:
        dhs = (s * (dy.double() @ B.double())) * inv
        out["dB"] = s * (dy.double().T @ h)
        out["dA"] = dhs.T @ xm
        out["dx"] = keep * (dhs @ A.double())
    return out


def maxrel(a, b):
    a, b = a.double(), b.double()
    if b.numel() == 0:
        return 0.0
    d, m = (a - b).abs().max().item(), b.abs().max().item()
    return d / m if m > 0 else d


def bf16_ulps(a, b):
    """Largest distance of bf16 a from fp64 b in bf16 ulps of b, over |b| >= 2^-10 max |b|; and the fraction of a
    equal to b rounded to bf16."""
    if b.numel() == 0:
        return 0.0, 1.0
    b = b.double()
    eq = (a == b.float().to(BF16)).double().mean().item()
    big = b.abs() >= b.abs().max() * 2.0 ** -10
    if not big.any():
        return 0.0, eq
    ulp = torch.exp2(torch.floor(torch.log2(b.abs().clamp_min(1e-300))) - 7)
    return ((a.double() - b).abs() / ulp)[big].max().item(), eq


def rnd(*shape, scale=1.0, dtype=F32, gen=None):
    return (torch.randn(*shape, generator=gen) * scale).to(dtype)


def make_case(M, K, N, r, dt, gen):
    """Inputs at the scale of a LoRA branch that matters: h ~ 1, the branch ~ the base output."""
    x = rnd(M, K, dtype=dt, gen=gen)
    A = rnd(r, K, scale=1.0 / math.sqrt(K), gen=gen)
    B = rnd(N, r, scale=0.3 / math.sqrt(r), gen=gen)
    base = rnd(M, N, scale=0.5, dtype=dt, gen=gen)
    dy = rnd(M, N, dtype=dt, gen=gen)
    return x, A, B, base, dy


def check_case(M, K, N, r, dt, seed, gen, need_dx=True):
    x, A, B, base, dy = make_case(M, K, N, r, dt, gen)
    o = ops()
    t0 = time.perf_counter()
    y, h = o.lora_fwd(x, A, B, base, S, P, seed)
    t1 = time.perf_counter()
    dx, dA, dB = o.lora_bwd(dy, x, A, B, h, S, P, seed, need_dx)
    t2 = time.perf_counter()
    ref = reference(x, A, B, base, dy, S, P, seed)
    e = {"M": M, "K": K, "N": N, "r": r, "dtype": str(dt).split(".")[-1], "fwd_ms": round((t1 - t0) * 1e3, 3),
         "bwd_ms": round((t2 - t1) * 1e3, 3)}
    ok = y.dtype == dt and y.shape == (M, N) and h.dtype == F32 and h.shape == (M, r) and dA.shape == (r, K) \
        and dB.shape == (N, r) and dA.dtype == F32 and dB.dtype == F32
    outs = {"h": h, "dA": dA, "dB": dB, "y": y}
    if need_dx:
        ok &= dx.dtype == dt and dx.shape == (M, K)
        outs["dx"] = dx
    else:
        ok &= dx.numel() == 0
    for k, v in outs.items():
        e[k] = maxrel(v, ref[k])
        lim = TOLBF if (dt == BF16 and k in ("y", "dx")) else TOL32
        ok &= bool(e[k] <= lim) and bool(torch.isfinite(v).all())
        if dt == BF16 and k in ("y", "dx"):
            u, eq = bf16_ulps(v, ref[k])
            e[k + "_ulps"], e[k + "_eq"] = round(u, 3), round(eq, 5)
            ok &= u <= ULPBF
    if need_dx:  # need_dx = False must give the same dA and dB
        _, dA2, dB2 = o.lora_bwd(dy, x, A, B, h, S, P, seed, False)
        e["no_dx_same"] = bool(torch.equal(dA2, dA) and torch.equal(dB2, dB))
        ok &= e["no_dx_same"]
    e["ok"] = bool(ok)
    return e


def fmt(e):
    return {k: (float(f"{v:.3e}") if isinstance(v, float) and not k.endswith(("_ms", "_eq", "_ulps")) else v)
            for k, v in e.items()}


def test_unit(a):
    gen = torch.Generator().manual_seed(1)
    rows, seed = [], 1000
    cases = [(M, K, N, R) for (K, N) in SHAPES for M in MS]
    if a.quick:
        cases = [(M, K, N, R) for (K, N) in SHAPES for M in (7, 744)]
    cases += [c for c in ODD]
    for (M, K, N, r) in cases:
        for dt in (F32, BF16):
            seed += 7919
            e = check_case(M, K, N, r, dt, seed, gen)
            rows.append(e)
            print(json.dumps(fmt(e)), flush=True)
    # empty batch, and need_dx = False on its own
    o = ops()
    x, A, B, base, dy = make_case(0, 64, 48, 16, BF16, gen)
    y, h = o.lora_fwd(x, A, B, base, S, P, 5)
    dx, dA, dB = o.lora_bwd(dy, x, A, B, h, S, P, 5)
    empty_ok = y.shape == (0, 48) and h.shape == (0, 16) and dx.shape == (0, 64) and bool((dA == 0).all()) \
        and bool((dB == 0).all())
    nd = check_case(33, 2560, 1024, 16, BF16, 77, gen, need_dx=False)
    worst = {}
    for e in rows:
        for k in ("y", "h", "dx", "dA", "dB"):
            key = f"{k}_{e['dtype']}"
            worst[key] = max(worst.get(key, 0.0), e[k])
    for e in rows:
        if e["dtype"] == "bfloat16":
            worst["y_ulps_bf16"] = max(worst.get("y_ulps_bf16", 0.0), e["y_ulps"])
            worst["dx_ulps_bf16"] = max(worst.get("dx_ulps_bf16", 0.0), e["dx_ulps"])
    n_ok = sum(e["ok"] for e in rows)
    res = {"cases": len(rows), "passed": n_ok, "empty_ok": bool(empty_ok), "need_dx_false": nd, "worst": worst,
           "rows": rows, "ok": n_ok == len(rows) and empty_ok and nd["ok"]}
    print(f"UNIT {'PASS' if res['ok'] else 'FAIL'}: {n_ok}/{len(rows)} cases, empty {empty_ok}, need_dx=False "
          f"{nd['ok']}; worst {json.dumps({k: float(f'{v:.3e}') for k, v in worst.items()})}", flush=True)
    return res


def test_mask(a):
    o = ops()
    res, ok = {"bitwise": [], "rates": [], "corr": []}, True
    for (M, K) in ((744, 2560), (2048, 9216), (1, 2560), (33, 4096), (7, 37), (5, 3)):
        for seed in (0, 1, 12345, (1 << 62) - 1, -5, 1 << 40):
            ko = o.lora_keep(torch.empty(M, K), P, seed)
            kr = L.keep_mask_ref(M, K, P, seed)
            eq = bool(torch.equal(ko, kr))
            ok &= eq
            res["bitwise"].append({"M": M, "K": K, "seed": seed, "equal": eq})
    for p in (0.0, 0.05, 0.1, 0.5):
        M, K, seed = 2048, 9216, 99
        k = o.lora_keep(torch.empty(M, K), p, seed)
        q = 1 - L.mask_threshold(p) / 65536
        n = k.numel()
        frac = k.double().mean().item()
        sig = math.sqrt(max(q * (1 - q), 1e-12) / n)
        rows_ = k.double().mean(1)
        cols = k.double().mean(0)
        sr, sc = math.sqrt(max(q * (1 - q), 1e-12) / K), math.sqrt(max(q * (1 - q), 1e-12) / M)
        e = {"p": p, "q": q, "keep": frac, "z": (frac - q) / sig if q < 1 else 0.0,
             "row_maxz": ((rows_ - q).abs().max().item() / sr) if q < 1 else 0.0,
             "col_maxz": ((cols - q).abs().max().item() / sc) if q < 1 else 0.0}
        e["ok"] = bool(abs(frac - q) <= 5 * sig + 1e-12 and e["row_maxz"] <= 5.5 and e["col_maxz"] <= 5.5)
        ok &= e["ok"]
        res["rates"].append(e)
        print(json.dumps(e), flush=True)
    # independence: neighbours along k and along i, and two seeds (agreement of two independent masks: q^2 + (1-q)^2)
    M, K = 2048, 9216
    k1 = o.lora_keep(torch.empty(M, K), P, 7)
    k2 = o.lora_keep(torch.empty(M, K), P, 8)
    q = 1 - L.mask_threshold(P) / 65536
    agree = q * q + (1 - q) ** 2
    for name, u, v in (("k,k+1", k1[:, :-1], k1[:, 1:]), ("i,i+1", k1[:-1], k1[1:]), ("seed,seed+1", k1, k2),
                       ("k,k+K/2", k1[:, :K // 2], k1[:, K // 2:])):
        n = u.numel()
        fr = (u == v).double().mean().item()
        z = (fr - agree) / math.sqrt(agree * (1 - agree) / n)
        e = {"pair": name, "agree": fr, "expected": agree, "z": z, "ok": bool(abs(z) <= 5)}
        ok &= e["ok"]
        res["corr"].append(e)
        print(json.dumps(e), flush=True)
    n_bit = sum(e["equal"] for e in res["bitwise"])
    res["ok"] = bool(ok)
    print(f"MASK {'PASS' if ok else 'FAIL'}: bitwise {n_bit}/{len(res['bitwise'])}, rates "
          f"{[round(e['keep'], 6) for e in res['rates']]}, correlations "
          f"{[round(e['z'], 2) for e in res['corr']]} sigma", flush=True)
    return res


def run_once(x, A, B, base, dy, seed):
    o = ops()
    y, h = o.lora_fwd(x, A, B, base, S, P, seed)
    dx, dA, dB = o.lora_bwd(dy, x, A, B, h, S, P, seed)
    return [y, h, dx, dA, dB]


def test_det(a):
    gen = torch.Generator().manual_seed(2)
    res, ok = [], True
    th0 = torch.get_num_threads()
    for (M, K, N, r) in ((744, 2560, 9216, 16), (744, 9216, 2560, 16), (744, 2560, 32, 16), (2048, 4096, 2560, 16),
                         (66, 1027, 1029, 32), (7, 2560, 8192, 16)):
        for dt in (F32, BF16):
            x, A, B, base, dy = make_case(M, K, N, r, dt, gen)
            torch.set_num_threads(th0)
            ref = run_once(x, A, B, base, dy, 4242)
            e = {"M": M, "K": K, "N": N, "r": r, "dtype": str(dt).split(".")[-1], "same": {}}
            for th in (th0, 1, 2, 3, th0):
                torch.set_num_threads(th)
                got = run_once(x, A, B, base, dy, 4242)
                e["same"][str(th)] = e["same"].get(str(th), True) and all(torch.equal(u, v) for u, v in zip(got, ref))
            e["ok"] = all(e["same"].values())
            ok &= e["ok"]
            res.append(e)
            print(json.dumps(e), flush=True)
    torch.set_num_threads(th0)
    print(f"DET {'PASS' if ok else 'FAIL'}: {sum(e['ok'] for e in res)}/{len(res)} cases bitwise equal over threads "
          f"{th0}, 1, 2, 3 and repeated", flush=True)
    return {"rows": res, "ok": bool(ok)}


# ------------------------------------------------------------------------------------------------ PEFT end to end
class ChunkedDropout(torch.nn.Module):
    """A copy of research/personalize/train_personal.py's ChunkedDropout (--fast-dropout K), for the tests."""

    pool = None
    dtype_exact = True

    def __init__(self, p, k):
        super().__init__()
        self.p, self.k = p, k
        self.gens = [torch.Generator() for _ in range(k)]
        if ChunkedDropout.pool is None:
            from concurrent.futures import ThreadPoolExecutor
            ChunkedDropout.pool = ThreadPoolExecutor(k)

    def mask(self, shape):
        seed = int(torch.randint(1 << 62, (1,)))
        keep = torch.empty(shape, dtype=torch.bool)
        flat, n, k = keep.view(-1), keep.numel(), self.k

        def fill(i):
            self.gens[i].manual_seed(seed + i)
            flat[i * n // k:(i + 1) * n // k].bernoulli_(1 - self.p, generator=self.gens[i])

        list(ChunkedDropout.pool.map(fill, range(k)))
        return keep

    def forward(self, x):
        if not self.training or self.p == 0:
            return x
        return torch.where(self.mask(x.shape), x, 0).mul_(1 / (1 - self.p))


class Tiny(torch.nn.Module):
    """Two residual blocks (up, down) and a head; each block optionally under non-reentrant checkpointing."""

    def __init__(self, d=48, f=80, o=24):
        super().__init__()
        self.up1, self.down1 = torch.nn.Linear(d, f, bias=False), torch.nn.Linear(f, d, bias=False)
        self.up2, self.down2 = torch.nn.Linear(d, f, bias=False), torch.nn.Linear(f, d, bias=False)
        self.head = torch.nn.Linear(d, o, bias=False)
        self.ckpt = False

    def block1(self, x):
        return x + self.down1(torch.nn.functional.silu(self.up1(x)))

    def block2(self, x):
        return x + self.down2(torch.nn.functional.silu(self.up2(x)))

    def forward(self, x):
        from torch.utils.checkpoint import checkpoint
        for blk in (self.block1, self.block2):
            x = checkpoint(blk, x, use_reentrant=False) if self.ckpt else blk(x)
        return self.head(x)


def ref_forward(self, x, *args, **kwargs):
    """The fused path's math in fp64 autograd ops, with the same seed draws (patched like lora_op.fused_forward)."""
    name = L._fusable(self, x, args, kwargs)
    if name is None:
        return type(self).forward(self, x, *args, **kwargs)
    base = self.base_layer(x)
    seed = int(torch.randint(1 << 62, (1,)))
    p, s = float(self.lora_dropout[name].p), float(self.scaling[name])
    k, n = x.shape[-1], base.shape[-1]
    with torch.autocast("cpu", enabled=False):
        x2 = x.reshape(-1, k)
        keep = L.keep_mask_ref(x2.shape[0], k, p, seed)
        h = ((x2.double() * keep) @ self.lora_A[name].weight.double().T) * inv_f32(p)
        y = (base.reshape(-1, n).double() + s * (h @ self.lora_B[name].weight.double().T)).to(base.dtype)
    return y.view(base.shape)


def build_peft(dtype=F32, dropout=P, seed=3):
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(seed)
    m = Tiny()
    if dtype != F32:
        m = m.to(dtype)
    pm = get_peft_model(m, LoraConfig(r=R, lora_alpha=2 * R, lora_dropout=dropout,
                                      target_modules=["up1", "down1", "up2", "down2", "head"]))
    g = torch.Generator().manual_seed(seed + 1)
    for name, prm in pm.named_parameters():
        if "lora_A" in name:
            prm.data = torch.randn(prm.shape, generator=g) / math.sqrt(prm.shape[1])
        elif "lora_B" in name:
            prm.data = torch.randn(prm.shape, generator=g) * 0.2
    return pm


def patch(model, fn):
    from peft.tuners.lora.layer import Linear
    import types
    n = 0
    for mod in model.modules():
        if isinstance(mod, Linear):
            mod.forward = types.MethodType(fn, mod)
            n += 1
    return n


def unpatch(model):
    from peft.tuners.lora.layer import Linear
    for mod in model.modules():
        if isinstance(mod, Linear) and "forward" in mod.__dict__:
            del mod.forward


def step(model, x, w, autocast, seed=11):
    """One forward + backward from a fixed generator state: (loss, {name: grad}, x.grad)."""
    model.zero_grad(set_to_none=True)
    xx = x.detach().clone().requires_grad_(True)
    torch.manual_seed(seed)
    with torch.autocast("cpu", dtype=BF16, enabled=autocast):
        out = model(xx)
    loss = (out.float() * w).sum()
    loss.backward()
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    return loss.detach(), grads, xx.grad.detach().clone()


def compare(a, b):
    la, ga, xa = a
    lb, gb, xb = b
    return {"loss": abs(la.item() - lb.item()) / max(abs(lb.item()), 1e-30),
            "grads": max(maxrel(ga[k], gb[k]) for k in gb), "x_grad": maxrel(xa, xb),
            "n_grads": len(gb), "keys_same": sorted(ga) == sorted(gb)}


def bitwise(a, b):
    la, ga, xa = a
    lb, gb, xb = b
    return bool(torch.equal(la, lb) and all(torch.equal(ga[k], gb[k]) for k in gb) and torch.equal(xa, xb))


def test_peft(a):
    import peft
    res, ok = {"peft": peft.__version__}, True
    x = torch.randn(2, 37, 48, generator=torch.Generator().manual_seed(5))
    w = torch.randn(2, 37, 24, generator=torch.Generator().manual_seed(6))
    for dtype, autocast, tol_l, tol_g in ((F32, False, 1e-5, 1e-4), (BF16, True, 2e-2, 3e-2)):
        tag = "fp32" if dtype == F32 else "bf16_autocast"
        r = {}
        xin = x.to(dtype)  # the model's hidden states are in its dtype (bf16 under the trainer's autocast)
        for ckpt in (False, True):
            m = build_peft(dtype)
            m.train()
            m.base_model.model.ckpt = ckpt
            patch(m, ref_forward)
            ref = step(m, xin, w, autocast)
            unpatch(m)
            n_inst = L.install(m, verbose=False)
            L.STATS.update(fused=0, fallback=0)
            L.TRACE.clear()
            L.TRACING[0] = True
            fused = step(m, xin, w, autocast)
            L.TRACING[0] = False
            trace = list(L.TRACE)
            L.TRACE.clear()
            stats = dict(L.STATS)
            c = compare(fused, ref)
            e = {"installed": n_inst, "stats": stats, **{k: (float(f"{v:.3e}") if isinstance(v, float) else v)
                                                         for k, v in c.items()}}
            e["ok"] = bool(c["loss"] <= tol_l and c["grads"] <= tol_g and c["x_grad"] <= tol_g and c["keys_same"]
                           and n_inst == 5 and stats == {"fused": 5 + (4 if ckpt else 0), "fallback": 0})
            if ckpt:
                # every checkpointed call recomputed with the forward's seed, y and h bitwise
                fwd = {t["seed"]: t for t in trace[:5]}
                rec = trace[5:]
                e["recomputed"] = len(rec)
                e["recompute_bitwise"] = bool(len(rec) == 4 and all(
                    t["seed"] in fwd and torch.equal(t["y"], fwd[t["seed"]]["y"])
                    and torch.equal(t["h"], fwd[t["seed"]]["h"]) for t in rec))
                e["vs_no_ckpt_bitwise"] = bitwise(fused, r["no_ckpt"]["_fused"])
                e["vs_no_ckpt"] = {k: (float(f"{v:.3e}") if isinstance(v, float) else v)
                                   for k, v in compare(fused, r["no_ckpt"]["_fused"]).items()}
                e["ok"] &= e["recompute_bitwise"] and e["vs_no_ckpt"]["loss"] == 0.0
            e["_fused"] = fused
            r["ckpt" if ckpt else "no_ckpt"] = e
            ok &= e["ok"]
            print(f"peft {tag} ckpt={ckpt}: " + json.dumps({k: v for k, v in e.items() if k != "_fused"}), flush=True)
        for e in r.values():
            e.pop("_fused", None)
        res[tag] = r
    # ChunkedDropout (--fast-dropout) as the module's dropout: the op reads its p
    m = build_peft(F32)
    m.train()
    for mod in m.modules():
        d = getattr(mod, "lora_dropout", None)
        if d is not None and "default" in d:
            d["default"] = ChunkedDropout(d["default"].p, 4)
    patch(m, ref_forward)
    ref = step(m, x, w, False)
    unpatch(m)
    L.install(m, verbose=False)
    L.STATS.update(fused=0, fallback=0)
    fused = step(m, x, w, False)
    c = compare(fused, ref)
    e = {"stats": dict(L.STATS), **{k: (float(f"{v:.3e}") if isinstance(v, float) else v) for k, v in c.items()}}
    e["ok"] = bool(c["loss"] <= 1e-5 and c["grads"] <= 1e-4 and L.STATS == {"fused": 5, "fallback": 0})
    ok &= e["ok"]
    res["chunked_dropout"] = e
    print("peft chunked dropout: " + json.dumps(e), flush=True)
    res["fallbacks"] = fb = test_fallbacks(x, w)
    ok &= fb["ok"]
    res["ok"] = bool(ok)
    print(f"PEFT {'PASS' if ok else 'FAIL'}", flush=True)
    return res


def test_fallbacks(x, w):
    """Calls the op must not take: PEFT's own forward runs (outputs bitwise equal to unpatched PEFT), STATS counts."""
    res, ok = {}, True

    def run(m, fn, autocast=False):
        torch.manual_seed(21)
        with torch.no_grad(), torch.autocast("cpu", dtype=BF16, enabled=autocast):
            return fn(m)

    def case(name, build, fn, expect_fused=0, autocast=False):
        m = build()
        plain = run(m, fn, autocast)
        L.install(m, verbose=False)
        L.STATS.update(fused=0, fallback=0)
        got = run(m, fn, autocast)
        st = dict(L.STATS)
        L.uninstall(m)
        same = bool(torch.equal(plain, got))
        e = {"stats": st, "same_as_peft": same, "ok": bool(same and st["fused"] == expect_fused and st["fallback"] > 0)}
        res[name] = e
        return e["ok"]

    def train_peft(dtype=F32, dropout=P, **kw):
        def b():
            m = build_peft(dtype, dropout)
            m.train()
            return m
        return b

    def eval_peft():
        m = build_peft()
        m.eval()
        return m

    ok &= case("eval", eval_peft, lambda m: m(x))
    ok &= case("p0", train_peft(dropout=0.0), lambda m: m(x))

    def disabled(m):
        with m.disable_adapter():
            return m(x)
    ok &= case("disabled", train_peft(), disabled)

    def merged(m):
        m.merge_adapter()
        try:
            return m(x)
        finally:
            m.unmerge_adapter()
    ok &= case("merged", train_peft(), merged)

    def two_adapters():
        from peft import LoraConfig
        m = build_peft()
        m.add_adapter("second", LoraConfig(r=R, lora_alpha=2 * R, lora_dropout=P,
                                           target_modules=["up1", "down1", "up2", "down2", "head"]))
        m.base_model.set_adapter(["default", "second"])
        m.train()
        return m
    ok &= case("two_active_adapters", two_adapters, lambda m: m(x))

    def bf16_adapters():
        from peft import LoraConfig, get_peft_model
        torch.manual_seed(3)
        m = get_peft_model(Tiny().to(BF16), LoraConfig(r=R, lora_alpha=2 * R, lora_dropout=P,
                                                       target_modules=["up1", "down1", "up2", "down2", "head"]),
                           autocast_adapter_dtype=False)
        m.train()
        return m
    ok &= case("bf16_adapter_weights", bf16_adapters, lambda m: m(x.to(BF16)))
    res["ok"] = bool(ok)
    print("peft fallbacks: " + json.dumps(res), flush=True)
    return res


# ------------------------------------------------------------------------------------------------ timing
class FixedBase(torch.nn.Module):
    """Stands in for the frozen projection: returns a fixed output (a leaf that takes the add's gradient), so only the
    LoRA side is timed."""

    def __init__(self, out):
        super().__init__()
        self.out = out

    def forward(self, x):
        return self.out


def fast_cast_input_dtype(self, x, dtype):
    """research/personalize/cpu_fast2.py's guarded cast (--fast-lora-cast), inlined: no fp32 cast of a bf16 input
    under bf16 autocast when the dropout is dtype-exact (ChunkedDropout) or off."""
    if x is not None and dtype == torch.float32 and x.dtype != dtype and not self.lora_variant:
        dev = x.device.type
        if torch.is_autocast_enabled(dev) and torch.get_autocast_dtype(dev) == x.dtype and all(
                getattr(self.lora_dropout[n], "dtype_exact", False) or not self.lora_dropout[n].training
                for n in self.active_adapters if n in self.lora_dropout):
            return x
    return type(self)._cast_input_dtype(self, x, dtype)


def timed(fn, reps):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    ts.sort()
    return ts[len(ts) // 2]


class OneProj(torch.nn.Module):
    def __init__(self, lin):
        super().__init__()
        self.proj = lin

    def forward(self, x):
        return self.proj(x)


def test_bench(a):
    import types
    from peft import LoraConfig, get_peft_model
    M, reps = a.M, a.reps
    rows, tot = [], {}
    for (K, N), (cnt, names) in SHAPES.items():
        g = torch.Generator().manual_seed(K * 7 + N)
        pm = get_peft_model(OneProj(torch.nn.Linear(K, N, bias=False).to(BF16)),
                            LoraConfig(r=R, lora_alpha=2 * R, lora_dropout=P, target_modules=["proj"]))
        layer = pm.base_model.model.proj  # the peft lora.Linear, fp32 adapter weights as in the trainer
        assert layer.lora_A["default"].weight.dtype == F32
        layer.lora_A["default"].weight.data = torch.randn(R, K, generator=g) / math.sqrt(K)
        layer.lora_B["default"].weight.data = torch.randn(N, R, generator=g) * 0.01
        layer.train()
        x0 = torch.randn(M, K, generator=g).to(BF16)
        base0 = torch.randn(M, N, generator=g).to(BF16)
        dy = torch.randn(M, N, generator=g).to(BF16)
        layer.base_layer = FixedBase(base0.clone().requires_grad_(True))
        row = {"K": K, "N": N, "count": cnt, "names": names}
        for v in ("peft", "peft_chunked_nocast", "fused"):
            layer.lora_dropout["default"] = ChunkedDropout(P, 8) if v == "peft_chunked_nocast" \
                else torch.nn.Dropout(P)
            layer.train()
            if "forward" in layer.__dict__:
                del layer.forward
            if "_cast_input_dtype" in layer.__dict__:
                del layer._cast_input_dtype
            if v == "fused":
                layer.forward = types.MethodType(L.fused_forward, layer)
            if v == "peft_chunked_nocast":
                layer._cast_input_dtype = types.MethodType(fast_cast_input_dtype, layer)
            L.STATS.update(fused=0, fallback=0)
            x = x0.clone().requires_grad_(True)
            state = {}

            def fwd():
                with torch.autocast("cpu", dtype=BF16):
                    state["y"] = layer(x)

            def bwd():
                state["y"].backward(dy)
                x.grad = None
                layer.base_layer.out.grad = None
                for prm in layer.parameters():
                    prm.grad = None

            for _ in range(2):
                fwd()
                bwd()
            tf, tb = [], []
            for _ in range(reps):
                t0 = time.perf_counter()
                fwd()
                t1 = time.perf_counter()
                bwd()
                t2 = time.perf_counter()
                tf.append(t1 - t0)
                tb.append(t2 - t1)
            tf.sort()
            tb.sort()
            row[v] = {"fwd_ms": round(tf[len(tf) // 2] * 1e3, 3), "bwd_ms": round(tb[len(tb) // 2] * 1e3, 3)}
            if v == "fused":
                row[v]["stats"] = dict(L.STATS)
                assert L.STATS["fallback"] == 0 and L.STATS["fused"] > 0, L.STATS
        # the raw ops (no autograd, no PEFT forward)
        A = layer.lora_A["default"].weight.detach()
        B = layer.lora_B["default"].weight.detach()
        o = ops()
        y, h = o.lora_fwd(x0, A, B, base0, S, P, 1)
        row["op"] = {"fwd_ms": round(timed(lambda: o.lora_fwd(x0, A, B, base0, S, P, 1), reps) * 1e3, 3),
                     "bwd_ms": round(timed(lambda: o.lora_bwd(dy, x0, A, B, h, S, P, 1), reps) * 1e3, 3)}
        for v in ("peft", "peft_chunked_nocast", "fused", "op"):
            t = tot.setdefault(v, {"fwd_s": 0.0, "bwd_s": 0.0})
            t["fwd_s"] += cnt * row[v]["fwd_ms"] / 1e3
            t["bwd_s"] += cnt * row[v]["bwd_ms"] / 1e3
        rows.append(row)
        print(json.dumps(row), flush=True)
    for t in tot.values():
        t["fwd_s"], t["bwd_s"] = round(t["fwd_s"], 4), round(t["bwd_s"], 4)
        t["step_s"] = round(2 * t["fwd_s"] + t["bwd_s"], 4)  # forward + checkpoint recompute + backward
    res = {"M": M, "threads": torch.get_num_threads(), "rows": rows, "total_248": tot,
           "machine": platform.machine(), "torch": torch.__version__}
    print("BENCH totals over the 248 projections (s): " + json.dumps(tot), flush=True)
    return res


# ------------------------------------------------------------------------------------------------ digests
DIGEST_CASES = [(37, 2560, 1024, 16), (744, 2560, 32, 16), (33, 4096, 2560, 16), (9, 100, 37, 8), (17, 64, 72, 32),
                (66, 1027, 1029, 16), (130, 9216, 2560, 16)]


def det_tensor(shape, salt, scale, dtype):
    """Uniform values in [-scale, scale) from the hash of the element index (the same bits on every platform)."""
    n = math.prod(shape)
    u = L.lowbias32((torch.arange(n, dtype=torch.int64) + salt * 0x9E3779B9) & L.M32)
    v = ((u.double() + 0.5) / 2.0 ** 32 - 0.5) * (2 * scale)
    return v.float().to(dtype).view(*shape)


def sha(t):
    return hashlib.sha1(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:16]


def test_digest(a):
    o = ops()
    out = {}
    for i, (M, K, N, r) in enumerate(DIGEST_CASES):
        for dt in (F32, BF16):
            x = det_tensor((M, K), 10 * i + 1, 2.0, dt)
            A = det_tensor((r, K), 10 * i + 2, 1.7 / math.sqrt(K), F32)
            B = det_tensor((N, r), 10 * i + 3, 0.5 / math.sqrt(r), F32)
            base = det_tensor((M, N), 10 * i + 4, 1.0, dt)
            dy = det_tensor((M, N), 10 * i + 5, 1.0, dt)
            seed = 1000003 * (i + 1)
            y, h = o.lora_fwd(x, A, B, base, S, P, seed)
            dx, dA, dB = o.lora_bwd(dy, x, A, B, h, S, P, seed)
            key = f"{M}x{K}x{N}r{r}_{str(dt).split('.')[-1]}"
            out[key] = {"inputs": sha(torch.cat([x.float().flatten(), A.flatten(), B.flatten(), base.float().flatten(),
                                                 dy.float().flatten()])),
                        "y": sha(y), "h": sha(h), "dx": sha(dx), "dA": sha(dA), "dB": sha(dB),
                        "keep": sha(o.lora_keep(x, P, seed))}
    res = {"machine": platform.machine(), "torch": torch.__version__, "digests": out}
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
        print(f"DIGEST wrote {len(out)} cases to {a.out}", flush=True)
    if a.compare:
        with open(a.compare) as f:
            want = json.load(f)["digests"]
        bad = {k: [f for f in v if want.get(k, {}).get(f) != v[f]] for k, v in out.items()}
        bad = {k: v for k, v in bad.items() if v}
        res["compare"] = {"file": a.compare, "mismatch": bad, "ok": not bad and set(want) == set(out)}
        print(f"DIGEST {'PASS' if res['compare']['ok'] else 'FAIL'} vs {a.compare}: "
              f"{len(out) - len(bad)}/{len(out)} cases bitwise equal" + (f"; mismatches {bad}" if bad else ""),
              flush=True)
        res["ok"] = res["compare"]["ok"]
    return res


def _bits(u, v):
    """Bitwise equal tensors (dtype, shape and every bit)."""
    return u.dtype == v.dtype and u.shape == v.shape and torch.equal(u.contiguous().view(torch.uint8),
                                                                     v.contiguous().view(torch.uint8))


def test_split(a):
    """lora_h then lora_y (lora_fwd in two halves, for the NPU overlap) against lora_fwd: y and h bitwise equal, for the
    model's shapes and the odd ones, fp32 and bf16, and a thread count that differs from the pool's (the task split
    never depends on it)."""
    o = ops()
    if not hasattr(o, "lora_h"):
        print("SPLIT: this library has no lora_h / lora_y", flush=True)
        return {"ok": False, "reason": "no lora_h"}
    cases = [(m, k, n, R) for (k, n) in SHAPES for m in (1, 7, 33, 744)] + ODD
    bad, n = [], 0
    for i, (M, K, N, r) in enumerate(cases):
        for dt in (F32, BF16):
            x = det_tensor((M, K), 10 * i + 1, 2.0, dt)
            A = det_tensor((r, K), 10 * i + 2, 1.7 / math.sqrt(K), F32)
            B = det_tensor((N, r), 10 * i + 3, 0.5 / math.sqrt(r), F32)
            base = det_tensor((M, N), 10 * i + 4, 1.0, dt)
            seed = 7919 * (i + 1)
            y, h = o.lora_fwd(x, A, B, base, S, P, seed)
            h2, hk = o.lora_h(x, A, P, seed)
            torch.set_num_threads(3)
            y2 = o.lora_y(hk, B, base, S)
            torch.set_num_threads(a.threads)
            n += 1
            if not (_bits(y, y2) and _bits(h, h2)):
                bad.append(f"{M}x{K}x{N}r{r}_{str(dt).split('.')[-1]}")
    print(f"SPLIT {'PASS' if not bad else 'FAIL'}: lora_h + lora_y = lora_fwd bitwise in {n - len(bad)}/{n} cases"
          + (f"; differ: {bad}" if bad else ""), flush=True)
    return {"cases": n, "differ": bad, "ok": not bad}


def test_gdndigest(a):
    """gdn_op's ops (the same library) on fixed synthetic inputs: SHA-1 of every output. Run with the library before
    and after a change (--lib) and compare (--out / --compare): lora_op.cpp must leave gdn_op's results untouched."""
    import gdn_op as G
    G._LIB[0] = L._LIB[0]  # the library lora_op loaded (the same file; the namespace is registered once)
    o = ops()
    cfg = G.Cfg()
    out = {}
    for io in (F32, BF16):
        for T, form, ckpt in ((17, 0, 16), (100, 8, 16), (744, 0, 16), (64, 16, 16)):
            g = torch.Generator().manual_seed(T * 31 + form)
            qkv = torch.randn(1, T, 2 * cfg.hk * cfg.dk + cfg.hv * cfg.dv, generator=g).to(io)
            z = torch.randn(1, T, cfg.hv * cfg.dv, generator=g).to(io)
            b = torch.randn(1, T, cfg.hv, generator=g).to(io)
            a_ = torch.randn(1, T, cfg.hv, generator=g).to(io)
            conv_w = (torch.randn(qkv.shape[-1], cfg.kernel, generator=g) * 0.3).to(io)
            A_log = torch.rand(cfg.hv, generator=g).to(io)
            dt_bias = torch.randn(cfg.hv, generator=g).to(io)
            norm_w = (1 + 0.1 * torch.randn(cfg.dv, generator=g)).to(io)
            dout = torch.randn(1, T, cfg.hv * cfg.dv, generator=g).to(io)
            y, o_pre, ck, hf = o.gdn_fwd(qkv, z, b, a_, conv_w, A_log, dt_bias, norm_w, cfg.hk, cfg.hv, cfg.dk, cfg.dv,
                                         cfg.eps, ckpt, True, None, None, True, form, 0)
            grads = o.gdn_bwd(dout, qkv, z, b, a_, conv_w, A_log, dt_bias, norm_w, o_pre, ck, cfg.hk, cfg.hv, cfg.dk,
                              cfg.dv, cfg.eps, ckpt, ckpt, None, None, 0)
            key = f"T{T}_form{form}_{str(io).split('.')[-1]}"
            out[key] = {"out": sha(y), "o_pre": sha(o_pre), "ckpts": sha(ck), "h_final": sha(hf),
                        **{f"d{k}": sha(t) for k, t in zip(("qkv", "z", "b", "a"), grads)}}
    res = {"library": L._LIB[0], "digests": out}
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
        print(f"GDNDIGEST wrote {len(out)} cases to {a.out}", flush=True)
    if a.compare:
        with open(a.compare) as f:
            want = json.load(f)["digests"]
        bad = {k: [f for f in v if want.get(k, {}).get(f) != v[f]] for k, v in out.items()}
        bad = {k: v for k, v in bad.items() if v}
        res["compare"] = {"file": a.compare, "mismatch": bad, "ok": not bad and set(want) == set(out)}
        res["ok"] = res["compare"]["ok"]
        print(f"GDNDIGEST {'PASS' if res['ok'] else 'FAIL'} vs {a.compare}: {len(out) - len(bad)}/{len(out)} cases "
              f"bitwise equal" + (f"; mismatches {bad}" if bad else ""), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["unit", "mask", "det", "peft", "bench", "digest", "gdndigest", "split", "all"])
    ap.add_argument("--lib", default=None)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--json", default="")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--M", type=int, default=744)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out", default="")
    ap.add_argument("--compare", default="")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    L.ops(a.lib)
    print(f"lora_op tests: torch {torch.__version__}, {platform.machine()}, {torch.get_num_threads()} threads, "
          f"library {L._LIB[0]}", flush=True)
    t0 = time.time()
    res = {}
    todo = ["unit", "mask", "det", "peft"] if a.what == "all" else [a.what]
    for w in todo:
        res[w] = globals()[f"test_{w}"](a)
    res["seconds"] = round(time.time() - t0, 1)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1, default=str)
    oks = [res[w].get("ok") for w in todo if isinstance(res[w], dict) and "ok" in res[w]]
    print(f"DONE {' '.join(todo)}: {'PASS' if all(oks) else 'FAIL'} ({res['seconds']} s)", flush=True)
    sys.exit(0 if all(oks) else 1)


if __name__ == "__main__":
    main()
