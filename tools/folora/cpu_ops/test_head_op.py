"""N6c: tests of the fused vocabulary head (lib/head_op.cpp through head_op.py), HEAD_FUSED.md. Synthetic tensors only.
usage (5090: CPU only, 8 threads; the phone: the same file with the aarch64 library, HEAD_FUSED.md 9):
  test_head_op.py unit   [--quick]  forward / backward against an fp64 reference and against today's head
                                    (cpu_fast2._VocabSplitLinear, K = 32, bf16 autocast) on the real head shape
                                    248320 x 2560 (synthetic values), M in {1, 7, 38, 64, 256} (--quick: 7, 38), every
                                    kernel this CPU runs fast (0; 1 with BF16); odd shapes (H, V not multiples of 8,
                                    M odd, M > 64, several chunks) for kernels 0, 1 and 2
  test_head_op.py emul              kernel 1 against kernel 2 (BFMMLA's arithmetic in scalar code) bitwise, forward and
                                    backward, shapes with every tail; on x86 kernel 1 is the BFMMLA kernel with the
                                    instruction emulated (checks its tiling), on the phone the real instruction (checks
                                    the hardware's arithmetic against the model in head_op.cpp)
  test_head_op.py bfmmla            BFMMLA's arithmetic on the real head shape at M = 38 (kernel 1 with BF16, else
                                    kernel 2, ~1 min on 8 x86 threads): error against fp64 (fp32 ulps, bias) and
                                    against kernel 0
  test_head_op.py det               threads 8, 1, 2, 3, 8 and repeats: bitwise equal (kernels 0 and 1)
  test_head_op.py digest [--out f.json | --compare f.json]   SHA-1 of kernel 0's and kernel 2's outputs on hash-
                                    generated inputs (bitwise the same on x86 and aarch64), and of kernel 1's, compared
                                    with kernel 2's
  test_head_op.py bench  [--reps 5] one forward + one backward at M = 38 and 128: the op (each kernel), the fused head
                                    (autograd, bf16 autocast), _VocabSplitLinear K = 32, F.linear
  test_head_op.py model  [--real] [--with-ops]   a small Qwen3.5 (the real config class, synthetic weights, tied
                                    embeddings), PEFT LoRA on all targets, gradient checkpointing, the --answer-logits
                                    loss under bf16 autocast: loss and LoRA gradients with the fused head, today's head
                                    and an fp64 head; --real: Qwen3.5-4B's widths (2560, V 248320), 744 tokens;
                                    --with-ops: lora_op, mlp_op and gdn_op installed as well (one library)
  test_head_op.py all               unit, emul, det, model
common: --lib <understudy_ops_*.so> (default head_op.lib_path()), --threads N (default 8), --json <results file>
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
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.modules.setdefault("fla", None)  # transformers: no flash-linear-attention -> its torch fallback (as on the phone)
import head_op as HO  # noqa: E402

F64, F32, BF16 = torch.float64, torch.float32, torch.bfloat16
V_REAL, H_REAL = 248320, 2560
TAIL = 64  # research/finetune/train_lora.py: the answer sits in the last TAIL positions
ODD = [(1, 1, 1), (3, 37, 13), (5, 1003, 100), (9, 4099, 264), (70, 1500, 72), (2, 300, 2558), (65, 600, 40),
       (4, 257, 7)]  # (M, V, H): H % 8 in 1..7 and 0, V % 8 != 0, M odd, M > 64 (two groups), several chunks


def ops():
    return HO.ops()


def fast_kernels():
    """Kernels that run at full speed here: 0, and 1 where the CPU has BF16 (aarch64)."""
    return [0, 1] if HO.info()["bf16"] else [0]


def k1_runs():
    """Kernel 1 runs here: with BF16 on aarch64 (the instruction), always on x86 (emulated); not on aarch64 without."""
    i = HO.info()
    return i["bf16"] or not i["aarch64"]


def with_k1(kernels):
    return [k for k in kernels if k != 1 or k1_runs()]


# ------------------------------------------------------------------------------------------------ today's head
def _load_cpu_fast2():
    """research/personalize/cpu_fast2.py (today's --fast-head), or the copy below if it is not next to us."""
    for d in (os.environ.get("CPU_FAST2_DIR", ""), os.path.join(HERE, "..", "..", "personalize"), HERE):
        if d and os.path.isfile(os.path.join(d, "cpu_fast2.py")):
            sys.path.insert(0, os.path.abspath(d))
            import cpu_fast2
            return cpu_fast2, os.path.join(os.path.abspath(d), "cpu_fast2.py")
    return None, "embedded copy"


class _VocabSplitLinearCopy(torch.autograd.Function):
    """A copy of research/personalize/cpu_fast2.py's _VocabSplitLinear (nputrain 432f199), used only if cpu_fast2.py
    cannot be imported."""

    @staticmethod
    def forward(ctx, x, w, k):
        v, hd = w.shape
        c = v // k
        ctx.k, ctx.x_dtype = k, x.dtype
        ctx.save_for_backward(x if ctx.needs_input_grad[1] else None, w)
        x2 = x.reshape(-1, hd)
        out = torch.bmm(x2.expand(k, *x2.shape), w.view(k, c, hd).transpose(1, 2))
        return out.transpose(0, 1).reshape(*x.shape[:-1], v)

    @staticmethod
    def backward(ctx, grad):
        x, w = ctx.saved_tensors
        k, (v, hd) = ctx.k, w.shape
        c = v // k
        g = grad.reshape(-1, v)
        dx = dw = None
        if ctx.needs_input_grad[0]:
            parts = torch.bmm(g.reshape(-1, k, c).transpose(0, 1), w.view(k, c, hd))
            dx = parts.sum(0, dtype=torch.float32).to(ctx.x_dtype).view(*grad.shape[:-1], hd)
        if ctx.needs_input_grad[1]:
            dw = g.t() @ x.reshape(-1, hd)
        return dx, dw, None


CF2, CF2_SRC = _load_cpu_fast2()
VSL = CF2._VocabSplitLinear if CF2 is not None else _VocabSplitLinearCopy


def install_today(model, k=32):
    """Today's --fast-head K (cpu_fast2.install_fast_head; the same code inlined when cpu_fast2 is not found)."""
    if CF2 is not None:
        return CF2.install_fast_head(model, k)
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    head = base.get_output_embeddings()

    def forward(x):
        w, dev = head.weight, x.device.type
        if x.numel() > 256 * x.shape[-1]:
            return F.linear(x, w)
        if not torch.is_autocast_enabled(dev):
            return VSL.apply(x, w, k)
        dt = torch.get_autocast_dtype(dev)
        with torch.autocast(dev, enabled=False):
            return VSL.apply(x.to(dt), w.to(dt), k)
    head.forward = forward
    return lambda: delattr(head, "forward")


def today_fwd_bwd(x, w, g_bf, k=32):
    """Today's head under bf16 autocast on bf16 x: bf16 logits, and dx from the gradient rounded to bf16 (what the loss's
    .float() hands back)."""
    xx = x.detach().clone().requires_grad_(True)
    y = VSL.apply(xx, w, k)
    y.backward(g_bf)
    return y.detach(), xx.grad


# ------------------------------------------------------------------------------------------------ helpers
def make_w(V, H, seed, scale=0.02):
    """Synthetic head weight in bf16, generated in row blocks (no fp32 copy of the whole matrix)."""
    g = torch.Generator().manual_seed(seed)
    w = torch.empty(V, H, dtype=BF16)
    for v0 in range(0, V, 16384):
        v1 = min(V, v0 + 16384)
        w[v0:v1] = (torch.randn(v1 - v0, H, generator=g) * scale).to(BF16)
    return w


def ref_fwd(x, w, chunk=16384):
    """fp64 logits of bf16 x and w."""
    xd = x.double()
    out = torch.empty(x.shape[0], w.shape[0], dtype=F64)
    for v0 in range(0, w.shape[0], chunk):
        out[:, v0:v0 + chunk] = xd @ w[v0:v0 + chunk].double().T
    return out


def ref_bwd(g, w, chunk=16384):
    """fp64 g w."""
    acc = torch.zeros(g.shape[0], w.shape[1], dtype=F64)
    for v0 in range(0, w.shape[0], chunk):
        acc += g[:, v0:v0 + chunk].double() @ w[v0:v0 + chunk].double()
    return acc


def loss_grad(logits64, seed):
    """A realistic loss gradient: (softmax(logits) - onehot(target)) / M in fp32, targets drawn among the top logits."""
    M = logits64.shape[0]
    gen = torch.Generator().manual_seed(seed)
    top = logits64.topk(min(5, logits64.shape[1]), dim=1).indices
    tgt = top[torch.arange(M), torch.randint(top.shape[1], (M,), generator=gen)]
    p = torch.softmax(logits64, dim=1)
    p[torch.arange(M), tgt] -= 1.0
    return (p / M).float()


def maxrel(a, b):
    a, b = a.double(), b.double()
    if b.numel() == 0:
        return 0.0
    d, m = (a - b).abs().max().item(), b.abs().max().item()
    return d / m if m > 0 else d


def normrel(a, b):
    a, b = a.double(), b.double()
    n = b.norm().item()
    return (a - b).norm().item() / n if n > 0 else (a - b).norm().item()


def bf16_ulps(a, b):
    """Largest distance of a from fp64 b in bf16 ulps of b, over |b| >= 2^-10 max |b|; and the fraction of a equal to b
    rounded to bf16."""
    if b.numel() == 0:
        return 0.0, 1.0
    b = b.double()
    eq = (a.to(BF16) == b.float().to(BF16)).double().mean().item()
    big = b.abs() >= b.abs().max() * 2.0 ** -10
    if not big.any():
        return 0.0, eq
    ulp = torch.exp2(torch.floor(torch.log2(b.abs().clamp_min(1e-300))) - 7)
    return ((a.double() - b).abs() / ulp)[big].max().item(), eq


def e3(v):
    return float(f"{v:.3e}")


def timed(fn, reps=1):
    ts = []
    out = None
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        ts.append(time.perf_counter() - t0)
    ts.sort()
    return out, ts[len(ts) // 2]


# ------------------------------------------------------------------------------------------------ unit
def check_real(M, w, kernels, seed):
    """One M on the real head shape: every kernel against fp64 and against today's head."""
    gen = torch.Generator().manual_seed(seed)
    H = w.shape[1]
    x = (torch.randn(M, H, generator=gen) * 4.0).to(BF16)
    o = ops()
    ref_y = ref_fwd(x, w)
    g = loss_grad(ref_y, seed + 1)
    g_bf = g.to(BF16)
    ref_dx = ref_bwd(g, w)
    ref_dx_bf = ref_bwd(g_bf.float(), w)  # the exact input gradient for g rounded to bf16 (kernel 1's input)
    e = {"M": M, "V": w.shape[0], "H": H}
    (ty, tdx), t_today = timed(lambda: today_fwd_bwd(x, w, g_bf))
    e["today"] = {"y_maxabs": e3((ty.double() - ref_y).abs().max().item()), "y_maxrel": e3(maxrel(ty, ref_y)),
                  "dx_normrel": e3(normrel(tdx, ref_dx)), "dx_maxrel": e3(maxrel(tdx, ref_dx)),
                  "ms_fwd_bwd": round(t_today * 1e3, 1)}
    ok = True
    for k in kernels:
        y, tf = timed(lambda: o.head_fwd(x, w, k))
        dx32, tb = timed(lambda: o.head_bwd(g, w, False, k))
        dx16 = o.head_bwd(g, w, True, k)
        r = {"ms_fwd": round(tf * 1e3, 1), "ms_bwd": round(tb * 1e3, 1),
             "y_maxabs": e3((y.double() - ref_y).abs().max().item()), "y_maxrel": e3(maxrel(y, ref_y)),
             "dx32_maxrel": e3(maxrel(dx32, ref_dx)), "dx32_normrel": e3(normrel(dx32, ref_dx)),
             "dx16_normrel": e3(normrel(dx16, ref_dx))}
        ok_k = y.dtype == F32 and y.shape == (M, w.shape[0]) and dx32.dtype == F32 and dx16.dtype == BF16 \
            and bool(torch.isfinite(y).all()) and bool(torch.isfinite(dx32).all())
        ok_k &= r["y_maxrel"] <= 1e-5
        if k in (1, 2):  # g enters in bf16: exact against the bf16 g's gradient, ~ the g rounding against the fp32 g's
            r["dx32_maxrel_vs_gbf"] = e3(maxrel(dx32, ref_dx_bf))
            u, eq = bf16_ulps(dx16, ref_dx_bf)
            ok_k &= r["dx32_maxrel_vs_gbf"] <= 1e-5 and r["dx32_normrel"] <= 2.0 ** -7
        else:
            u, eq = bf16_ulps(dx16, ref_dx)
            ok_k &= r["dx32_maxrel"] <= 1e-5
        r["dx16_ulps"], r["dx16_eq"] = round(u, 3), round(eq, 5)
        ok_k &= u <= 1.0
        # at least as accurate as today's head: logits and input gradient
        r["better_than_today"] = bool(r["y_maxabs"] <= e["today"]["y_maxabs"]
                                      and r["dx16_normrel"] <= e["today"]["dx_normrel"])
        ok_k &= r["better_than_today"]
        r["ok"] = bool(ok_k)
        ok &= ok_k
        e[f"k{k}"] = r
    if len(kernels) > 1:  # the BFMMLA kernel (1, or its model 2) against the portable one
        kb = kernels[-1]
        y0, y1 = o.head_fwd(x, w, 0), o.head_fwd(x, w, kb)
        e[f"k{kb}_vs_k0"] = {"y_maxabs": e3((y1 - y0).abs().max().item()),
                             "dx_normrel": e3(normrel(o.head_bwd(g, w, False, kb), o.head_bwd(g, w, False, 0)))}
    e["ok"] = bool(ok)
    return e


def check_odd(M, V, H, kernels, seed):
    """Small odd shapes, every kernel, against fp64; kernels 1 and 2 also against each other (bitwise)."""
    gen = torch.Generator().manual_seed(seed)
    w = (torch.randn(V, H, generator=gen) * 0.3).to(BF16)
    x = torch.randn(M, H, generator=gen).to(BF16)
    g = torch.randn(M, V, generator=gen) / math.sqrt(V)
    o = ops()
    ref_y, ref_dx, ref_dx_bf = ref_fwd(x, w), ref_bwd(g, w), ref_bwd(g.to(BF16).float(), w)
    e, ok, outs = {"M": M, "V": V, "H": H}, True, {}
    for k in kernels:
        y, dx = o.head_fwd(x, w, k), o.head_bwd(g, w, False, k)
        dx16, dxg16 = o.head_bwd(g, w, True, k), o.head_bwd(g.to(BF16), w, False, k)
        rdx = ref_dx if k == 0 else ref_dx_bf
        r = {"y": e3(maxrel(y, ref_y)), "dx": e3(maxrel(dx, rdx)), "dx_gbf16": e3(maxrel(dxg16, ref_dx_bf))}
        u, _ = bf16_ulps(dx16, rdx)
        r["dx16_ulps"] = round(u, 3)
        r["ok"] = bool(r["y"] <= 1e-5 and r["dx"] <= 1e-5 and r["dx_gbf16"] <= 1e-5 and u <= 1.0
                       and y.shape == (M, V) and dx.shape == (M, H))
        ok &= r["ok"]
        e[f"k{k}"] = r
        outs[k] = (y, dx, dx16, dxg16)
    if 1 in outs and 2 in outs:
        e["k1_eq_k2"] = all(torch.equal(a, b) for a, b in zip(outs[1], outs[2]))
        ok &= e["k1_eq_k2"]
    e["ok"] = bool(ok)
    return e


def test_unit(a):
    res, ok = {"real": [], "odd": []}, True
    kernels = fast_kernels()
    w = make_w(V_REAL, H_REAL, 1)
    for i, M in enumerate((7, 38) if a.quick else (1, 7, 38, 64, 256)):
        e = check_real(M, w, kernels, 100 + i)
        ok &= e["ok"]
        res["real"].append(e)
        print(json.dumps(e), flush=True)
    del w
    for i, (M, V, H) in enumerate(ODD):
        e = check_odd(M, V, H, with_k1([0, 1, 2]), 200 + i)
        ok &= e["ok"]
        res["odd"].append(e)
        print(json.dumps(e), flush=True)
    # empty batch, bad arguments
    o = ops()
    w = torch.zeros(40, 16, dtype=BF16)
    y0, d0 = o.head_fwd(torch.zeros(0, 16, dtype=BF16), w), o.head_bwd(torch.zeros(0, 40), w)
    empty_ok = y0.shape == (0, 40) and d0.shape == (0, 16)
    bad = 0
    for fn in (lambda: o.head_fwd(torch.zeros(3, 16), w), lambda: o.head_fwd(torch.zeros(3, 15, dtype=BF16), w),
               lambda: o.head_bwd(torch.zeros(3, 41), w), lambda: o.head_fwd(torch.zeros(3, 16, dtype=BF16), w.float()),
               lambda: o.head_fwd(torch.zeros(3, 16, dtype=BF16), w, 3),
               lambda: o.head_bwd(torch.zeros(3, 40, dtype=F64), w)):
        try:
            fn()
        except RuntimeError:
            bad += 1
    res.update(empty_ok=bool(empty_ok), bad_args_raise=f"{bad}/6", kernels=kernels, info=HO.info())
    ok &= empty_ok and bad == 6
    worst = {}
    for e in res["real"]:
        for k in kernels:
            for f in ("y_maxrel", "y_maxabs", "dx32_maxrel", "dx16_normrel", "dx16_ulps"):
                worst[f"k{k}_{f}"] = max(worst.get(f"k{k}_{f}", 0.0), e[f"k{k}"][f])
        for f in ("y_maxabs", "dx_normrel"):
            worst[f"today_{f}"] = max(worst.get(f"today_{f}", 0.0), e["today"][f])
    res["worst"] = worst
    res["ok"] = bool(ok)
    print(f"UNIT {'PASS' if ok else 'FAIL'}: real {sum(e['ok'] for e in res['real'])}/{len(res['real'])}, odd "
          f"{sum(e['ok'] for e in res['odd'])}/{len(res['odd'])}, empty {empty_ok}, bad args {bad}/6; worst "
          f"{json.dumps(worst)}", flush=True)
    return res


# ------------------------------------------------------------------------------------------------ emul
EMUL = ODD + [(38, 4096, 2560), (64, 2048, 2560), (130, 1024, 264), (7, 8192, 2560), (17, 3000, 136)]


def test_emul(a):
    """Kernel 1 against kernel 2, bitwise: logits, dx (fp32 and bf16 out), dx from a bf16 g."""
    o = ops()
    if not k1_runs():
        print("EMUL SKIP: this aarch64 CPU has no BF16 (kernel 1 cannot run)", flush=True)
        return {"rows": [], "ok": True, "skipped": "no BF16"}
    res, ok = [], True
    for i, (M, V, H) in enumerate(EMUL):
        gen = torch.Generator().manual_seed(300 + i)
        w = (torch.randn(V, H, generator=gen) * 0.05).to(BF16)
        x = (torch.randn(M, H, generator=gen) * 2).to(BF16)
        g = torch.randn(M, V, generator=gen) / math.sqrt(V)
        if i % 3 == 0:  # some tiny values: products and sums near the bottom of the float range (flushing)
            g[:, ::7] *= 1e-36
        outs = {}
        for k in (1, 2):
            t0 = time.perf_counter()
            outs[k] = [o.head_fwd(x, w, k), o.head_bwd(g, w, False, k), o.head_bwd(g, w, True, k),
                       o.head_bwd(g.to(BF16), w, False, k)]
            outs[f"t{k}"] = round(time.perf_counter() - t0, 2)
        same = [bool(torch.equal(u, v)) for u, v in zip(outs[1], outs[2])]
        e = {"M": M, "V": V, "H": H, "equal": same, "sec": [outs["t1"], outs["t2"]]}
        if not all(same):
            e["maxabs"] = [e3((u.float() - v.float()).abs().max().item()) for u, v in zip(outs[1], outs[2])]
            e["frac_equal"] = [round((u == v).double().mean().item(), 6) for u, v in zip(outs[1], outs[2])]
        e["ok"] = all(same)
        ok &= e["ok"]
        res.append(e)
        print(json.dumps(e), flush=True)
    print(f"EMUL {'PASS' if ok else 'FAIL'}: {sum(e['ok'] for e in res)}/{len(res)} shapes, kernel 1 bitwise kernel 2 "
          f"({'BFMMLA instruction' if HO.info()['bf16'] else 'emulated instruction'})", flush=True)
    return {"rows": res, "ok": bool(ok), "instruction": "hardware" if HO.info()["bf16"] else "emulated"}


def test_bfmmla(a):
    """BFMMLA's arithmetic on the real head shape (M = 38): kernel 1 where the CPU has BF16, else kernel 2 (the scalar
    model of the instruction, ~1 min on 8 x86 threads), against fp64 and against kernel 0; error of the logits in units
    of their fp32 ulp and of the input gradient before and after its rounding to bf16."""
    o = ops()
    k = 1 if HO.info()["bf16"] else 2
    w = make_w(V_REAL, H_REAL, 1)
    gen = torch.Generator().manual_seed(100)
    M = 38
    x = (torch.randn(M, H_REAL, generator=gen) * 4.0).to(BF16)
    ref_y = ref_fwd(x, w)
    g = loss_grad(ref_y, 101)
    ref_dx_bf = ref_bwd(g.to(BF16).float(), w)
    (y, tf), (y0, _) = timed(lambda: o.head_fwd(x, w, k)), timed(lambda: o.head_fwd(x, w, 0))
    (dx, tb), dx0 = timed(lambda: o.head_bwd(g, w, False, k)), o.head_bwd(g.to(BF16), w, False, 0)
    dx16 = o.head_bwd(g, w, True, k)

    def ulps32(t, ref):  # |t - ref| in fp32 ulps of ref
        ulp = torch.exp2(torch.floor(torch.log2(ref.abs().clamp_min(1e-30))) - 23)
        return ((t.double() - ref) / ulp).abs()

    uy, uy0 = ulps32(y, ref_y), ulps32(y0, ref_y)
    bias = ((y.double() - ref_y) / ref_y.abs().clamp_min(1e-30)).mean().item()
    u16, eq = bf16_ulps(dx16, ref_dx_bf)
    res = {"kernel": k, "sec_fwd": round(tf, 1), "sec_bwd": round(tb, 1),
           "y_maxrel": e3(maxrel(y, ref_y)), "y_maxabs": e3((y.double() - ref_y).abs().max().item()),
           "y_ulps_median": round(uy.median().item(), 3), "y_ulps_p99": round(uy.quantile(0.99).item(), 2)
           if uy.numel() <= 16_000_000 else None, "y_ulps_max": round(uy.max().item(), 1),
           "y_mean_rel_bias": e3(bias),
           "k0_y_ulps_median": round(uy0.median().item(), 3), "k0_y_ulps_max": round(uy0.max().item(), 1),
           "y_vs_k0_maxabs": e3((y - y0).abs().max().item()),
           "dx32_maxrel_vs_gbf": e3(maxrel(dx, ref_dx_bf)), "dx32_normrel_vs_gbf": e3(normrel(dx, ref_dx_bf)),
           "k0_dx32_maxrel_vs_gbf": e3(maxrel(dx0, ref_dx_bf)), "dx16_ulps": round(u16, 3), "dx16_eq": round(eq, 5)}
    res["ok"] = bool(res["y_maxrel"] <= 1e-5 and res["dx32_maxrel_vs_gbf"] <= 1e-5 and u16 <= 1.0)
    print("BFMMLA " + json.dumps(res), flush=True)
    return res


# ------------------------------------------------------------------------------------------------ det
def test_det(a):
    o = ops()
    res, ok = [], True
    th0 = torch.get_num_threads()
    real = make_w(V_REAL, H_REAL, 2)
    cases = [(38, real, fast_kernels()), (130, None, with_k1([0, 1])), (5, None, with_k1([0, 1, 2]))]
    for M, w, kernels in cases:
        gen = torch.Generator().manual_seed(M)
        if w is None:
            w = (torch.randn(4099 if M == 130 else 1003, 264 if M == 130 else 100, generator=gen) * 0.05).to(BF16)
        if not HO.info()["bf16"] and w.shape[0] > 10000:
            kernels = [k for k in kernels if k == 0]
        x = (torch.randn(M, w.shape[1], generator=gen) * 2).to(BF16)
        g = torch.randn(M, w.shape[0], generator=gen) / math.sqrt(w.shape[0])
        for k in kernels:
            def run():
                return [o.head_fwd(x, w, k), o.head_bwd(g, w, False, k), o.head_bwd(g, w, True, k)]
            torch.set_num_threads(th0)
            ref = run()
            e = {"M": M, "V": w.shape[0], "H": w.shape[1], "kernel": k, "same": {}}
            for th in (th0, 1, 2, 3, th0):
                torch.set_num_threads(th)
                got = run()
                e["same"][str(th)] = e["same"].get(str(th), True) and all(torch.equal(u, v) for u, v in zip(got, ref))
            e["ok"] = all(e["same"].values())
            ok &= e["ok"]
            res.append(e)
            print(json.dumps(e), flush=True)
    torch.set_num_threads(th0)
    print(f"DET {'PASS' if ok else 'FAIL'}: {sum(e['ok'] for e in res)}/{len(res)} cases bitwise equal over threads "
          f"{th0}, 1, 2, 3 and repeated", flush=True)
    return {"rows": res, "ok": bool(ok)}


# ------------------------------------------------------------------------------------------------ digest
DIGEST_CASES = [(38, 8192, 2560), (7, 1003, 100), (64, 4100, 264), (1, 520, 2560), (130, 2000, 72), (5, 300, 13)]
M32 = 0xFFFFFFFF


def _lowbias32(v):
    def mul32(v, c):
        lo, hi = c & 0xFFFF, c >> 16
        return (v * lo + ((v * hi) & 0xFFFF) * 65536) & M32
    v = v ^ (v >> 16)
    v = mul32(v, 0x7FEB352D)
    v = v ^ (v >> 15)
    v = mul32(v, 0x846CA68B)
    return v ^ (v >> 16)


def det_tensor(shape, salt, scale, dtype):
    """Uniform values in [-scale, scale) from the hash of the element index (the same bits on every platform)."""
    n = math.prod(shape)
    u = _lowbias32((torch.arange(n, dtype=torch.int64) + salt * 0x9E3779B9) & M32)
    v = ((u.double() + 0.5) / 2.0 ** 32 - 0.5) * (2 * scale)
    return v.float().to(dtype).view(*shape)


def sha(t):
    return hashlib.sha1(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:16]


def test_digest(a):
    o = ops()
    out, k1 = {}, {}
    hw = HO.info()["bf16"]
    for i, (M, V, H) in enumerate(DIGEST_CASES):
        x = det_tensor((M, H), 10 * i + 1, 3.0, BF16)
        w = det_tensor((V, H), 10 * i + 2, 0.1, BF16)
        g = det_tensor((M, V), 10 * i + 3, 1.0 / math.sqrt(V), F32)
        key = f"{M}x{V}x{H}"
        d = {"inputs": sha(torch.cat([x.float().flatten(), w.float().flatten(), g.flatten()]))}
        for k in with_k1([0, 2, 1]):
            if k == 1 and not hw and V * H * M > 4e8:
                continue  # emulated instruction on a big case: slow, and emul covers it
            r = {"y": sha(o.head_fwd(x, w, k)), "dx32": sha(o.head_bwd(g, w, False, k)),
                 "dx16": sha(o.head_bwd(g, w, True, k)), "dx_gbf": sha(o.head_bwd(g.to(BF16), w, False, k))}
            if k == 1:
                k1[key] = {f: r[f] == d[f"k2_{f}"] for f in r}
            else:
                d.update({f"k{k}_{f}": v for f, v in r.items()})
        out[key] = d
    res = {"machine": platform.machine(), "torch": torch.__version__, "info": HO.info(), "digests": out,
           "k1_eq_k2": k1}
    ok_k1 = all(all(v.values()) for v in k1.values())
    print(f"DIGEST kernel 1 {'(BFMMLA)' if hw else '(emulated instruction)'} vs kernel 2 on this machine: "
          f"{sum(all(v.values()) for v in k1.values())}/{len(k1)} cases bitwise equal", flush=True)
    res["ok"] = ok_k1
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
        print(f"DIGEST wrote {len(out)} cases to {a.out}", flush=True)
    if a.compare:
        with open(a.compare) as f:
            want = json.load(f)["digests"]
        bad = {k: [f for f in v if want.get(k, {}).get(f) != v[f]] for k, v in out.items()}
        bad = {k: v for k, v in bad.items() if v}
        # the phone's kernel 1 against the reference machine's kernel 2 (x86: BFMMLA's arithmetic in scalar code)
        k1x = {key: all(want.get(key, {}).get(f"k2_{f}") == out[key][f"k2_{f}"] for f in ("y", "dx32", "dx16", "dx_gbf"))
               and all(k1[key].values()) for key in k1}
        res["compare"] = {"file": a.compare, "mismatch": bad, "k1_eq_ref_k2": k1x,
                          "ok": not bad and set(want) == set(out)}
        print(f"DIGEST {'PASS' if res['compare']['ok'] else 'FAIL'} vs {a.compare}: {len(out) - len(bad)}/{len(out)} "
              f"cases bitwise equal (kernels 0 and 2)" + (f"; mismatches {bad}" if bad else "")
              + f"; kernel 1 = reference kernel 2: {sum(k1x.values())}/{len(k1x)}", flush=True)
        res["ok"] = res["compare"]["ok"] and ok_k1
    return res


# ------------------------------------------------------------------------------------------------ bench
def test_bench(a):
    o = ops()
    w = make_w(V_REAL, H_REAL, 3)
    rows = []
    for M in (38, 128):
        gen = torch.Generator().manual_seed(M)
        x = (torch.randn(M, H_REAL, generator=gen) * 4).to(BF16)
        g = torch.randn(M, V_REAL, generator=gen) / math.sqrt(V_REAL)
        g_bf = g.to(BF16)
        row = {"M": M}
        for k in fast_kernels():
            o.head_fwd(x, w, k)
            o.head_bwd(g, w, True, k)
            _, tf = timed(lambda: o.head_fwd(x, w, k), a.reps)
            _, tb = timed(lambda: o.head_bwd(g, w, True, k), a.reps)
            row[f"op_k{k}"] = {"fwd_ms": round(tf * 1e3, 1), "bwd_ms": round(tb * 1e3, 1)}

        def fused():
            xx = x.clone().requires_grad_(True)
            with torch.autocast("cpu", dtype=BF16):
                y = HO.HeadFn.apply(xx, w, -1)
            t1 = time.perf_counter()
            y.backward(g)
            return t1

        def vsl():
            xx = x.clone().requires_grad_(True)
            with torch.autocast("cpu", enabled=False):
                y = VSL.apply(xx, w, 32)
            t1 = time.perf_counter()
            y.backward(g_bf)
            return t1

        def plain():
            xx = x.clone().requires_grad_(True)
            with torch.autocast("cpu", dtype=BF16):
                y = F.linear(xx, w)
            t1 = time.perf_counter()
            y.backward(g_bf)
            return t1

        for name, fn in (("fused", fused), ("vsl_k32", vsl), ("f_linear", plain)):
            fn()
            tf, tb = [], []
            for _ in range(a.reps):
                t0 = time.perf_counter()
                t1 = fn()
                t2 = time.perf_counter()
                tf.append(t1 - t0)
                tb.append(t2 - t1)
            tf.sort()
            tb.sort()
            row[name] = {"fwd_ms": round(tf[len(tf) // 2] * 1e3, 1), "bwd_ms": round(tb[len(tb) // 2] * 1e3, 1)}
        gfl = 2 * M * V_REAL * H_REAL / 1e9
        for k, v in list(row.items()):
            if isinstance(v, dict):
                v["fwd_gflops"] = round(gfl / (v["fwd_ms"] / 1e3), 1)
                v["bwd_gflops"] = round(gfl / (v["bwd_ms"] / 1e3), 1)
        rows.append(row)
        print(json.dumps(row), flush=True)
    res = {"threads": torch.get_num_threads(), "rows": rows, "machine": platform.machine(), "torch": torch.__version__,
           "info": HO.info(), "today": CF2_SRC, "ok": True}
    return res


# ------------------------------------------------------------------------------------------------ model
class RefHead(torch.autograd.Function):
    """The head in fp64: logits rounded once to fp32, dx rounded once to x's dtype (the truth the variants approach)."""

    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(w)
        ctx.dt = x.dtype
        return (x.double() @ w.double().T).float()

    @staticmethod
    def backward(ctx, g):
        (w,) = ctx.saved_tensors
        return (g.double() @ w.double()).to(ctx.dt), None


def install_ref(model):
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    head = base.get_output_embeddings()

    def forward(x):
        with torch.autocast("cpu", enabled=False):
            return RefHead.apply(x.to(BF16) if torch.is_autocast_enabled("cpu") else x, head.weight)
    head.forward = forward
    return lambda: delattr(head, "forward")


def build_model(real, seed=0):
    from peft import LoraConfig, get_peft_model
    from transformers.models.qwen3_5 import configuration_qwen3_5 as qc
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qm
    torch.manual_seed(seed)
    if real:  # Qwen3.5-4B's widths, two layers (one Gated DeltaNet, one attention)
        cfg = qc.Qwen3_5TextConfig(hidden_size=2560, intermediate_size=9216, num_hidden_layers=2,
                                   num_attention_heads=16, num_key_value_heads=4, head_dim=256,
                                   linear_num_key_heads=16, linear_num_value_heads=32, linear_key_head_dim=128,
                                   linear_value_head_dim=128, linear_conv_kernel_dim=4, vocab_size=V_REAL,
                                   max_position_embeddings=4096, layer_types=["linear_attention", "full_attention"],
                                   tie_word_embeddings=True)
        emb_std = 0.02
    else:  # small; hidden 132 (not a multiple of 8: the op's column tails), V a multiple of 32 (today's K = 32)
        cfg = qc.Qwen3_5TextConfig(hidden_size=132, intermediate_size=344, num_hidden_layers=4, num_attention_heads=4,
                                   num_key_value_heads=2, head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4,
                                   linear_key_head_dim=16, linear_value_head_dim=16, linear_conv_kernel_dim=4,
                                   vocab_size=4128, max_position_embeddings=1024,
                                   layer_types=["linear_attention"] * 3 + ["full_attention"], tie_word_embeddings=True)
        emb_std = 0.15
    m = qm.Qwen3_5ForCausalLM(cfg)
    with torch.no_grad():
        m.get_input_embeddings().weight.normal_(0.0, emb_std)
    m = m.to(BF16)
    m.enable_input_require_grads()
    targets = sorted({n.split(".")[-1] for n, _ in m.named_modules() if n.endswith("proj")})
    pm = get_peft_model(m, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=targets,
                                      task_type="CAUSAL_LM"))
    g = torch.Generator().manual_seed(seed + 1)
    for name, p in pm.named_parameters():
        if "lora_B" in name:
            p.data = torch.randn(p.shape, generator=g) * 0.02
    pm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    pm.train()
    return pm, cfg


def answer_logits_loss(model, batch):
    """research/personalize/train_personal.py AnswerLogitsTrainer.compute_loss (nputrain 432f199)."""
    inputs = dict(batch)
    labels = inputs.pop("labels")
    cols = (labels != -100).any(0).nonzero().flatten()
    cols = cols[cols >= labels.shape[1] - TAIL]
    out = model(**inputs, logits_to_keep=cols - 1)
    tgt = labels[:, cols]
    mask = tgt != -100
    loss = F.cross_entropy(out.logits.float()[mask], tgt[mask], reduction="sum")
    return loss / mask.sum(), out.logits.dtype


def test_model(a):
    import peft
    import transformers
    real = a.real
    model, cfg = build_model(real)
    base = model.get_base_model()
    head, emb = base.get_output_embeddings(), base.get_input_embeddings()
    V, H = head.weight.shape
    res = {"transformers": transformers.__version__, "peft": peft.__version__, "real": real, "V": V, "H": H,
           "tied": head.weight is emb.weight, "head_dtype": str(head.weight.dtype).split(".")[-1],
           "head_requires_grad": head.weight.requires_grad,
           "w_to_bf16_is_w": head.weight.to(BF16) is head.weight, "today": CF2_SRC}
    T, A = (744, 38) if real else (97, 21)
    gen = torch.Generator().manual_seed(7)
    batches = []
    for b in range(2):
        ids = torch.randint(V, (1, T), generator=gen)
        labels = torch.full((1, T), -100)
        labels[0, T - A:] = ids[0, T - A:]
        batches.append({"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": labels})
    lora = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    undo_ops = []
    if a.with_ops:  # the other fused ops in the same library: coexistence
        import gdn_op
        import lora_op
        import mlp_op
        for mod in (gdn_op, lora_op, mlp_op):
            mod._LIB[0] = HO._LIB[0]
        orig = gdn_op.install_fused(C=16, strict=True)
        from transformers.models.qwen3_5 import modeling_qwen3_5 as qm
        undo_ops.append(lambda: setattr(qm.Qwen3_5GatedDeltaNet, "forward", orig))
        lora_op.install(model, verbose=False)
        undo_ops.append(lambda: lora_op.uninstall(model))
        mlp_op.install(model, verbose=False)
        undo_ops.append(lambda: mlp_op.uninstall(model))
        res["with_ops"] = ["gdn_op", "lora_op", "mlp_op"]

    def run(install, seed=11):
        undo = install(model) if install else None
        HO.STATS.update(fused=0, fallback=0, rows=0)
        losses, grads, dts, t0 = [], [], [], time.perf_counter()
        for i, b in enumerate(batches):
            model.zero_grad(set_to_none=True)
            torch.manual_seed(seed + i)
            with torch.autocast("cpu", dtype=BF16):
                loss, dt = answer_logits_loss(model, b)
            loss.backward()
            losses.append(loss.item())
            dts.append(str(dt).split(".")[-1])
            grads.append(torch.cat([p.grad.detach().float().flatten() for _, p in lora]))
        sec = time.perf_counter() - t0
        stats = dict(HO.STATS)
        if undo:
            undo()
        return {"loss": losses, "grads": grads, "logits_dtype": dts, "stats": stats, "sec": round(sec, 2)}

    def fused(kernel):
        def inst(m):
            HO.install(m, kernel=kernel, verbose=False)
            return lambda: HO.uninstall(m)
        return inst

    variants = {"ref": install_ref, "today": lambda m: install_today(m, 32), "today_k16": lambda m: install_today(m, 16),
                "fused": fused(-1)}
    if HO.info()["bf16"]:
        variants["fused_k0"] = fused(0)
    out = {name: run(fn) for name, fn in variants.items()}
    for fn in undo_ops:
        fn()

    def cmp(x, y):
        """loss relative difference (max over micro-batches); LoRA gradient: normwise relative error of the flat
        gradient (max over micro-batches) and the median over parameter tensors of their own relative error"""
        lr = max(abs(u - v) / abs(v) for u, v in zip(x["loss"], y["loss"]))
        gn = max(normrel(u, v) for u, v in zip(x["grads"], y["grads"]))
        per = []
        for gu, gv in zip(x["grads"], y["grads"]):
            off = 0
            for _, p in lora:
                n = p.numel()
                d = gv[off:off + n].norm().item()
                if d > 0:
                    per.append((gu[off:off + n] - gv[off:off + n]).norm().item() / d)
                off += n
        per.sort()
        return {"loss_rel": e3(lr), "grad_normrel": e3(gn), "grad_median_rel": e3(per[len(per) // 2]),
                "grad_max_rel": e3(per[-1])}

    rep = {name: {"loss": [round(v, 6) for v in r["loss"]], "logits_dtype": r["logits_dtype"], "stats": r["stats"],
                  "sec": r["sec"], **({"vs_ref": cmp(r, out["ref"])} if name != "ref" else {})}
           for name, r in out.items()}
    rep["fused"]["vs_today"] = cmp(out["fused"], out["today"])
    rep["today_k16"]["vs_today"] = cmp(out["today_k16"], out["today"])  # today's own rounding floor
    res["variants"] = rep
    f, t = rep["fused"], rep["today"]
    ok = f["stats"] == {"fused": len(batches), "fallback": 0, "rows": len(batches) * A} \
        and f["logits_dtype"] == ["float32"] * len(batches)
    ok &= f["vs_ref"]["loss_rel"] <= t["vs_ref"]["loss_rel"] and f["vs_ref"]["grad_normrel"] <= t["vs_ref"]["grad_normrel"]
    ok &= f["vs_today"]["loss_rel"] <= 2e-2 and f["vs_today"]["grad_normrel"] <= 0.1
    res["fallbacks"] = fb = model_fallbacks(model, batches[0], A)
    ok &= fb["ok"]
    res["ok"] = bool(ok)
    print("MODEL " + json.dumps({k: v for k, v in res.items()}), flush=True)
    print(f"MODEL {'PASS' if ok else 'FAIL'}: fused vs fp64 head loss {f['vs_ref']['loss_rel']}, grads "
          f"{f['vs_ref']['grad_normrel']} (today's {t['vs_ref']['loss_rel']}, {t['vs_ref']['grad_normrel']}); fused vs "
          f"today loss {f['vs_today']['loss_rel']}, grads {f['vs_today']['grad_normrel']} (today K=16 vs K=32: "
          f"{rep['today_k16']['vs_today']['loss_rel']}, {rep['today_k16']['vs_today']['grad_normrel']})", flush=True)
    return res


def model_fallbacks(model, batch, A):
    """Calls that must not take the op, and install / uninstall: STATS, results equal to the unpatched head."""
    res, ok = {}, True
    base = model.get_base_model()
    head = base.get_output_embeddings()

    def logits():
        torch.manual_seed(5)  # the same LoRA dropout masks in every call (train mode)
        with torch.no_grad(), torch.autocast("cpu", dtype=BF16):
            inputs = {k: v for k, v in batch.items() if k != "labels"}
            return model(**inputs, logits_to_keep=A).logits.float()

    plain = logits()
    model.eval()
    plain_eval = logits()
    model.train()
    # more rows than max_rows: the previous forward (here: nn.Linear's) runs, bitwise equal to the unpatched head
    HO.install(model, max_rows=A - 1, verbose=False)
    HO.STATS.update(fused=0, fallback=0, rows=0)
    big = logits()
    res["too_many_rows"] = {"stats": dict(HO.STATS), "equal_unpatched": bool(torch.equal(big, plain))}
    ok &= res["too_many_rows"]["equal_unpatched"] and HO.STATS["fallback"] == 1 and HO.STATS["fused"] == 0
    HO.uninstall(model)
    # a trainable head weight: falls back (its gradient flows through the original forward); compared with the unpatched
    # head with the same requires_grad (x86 torch's bf16 linear on the full head rounds differently when it is set)
    head.weight.requires_grad_(True)
    plain_tw = logits()
    HO.install(model, verbose=False)
    HO.STATS.update(fused=0, fallback=0, rows=0)
    tw = logits()
    res["trainable_weight"] = {"stats": dict(HO.STATS), "equal_unpatched": bool(torch.equal(tw, plain_tw)),
                               "torch_requires_grad_changes_linear": not bool(torch.equal(plain_tw, plain))}
    ok &= res["trainable_weight"]["equal_unpatched"] and HO.STATS["fallback"] == 1
    head.weight.requires_grad_(False)
    # eval / no_grad within max_rows: the op runs (fp32 logits within 1e-2 of the bf16 head's)
    model.eval()
    HO.STATS.update(fused=0, fallback=0, rows=0)
    ev = logits()
    model.train()
    res["eval_fused"] = {"stats": dict(HO.STATS), "maxabs_vs_bf16_head": e3((ev - plain_eval).abs().max().item()),
                         "max_logit": e3(plain_eval.abs().max().item())}
    ok &= HO.STATS["fused"] == 1 and res["eval_fused"]["maxabs_vs_bf16_head"] <= 2.0 ** -7 * res["eval_fused"]["max_logit"]
    HO.uninstall(model)
    # on top of today's --fast-head: replaces it, uninstall gives it back
    undo = install_today(model, 32)
    fast = head.__dict__.get("forward")
    HO.install(model, verbose=False)
    replaced = head.__dict__.get("forward") is not fast
    HO.uninstall(model)
    res["over_fast_head"] = {"replaced": replaced, "restored": head.__dict__.get("forward") is fast}
    ok &= replaced and res["over_fast_head"]["restored"]
    undo()
    res["uninstalled"] = "forward" not in head.__dict__
    ok &= res["uninstalled"]
    res["ok"] = bool(ok)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["unit", "emul", "bfmmla", "det", "digest", "bench", "model", "all"])
    ap.add_argument("--lib", default=None)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--json", default="")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out", default="")
    ap.add_argument("--compare", default="")
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--with-ops", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    HO.ops(a.lib)
    print(f"head_op tests: torch {torch.__version__}, {platform.machine()}, {torch.get_num_threads()} threads, library "
          f"{HO._LIB[0]}, info {HO.info()}, today's head from {CF2_SRC}", flush=True)
    t0 = time.time()
    res = {}
    todo = ["unit", "emul", "det", "model"] if a.what == "all" else [a.what]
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
