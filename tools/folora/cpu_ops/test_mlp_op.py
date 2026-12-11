"""N6d: tests of the fused SwiGLU / RMSNorm / residual add + RMSNorm ops (lib/mlp_op.cpp through mlp_op.py),
MLP_FUSED.md. Synthetic tensors only.
usage (5090: CPU only, OMP_NUM_THREADS=8; the phone: the same file with the aarch64 library, see MLP_FUSED.md):
  test_mlp_op.py unit   [--quick]  each op forward / backward against an fp64 evaluation with the same rounding points
                                   ("spec") and against the transformers modules (SiLUActivation * up, Qwen3_5RMSNorm,
                                   the residual add) through autograd under bf16 autocast ("torch"), bf16 and fp32,
                                   the model's shapes (SwiGLU [M, 9216], norms [M, 2560]) x M in {1, 7, 33, 744, 2048}
                                   plus odd shapes (every tail path)
  test_mlp_op.py det               repeated calls, and 1 / 2 / 3 / 8 threads: bitwise equal
  test_mlp_op.py model  [--real]   a tiny Qwen3.5 (the real config class, synthetic weights, PEFT LoRA on every target,
                                   non-reentrant gradient checkpointing as in the trainer): fused vs unfused loss and
                                   LoRA gradients (bf16 model under bf16 autocast, also with lora_op; fp32 model; fp32
                                   model under autocast) next to the noise floor of an equivalent rounding change,
                                   checkpoint recompute bitwise, STATS, fallbacks; --real: Qwen3.5-4B's widths, 4
                                   layers, 744 tokens
  test_mlp_op.py bench  [--M 744] [--reps 9]   one 744-token step's calls: fused vs PyTorch, per op and per layer
  test_mlp_op.py digest [--out f.json | --compare f.json]   SHA-1 of the ops' outputs on hash-generated inputs: the
                                   phone's build must give the x86 build's numbers bitwise
  test_mlp_op.py all               unit, det, model
common: --lib <understudy_ops_*.so> (default mlp_op.lib_path()), --threads N (default 8), --json <results file>
"""
import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time

sys.modules.setdefault("fla", None)  # transformers: no flash-linear-attention -> its torch fallback (as on the phone)

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mlp_op as M  # noqa: E402

F64, F32, BF16 = torch.float64, torch.float32, torch.bfloat16
HID, INTER, EPS = 2560, 9216, 1e-6  # Qwen3.5-4B: hidden size, MLP width, rms_norm_eps
MS = (1, 7, 33, 744, 2048)
ODD_EW = [(3, 37), (1, 5), (5, 4099), (17, 1), (2, 3, 100)]  # SwiGLU: elementwise, any shape (partial last vectors)
ODD_NORM = [(1, 1), (3, 5), (17, 16), (4, 37), (2, 100), (3, 4099), (2, 7, 64)]  # norms [..., D]: partial chunks
TOL32 = 1e-5  # fp32 outputs: max |op - ref| / max |ref|
# bf16 outputs: largest distance from the reference in bf16 ulps (where |ref| >= 2^-10 max |ref|): 1 for an output
# rounded once from fp32 values (y, dx, s); 2 where an earlier rounding point feeds it (h = R(R(silu(g)) u), du, dg,
# dx + dres = R(dres + R(dx))): a 1-ulp difference there, then ties to even in opposite directions, makes 2 (the
# reference rounds the same way)
ULPS = {"h": 2.0, "dg": 2.0, "du": 2.0, "dx_res": 2.0}
EQ_MIN = 0.999  # bf16 outputs: fraction bitwise equal to the reference rounded to bf16


def ops():
    return M.ops()


def maxrel(a, b):
    a, b = a.double(), b.double()
    if b.numel() == 0:
        return 0.0
    d, m = (a - b).abs().max().item(), b.abs().max().item()
    return d / m if m > 0 else d


def bf16_ulps(a, b, scale=None):
    """Largest distance of bf16 a from b (fp64 or bf16) in bf16 ulps of max(|a|, |b|) (and of scale, when given: e.g.
    the summands of a sum that cancels), over the elements where that is >= 2^-10 of its maximum; and the fraction of a
    equal to b rounded to bf16."""
    if b.numel() == 0:
        return 0.0, 1.0
    b = b.double()
    eq = (a == b.float().to(BF16)).double().mean().item()
    sc = torch.maximum(b.abs(), a.double().abs())
    if scale is not None:
        sc = torch.maximum(sc, scale.double().abs())
    big = sc >= sc.max() * 2.0 ** -10
    if not big.any():
        return 0.0, eq
    ulp = torch.exp2(torch.floor(torch.log2(sc.clamp_min(1e-300))) - 7)
    return ((a.double() - b).abs() / ulp)[big].max().item(), eq


def compare(got, ref, io, name, e, scale=None):
    """Adds name's error against ref to e; returns whether it is within the limits."""
    if io == BF16:
        u, eq = bf16_ulps(got, ref, scale)
        e[name + "_ulps"], e[name + "_eq"] = round(u, 3), round(eq, 6)
        return u <= ULPS.get(name.rsplit("_", 1)[0], 1.0) and eq >= EQ_MIN
    e[name] = float(f"{maxrel(got, ref):.3e}")
    return e[name] <= TOL32


def gen(seed):
    return torch.Generator().manual_seed(seed)


# ------------------------------------------------------------------------------------------------ references
def R(t, io):
    """an fp64 tensor rounded to bf16 (and back) for bf16 io; unchanged for fp32 io (the exact value)"""
    return t.to(BF16).to(F64) if io == BF16 else t


def spec_swiglu(g, u, dh, io):
    """fp64 with the op's (= the autocast reference's) bf16 rounding points"""
    g, u, dh = g.double(), u.double(), dh.double()
    t = 1 + torch.exp(-g)
    a = R(g / t, io)
    s = 1 / t
    da = R(dh * u, io)
    return {"h": R(a * u, io), "dg": R((da * s) * (1 + g * (1 - s)), io), "du": R(dh * a, io)}


def spec_norm(x, w, dy, io, eps, r=None, dres=None):
    """fp64 RMSNorm (Qwen3_5RMSNorm) with the op's rounding points: s = R(x + r) when r is given; y = R((v rs)(1 + w));
    dx = R(rs dn - rs^3 sum(dn v) / D v), dn = dy (1 + w); with dres dx = R(dres + dx)"""
    v = x.double()
    out = {}
    if r is not None:
        v = R(v + r.double(), io)
        out["s"] = v
    D = v.shape[-1]
    rs = 1 / torch.sqrt((v * v).mean(-1, keepdim=True) + float(torch.tensor(eps, dtype=F32)))
    gw = 1 + w.double()
    out["y"] = R((v * rs) * gw, io)
    out["rstd"] = rs.reshape(-1)
    dn = dy.double() * gw
    dx = R(rs * dn - (rs ** 3 * (dn * v).sum(-1, keepdim=True) / D) * v, io)
    if dres is not None:
        dx = R(dres.double() + dx, io)
    out["dx"] = dx
    return out


def torch_swiglu(g, u, dh):
    """transformers' SiLUActivation(g) * u through autograd under bf16 autocast (as Qwen3_5MLP in the trainer)"""
    from transformers.activations import SiLUActivation
    g, u = g.clone().requires_grad_(True), u.clone().requires_grad_(True)
    with torch.autocast("cpu", dtype=BF16):
        h = SiLUActivation()(g) * u
    h.backward(dh)
    return {"h": h.detach(), "dg": g.grad, "du": u.grad}


def norm_module(w, eps):
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
    n = mq.Qwen3_5RMSNorm(w.shape[0], eps=eps)
    n.weight.data = w.clone()
    n.weight.requires_grad_(False)
    return n


def torch_norm(x, w, dy, eps, r=None, dres=None):
    """Qwen3_5RMSNorm (and the residual add before it) through autograd under bf16 autocast. With r: s = x + r,
    y = norm(s), gradients of s (dres, the residual's) and y; dx = dr. Without r but with dres: the input's gradient
    plus dres (autograd's accumulation of the residual branch)."""
    n = norm_module(w, eps)
    x = x.clone().requires_grad_(True)
    with torch.autocast("cpu", dtype=BF16):
        if r is not None:
            rr = r.clone().requires_grad_(True)
            s = x + rr
            y = n(s)
        else:
            y = n(x)
    if r is not None:
        torch.autograd.backward([s, y], [dres, dy])
        return {"s": s.detach(), "y": y.detach(), "dx": x.grad, "dr": rr.grad}
    y.backward(dy)
    return {"y": y.detach(), "dx": x.grad if dres is None else dres + x.grad}


# ------------------------------------------------------------------------------------------------ unit
def ew_inputs(shape, io, g_):
    g = (torch.randn(*shape, generator=g_) * 2.5).to(io)  # gate_proj outputs: most within +-8, the tail both ways
    u = torch.randn(*shape, generator=g_).to(io)
    dh = (torch.randn(*shape, generator=g_) * 0.3).to(io)
    return g, u, dh


def norm_inputs(shape, io, g_):
    D = shape[-1]
    col = torch.exp(torch.randn(D, generator=g_) * 0.7)  # per-channel scales (hidden states have outlier channels)
    x = (torch.randn(*shape, generator=g_) * col).to(io)
    w = (torch.randn(D, generator=g_) * 0.15).to(io)  # trained norm weights (y = n (1 + w)), in the model's dtype
    dy = torch.randn(*shape, generator=g_).to(io)
    r = (torch.randn(*shape, generator=g_) * 0.5).to(io)
    dres = (torch.randn(*shape, generator=g_) * 0.5).to(io)
    return x, w, dy, r, dres


def check_swiglu(shape, io, g_):
    g, u, dh = ew_inputs(shape, io, g_)
    o = ops()
    t0 = time.perf_counter()
    h = o.swiglu_fwd(g, u)
    t1 = time.perf_counter()
    dg, du = o.swiglu_bwd(dh, g, u)
    t2 = time.perf_counter()
    e = {"op": "swiglu", "shape": list(shape), "dtype": str(io).split(".")[-1], "fwd_ms": round((t1 - t0) * 1e3, 3),
         "bwd_ms": round((t2 - t1) * 1e3, 3)}
    ok = all(t.dtype == io and t.shape == g.shape for t in (h, dg, du))
    got = {"h": h, "dg": dg, "du": du}
    sp, tr = spec_swiglu(g, u, dh, io), torch_swiglu(g, u, dh)
    for k in got:
        ok &= compare(got[k], sp[k], io, f"{k}_spec", e) and bool(torch.isfinite(got[k]).all())
        ok &= compare(got[k], tr[k], io, f"{k}_torch", e)
    e["ok"] = bool(ok)
    return e


def check_norm(shape, io, g_, add):
    x, w, dy, r, dres = norm_inputs(shape, io, g_)
    o = ops()
    t0 = time.perf_counter()
    if add:
        s, y, rstd = o.add_rmsnorm_fwd(x, r, w, EPS)
    else:
        y, rstd = o.rmsnorm_fwd(x, w, EPS)
    t1 = time.perf_counter()
    dx = o.rmsnorm_bwd(dy, s if add else x, w, rstd, None)
    t2 = time.perf_counter()
    dxr = o.rmsnorm_bwd(dy, s if add else x, w, rstd, dres)
    e = {"op": "add_rmsnorm" if add else "rmsnorm", "shape": list(shape), "dtype": str(io).split(".")[-1],
         "fwd_ms": round((t1 - t0) * 1e3, 3), "bwd_ms": round((t2 - t1) * 1e3, 3)}
    rows = x.numel() // x.shape[-1]
    ok = y.dtype == io and y.shape == x.shape and rstd.dtype == F32 and rstd.shape == (rows,) \
        and dx.dtype == io and dx.shape == x.shape and dxr.shape == x.shape
    sp = spec_norm(x, w, dy, io, EPS, r if add else None)
    spr = spec_norm(x, w, dy, io, EPS, r if add else None, dres)
    # dres + dx can cancel: its error is measured in ulps of the largest of the summands and the sum. Rows of D < 4 are
    # not checked for dx: their gradient is mostly cancellation (D = 1: dn rstd eps / (x^2 + eps)), for the reference
    # as for the op.
    big = torch.maximum(torch.maximum(dres.double().abs(), sp["dx"].abs()), spr["dx"].abs())
    chk = x.shape[-1] >= 4
    if not chk:
        e["dx_not_checked"] = True
    if add:
        tr = torch_norm(x, w, dy, EPS, r, dres)
        got = {"s": s, "y": y}
        ok &= bool(torch.equal(tr["dx"], tr["dr"]))
        ok &= compare(dxr, tr["dx"], io, "dx_res_torch", e, big) or not chk
    else:
        tr, trr = torch_norm(x, w, dy, EPS), torch_norm(x, w, dy, EPS, dres=dres)
        got = {"y": y}
        ok &= compare(dx, tr["dx"], io, "dx_torch", e) or not chk
        ok &= compare(dxr, trr["dx"], io, "dx_res_torch", e, big) or not chk
    for k in got:
        ok &= compare(got[k], sp[k], io, f"{k}_spec", e) and compare(got[k], tr[k], io, f"{k}_torch", e)
    ok &= (compare(dx, sp["dx"], io, "dx_spec", e) and compare(dxr, spr["dx"], io, "dx_res_spec", e, big)) or not chk
    e["rstd_rel"] = float(f"{maxrel(rstd, sp['rstd']):.3e}")
    ok &= e["rstd_rel"] <= 1e-6
    ok &= all(bool(torch.isfinite(t).all()) for t in (y, rstd, dx, dxr))
    if add:
        e["s_bitwise_torch"] = bool(torch.equal(s, tr["s"]))  # x + r: one rounding of the fp32 sum, as torch's add
        ok &= e["s_bitwise_torch"]
    e["ok"] = bool(ok)
    return e


def fmt(e):
    return {k: (float(f"{v:.3e}") if isinstance(v, float) and not k.endswith(("_ms", "_eq", "_ulps")) else v)
            for k, v in e.items()}


def test_unit(a):
    g_ = gen(1)
    ms = (7, 744) if a.quick else MS
    cases = [("swiglu", (m, INTER)) for m in ms] + [("swiglu", s) for s in ODD_EW]
    cases += [("rmsnorm", (m, HID)) for m in ms] + [("rmsnorm", s) for s in ODD_NORM]
    cases += [("add_rmsnorm", (m, HID)) for m in ms] + [("add_rmsnorm", s) for s in ODD_NORM]
    rows = []
    for kind, shape in cases:
        for io in (F32, BF16):
            e = check_swiglu(shape, io, g_) if kind == "swiglu" else check_norm(shape, io, g_, kind == "add_rmsnorm")
            rows.append(e)
            print(json.dumps(fmt(e)), flush=True)
    # empty inputs
    o = ops()
    z = torch.empty(0, INTER, dtype=BF16)
    h = o.swiglu_fwd(z, z)
    dg, du = o.swiglu_bwd(z, z, z)
    zx = torch.empty(0, HID, dtype=BF16)
    w = torch.zeros(HID, dtype=BF16)
    y, rs = o.rmsnorm_fwd(zx, w, EPS)
    s, y2, rs2 = o.add_rmsnorm_fwd(zx, zx, w, EPS)
    dx = o.rmsnorm_bwd(zx, zx, w, rs, zx)
    empty_ok = h.shape == z.shape and dg.shape == z.shape and y.shape == zx.shape and rs.shape == (0,) \
        and s.shape == zx.shape and dx.shape == zx.shape
    # argument checks raise (before any parallel region)
    bad = 0
    for f in (lambda: o.swiglu_fwd(z, z.float()), lambda: o.swiglu_fwd(torch.ones(2, 3, dtype=BF16), torch.ones(3, 2, dtype=BF16)),
              lambda: o.rmsnorm_fwd(torch.ones(2, 5), torch.ones(4), EPS),
              lambda: o.rmsnorm_fwd(torch.ones(2, 5, dtype=torch.float16), torch.ones(5), EPS),
              lambda: o.rmsnorm_bwd(torch.ones(2, 5), torch.ones(2, 5), torch.ones(5), torch.ones(3), None),
              lambda: o.add_rmsnorm_fwd(torch.ones(2, 5), torch.ones(2, 5, dtype=BF16), torch.ones(5), EPS),
              lambda: o.rmsnorm_fwd(torch.ones(2, 5), torch.ones(5), -1.0)):
        try:
            f()
        except RuntimeError:
            bad += 1
    checks_ok = bad == 7
    worst = {}
    for e in rows:
        for k, v in e.items():
            if k.startswith("dx") and e.get("dx_not_checked"):
                continue
            if k.endswith(("_ulps", "_spec", "_torch", "_rel")) and isinstance(v, float) and not k.endswith("_eq"):
                key = f"{e['op']}.{k}.{e['dtype']}"
                worst[key] = max(worst.get(key, 0.0), v)
            if k.endswith("_eq"):
                key = f"{e['op']}.{k}.{e['dtype']}"
                worst[key] = min(worst.get(key, 1.0), v)
    n_ok = sum(e["ok"] for e in rows)
    res = {"cases": len(rows), "passed": n_ok, "empty_ok": bool(empty_ok), "arg_checks_raise": bad, "worst": worst,
           "rows": rows, "ok": n_ok == len(rows) and empty_ok and checks_ok}
    print(f"UNIT {'PASS' if res['ok'] else 'FAIL'}: {n_ok}/{len(rows)} cases, empty {empty_ok}, argument checks "
          f"{bad}/7 raise; worst {json.dumps(worst)}", flush=True)
    return res


# ------------------------------------------------------------------------------------------------ determinism
def run_all_ops(ins):
    o = ops()
    (g, u, dh), (x, w, dy, r, dres) = ins
    out = [o.swiglu_fwd(g, u), *o.swiglu_bwd(dh, g, u)]
    y, rs = o.rmsnorm_fwd(x, w, EPS)
    s, y2, rs2 = o.add_rmsnorm_fwd(x, r, w, EPS)
    out += [y, rs, o.rmsnorm_bwd(dy, x, w, rs, None), o.rmsnorm_bwd(dy, x, w, rs, dres), s, y2, rs2,
            o.rmsnorm_bwd(dy, s, w, rs2, dres)]
    return out


def test_det(a):
    g_ = gen(2)
    res, ok = [], True
    th0 = torch.get_num_threads()
    for (m, ew, nd) in ((744, (744, INTER), (744, HID)), (2048, (2048, INTER), (2048, HID)), (33, (5, 4099), (3, 4099)),
                        (7, (7, INTER), (2, 7, 37))):
        for io in (F32, BF16):
            ins = (ew_inputs(ew, io, g_), norm_inputs(nd, io, g_))
            torch.set_num_threads(th0)
            ref = run_all_ops(ins)
            e = {"ew": list(ew), "norm": list(nd), "dtype": str(io).split(".")[-1], "same": {}}
            for th in (th0, 1, 2, 3, th0):
                torch.set_num_threads(th)
                got = run_all_ops(ins)
                e["same"][str(th)] = e["same"].get(str(th), True) and all(torch.equal(p, q) for p, q in zip(got, ref))
            e["ok"] = all(e["same"].values())
            ok &= e["ok"]
            res.append(e)
            print(json.dumps(e), flush=True)
    torch.set_num_threads(th0)
    print(f"DET {'PASS' if ok else 'FAIL'}: {sum(e['ok'] for e in res)}/{len(res)} cases bitwise equal over threads "
          f"{th0}, 1, 2, 3 and repeated", flush=True)
    return {"rows": res, "ok": bool(ok)}


# ------------------------------------------------------------------------------------------------ tiny Qwen3.5
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj",
           "gate_proj", "up_proj", "down_proj"]  # train_personal.py's


# Qwen3.5-4B's widths (hidden, MLP, attention and Gated DeltaNet heads), for test_mlp_op.py model --real
REAL = dict(hidden_size=HID, intermediate_size=INTER, num_attention_heads=16, num_key_value_heads=4, head_dim=256,
            linear_num_key_heads=16, linear_num_value_heads=32, linear_key_head_dim=128, linear_value_head_dim=128)


def tiny_model(dtype=BF16, seed=0, hidden=136, inter=344, layers=4, vocab=512, peft=True, real=False):
    """A small Qwen3.5 text model from the real config / model classes (3 Gated DeltaNet layers + 1 full attention
    layer per 4; hidden 136 and MLP 344 take the ops' partial-chunk paths; real: Qwen3.5-4B's widths), synthetic
    weights at O(1) activations and nonzero norm weights, PEFT LoRA r 16 on every target (lora_B random so the branch
    matters), as train_personal.py builds it: bf16 weights, fp32 adapters, enable_input_require_grads, non-reentrant
    gradient checkpointing."""
    from peft import LoraConfig, get_peft_model
    from transformers.models.qwen3_5 import configuration_qwen3_5 as qc
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
    torch.manual_seed(seed)
    dims = REAL if real else dict(hidden_size=hidden, intermediate_size=inter, num_attention_heads=4,
                                  num_key_value_heads=2, head_dim=32, linear_num_key_heads=2, linear_num_value_heads=4,
                                  linear_key_head_dim=32, linear_value_head_dim=32)
    cfg = qc.Qwen3_5TextConfig(**dims, num_hidden_layers=layers,
                               linear_conv_kernel_dim=4, vocab_size=vocab, max_position_embeddings=2048,
                               layer_types=(["linear_attention"] * 3 + ["full_attention"]) * (layers // 4)
                               + ["linear_attention"] * (layers % 4), tie_word_embeddings=False, rms_norm_eps=EPS)
    model = mq.Qwen3_5ForCausalLM(cfg)
    g_ = gen(seed + 100)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() == 2:
                p.copy_(torch.randn(p.shape, generator=g_) / math.sqrt(p.shape[1]))
            elif name.endswith("norm.weight") and "linear_attn" not in name:
                p.copy_(torch.randn(p.shape, generator=g_) * 0.2)
    model = model.to(dtype)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    if not peft:
        return model
    present = {n.split(".")[-1] for n, _ in model.named_modules()}
    pm = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                                          target_modules=[t for t in TARGETS if t in present], task_type="CAUSAL_LM"))
    with torch.no_grad():
        for name, p in pm.named_parameters():
            if "lora_B" in name:
                p.copy_(torch.randn(p.shape, generator=g_) * 0.05)
    return pm


def train_step(model, ids, autocast, seed=11):
    """One forward + backward in train mode from a fixed generator state: (loss, {trainable name: grad})."""
    model.train()
    model.zero_grad(set_to_none=True)
    torch.manual_seed(seed)
    with torch.autocast("cpu", dtype=BF16, enabled=autocast):
        out = model(input_ids=ids, labels=ids)
    out.loss.backward()
    return out.loss.detach().float(), {n: p.grad.detach().clone() for n, p in model.named_parameters()
                                       if p.requires_grad and p.grad is not None}


def cmp_runs(f, r):
    lf, gf = f
    lr, gr = r
    rels = sorted(maxrel(gf[k], gr[k]) for k in gr)
    return {"loss_f": lf.item(), "loss_ref": lr.item(), "loss_rel": abs(lf.item() - lr.item()) / max(abs(lr.item()), 1e-30),
            "grad_max": rels[-1] if rels else 0.0, "grad_median": rels[len(rels) // 2] if rels else 0.0,
            "grads_bitwise": sum(torch.equal(gf[k], gr[k]) for k in gr), "n_grads": len(gr),
            "keys_same": sorted(gf) == sorted(gr), "loss_bitwise": bool(torch.equal(lf, lr))}


def bitwise_runs(a, b):
    return bool(torch.equal(a[0], b[0]) and sorted(a[1]) == sorted(b[1]) and all(torch.equal(a[1][k], b[1][k]) for k in b[1]))


def norm_reordered(self, x):
    """Qwen3_5RMSNorm.forward with the mean of squares summed in another (equally valid) fp32 order: a sequential sum
    from the last element. The unfused model with it, against the unfused model, is the noise floor of this bf16 step
    for a change of rounding inside one op."""
    xf = x.float()
    var = xf.pow(2).flip(-1).cumsum(-1)[..., -1:] / xf.shape[-1]
    return ((xf * torch.rsqrt(var + self.eps)) * (1.0 + self.weight.float())).type_as(x)


def noise_floor(model, ids, ac, ref):
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
    orig = mq.Qwen3_5RMSNorm.forward
    mq.Qwen3_5RMSNorm.forward = norm_reordered
    try:
        run = train_step(model, ids, ac)
    finally:
        mq.Qwen3_5RMSNorm.forward = orig
    c = cmp_runs(run, ref)
    return {k: (float(f"{c[k]:.3e}") if isinstance(c[k], float) else c[k])
            for k in ("loss_rel", "grad_max", "grad_median", "grads_bitwise")}


def test_model(a):
    import lora_op as L
    res, ok = {"real_widths": bool(a.real)}, True
    T = a.M if a.real else 97
    ids = torch.randint(0, 512, (1, T), generator=gen(7))
    L4 = 4
    expect = {"fused": 6 * L4 + 1, "fallback": 0, "swiglu": 2 * L4, "rmsnorm": 2 * L4 + 1, "add_rmsnorm": 2 * L4}
    variants = (("bf16_autocast", BF16, True, False, 3e-2, 3e-2), ("bf16_autocast_lora_op", BF16, True, True, 3e-2, 3e-2),
                ("fp32", F32, False, False, 1e-5, 1e-4), ("fp32_autocast", F32, True, False, 3e-2, 3e-2))
    for tag, dtype, ac, with_lora, tol_l, tol_g in variants:
        t0 = time.time()
        m = tiny_model(dtype, real=a.real)
        if with_lora:
            L.install(m, verbose=False)
        ref = train_step(m, ids, ac)
        floor = noise_floor(m, ids, ac, ref)
        m.base_model.model.gradient_checkpointing_disable()
        ref_noc = train_step(m, ids, ac)
        m.base_model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        n = M.install(m, verbose=False)
        M.STATS.update({k: 0 for k in M.STATS})
        M.TRACE.clear()
        M.TRACING[0] = True
        fused = train_step(m, ids, ac)
        M.TRACING[0] = False
        trace = list(M.TRACE)
        M.TRACE.clear()
        stats = dict(M.STATS)
        c = cmp_runs(fused, ref)
        e = {"installed": n, "stats": stats, **{k: (float(f"{v:.3e}") if isinstance(v, float) else v)
                                                 for k, v in c.items()}, "noise_floor": floor}
        # within the fixed tolerance, or within twice the noise floor (bf16 gradients move by ~1e-2 for any last-bit
        # change of one op's rounding; MLP_FUSED.md 5)
        e["ok"] = bool(c["loss_rel"] <= max(tol_l, 2 * floor["loss_rel"]) and c["grad_max"] <= max(tol_g, 2 * floor["grad_max"])
                       and c["keys_same"] and n == {"mlp": L4, "norm": 2 * L4 + 1, "layer": L4})
        e["unfused_ckpt_vs_no_ckpt_bitwise"] = bitwise_runs(ref, ref_noc)
        if tag == "fp32_autocast":
            # the token mixer returns bf16 under autocast while the residual stream is fp32: the reference's add and
            # norm run there (the norm through its own patch)
            e["ok"] &= stats["add_rmsnorm"] == 0 and stats["fallback"] == 2 * L4 and stats["swiglu"] == 2 * L4
        else:
            e["ok"] &= stats == expect
            # checkpoint recompute: each layer's three ops again, in reverse layer order, bitwise the forward's
            nf = 3 * L4 + 1
            fwd, rec = trace[:nf], trace[nf:]
            same = len(rec) == 3 * L4
            for j in range(L4 if same else 0):
                for q in range(3):
                    kf, tf = fwd[3 * (L4 - 1 - j) + q]
                    kr, tr = rec[3 * j + q]
                    same &= kf == kr and len(tf) == len(tr) and all(torch.equal(x, y) for x, y in zip(tf, tr))
            e["recompute_bitwise"] = bool(same)
            e["ok"] &= same
            # the fused model with and without checkpointing: bitwise equal wherever the unfused model is (bf16; torch's
            # fp32 path itself differs between the two in its backward)
            m.base_model.model.gradient_checkpointing_disable()
            noc = train_step(m, ids, ac)
            m.base_model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            e["ckpt_vs_no_ckpt_bitwise"] = bitwise_runs(fused, noc)
            e["ok"] &= e["ckpt_vs_no_ckpt_bitwise"] or not e["unfused_ckpt_vs_no_ckpt_bitwise"]
        e["ok"] = bool(e["ok"])
        e["seconds"] = round(time.time() - t0, 1)
        ok &= e["ok"]
        res[tag] = e
        print(f"model {tag}: " + json.dumps(e), flush=True)
        if with_lora:
            L.uninstall(m)
        del m
    if a.real:  # the module-level checks below run on the small model
        ids = torch.randint(0, 512, (1, 97), generator=gen(7))
    res["layers_off"] = e = model_layers_off(ids)
    ok &= e["ok"]
    res["fallbacks"] = fb = model_fallbacks(ids)
    ok &= fb["ok"]
    res["ok"] = bool(ok)
    print(f"MODEL {'PASS' if ok else 'FAIL'}", flush=True)
    return res


def model_layers_off(ids):
    """install(layers=False): norms and SwiGLU fused, the decoder layers' own forward (torch's residual adds)"""
    m = tiny_model(BF16)
    ref = train_step(m, ids, True)
    n = M.install(m, verbose=False, layers=False)
    M.STATS.update({k: 0 for k in M.STATS})
    fused = train_step(m, ids, True)
    c = cmp_runs(fused, ref)
    e = {"installed": n, "stats": dict(M.STATS), **{k: (float(f"{v:.3e}") if isinstance(v, float) else v)
                                                     for k, v in c.items()}}
    e["ok"] = bool(c["loss_rel"] <= 3e-2 and c["grad_max"] <= 3e-2 and n["layer"] == 0
                   and M.STATS["rmsnorm"] == 4 * 4 + 1 and M.STATS["add_rmsnorm"] == 0 and M.STATS["fallback"] == 0)
    print("model layers_off: " + json.dumps(e), flush=True)
    return e


def model_fallbacks(ids):
    """Calls the ops must not take: the original forward runs (outputs bitwise equal to the unpatched model)."""
    res, ok = {}, True
    # eval mode, no gradients: every patched module takes its original forward
    m = tiny_model(BF16)
    m.eval()
    with torch.no_grad(), torch.autocast("cpu", dtype=BF16):
        plain = m(input_ids=ids).logits
        M.install(m, verbose=False)
        M.STATS.update({k: 0 for k in M.STATS})
        got = m(input_ids=ids).logits
    e = {"stats": dict(M.STATS), "same": bool(torch.equal(plain, got))}
    e["ok"] = bool(e["same"] and M.STATS["fused"] == 0 and M.STATS["fallback"] == 4 + 4 * 3 + 1)
    res["eval"] = e
    ok &= e["ok"]
    # a norm weight that needs a gradient: that norm (and the layer's fused path) falls back, the weight gets its
    # gradient, and the run equals the unfused one with the same trainable weight
    m = tiny_model(BF16)
    lay = m.base_model.model.model.layers
    lay[1].post_attention_layernorm.weight.requires_grad_(True)
    lay[2].input_layernorm.weight.requires_grad_(True)
    ref = train_step(m, ids, True)
    M.install(m, verbose=False)
    M.STATS.update({k: 0 for k in M.STATS})
    fused = train_step(m, ids, True)
    c = cmp_runs(fused, ref)
    e = {"stats": dict(M.STATS), **{k: (float(f"{v:.3e}") if isinstance(v, float) else v) for k, v in c.items()}}
    wk = [k for k in fused[1] if "layernorm" in k]
    e["norm_weight_grads"] = len(wk)
    # layer 1: add + norm falls back (forward + recompute); layer 2: the whole layer falls back (its post-attention
    # norm and MLP still fused through their own patches)
    e["ok"] = bool(c["loss_rel"] <= 3e-2 and c["grad_max"] <= 3e-2 and len(wk) == 2 and M.STATS["fallback"] == 2 * (2 + 2))
    res["trainable_norm_weight"] = e
    ok &= e["ok"]
    # an activation other than SiLU: install leaves the MLP alone
    m = tiny_model(BF16)
    from transformers.activations import GELUActivation
    for mod in m.modules():
        if type(mod).__name__ == "Qwen3_5MLP":
            mod.act_fn = GELUActivation()
    n = M.install(m, verbose=False)
    e = {"installed": n, "ok": n["mlp"] == 0 and n["norm"] == 9}
    res["gelu_not_patched"] = e
    ok &= e["ok"]
    # uninstall restores every module
    k = M.uninstall(m)
    e = {"restored": k, "ok": k == 9 + 4 and not any("forward" in mod.__dict__ for mod in m.modules())}
    res["uninstall"] = e
    ok &= e["ok"]
    # a library without the ops (simulated) and the source check
    sc = M.source_check()
    res["source_check"] = {"ok": all(sc.values()), "found": dict(M.SRC)}
    ok &= all(sc.values())
    res["ok"] = bool(ok)
    print("model fallbacks: " + json.dumps(res), flush=True)
    return res


# ------------------------------------------------------------------------------------------------ timing
def med(ts):
    ts = sorted(ts)
    return ts[len(ts) // 2]


def bench_pair(fwd, bwd, reps):
    """medians of fwd() and of bwd(state) over reps (after 2 warm-ups); fwd returns the state bwd needs"""
    for _ in range(2):
        bwd(fwd())
    tf, tb = [], []
    for _ in range(reps):
        t0 = time.perf_counter()
        st = fwd()
        t1 = time.perf_counter()
        bwd(st)
        t2 = time.perf_counter()
        tf.append(t1 - t0)
        tb.append(t2 - t1)
    return round(med(tf) * 1e3, 3), round(med(tb) * 1e3, 3)


def test_bench(a):
    """Times one forward and one backward through autograd (leaf inputs made once, outside the timed region; the
    backward also clears their gradients), PyTorch's modules under bf16 autocast vs the fused nodes, and the raw ops."""
    from transformers.activations import SiLUActivation
    Mtok, reps = a.M, a.reps
    g_ = gen(5)
    act = SiLUActivation()
    o = ops()
    rows = {}
    ac = lambda: torch.autocast("cpu", dtype=BF16)  # noqa: E731

    def leaves(*ts):
        return [t.clone().requires_grad_(True) for t in ts]

    def backward(outs, grads, lv):
        torch.autograd.backward(list(outs), list(grads))
        for t in lv:
            t.grad = None

    # SwiGLU [M, 9216]
    g0, u0, dh = ew_inputs((1, Mtok, INTER), BF16, g_)
    lv = leaves(g0, u0)

    def sw_torch():
        with ac():
            return (act(lv[0]) * lv[1],)

    def sw_fused():
        return (M.SwigluFn.apply(lv[0], lv[1]),)

    rows["swiglu"] = {"shape": [Mtok, INTER], "per_step": [64, 32],
                      "torch": bench_pair(sw_torch, lambda t: backward(t, [dh], lv), reps),
                      "fused": bench_pair(sw_fused, lambda t: backward(t, [dh], lv), reps),
                      "raw_op": bench_pair(lambda: o.swiglu_fwd(g0, u0), lambda h: o.swiglu_bwd(dh, g0, u0), reps)}
    # RMSNorm [M, 2560] (the final norm; input_layernorm adds the residual gradient: in the layer rows)
    x0, w, dy, r0, dres = norm_inputs((1, Mtok, HID), BF16, g_)
    nm = norm_module(w, EPS)
    lx = leaves(x0)

    def n_torch():
        with ac():
            return (nm(lx[0]),)

    def n_fused():
        return (M.RmsNormFn.apply(lx[0], w, EPS),)

    rows["rmsnorm"] = {"shape": [Mtok, HID], "per_step": [1, 1],
                       "torch": bench_pair(n_torch, lambda t: backward(t, [dy], lx), reps),
                       "fused": bench_pair(n_fused, lambda t: backward(t, [dy], lx), reps),
                       "raw_op": bench_pair(lambda: o.rmsnorm_fwd(x0, w, EPS),
                                            lambda t: o.rmsnorm_bwd(dy, x0, w, t[1], None), reps)}

    # one decoder layer's glue, the mixer and the projections replaced by leaves: n1 = norm1(h); s = h + a;
    # n2 = norm2(s); hh = silu(g) u; out = s + m; backward from (n1, n2, hh, out) with the four upstream gradients
    m0 = (torch.randn(1, Mtok, HID, generator=g_) * 0.5).to(BF16)
    dn2 = torch.randn(1, Mtok, HID, generator=g_).to(BF16)
    w2 = (torch.randn(HID, generator=g_) * 0.15).to(BF16)
    nm2 = norm_module(w2, EPS)
    ll = leaves(x0, r0, g0, u0, m0)
    upstream = [dy, dn2, dh, dres]

    def lay_torch():
        h, aa, g, u, mm = ll
        with ac():
            n1 = nm(h)
            s = h + aa
            n2 = nm2(s)
            hh = act(g) * u
            out = s + mm
        return n1, n2, hh, out

    def lay_fused():
        h, aa, g, u, mm = ll
        res, n1 = M.RmsNormResFn.apply(h, w, EPS)
        s, n2 = M.AddRmsNormFn.apply(res, aa, w2, EPS)
        hh = M.SwigluFn.apply(g, u)
        out = s + mm
        return n1, n2, hh, out

    rows["layer_glue"] = {"shape": [Mtok], "per_step": [64, 32],
                          "torch": bench_pair(lay_torch, lambda t: backward(t, upstream, ll), reps),
                          "fused": bench_pair(lay_fused, lambda t: backward(t, upstream, ll), reps)}
    # the two versions' outputs and input gradients: fractions bitwise equal
    same = {}
    outs = {}
    for v, f in (("torch", lay_torch), ("fused", lay_fused)):
        t = f()
        torch.autograd.backward(list(t), upstream)
        outs[v] = [x.detach() for x in t] + [x.grad for x in ll]
        for x in ll:
            x.grad = None
    for k, p_, q_ in zip(("n1", "n2", "hh", "out", "dh", "da", "dg", "du", "dm"), outs["torch"], outs["fused"]):
        same[k] = round((p_ == q_).double().mean().item(), 6)
    tot = {}
    for v in ("torch", "fused"):
        t = 0.0
        for k in ("layer_glue", "rmsnorm"):
            nf, nb = rows[k]["per_step"]
            t += (nf * rows[k][v][0] + nb * rows[k][v][1]) / 1e3
        tot[v] = round(t, 4)
    res = {"M": Mtok, "threads": torch.get_num_threads(), "rows": rows, "step_s": tot,
           "note": "per_step = [forward calls (forward + checkpoint recompute), backward calls] in one 744-token step: "
                   "32 layers x (2 forwards + 1 backward) of the layer glue, plus the final norm; ms per call",
           "machine": platform.machine(), "torch": torch.__version__, "same_values": same}
    for k, row in rows.items():
        print(json.dumps({"what": k, **row}), flush=True)
    print(f"BENCH one {Mtok}-token step (s): torch {tot['torch']}, fused {tot['fused']} "
          f"({torch.get_num_threads()} threads); fraction bitwise equal {json.dumps(same)}", flush=True)
    return res


# ------------------------------------------------------------------------------------------------ digests
M32 = 0xFFFFFFFF


def _mul32(v, c):
    lo, hi = c & 0xFFFF, c >> 16
    return (v * lo + ((v * hi) & 0xFFFF) * 65536) & M32


def lowbias32(v):
    v = v ^ (v >> 16)
    v = _mul32(v, 0x7FEB352D)
    v = v ^ (v >> 15)
    v = _mul32(v, 0x846CA68B)
    return v ^ (v >> 16)


def det_tensor(shape, salt, scale, dtype):
    """Uniform values in [-scale, scale) from the hash of the element index (the same bits on every platform)."""
    n = math.prod(shape)
    u = lowbias32((torch.arange(n, dtype=torch.int64) + salt * 0x9E3779B9) & M32)
    v = ((u.double() + 0.5) / 2.0 ** 32 - 0.5) * (2 * scale)
    return v.float().to(dtype).view(*shape)


def sha(t):
    return hashlib.sha1(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:16]


DIGEST_EW = [((7, INTER), 8.0), ((744, INTER), 6.0), ((33, 100), 8.0), ((3, 37), 110.0), ((1, 5), 3.0)]
DIGEST_NORM = [(1, HID), (7, HID), (744, HID), (5, 37), (3, 1), (2, 4099), (2, 3, 64)]


def test_digest(a):
    o = ops()
    out = {}
    for i, (shape, gs) in enumerate(DIGEST_EW):
        for io in (F32, BF16):
            g = det_tensor(shape, 10 * i + 1, gs, io)  # gs 110: exp's clamping, overflow and subnormal paths
            u = det_tensor(shape, 10 * i + 2, 2.0, io)
            dh = det_tensor(shape, 10 * i + 3, 1.0, io)
            h = o.swiglu_fwd(g, u)
            dg, du = o.swiglu_bwd(dh, g, u)
            out[f"swiglu_{'x'.join(map(str, shape))}_{str(io).split('.')[-1]}"] = {
                "inputs": sha(torch.cat([g.float().flatten(), u.float().flatten(), dh.float().flatten()])),
                "h": sha(h), "dg": sha(dg), "du": sha(du)}
    for i, shape in enumerate(DIGEST_NORM):
        for io in (F32, BF16):
            D = shape[-1]
            x = det_tensor(shape, 100 + 10 * i + 1, 3.0, io)
            if x.dim() == 2 and x.shape[0] >= 3 and D > 1:  # special rows: zeros (var 0), tiny, huge (x^2 overflows)
                x[0] = 0
                x[1] = (det_tensor((D,), 7 * i + 1, 1.0, F32) * 1e-30).to(io)
                x[2] = (det_tensor((D,), 7 * i + 2, 1.0, F32) * 1e20).to(io)
            r = det_tensor(shape, 100 + 10 * i + 2, 1.0, io)
            w = det_tensor((D,), 100 + 10 * i + 3, 0.3, io)
            dy = det_tensor(shape, 100 + 10 * i + 4, 1.0, io)
            dres = det_tensor(shape, 100 + 10 * i + 5, 1.0, io)
            y, rs = o.rmsnorm_fwd(x, w, EPS)
            dx = o.rmsnorm_bwd(dy, x, w, rs, None)
            dxr = o.rmsnorm_bwd(dy, x, w, rs, dres)
            s, y2, rs2 = o.add_rmsnorm_fwd(x, r, w, EPS)
            dx2 = o.rmsnorm_bwd(dy, s, w, rs2, dres)
            out[f"norm_{'x'.join(map(str, shape))}_{str(io).split('.')[-1]}"] = {
                "inputs": sha(torch.cat([x.float().flatten(), r.float().flatten(), w.float().flatten(),
                                         dy.float().flatten(), dres.float().flatten()])),
                "y": sha(y), "rstd": sha(rs), "dx": sha(dx), "dx_res": sha(dxr), "s": sha(s), "y_add": sha(y2),
                "rstd_add": sha(rs2), "dx_add": sha(dx2)}
    res = {"machine": platform.machine(), "torch": torch.__version__, "simd": int(o.mlp_simd(torch.empty(0))),
           "digests": out}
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["unit", "det", "model", "bench", "digest", "all"])
    ap.add_argument("--lib", default=None)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--json", default="")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--real", action="store_true", help="model: Qwen3.5-4B's widths (4 layers), T = --M tokens")
    ap.add_argument("--M", type=int, default=744)
    ap.add_argument("--reps", type=int, default=9)
    ap.add_argument("--out", default="")
    ap.add_argument("--compare", default="")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    M.ops(a.lib)
    if a.lib:  # lora_op (model test) must load the same file
        import lora_op
        lora_op._LIB[0] = M._LIB[0]
    print(f"mlp_op tests: torch {torch.__version__}, {platform.machine()}, {torch.get_num_threads()} threads, "
          f"library {M._LIB[0]}", flush=True)
    t0 = time.time()
    res = {}
    todo = ["unit", "det", "model"] if a.what == "all" else [a.what]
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
