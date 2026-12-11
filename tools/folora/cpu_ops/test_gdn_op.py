"""C3 stage 3: tests of the C++ fused Gated DeltaNet op (lib/gdn_op.cpp through gdn_op.py) per GDN_FUSED.md 10.3,
against the Python reference gdn_ref.py (fp64 and fp32 inside) and transformers' torch fallback, plus timing, memory,
the end-to-end LoRA-gradient check (10.2) and the phone's vectors.
usage (5090: CPU only, the fla stub is set below so transformers takes its torch fallback; paths absolute):
  test_gdn_op.py load [--lib understudy_ops_*.so]                 (the library loads; a small fp64 case vs gdn_ref)
  test_gdn_op.py unit --real real_acts.pt [--json res.json] [--threads 16] [--lib understudy_ops_x86.so]
  test_gdn_op.py e2e --base B --lora L --data D [--n 4] [--with-ref] [--form8] [--variants 4,16,c64] [--json res.json]
  test_gdn_op.py e2e32 --base B --lora L --data D [--n 4] [--forms 0,8,16]      (the fp32 model: forms without bf16 noise)
  test_gdn_op.py speed (--real real_acts.pt | --vectors V --base B) [--threads 1,8,16] [--reps 5] [--fallback]
  test_gdn_op.py memory [--T 2048] [--json res.json]          (fresh process: peak RSS of one layer's passes)
  test_gdn_op.py export --real real_acts.pt --out c3op_vectors.pt   (real inputs + this build's output hashes)
  test_gdn_op.py phone --vectors c3op_vectors.pt [--json res.json] [--threads 8]   (on the phone, E4 Python)
  test_gdn_op.py phonespeed --vectors c3op_vectors.pt --seconds S [--form 0] [--window 10] [--json res.json]
"""
import argparse
import json
import os
import platform
import resource
import sys
import time

sys.modules.setdefault("fla", None)  # transformers: no flash-linear-attention -> its torch fallback

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gdn_op as G  # noqa: E402
import gdn_ref as R  # noqa: E402

F64, F32, BF16 = torch.float64, torch.float32, torch.bfloat16
KEYS = ("qkv", "z", "b", "a")
# GDN_FUSED.md 10.1 trainer_dtype, "op(fp32 inside)": input-gradient error of the reference against fp64 truth
REF_OP_GRAD_ERR = {(0, 100): 0.003753, (0, 744): 0.003905, (14, 100): 0.002972, (14, 744): 0.003493,
                   (28, 100): 0.002979, (28, 744): 0.003658}


def fmt(e):
    return {k: (float(f"{v:.3e}") if isinstance(v, float) else v) for k, v in e.items()}


def op_fn(P, cfg, C=16, **kw):
    return lambda q_, z_, b_, a_: G.gdn(q_, z_, b_, a_, P, cfg, C, **kw)


def ref_fn(P, cfg, C=16, wd=F64, **kw):
    return lambda q_, z_, b_, a_: R.gdn(q_, z_, b_, a_, P, cfg, C, wd, **kw)


def maxrels(x, y):
    """per output maxrel (max |x - y| / max |y|) of (grads, out) pairs"""
    (gx, ox), (gy, oy) = x, y
    return {"out": R.err(ox, oy)["maxrel"], **{k: R.err(gx[k], gy[k])["maxrel"] for k in KEYS}}


def rels(x, y):
    (gx, ox), (gy, oy) = x, y
    return {"out": R.err(ox, oy)["rel"], **{k: R.err(gx[k], gy[k])["rel"] for k in KEYS}}


def raw(P, cfg, xs, dout, C=16, Cr=None, form=0, cols=0, h0=None, hist=None):
    """gdn_fwd (save, final state) and gdn_bwd called directly: every output of both ops"""
    o = G.ops()
    q, z, b, a = xs
    out, o_pre, ck, hf = o.gdn_fwd(q, z, b, a, P["conv_w"], P["A_log"], P["dt_bias"], P["norm_w"], cfg.hk, cfg.hv,
                                   cfg.dk, cfg.dv, float(cfg.eps), C, True, h0, hist, True, form, cols)
    dq, dz, db, da = o.gdn_bwd(dout, q, z, b, a, P["conv_w"], P["A_log"], P["dt_bias"], P["norm_w"], o_pre, ck, cfg.hk,
                               cfg.hv, cfg.dk, cfg.dv, float(cfg.eps), C, Cr or C, h0, hist, cols)
    return dict(out=out, o_pre=o_pre, ck=ck, hf=hf, dqkv=dq, dz=dz, db=db, da=da)


def same(r1, r2, keys=None):
    return all(torch.equal(r1[k], r2[k]) for k in (keys or r1))


def thash(t):
    """order-dependent integer hash of a tensor's bits (equal on every platform for equal bits)"""
    t = t.detach().contiguous()
    it = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()]
    v = t.view(it).flatten().to(torch.int64)
    w = (torch.arange(v.numel(), dtype=torch.int64) * 2654435761 + 12345) % 2147483647
    return int((v * w).sum()) ^ int(v.sum())


def minflt():
    return resource.getrusage(resource.RUSAGE_SELF).ru_minflt


def rss_mb():
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2 ** 20
    except OSError:
        return -1.0


# ------------------------------------------------------------------------------------------------------ unit tests
def t_fp64(rep, cfg, P, xs, dout, T, tag, C=16, hf=True):
    """10.3 item 1: fp64 instance against the reference (fp64, hand backward), per input maxrel < 1e-12; and against
    transformers' chunked fallback in fp64 (forward maxrel < 1e-12, gradients combined < 1e-10 as in 10.1)."""
    P64, x64, d64 = R.p64(P), [t.double() for t in xs], dout.double()
    t0 = time.time()
    op = R.autograd_grads(op_fn(P64, cfg, C), x64, d64)
    t1 = time.time()
    ref = R.autograd_grads(ref_fn(P64, cfg, C), x64, d64)
    t2 = time.time()
    e = maxrels(op, ref)
    rep.add("fp64_vs_ref", max(e.values()) < 1e-12, inputs=tag, T=T, maxrel=fmt(e), sec_op=round(t1 - t0, 2),
            sec_ref=round(t2 - t1, 1))
    if hf:
        g, o = R.autograd_grads(lambda q_, z_, b_, a_: R.hf_block(q_, z_, b_, a_, P64, cfg, F64), x64, d64)
        ef, eg = R.err(op[1], o)["maxrel"], R.gerr(op[0], g)
        rep.add("fp64_vs_hf", ef < 1e-12 and eg["all"] < 1e-10, inputs=tag, T=T, fwd_maxrel=float(f"{ef:.3e}"),
                grad_rel=fmt(eg))
    return op


def t_strong(rep):
    """strong decays (dt_bias ~ 20, A = 1.85: g down to about -46) and saturated beta, fp64: against the reference
    (maxrel < 1e-12) and transformers' chunked autograd (qkv, z, b rel < 1e-11; a absolute <= 1e-13 of the largest
    gradient: the chunked form's cancellation floor, GDN_FUSED.md 8)"""
    gen = torch.Generator().manual_seed(12)
    for cfg in (R.Cfg(2, 4, 4, 3), R.Cfg(2, 2, 3, 5), R.Cfg(4, 8, 8, 8), R.Cfg()):
        P = R.strong_params(cfg, gen)
        for T in ((3, 17, 65) if cfg.dk < 128 else (65,)):
            qkv, z, b, a = R.rand_inputs(cfg, T, gen)
            xs = [qkv, z, b * 3, a]
            dout = torch.randn(1, T, cfg.vd, generator=gen, dtype=F64)
            op = R.autograd_grads(op_fn(P, cfg, 4), xs, dout)
            ref = R.autograd_grads(ref_fn(P, cfg, 4), xs, dout)
            hf = R.autograd_grads(lambda q_, z_, b_, a_: R.hf_block(q_, z_, b_, a_, P, cfg, F64), xs, dout)
            e = maxrels(op, ref)
            ehf = {k: R.err(op[0][k], hf[0][k])["rel"] for k in KEYS}
            scale = max(float(g.abs().max()) for g in hf[0].values())
            a_abs = float((op[0]["a"] - hf[0]["a"]).abs().max()) / scale
            g = -P["A_log"].exp() * F.softplus(a + P["dt_bias"])
            ok = max(e.values()) < 1e-12 and max(ehf[k] for k in ("qkv", "z", "b")) < 1e-11 and a_abs < 1e-13
            rep.add("fp64_strong_decay", ok, cfg=repr(cfg), T=T, g_min=round(float(g.min()), 1),
                    vs_ref_maxrel=fmt(e), vs_hf_rel=fmt(ehf), a_absdiff_vs_hf_over_max_grad=float(f"{a_abs:.2e}"))


def t_gradcheck(rep):
    """10.3 item 2: torch.autograd.gradcheck of the C++ fp64 instance (h0 and conv history as constants: the op
    returns no gradient for them), the small configurations of 10.1 with segment boundaries inside the sequence, the
    stored-every-4 / replayed-by-2 / column-blocks-of-2 case, and the real head layout at T = 3 (fast_mode)."""
    gen = torch.Generator().manual_seed(1)
    for cfg in (R.Cfg(2, 4, 4, 3), R.Cfg(2, 2, 3, 5)):
        P = R.rand_params(cfg, gen)
        for T in (1, 5, 9):
            for st in (False, True):
                xs = R.leaf(*R.rand_inputs(cfg, T, gen))
                h0 = hist = None
                if st:
                    h0 = torch.randn(1, cfg.hv, cfg.dk, cfg.dv, generator=gen, dtype=F64) * 0.3
                    hist = torch.randn(1, cfg.kernel - 1, cfg.cd, generator=gen, dtype=F64)
                f = op_fn(P, cfg, 4, h0=h0, hist=hist)
                t0 = time.time()
                ok = torch.autograd.gradcheck(f, tuple(xs), eps=1e-6, atol=1e-6, rtol=1e-5, raise_exception=False)
                rep.add("gradcheck", ok, cfg=repr(cfg), T=T, h0_hist=st, sec=round(time.time() - t0, 1))
    cfg = R.Cfg(2, 4, 4, 3)
    P = R.rand_params(cfg, gen)
    xs = R.leaf(*R.rand_inputs(cfg, 9, gen))
    h0 = torch.randn(1, cfg.hv, cfg.dk, cfg.dv, generator=gen, dtype=F64) * 0.3
    hist = torch.randn(1, cfg.kernel - 1, cfg.cd, generator=gen, dtype=F64)
    ok = torch.autograd.gradcheck(op_fn(P, cfg, 4, h0=h0, hist=hist, Cr=2, cols=2), tuple(xs), eps=1e-6, atol=1e-6,
                                  rtol=1e-5, raise_exception=False)
    rep.add("gradcheck", ok, cfg=repr(cfg), T=9, h0_hist=True, C=4, Cr=2, cols=2)
    cfg = R.Cfg()
    P = R.rand_params(cfg, gen)
    xs = R.leaf(*R.rand_inputs(cfg, 3, gen))
    t0 = time.time()
    ok = torch.autograd.gradcheck(op_fn(P, cfg, 2), tuple(xs), eps=1e-6, atol=1e-6, rtol=1e-5, fast_mode=True,
                                  raise_exception=False)
    rep.add("gradcheck", ok, cfg=repr(cfg), T=3, C=2, fast_mode=True, sec=round(time.time() - t0, 1))


def t_trainer(rep, cfg, tc, P, X, L, T):
    """10.3 items 3 and 4 on a real layer (bf16 activations): fp32 instance against the fp32 reference (each output
    rel <= 1e-5); bf16 instance against the reference with fp32 inside (out bitwise >= 99.5 %, rel <= 5e-4; input
    gradients rel <= 5e-4, bitwise qkv, z, b >= 98.5 %, a >= 95 %); input-gradient error against fp64 truth within
    1.1x of the reference's (10.1 table), next to transformers' fallback with and without autocast."""
    tag = f"real L{L}"
    x = R.sl(X, T)
    xs = [x[k] for k in KEYS]
    dout = x["dout"]
    P64, x64 = R.p64(P), [t.double() for t in xs]
    truth = R.autograd_grads(ref_fn(P64, cfg, 16, F64), x64, dout.double())
    P32, x32 = {k: v.float() for k, v in P.items()}, [t.float() for t in xs]
    op32 = R.autograd_grads(op_fn(P32, cfg), x32, dout.float())
    ref32 = R.autograd_grads(ref_fn(P32, cfg, 16, F32), x32, dout.float())
    e = rels(op32, ref32)
    rep.add("fp32_vs_ref_fp32", max(e.values()) <= 1e-5, inputs=tag, T=T, rel=fmt(e),
            op_vs_fp64=fmt(rels(op32, truth)), ref_vs_fp64=fmt(rels(ref32, truth)))
    t0 = time.time()
    opb = R.autograd_grads(op_fn(P, cfg), xs, dout)
    t1 = time.time()
    refb = R.autograd_grads(ref_fn(P, cfg, 16, F32), xs, dout)
    t2 = time.time()
    u = {"out": R.ulps(opb[1], refb[1]), **{k: R.ulps(opb[0][k], refb[0][k]) for k in KEYS}}
    ok = (u["out"]["bitwise"] >= 0.995 and u["out"]["rel"] <= 5e-4 and all(u[k]["rel"] <= 5e-4 for k in KEYS)
          and all(u[k]["bitwise"] >= 0.985 for k in ("qkv", "z", "b")) and u["a"]["bitwise"] >= 0.95)
    rep.add("bf16_vs_ref_fp32inside", ok, inputs=tag, T=T, **u, sec_op=round(t1 - t0, 2), sec_ref=round(t2 - t1, 1))
    na = R.autograd_grads(lambda q_, z_, b_, a_: R.module_block(q_, z_, b_, a_, P, tc, False), xs, dout)
    ac = R.autograd_grads(lambda q_, z_, b_, a_: R.module_block(q_, z_, b_, a_, P, tc, True), xs, dout)
    g = {"op_cpp": R.gerr(opb[0], truth[0]), "ref_op": R.gerr(refb[0], truth[0]),
         "hf_noautocast": R.gerr(na[0], truth[0]), "hf_autocast(trainer today)": R.gerr(ac[0], truth[0])}
    f = {"op_cpp": R.err(opb[1], truth[1])["rel"], "ref_op": R.err(refb[1], truth[1])["rel"],
         "hf_autocast(trainer today)": R.err(ac[1], truth[1])["rel"]}
    tab = REF_OP_GRAD_ERR.get((L, T))
    ok = (g["op_cpp"]["all"] <= 1.1 * (tab or g["ref_op"]["all"]) and g["op_cpp"]["all"] <= 1.1 * g["ref_op"]["all"]
          and g["op_cpp"]["all"] <= 1.05 * g["hf_autocast(trainer today)"]["all"]
          and f["op_cpp"] <= 1.05 * f["hf_autocast(trainer today)"])
    rep.add("bf16_vs_fp64_truth", ok, inputs=tag, T=T, table_ref_op=tab, grad_rel_err=fmt({k: v["all"] for k, v in g.items()}),
            grad_rel_err_per_input={k: fmt(v) for k, v in g.items()}, fwd_rel_err=fmt(f),
            op_vs_hf_noautocast_out={"bitwise": round(float((opb[1] == na[1]).double().mean()), 6),
                                     **fmt(R.err(opb[1], na[1]))})
    return opb


def t_determinism(rep, cfg, P, X, T, tag, threads, nthr):
    """10.3 item 5: thread counts, (C, Cr), a repeated call, all bitwise; recurrent and block form (b = 8)."""
    x = R.sl(X, T)
    xs = [x[k] for k in KEYS]
    dout = x["dout"]
    for form in (0, 8):
        res = {}
        for n in threads:
            torch.set_num_threads(n)
            res[n] = raw(P, cfg, xs, dout, form=form)
        torch.set_num_threads(nthr)
        ok = all(same(res[threads[0]], res[n]) for n in threads[1:])
        rep.add("threads_bitwise", ok, inputs=tag, T=T, form=form, threads=list(threads))
        rep.add("repeat_bitwise", same(raw(P, cfg, xs, dout, form=form), raw(P, cfg, xs, dout, form=form)), inputs=tag,
                T=T, form=form)
    base = raw(P, cfg, xs, dout)
    keys = ("out", "o_pre", "hf", "dqkv", "dz", "db", "da")
    eq = {}
    for C, Cr in ((1, 1), (32, 32), (64, 64), (64, 16), (16, 4)):
        eq[f"{C}/{Cr}"] = same(base, raw(P, cfg, xs, dout, C=C, Cr=Cr), keys)
    rep.add("ckpt_interval_bitwise", all(eq.values()), inputs=tag, T=T, vs_16_16=eq)


def t_replay(rep, cfg, P, X, T, tag):
    """10.3 item 5: gdn_replay_check (the backward's replay from every checkpoint) lands bit for bit on the next
    checkpoint and on the final state; fp32 and bf16 instances, C = 16 and 64."""
    o = G.ops()
    x = R.sl(X, T)
    for io in (BF16, F32):
        q, z, b, a = [x[k].to(io) for k in KEYS]
        Pi = {k: v.to(io) for k, v in P.items()}
        for C in (16, 64):
            _, _, ck, hf = o.gdn_fwd(q, z, b, a, Pi["conv_w"], Pi["A_log"], Pi["dt_bias"], Pi["norm_w"], cfg.hk, cfg.hv,
                                     cfg.dk, cfg.dv, float(cfg.eps), C, True, None, None, True, 0, 0)
            land = o.gdn_replay_check(q, b, a, Pi["conv_w"], Pi["A_log"], Pi["dt_bias"], ck, cfg.hk, cfg.hv, cfg.dk,
                                      cfg.dv, C, None, None, 0)
            ok = torch.equal(land[:, :-1], ck[:, 1:]) and torch.equal(land[:, -1], hf)
            rep.add("replay_lands_bitwise", ok, inputs=tag, T=T, io=str(io).split(".")[-1], C=C, segments=ck.shape[1])


def t_generic(rep, nthr):
    """the generic path (fp64, small heads; fp32 with cols): threads, (C, Cr) and replay bitwise; the fp32 generic
    forward is bit-identical to the fast kernels' (same operations per element), its backward close"""
    gen = torch.Generator().manual_seed(21)
    cfg = R.Cfg(2, 4, 8, 6)
    P = R.rand_params(cfg, gen)
    xs = list(R.rand_inputs(cfg, 41, gen))
    dout = torch.randn(1, 41, cfg.vd, generator=gen, dtype=F64)
    res = {}
    for n in (1, 3, nthr):
        torch.set_num_threads(n)
        res[n] = raw(P, cfg, xs, dout, C=8, cols=4)
    torch.set_num_threads(nthr)
    ok = same(res[1], res[3]) and same(res[1], res[nthr])
    eq = {f"{C}/{Cr}": same(res[1], raw(P, cfg, xs, dout, C=C, Cr=Cr, cols=4), ("out", "o_pre", "hf", "dqkv", "dz", "db", "da"))
          for C, Cr in ((1, 1), (16, 16), (16, 4), (64, 64))}
    o = G.ops()
    land = o.gdn_replay_check(xs[0], xs[2], xs[3], P["conv_w"], P["A_log"], P["dt_bias"], res[1]["ck"], cfg.hk, cfg.hv,
                              cfg.dk, cfg.dv, 8, None, None, 4)
    lands = torch.equal(land[:, :-1], res[1]["ck"][:, 1:]) and torch.equal(land[:, -1], res[1]["hf"])
    rep.add("generic_fp64_bitwise", ok and all(eq.values()) and lands, cfg=repr(cfg), T=41, threads=[1, 3, nthr],
            ckpt_vs_8_8=eq, replay_lands=lands)
    cfg = R.Cfg()
    P32 = {k: v.float() for k, v in R.rand_params(cfg, gen).items()}
    xs = [t.float() for t in R.rand_inputs(cfg, 70, gen)]
    dout = torch.randn(1, 70, cfg.vd, generator=gen)
    fast, gen64 = raw(P32, cfg, xs, dout), raw(P32, cfg, xs, dout, cols=64)
    fwd_same = same(fast, gen64, ("out", "o_pre", "ck", "hf"))
    eb = {k: R.err(gen64[k], fast[k])["rel"] for k in ("dqkv", "dz", "db", "da")}
    rep.add("generic_vs_fast_fp32", fwd_same and max(eb.values()) < 1e-5, T=70, forward_bitwise=fwd_same,
            bwd_rel=fmt(eb))


def t_edges(rep, cfg, P, X, nthr):
    """10.3 item 6: T = 1, 2 (shorter than the conv history), T not a multiple of C; B = 2 with left padding; softplus
    input > 20 (real layer 0 has 0.66 %); b >= 6.25 (beta rounds to 1: db must be exactly 0); strong decays in bf16."""
    for T in (1, 2, 3, 37):
        x = R.sl(X, T)
        xs = [x[k] for k in KEYS]
        t_fp64(rep, cfg, P, xs, x["dout"], T, "real L0 (edge)", hf=False)
        if T > 1:
            opb = R.autograd_grads(op_fn(P, cfg), xs, x["dout"])
            refb = R.autograd_grads(ref_fn(P, cfg, 16, F32), xs, x["dout"])
            e = rels(opb, refb)
            rep.add("edge_bf16_short", max(e.values()) <= 5e-4, T=T, rel=fmt(e))
    # B = 2, left padding: row 1 = 30 padding positions (zero projections) + the first 70 tokens of row 0
    T, pad = 100, 30
    x = R.sl(X, T)
    xb = {}
    for k in KEYS + ("dout",):
        v = x[k]
        v2 = torch.zeros_like(v)
        v2[:, pad:] = v[:, :T - pad]
        xb[k] = torch.cat([v, v2], 0)
    xb["dout"][1, :pad] = x["dout"][0, :pad]  # any gradient at the padding positions
    xs = [xb[k] for k in KEYS]
    op64 = R.autograd_grads(op_fn(R.p64(P), cfg), [t.double() for t in xs], xb["dout"].double())
    ref64 = R.autograd_grads(ref_fn(R.p64(P), cfg), [t.double() for t in xs], xb["dout"].double())
    e64 = maxrels(op64, ref64)
    opb = R.autograd_grads(op_fn(P, cfg), xs, xb["dout"])
    refb = R.autograd_grads(ref_fn(P, cfg, 16, F32), xs, xb["dout"])
    eb = rels(opb, refb)
    x1 = R.sl(X, T - pad)
    one = R.autograd_grads(op_fn(P, cfg), [x1[k] for k in KEYS], x1["dout"])
    real_rows = torch.equal(opb[1][1, pad:], one[1][0]) and all(torch.equal(opb[0][k][1, pad:], one[0][k][0]) for k in KEYS)
    pad_zero = (float(opb[1][1, :pad].abs().max()) == 0.0 and all(float(opb[0][k][1, :pad].abs().max()) == 0.0
                                                                    for k in ("z", "b", "a")))
    rep.add("batch2_left_padding", max(e64.values()) < 1e-12 and max(eb.values()) <= 5e-4 and real_rows and pad_zero,
            T=T, pad=pad, fp64_vs_ref_maxrel=fmt(e64), bf16_vs_ref_rel=fmt(eb),
            padded_row_equals_unpadded_bitwise=real_rows, padding_out_dz_db_da_zero=pad_zero)
    # saturated beta and softplus above its threshold
    x = R.sl(X, 100)
    xs = [x[k].clone() for k in KEYS]
    xs[2][:, ::3, ::4] = 8.0  # b >= 6.25: sigmoid rounds to 1 in bf16
    sat = torch.sigmoid(xs[2].float()).to(BF16) == 1
    sp = xs[3].float() + P["dt_bias"].float()
    opb = R.autograd_grads(op_fn(P, cfg), xs, x["dout"])
    refb = R.autograd_grads(ref_fn(P, cfg, 16, F32), xs, x["dout"])
    e = rels(opb, refb)
    db0 = float(opb[0]["b"][sat].float().abs().max())
    rep.add("saturated_beta_softplus", db0 == 0.0 and max(e.values()) <= 5e-4 and int((sp > 20).sum()) > 0,
            frac_beta_one=round(float(sat.double().mean()), 4), db_absmax_where_beta_one=db0,
            frac_softplus_gt20=round(float((sp > 20).double().mean()), 4), rel=fmt(e))
    # strong decays at the real head layout, bf16 io
    gen = torch.Generator().manual_seed(31)
    Ps = {k: v.to(BF16) for k, v in R.strong_params(cfg, gen).items()}
    xs = [t.to(BF16) for t in R.rand_inputs(cfg, 100, gen)]
    xs[2] = (xs[2].float() * 3).to(BF16)
    dout = torch.randn(1, 100, cfg.vd, generator=gen).to(BF16)
    opb = R.autograd_grads(op_fn(Ps, cfg), xs, dout)
    refb = R.autograd_grads(ref_fn(Ps, cfg, 16, F32), xs, dout)
    e = rels(opb, refb)
    g = -Ps["A_log"].float().exp() * F.softplus(xs[3].float() + Ps["dt_bias"].float())
    rep.add("strong_decay_bf16", max(v for k, v in e.items() if k != "a") <= 5e-4 and e["a"] <= 5e-3, T=100,
            g_min=round(float(g.min()), 1), rel=fmt(e), note="a-gradient ~1e-15: rel bound 5e-3")


def t_wrapper(rep):
    """10.3 item 8: save decided before apply: grad on -> saves; no_grad or no input needing a gradient -> saves
    nothing (same number of saved tensors); non-reentrant checkpointing (determinism check on): both passes save and
    the gradients are bit-identical to the plain run."""
    gen = torch.Generator().manual_seed(11)
    cfg = R.Cfg(2, 4, 4, 3)
    P = R.rand_params(cfg, gen)
    xs = R.rand_inputs(cfg, 9, gen)
    dout = torch.randn(1, 9, cfg.vd, generator=gen, dtype=F64)
    f = op_fn(P, cfg, 4)
    traces = {}
    G.TRACING[0] = True
    try:
        G.TRACE.clear()
        g_plain, out_plain = R.autograd_grads(f, xs, dout)
        traces["grad_on"] = list(G.TRACE)
        G.TRACE.clear()
        with torch.no_grad():
            out_ng = f(*R.leaf(*xs))
        traces["no_grad"] = list(G.TRACE)
        G.TRACE.clear()
        f(*xs)
        traces["no_input_requires_grad"] = list(G.TRACE)
        G.TRACE.clear()
        g_ck, _ = R.autograd_grads(lambda *x: torch.utils.checkpoint.checkpoint(f, *x, use_reentrant=False), xs, dout)
        traces["checkpoint_non_reentrant"] = list(G.TRACE)
    finally:
        G.TRACING[0] = False
    ok = (traces["grad_on"] == [{"save": True, "grad_enabled_inside_forward": False}]
          and [r["save"] for r in traces["no_grad"]] == [False] and out_ng.grad_fn is None
          and [r["save"] for r in traces["no_input_requires_grad"]] == [False]
          and [r["save"] for r in traces["checkpoint_non_reentrant"]] == [True, True]
          and torch.equal(out_ng, out_plain) and all(torch.equal(g_plain[k], g_ck[k]) for k in g_plain))
    rep.add("wrapper_save", ok, **traces)


def t_module(rep, cfg, tc, P, X):
    """install_fused: the real Qwen3_5GatedDeltaNet module (projections stubbed, out_proj = identity) with the
    patched forward gives the op's output bit for bit, with and without autocast; STATS counts the calls."""
    orig = G.install_fused(C=16, strict=True)
    try:
        for T in (17, 744):
            x = R.sl(X, T)
            for ac in (False, True):
                G.STATS.update(fused=0, fallback=0)
                with torch.no_grad():
                    m = R.module_block(x["qkv"], x["z"], x["b"], x["a"], P, tc, ac)
                    d = G.gdn(x["qkv"], x["z"], x["b"], x["a"], P, cfg)
                rep.add("module_patched_eq_op", torch.equal(m, d) and G.STATS == {"fused": 1, "fallback": 0}, T=T,
                        autocast=ac, stats=dict(G.STATS))
    finally:
        from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
        mq.Qwen3_5GatedDeltaNet.forward = orig


def t_errors(rep, cfg, P, X):
    """argument errors raise RuntimeError before any parallel region (no crash)"""
    o = G.ops()
    x = R.sl(X, 8)
    q, z, b, a = [x[k] for k in KEYS]
    msgs = {}
    cases = {
        "fp16_input": lambda: o.gdn_fwd(q.half(), z.half(), b.half(), a.half(), P["conv_w"], P["A_log"], P["dt_bias"],
                                        P["norm_w"], 16, 32, 128, 128, 1e-6, 16, True, None, None, False, 0, 0),
        "wrong_heads": lambda: o.gdn_fwd(q, z, b, a, P["conv_w"], P["A_log"], P["dt_bias"], P["norm_w"], 16, 32, 128, 64,
                                         1e-6, 16, True, None, None, False, 0, 0),
        "bad_replay_seg": lambda: o.gdn_bwd(x["dout"], q, z, b, a, P["conv_w"], P["A_log"], P["dt_bias"], P["norm_w"],
                                            torch.empty(1, 8, 32, 128, dtype=BF16), torch.empty(1, 1, 32, 128, 128),
                                            16, 32, 128, 128, 1e-6, 16, 5, None, None, 0),
        "no_saved_ckpts": lambda: o.gdn_bwd(x["dout"], q, z, b, a, P["conv_w"], P["A_log"], P["dt_bias"], P["norm_w"],
                                            torch.empty(0, dtype=BF16), torch.empty(0), 16, 32, 128, 128, 1e-6, 16, 16,
                                            None, None, 0),
        "block_form_fp64": lambda: o.gdn_fwd(q.double(), z.double(), b.double(), a.double(), P["conv_w"], P["A_log"],
                                             P["dt_bias"], P["norm_w"], 16, 32, 128, 128, 1e-6, 16, True, None, None,
                                             False, 8, 0),
    }
    ok = True
    for k, f in cases.items():
        try:
            f()
            msgs[k] = "no error"
            ok = False
        except RuntimeError as e:
            msgs[k] = str(e).split("\n")[0][:160]
    rep.add("argument_errors_raise", ok, **msgs)


def t_block_form(rep, cfg, P, X, T):
    """the block form (b = 4, 8, 16) against fp64 on the strong-decay layer: forward and gradients (backward replays
    from the block form's checkpoints) within fp32 accuracy; lengths that leave a partial last block, whose outputs
    (the answer tokens in training) are also checked on their own"""
    for Tb in (37, 203, T):
        x = R.sl(X, Tb)
        xs = [x[k].float() for k in KEYS]
        P32 = {k: v.float() for k, v in P.items()}
        truth = R.autograd_grads(ref_fn(R.p64(P), cfg, 16, F64), [t.double() for t in xs], x["dout"].double())
        res, last = {}, {}
        for form in (0, 4, 8, 16):
            r = R.autograd_grads(op_fn(P32, cfg, form=form), xs, x["dout"].float())
            res[form] = rels(r, truth)
            last[form] = float(f"{R.err(r[1][:, -8:], truth[1][:, -8:])['rel']:.3e}")
        rep.add("block_form_fp32_vs_fp64", all(max(v.values()) < 1e-5 for v in res.values()) and max(last.values()) < 1e-5,
                T=Tb, rel_by_form={k: fmt(v) for k, v in res.items()}, out_last8_rel_by_form=last)


def t_block_bf16(rep, cfg, Rr, layers):
    """the block form in the trainer's dtype (bf16 io): per layer, output and input-gradient errors against fp64 truth
    next to the recurrent form's (within 1.1x)"""
    for L in layers:
        P, X = R.real_layer(Rr, L)
        T = min(744, X["qkv"].shape[1])
        x = R.sl(X, T)
        xs = [x[k] for k in KEYS]
        truth = R.autograd_grads(ref_fn(R.p64(P), cfg, 16, F64), [t.double() for t in xs], x["dout"].double())
        e = {}
        for form in (0, 4, 8, 16):
            r = R.autograd_grads(op_fn(P, cfg, form=form), xs, x["dout"])
            e[form] = {"grad": R.gerr(r[0], truth[0])["all"], "out": R.err(r[1], truth[1])["rel"]}
        ok = all(v["grad"] <= 1.1 * e[0]["grad"] and v["out"] <= 1.1 * e[0]["out"] for v in e.values())
        rep.add("block_form_bf16_vs_fp64_truth", ok, layer=L, T=T, err_by_form={k: fmt(v) for k, v in e.items()})


def t_pool(rep, cfg, P, X, T):
    """the checkpoint tensor comes from the op's pool: a freed one gives its block back to the next forward (same
    data pointer), and a forward with save then takes few page faults (the workspace is reused too)"""
    o = G.ops()
    x = R.sl(X, T)
    q, z, b, a = [x[k] for k in KEYS]
    args = (q, z, b, a, P["conv_w"], P["A_log"], P["dt_bias"], P["norm_w"], cfg.hk, cfg.hv, cfg.dk, cfg.dv,
            float(cfg.eps), 16, True, None, None, False, 0, 0)
    ptrs, flt = [], []
    for i in range(3):
        f0 = minflt()
        out, o_pre, ck, _ = o.gdn_fwd(*args)
        flt.append(minflt() - f0)
        ptrs.append(ck.data_ptr())
        del out, o_pre, ck
    rep.add("ckpt_pool_reuse", ptrs[1] == ptrs[2], T=T, minflt_per_forward=flt,
            ckpt_mb=round(((T + 15) // 16) * cfg.hv * cfg.dk * cfg.dv * 4 / 2 ** 20, 1),
            held_mb=round(G.workspace_bytes() / 2 ** 20))


def cmd_unit(a):
    torch.set_num_threads(a.threads)
    G.ops(a.lib)
    R.install_fast_conv()
    rep = R.Rep()
    t0 = time.time()
    t_gradcheck(rep)
    t_wrapper(rep)
    t_strong(rep)
    t_generic(rep, a.threads)
    gen = torch.Generator().manual_seed(0)
    cfg = R.Cfg()
    Pr = R.rand_params(cfg, gen)
    for T in [int(v) for v in a.lengths.split(",")]:
        xs = R.rand_inputs(cfg, T, gen)
        dout = torch.randn(1, T, cfg.vd, generator=gen, dtype=F64)
        t_fp64(rep, cfg, Pr, xs, dout, T, "random", hf=T <= 744)
    if a.real:
        Rr = torch.load(a.real)
        from transformers import AutoConfig
        tc = AutoConfig.from_pretrained(Rr["base"])
        tc = getattr(tc, "text_config", tc)
        cfg = R.Cfg.of(tc)
        layers = sorted(Rr["layers"])
        for L in layers:
            P, X = R.real_layer(Rr, L)
            Tl = min(744, X["qkv"].shape[1])
            for T in ((1, 17, 64, 100, Tl) if L == layers[0] else (100, Tl)):
                x = R.sl(X, T)
                t_fp64(rep, cfg, P, [x[k] for k in KEYS], x["dout"], T, f"real L{L}")
            if L == layers[0]:
                stats = {k: (X[k].double().mean((0, 1)), X[k].double().std((0, 1))) for k in KEYS}
                xr = R.rand_inputs(cfg, Tl, gen, stats)
                t_fp64(rep, cfg, P, xr, torch.randn(1, Tl, cfg.vd, generator=gen, dtype=F64) * float(
                    X["dout"].double().std()), Tl, f"realscale L{L}")
            for T in (100, Tl):
                t_trainer(rep, cfg, tc, P, X, L, T)
            t_replay(rep, cfg, P, X, Tl, f"real L{L}")
        P, X = R.real_layer(Rr, 14 if 14 in Rr["layers"] else layers[0])
        t_determinism(rep, cfg, P, X, min(744, X["qkv"].shape[1]), "real L14", (1, 3, a.threads), a.threads)
        t_block_form(rep, cfg, P, X, min(744, X["qkv"].shape[1]))
        t_block_bf16(rep, cfg, Rr, layers)
        t_pool(rep, cfg, P, X, min(744, X["qkv"].shape[1]))
        P, X = R.real_layer(Rr, layers[0])
        t_edges(rep, cfg, P, X, a.threads)
        t_module(rep, cfg, tc, P, X)
        t_errors(rep, cfg, P, X)
    res = {"fails": rep.fails, "n": len(rep.rows), "sec": round(time.time() - t0, 1), "threads": a.threads,
           "library": G._LIB[0], "workspace_bytes": G.workspace_bytes(), "rows": rep.rows}
    print(f"DONE {len(rep.rows)} checks, {len(rep.fails)} failed: {rep.fails}, {res['sec']} s")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1, default=str)


# ------------------------------------------------------------------------------------------------------------- e2e
def cmd_e2e(a):
    """10.3 item 7 (10.2 again with the C++ op): LoRA gradients of N samples against the fp32 model (check_aprime.py's
    metric). Runs: bf16 without autocast, bf16 under autocast with the fallback (the trainer today), the C++ op under
    autocast (eval, and train mode with non-reentrant checkpointing per decoder layer, dropout off), optionally the
    block form (--form8) and the Python reference op (--with-ref, for a direct comparison); then the fp32 model."""
    torch.set_num_threads(a.threads)
    G.ops(a.lib)
    from transformers import AutoTokenizer
    R.install_fast_conv()
    tok = AutoTokenizer.from_pretrained(a.base)
    rows, encode = R.encoded(a, tok)
    enc = [encode(m, tok) for m in rows[:a.n]]
    n_ans = sum(len(x[1]) for x in enc)
    print("samples", [len(p) + len(q) for p, q in enc], flush=True)

    def run(model, autocast):
        model.zero_grad(set_to_none=True)
        losses, t0 = [], time.time()
        for p, ans in enc:
            ids = torch.tensor([p + ans])
            with torch.autocast("cpu", dtype=BF16, enabled=autocast):
                logits = model(input_ids=ids, use_cache=False).logits[0, len(p) - 1:-1].float()
            loss = F.cross_entropy(logits, ids[0, len(p):], reduction="sum") / n_ans
            loss.backward()
            losses.append(loss.item() * n_ans / len(ans))
        return losses, R.lora_grads(model), round(time.time() - t0, 1)

    def compare(ref_g, g2):  # check_aprime.py's compare()
        num = den = dot = nr = nn = 0.0
        worst = (1.0, "")
        for n, g in ref_g.items():
            h = g2[n]
            num += float((g - h).pow(2).sum())
            den += float(g.pow(2).sum())
            d, a2, b2 = float((g * h).sum()), float(g.pow(2).sum()), float(h.pow(2).sum())
            dot, nr, nn = dot + d, nr + a2, nn + b2
            cos = d / max((a2 * b2) ** 0.5, 1e-30)
            if a2 > 0 and cos < worst[0]:
                worst = (cos, n)
        return {"grad_cosine": round(dot / max((nr * nn) ** 0.5, 1e-30), 6),
                "grad_rel_err": round((num / max(den, 1e-30)) ** 0.5, 6),
                "worst_module_cosine": [round(worst[0], 6), worst[1]]}

    def gdn_only(gs):
        return {n: g for n, g in gs.items() if "linear_attn" in n}

    model = R.load_model(a.base, a.lora, BF16)
    for m in model.modules():
        d = getattr(m, "lora_dropout", None)
        if isinstance(d, torch.nn.ModuleDict):
            for k in list(d.keys()):
                d[k] = torch.nn.Identity()
    runs, calls = {}, {}
    if not a.skip_baselines:
        runs["bf16"] = run(model, False)
        print("bf16", runs["bf16"][0], runs["bf16"][2], flush=True)
        runs["bf16_autocast"] = run(model, True)
        print("bf16_autocast", runs["bf16_autocast"][0], runs["bf16_autocast"][2], flush=True)
    variants = [("fused_cpp_autocast", 0, None)] + ([("fused_cpp_form8_autocast", 8, None)] if a.form8 else [])
    for v in [x for x in a.variants.split(",") if x]:  # extra variants: b-token form "4" / "16", generic path "c64"
        variants.append((f"fused_cpp_cols{v[1:]}_autocast", 0, int(v[1:])) if v.startswith("c")
                        else (f"fused_cpp_form{v}_autocast", int(v), None))
    for name, form, cols in variants:
        orig = G.install_fused(C=a.ckpt, strict=True, form=form, cols=cols)
        G.STATS.update(fused=0, fallback=0)
        runs[name] = run(model, True)
        calls[name] = dict(G.STATS)
        print(name, runs[name][0], runs[name][2], calls[name], flush=True)
        if name == "fused_cpp_autocast" and not a.no_ckpt:
            model.train()
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            G.STATS.update(fused=0, fallback=0)
            runs["fused_cpp_autocast_ckpt"] = run(model, True)
            calls["fused_cpp_autocast_ckpt"] = dict(G.STATS)
            print("fused_cpp_autocast_ckpt", runs["fused_cpp_autocast_ckpt"][0], runs["fused_cpp_autocast_ckpt"][2],
                  calls["fused_cpp_autocast_ckpt"], flush=True)
            model.gradient_checkpointing_disable()
            model.eval()
        R._mq().Qwen3_5GatedDeltaNet.forward = orig
    if a.with_ref:
        orig = R.install_fused(C=a.ckpt, strict=True)
        R.STATS.update(fused=0, fallback=0)
        runs["fused_ref_autocast"] = run(model, True)
        calls["fused_ref_autocast"] = dict(R.STATS)
        print("fused_ref_autocast", runs["fused_ref_autocast"][0], runs["fused_ref_autocast"][2], flush=True)
        R._mq().Qwen3_5GatedDeltaNet.forward = orig
    del model
    model = R.load_model(a.base, a.lora, F32)
    runs["fp32"] = run(model, False)
    print("fp32", runs["fp32"][0], runs["fp32"][2], flush=True)
    f32_l, f32_g, _ = runs["fp32"]
    res = {}
    for k, (l, g, sec) in runs.items():
        if k == "fp32":
            continue
        res[k] = {"loss": [round(x, 5) for x in l], "max_loss_diff_vs_fp32": round(max(abs(x - y) for x, y in zip(l, f32_l)), 5),
                  "vs_fp32": compare(f32_g, g), "vs_fp32_gdn_lora_only": compare(gdn_only(f32_g), gdn_only(g)), "sec": sec}
    for k in runs:  # every fused variant against the C++ op's default (recurrent form)
        if k.startswith("fused") and k != "fused_cpp_autocast":
            res[f"{k}_vs_fused_cpp"] = compare(runs["fused_cpp_autocast"][1], runs[k][1])
    if "bf16_autocast" in runs:
        res["fused_cpp_vs_bf16_autocast"] = compare(runs["bf16_autocast"][1], runs["fused_cpp_autocast"][1])
    if a.with_ref:
        res["fused_cpp_vs_fused_ref"] = compare(runs["fused_ref_autocast"][1], runs["fused_cpp_autocast"][1])
    if "fused_cpp_autocast_ckpt" in runs:
        res["ckpt_vs_nockpt"] = {"bitwise": all(torch.equal(runs["fused_cpp_autocast"][1][n], g)
                                                for n, g in runs["fused_cpp_autocast_ckpt"][1].items()),
                                 **compare(runs["fused_cpp_autocast"][1], runs["fused_cpp_autocast_ckpt"][1])}
    res["fp32"] = {"loss": [round(x, 5) for x in f32_l], "sec": runs["fp32"][2]}
    res["patched_forward_calls"] = calls
    res["samples"] = [len(p) + len(q) for p, q in enc]
    res["pass"] = {"no_fallback": all(c["fallback"] == 0 for k, c in calls.items() if k.startswith("fused_cpp"))}
    if "bf16_autocast" in runs:
        res["pass"]["lora_grad_err_not_above_trainer_today"] = (res["fused_cpp_autocast"]["vs_fp32"]["grad_rel_err"]
                                                                <= res["bf16_autocast"]["vs_fp32"]["grad_rel_err"])
    if "ckpt_vs_nockpt" in res:
        res["pass"]["ckpt_bitwise"] = res["ckpt_vs_nockpt"]["bitwise"]
    print(json.dumps(res, indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)


def cmd_e2e32(a):
    """the forms without bf16 noise: the fp32 model (fp32 inside, no autocast), LoRA gradients of N samples with the
    C++ op in each form against the same model on transformers' fallback; a systematic difference between the forms'
    recurrences would show here at the 1e-6 level, where bf16 runs scatter by several percent"""
    torch.set_num_threads(a.threads)
    G.ops(a.lib)
    from transformers import AutoTokenizer
    R.install_fast_conv()
    tok = AutoTokenizer.from_pretrained(a.base)
    rows, encode = R.encoded(a, tok)
    enc = [encode(m, tok) for m in rows[:a.n]]
    n_ans = sum(len(x[1]) for x in enc)

    def run(model):
        model.zero_grad(set_to_none=True)
        losses = []
        for p, ans in enc:
            ids = torch.tensor([p + ans])
            logits = model(input_ids=ids, use_cache=False).logits[0, len(p) - 1:-1].float()
            loss = F.cross_entropy(logits, ids[0, len(p):], reduction="sum") / n_ans
            loss.backward()
            losses.append(loss.item() * n_ans / len(ans))
        return losses, R.lora_grads(model)

    def rel(g, h):
        num = sum(float((g[n] - h[n]).pow(2).sum()) for n in g)
        return (num / max(sum(float(x.pow(2).sum()) for x in g.values()), 1e-30)) ** 0.5

    model = R.load_model(a.base, a.lora, F32)
    for m in model.modules():
        d = getattr(m, "lora_dropout", None)
        if isinstance(d, torch.nn.ModuleDict):
            for k in list(d.keys()):
                d[k] = torch.nn.Identity()
    t0 = time.time()
    ref_l, ref_g = run(model)
    res = {"samples": [len(p) + len(q) for p, q in enc], "fallback_fp32": {"loss": ref_l, "sec": round(time.time() - t0, 1)}}
    print("fallback fp32", ref_l, flush=True)
    for form in [int(v) for v in a.forms.split(",")]:
        orig = G.install_fused(C=a.ckpt, strict=True, form=form)
        G.STATS.update(fused=0, fallback=0)
        t0 = time.time()
        l, g = run(model)
        R._mq().Qwen3_5GatedDeltaNet.forward = orig
        res[f"fused_cpp_fp32_form{form}"] = {"loss": l, "max_loss_diff": max(abs(x - y) for x, y in zip(l, ref_l)),
                                             "lora_grad_rel_err_vs_fallback": rel(ref_g, g),
                                             "gdn_lora_only": rel({n: v for n, v in ref_g.items() if "linear_attn" in n},
                                                                  {n: v for n, v in g.items() if "linear_attn" in n}),
                                             "calls": dict(G.STATS), "sec": round(time.time() - t0, 1)}
        print(form, json.dumps(res[f"fused_cpp_fp32_form{form}"]), flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)


# ----------------------------------------------------------------------------------------------- speed and memory
def layer_inputs(Rr, L, T):
    P, X = R.real_layer(Rr, L)
    x = R.sl(X, T)
    return P, [x[k] for k in KEYS], x["dout"]


def time_op(P, cfg, xs, dout, reps, form=0):
    """per call medians (s) of gdn_fwd without saving, with saving (the training forward and the checkpoint
    recompute), gdn_bwd; minflt and RSS growth per call after the first (persistent workspace)"""
    o = G.ops()
    q, z, b, a = xs
    pa = (P["conv_w"], P["A_log"], P["dt_bias"], P["norm_w"])
    dims = (cfg.hk, cfg.hv, cfg.dk, cfg.dv, float(cfg.eps))
    t = {"fwd_nosave": [], "fwd_save": [], "bwd": []}
    flt = {k: [] for k in t}
    for i in range(reps + 1):
        f0, t0 = minflt(), time.perf_counter()
        o.gdn_fwd(q, z, b, a, *pa, *dims, 16, False, None, None, False, form, 0)
        t1, f1 = time.perf_counter(), minflt()
        out, o_pre, ck, _ = o.gdn_fwd(q, z, b, a, *pa, *dims, 16, True, None, None, False, form, 0)
        t2, f2 = time.perf_counter(), minflt()
        o.gdn_bwd(dout, q, z, b, a, *pa, o_pre, ck, *dims, 16, 16, None, None, 0)
        t3, f3 = time.perf_counter(), minflt()
        if i:  # the first call grows the workspace
            for k, dt, df in (("fwd_nosave", t1 - t0, f1 - f0), ("fwd_save", t2 - t1, f2 - f1), ("bwd", t3 - t2, f3 - f2)):
                t[k].append(dt)
                flt[k].append(df)
        del out, o_pre, ck
    med = {k: sorted(v)[len(v) // 2] for k, v in t.items()}
    med.update({k + "_min": min(v) for k, v in t.items()})
    return med, {k: sorted(v)[len(v) // 2] for k, v in flt.items()}


def time_fallback(P, tc, xs, dout, reps):
    """today's path: the module under autocast (transformers' chunked fallback, the trainer's fast conv), forward with
    grad and backward, per call minimum (the least disturbed of the repetitions)"""
    tf, tb = [], []
    for i in range(reps + 1):
        lx = R.leaf(*xs)
        t0 = time.perf_counter()
        out = R.module_block(*lx, P, tc, True)
        t1 = time.perf_counter()
        out.backward(dout)
        t2 = time.perf_counter()
        if i:
            tf.append(t1 - t0)
            tb.append(t2 - t1)
    return min(tf), min(tb)


def cmd_speed(a):
    """10.3 item 9 (on x86 a regression reference only): one layer (real layer 14), 744 tokens, threads e.g. 1, 8, 16;
    24-layer cost per token = 24 (2 forward-with-save + backward) / T; --fallback also times today's path. Inputs from
    --real (real_acts.pt; the model config from its base) or --vectors (the phone's file; the config from --base)."""
    G.ops(a.lib)
    if a.vectors:
        V = torch.load(a.vectors)
        cfg = R.Cfg(**V["cfg"])
        d = V["layers"][14]
        P = {k: d[k] for k in ("conv_w", "A_log", "dt_bias", "norm_w")}
        xs, dout, T, base = [d[k] for k in KEYS], d["dout"], d["qkv"].shape[1], a.base
    else:
        Rr = torch.load(a.real)
        cfg = R.Cfg()
        T = min(744, Rr["layers"][14]["qkv"].shape[1])
        P, xs, dout = layer_inputs(Rr, 14, T)
        base = Rr["base"]
    tc = None
    if a.fallback:
        R.install_fast_conv()
        from transformers import AutoConfig
        tc = AutoConfig.from_pretrained(base)
        tc = getattr(tc, "text_config", tc)
    res = {"T": T, "machine": platform.machine(), "cpu": platform.processor(), "rows": []}
    for n in [int(v) for v in a.threads.split(",")]:
        torch.set_num_threads(n)
        for form in (0, 8):
            med, flt = time_op(P, cfg, xs, dout, a.reps, form)
            ms24 = 24 * (2 * med["fwd_save"] + med["bwd"]) / T * 1e3
            ms24m = 24 * (2 * med["fwd_save_min"] + med["bwd_min"]) / T * 1e3
            row = {"threads": n, "form": form, "ms_per_call": {k: round(v * 1e3, 2) for k, v in med.items()},
                   "minflt_per_call": flt, "ms_per_token_24_layers": round(ms24, 3),
                   "ms_per_token_24_layers_min": round(ms24m, 3), "rss_mb": round(rss_mb())}
            if a.fallback and form == 0:
                tf, tb = time_fallback(P, tc, xs, dout, max(1, a.reps // 2))
                row["fallback_autocast_ms_per_call"] = {"fwd": round(tf * 1e3, 1), "bwd": round(tb * 1e3, 1)}
                row["fallback_ms_per_token_24_layers"] = round(24 * (2 * tf + tb) / T * 1e3, 3)
            res["rows"].append(row)
            print(json.dumps(row), flush=True)
    res["workspace_bytes"] = G.workspace_bytes()
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)


def cmd_memory(a):
    """10.3 item 10: peak RSS growth of one layer at T tokens (real-scale random inputs, bf16): the forward with save,
    then the backward; first call (workspace grows) and second call (workspace reused); next to GDN_FUSED.md 6"""
    torch.set_num_threads(a.threads)
    G.ops(a.lib)
    gen = torch.Generator().manual_seed(5)
    cfg = R.Cfg()
    P = {k: v.to(BF16) for k, v in R.rand_params(cfg, gen).items()}
    xs = [t.to(BF16) for t in R.rand_inputs(cfg, a.T, gen, wd=F32)]
    dout = (torch.randn(1, a.T, cfg.vd, generator=gen) * 0.05).to(BF16)
    o = G.ops()
    pa = (P["conv_w"], P["A_log"], P["dt_bias"], P["norm_w"])
    dims = (cfg.hk, cfg.hv, cfg.dk, cfg.dv, 1e-6)
    def hwm(reset=False):  # peak RSS (MB) since the last reset (/proc/self/clear_refs 5 resets VmHWM)
        try:
            if reset:
                with open("/proc/self/clear_refs", "w") as f:
                    f.write("5")
            with open("/proc/self/status") as f:
                return next(int(l.split()[1]) for l in f if l.startswith("VmHWM")) / 1024
        except (OSError, StopIteration):
            return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    res = {"T": a.T, "threads": a.threads, "inputs_mb": round(sum(t.numel() * 2 for t in xs + [dout]) / 2 ** 20, 1),
           "calls": []}
    for call in range(2):
        r0, _ = rss_mb(), hwm(True)
        out, o_pre, ck, _ = o.gdn_fwd(*xs, *pa, *dims, 16, True, None, None, False, 0, 0)
        r1, h1, ws1 = rss_mb(), hwm(), G.workspace_bytes()
        hwm(True)
        grads = o.gdn_bwd(dout, *xs, *pa, o_pre, ck, *dims, 16, 16, None, None, 0)
        r2, h2, ws2 = rss_mb(), hwm(), G.workspace_bytes()
        saved = (o_pre.numel() * 2 + ck.numel() * 4) / 2 ** 20
        outs = sum(g.numel() * 2 for g in grads) / 2 ** 20
        res["calls"].append({"call": call, "rss_mb": [round(r0), round(r1), round(r2)], "peak_mb_fwd_bwd": [round(h1), round(h2)],
                             "fwd_peak_growth_mb": round(h1 - r0), "bwd_peak_growth_mb": round(h2 - r1),
                             "workspace_mb_after_fwd": round(ws1 / 2 ** 20), "workspace_mb_after_bwd": round(ws2 / 2 ** 20),
                             "saved_o_pre_ckpts_mb": round(saved), "grads_out_mb": round(outs)})
        print(json.dumps(res["calls"][-1]), flush=True)
        del out, o_pre, ck, grads
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)


# ------------------------------------------------------------------------------------------------------- the phone
PHONE_RUNS = (("bf16_f0", BF16, 0), ("bf16_f8", BF16, 8), ("f32_f0", F32, 0), ("f64", F64, 0))


def phone_outputs(V, L, io, form):
    d = V["layers"][L]
    cfg = R.Cfg(**V["cfg"])
    P = {k: d[k].to(io) for k in ("conv_w", "A_log", "dt_bias", "norm_w")}
    xs = [d[k].to(io) for k in KEYS]
    return raw(P, cfg, xs, d["dout"].to(io), form=form)


def cmd_export(a):
    """the phone's vectors: real layers 0, 14, 28 (744 tokens, bf16 inputs as captured) and this build's output
    hashes for each run of PHONE_RUNS, plus the errors of each run against the fp64 run (the phone recomputes both)"""
    torch.set_num_threads(a.threads)
    G.ops(a.lib)
    Rr = torch.load(a.real)
    V = {"cfg": dict(hk=16, hv=32, dk=128, dv=128, kernel=4, eps=1e-6), "layers": {}, "x86": {}, "made": time.time(),
         "library": G._LIB[0]}
    for L in sorted(Rr["layers"]):
        d = Rr["layers"][L]
        T = min(744, d["qkv"].shape[1])
        V["layers"][L] = {k: d[k][:, :T].contiguous() if d[k].dim() == 3 else d[k] for k in
                          ("qkv", "z", "b", "a", "dout", "conv_w", "A_log", "dt_bias", "norm_w")}
        h, outs = {}, {}
        for name, io, form in PHONE_RUNS:
            outs[name] = phone_outputs(V, L, io, form)
            h[name] = {k: thash(v) for k, v in outs[name].items()}
        h["err_vs_f64"] = {name: {k: R.err(outs[name][k], outs["f64"][k])["rel"] for k in ("out", "dqkv", "dz", "db", "da")}
                           for name, _, _ in PHONE_RUNS if name != "f64"}
        V["x86"][L] = h
        print(L, T, json.dumps(h["err_vs_f64"]), flush=True)
    torch.save(V, a.out)
    print("wrote", a.out, os.path.getsize(a.out))


def cmd_phone(a):
    """on the phone: the same runs as export, hashes against the x86 build's (bit-identical arithmetic expected for
    bf16 / fp32; fp64 goes through libm's double exp / log1p and may differ in the last bits), errors against the
    phone's own fp64 run, thread counts 1 / 3 / N and the replay landing bitwise (layer 14), timing of one call"""
    torch.set_num_threads(a.threads)
    G.ops(a.lib)
    V = torch.load(a.vectors)
    cfg = R.Cfg(**V["cfg"])
    rep = R.Rep()
    t00 = time.time()
    for L in sorted(V["layers"]):
        outs, eqs = {}, {}
        for name, io, form in PHONE_RUNS:
            t0 = time.time()
            outs[name] = phone_outputs(V, L, io, form)
            sec = time.time() - t0
            mine = {k: thash(v) for k, v in outs[name].items()}
            eqs[name] = {k: mine[k] == V["x86"][L][name][k] for k in mine}
            rep.add("phone_vs_x86_bitwise", all(eqs[name].values()) or name == "f64", layer=L, run=name,
                    equal=eqs[name], sec=round(sec, 2))
        err = {name: {k: R.err(outs[name][k], outs["f64"][k])["rel"] for k in ("out", "dqkv", "dz", "db", "da")}
               for name, _, _ in PHONE_RUNS if name != "f64"}
        x86 = V["x86"][L]["err_vs_f64"]
        worst = max(abs(err[n][k] / max(x86[n][k], 1e-300) - 1) for n in err for k in err[n])
        rep.add("phone_err_vs_f64_like_x86", worst < 0.02, layer=L, err=err, x86=x86, worst_rel_diff=round(worst, 4))
    d = V["layers"][14]
    xs = [d[k] for k in KEYS]
    P = {k: d[k] for k in ("conv_w", "A_log", "dt_bias", "norm_w")}
    for form in (0, 8):
        res = {}
        for n in sorted({1, 3, a.threads}):
            torch.set_num_threads(n)
            res[n] = raw(P, cfg, xs, d["dout"], form=form)
        torch.set_num_threads(a.threads)
        ok = all(same(res[1], r) for r in res.values())
        rep.add("phone_threads_bitwise", ok, form=form, threads=sorted(res))
    o = G.ops()
    r = raw(P, cfg, xs, d["dout"])
    land = o.gdn_replay_check(xs[0], xs[2], xs[3], P["conv_w"], P["A_log"], P["dt_bias"], r["ck"], 16, 32, 128, 128, 16,
                              None, None, 0)
    rep.add("phone_replay_lands_bitwise", torch.equal(land[:, :-1], r["ck"][:, 1:]) and torch.equal(land[:, -1], r["hf"]))
    T = d["qkv"].shape[1]
    for form in (0, 8):
        med, flt = time_op(P, cfg, xs, d["dout"], 3, form)
        rep.add("phone_time_one_layer", True, form=form, threads=a.threads, T=T,
                ms_per_call={k: round(v * 1e3, 2) for k, v in med.items()}, minflt_per_call=flt,
                ms_per_token_24_layers=round(24 * (2 * med["fwd_save"] + med["bwd"]) / T * 1e3, 3))
    out = {"fails": rep.fails, "n": len(rep.rows), "sec": round(time.time() - t00, 1), "threads": a.threads,
           "torch": torch.__version__, "machine": platform.machine(), "library": G._LIB[0],
           "omp_wait_policy": os.environ.get("OMP_WAIT_POLICY", ""), "rows": rep.rows}
    print(f"DONE {len(rep.rows)} checks, {len(rep.fails)} failed: {rep.fails}, {out['sec']} s")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1, default=str)


def sysfs_state():
    """CPU frequency per cpufreq policy (MHz) and the hottest cpu-* thermal zone (C), read-only"""
    fr, hot = {}, None
    base = "/sys/devices/system/cpu/cpufreq"
    try:
        for p in sorted(os.listdir(base)):
            if p.startswith("policy"):
                with open(f"{base}/{p}/scaling_cur_freq") as f:
                    fr[p] = int(f.read()) // 1000
    except OSError:
        pass
    try:
        for z in os.listdir("/sys/class/thermal"):
            if not z.startswith("thermal_zone"):
                continue
            with open(f"/sys/class/thermal/{z}/type") as f:
                ty = f.read().strip()
            if ty.startswith("cpu-") and ty[4:5].isdigit():
                with open(f"/sys/class/thermal/{z}/temp") as f:
                    t = int(f.read()) / 1000
                hot = t if hot is None or t > hot else hot
    except OSError:
        pass
    return fr, hot


def cmd_phonespeed(a):
    """the training mix on the phone for --seconds: per iteration one layer (0, 14, 28 in turn) forward with save
    twice (first pass, checkpoint recompute) and one backward; every --window s one record of the 24-layer ms/token,
    the CPU frequencies and the hottest CPU zone; summary cold (first 60 s) and sustained (last 60 s)"""
    torch.set_num_threads(a.threads)
    G.ops(a.lib)
    V = torch.load(a.vectors)
    cfg = R.Cfg(**V["cfg"])
    o = G.ops()
    data = []
    for L in sorted(V["layers"]):
        d = V["layers"][L]
        data.append(([d[k] for k in KEYS], d["dout"], {k: d[k] for k in ("conv_w", "A_log", "dt_bias", "norm_w")}))
    T = data[0][0][0].shape[1]
    rows, win, t_start = [], {"ns": 0, "tok": 0, "n": 0}, time.time()
    t_win = t_start
    while time.time() - t_start < a.seconds:
        for xs, dout, P in data:
            q, z, b, aa = xs
            pa = (P["conv_w"], P["A_log"], P["dt_bias"], P["norm_w"])
            dims = (16, 32, 128, 128, 1e-6)
            t0 = time.perf_counter_ns()
            o.gdn_fwd(q, z, b, aa, *pa, *dims, 16, True, None, None, False, a.form, 0)
            out, o_pre, ck, _ = o.gdn_fwd(q, z, b, aa, *pa, *dims, 16, True, None, None, False, a.form, 0)
            o.gdn_bwd(dout, q, z, b, aa, *pa, o_pre, ck, *dims, 16, 16, None, None, 0)
            win["ns"] += time.perf_counter_ns() - t0
            win["tok"] += T
            win["n"] += 1
        now = time.time()
        if now - t_win >= a.window:
            fr, hot = sysfs_state()
            r = {"t": round(now - t_start, 1), "ms_per_token_24_layers": round(24 * win["ns"] / 1e6 / win["tok"], 3),
                 "layer_calls": win["n"], "freq_mhz": fr, "cpu_temp_c": hot, "minflt": minflt(), "rss_mb": round(rss_mb())}
            rows.append(r)
            print(json.dumps(r), flush=True)
            win, t_win = {"ns": 0, "tok": 0, "n": 0}, now
    cold = [r["ms_per_token_24_layers"] for r in rows if r["t"] <= 60]
    sus = [r["ms_per_token_24_layers"] for r in rows if r["t"] >= rows[-1]["t"] - 60] if rows else []
    summ = {"form": a.form, "threads": a.threads, "seconds": a.seconds, "omp_wait_policy": os.environ.get("OMP_WAIT_POLICY", ""),
            "cold_ms": round(sum(cold) / len(cold), 3) if cold else None,
            "sustained_ms": round(sum(sus) / len(sus), 3) if sus else None, "gate": {"cold": 4.0, "sustained": 5.6}}
    print("SUMMARY " + json.dumps(summ), flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"summary": summ, "windows": rows}, f, indent=1)


def cmd_load(a):
    """C2's check for the new op in this Python: torch, threads, the ops registered, a small fp64 case (forward and
    gradients) against gdn_ref.py"""
    t0 = time.time()
    G.ops(a.lib)
    gen = torch.Generator().manual_seed(3)
    cfg = R.Cfg(2, 4, 4, 3)
    P = R.rand_params(cfg, gen)
    xs = R.rand_inputs(cfg, 9, gen)
    dout = torch.randn(1, 9, cfg.vd, generator=gen, dtype=F64)
    e = maxrels(R.autograd_grads(op_fn(P, cfg, 4), xs, dout), R.autograd_grads(ref_fn(P, cfg, 4), xs, dout))
    print(f"torch {torch.__version__}, {platform.machine()}, threads {torch.get_num_threads()}, library {G._LIB[0]}")
    print("ops:", [n for n in ("gdn_fwd", "gdn_bwd", "gdn_replay_check", "gdn_workspace") if hasattr(torch.ops.nputrain, n)])
    print(f"small fp64 case against gdn_ref: maxrel {max(e.values()):.2e} -> "
          f"{'LOAD OK' if max(e.values()) < 1e-12 else 'LOAD MISMATCH'} ({time.time() - t0:.1f} s)")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    ld = sub.add_parser("load")
    u = sub.add_parser("unit")
    u.add_argument("--real", default="")
    u.add_argument("--lengths", default="1,17,64,100,744,2048")
    e = sub.add_parser("e2e")
    e.add_argument("--base", required=True)
    e.add_argument("--lora", required=True)
    e.add_argument("--data", required=True)
    e.add_argument("--n", type=int, default=4)
    e.add_argument("--ckpt", type=int, default=16)
    e.add_argument("--with-ref", action="store_true")
    e.add_argument("--form8", action="store_true")
    e.add_argument("--variants", default="", help="more C++ variants: b-token forms (4, 16), generic path (c64)")
    e.add_argument("--skip-baselines", action="store_true", help="no bf16 / bf16 autocast fallback runs")
    e.add_argument("--no-ckpt", action="store_true", help="no checkpointed run")
    e32 = sub.add_parser("e2e32")
    e32.add_argument("--base", required=True)
    e32.add_argument("--lora", required=True)
    e32.add_argument("--data", required=True)
    e32.add_argument("--n", type=int, default=4)
    e32.add_argument("--ckpt", type=int, default=16)
    e32.add_argument("--forms", default="0,8")
    s = sub.add_parser("speed")
    s.add_argument("--real", default="")
    s.add_argument("--vectors", default="")
    s.add_argument("--base", default="")
    s.add_argument("--reps", type=int, default=5)
    s.add_argument("--fallback", action="store_true")
    m = sub.add_parser("memory")
    m.add_argument("--T", type=int, default=2048)
    x = sub.add_parser("export")
    x.add_argument("--real", required=True)
    x.add_argument("--out", required=True)
    p = sub.add_parser("phone")
    p.add_argument("--vectors", required=True)
    q = sub.add_parser("phonespeed")
    q.add_argument("--vectors", required=True)
    q.add_argument("--seconds", type=float, default=60)
    q.add_argument("--window", type=float, default=10)
    q.add_argument("--form", type=int, default=0)
    for sp in (ld, u, e, e32, s, m, x, p, q):
        sp.add_argument("--json", default="")
        sp.add_argument("--lib", default=None)
        sp.add_argument("--threads", default="1,8,16" if sp is s else (8 if sp in (p, q) else 16),
                        type=str if sp is s else int)
    a = ap.parse_args()
    {"load": cmd_load, "unit": cmd_unit, "e2e": cmd_e2e, "e2e32": cmd_e2e32, "speed": cmd_speed, "memory": cmd_memory, "export": cmd_export,
     "phone": cmd_phone, "phonespeed": cmd_phonespeed}[a.cmd](a)


if __name__ == "__main__":
    main()
