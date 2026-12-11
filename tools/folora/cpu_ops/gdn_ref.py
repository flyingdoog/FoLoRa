"""C3 reference: Qwen3.5's Gated DeltaNet block interior as one fused op, in the recurrent form, with a hand-derived
backward (state checkpoints every C tokens, segment replay), and the tests that tie it to transformers' torch fallback.
Design and derivation: GDN_FUSED.md (same directory). The C++ op is to be a line-by-line port of gdn_forward and
gdn_backward below (prep_fwd, recur_fwd, norm_fwd / norm_bwd, recur_bwd, prep_bwd); gdn() is its Python wrapper
(decides whether to save for backward). recur_bwd takes the op's options: stored-checkpoint interval C, replay segment
Cr, column blocks of the state. block_fwd is the b-tokens-per-pass variant of the forward recurrence (GDN_FUSED.md 5.3).

Block (inputs are the outputs of in_proj_qkv, in_proj_z, in_proj_b, in_proj_a; the output feeds out_proj):
    causal depthwise conv (kernel 4) + SiLU on qkv -> q, k, v; l2norm(q) / sqrt(dk), l2norm(k); k-heads repeated to the
    v-heads; beta = sigmoid(b); g = -exp(A_log) * softplus(a + dt_bias); S_t = exp(g_t) S_{t-1} + k_t delta_t^T with
    delta_t = beta_t (v_t - exp(g_t) S_{t-1}^T k_t); o_t = S_t^T q_t; out = rmsnorm(o) * w * silu(z).
dtype behaviour: the working dtype wd (fp64 for tests, fp32 for the op) is used everywhere inside; the values are
rounded to the io dtype (bf16 in the trainer) exactly where transformers' fallback rounds them (conv+SiLU output, beta,
the core output, the normalized output, weight * normalized, the block output). Nothing else is rounded: the fallback's
own bf16 matmuls under CPU autocast are not reproduced (the op is more accurate there; see GDN_FUSED.md section 8).

usage (5090, CPU only; prefix with the fla stub so transformers takes its torch fallback):
  python -c 'import sys; sys.modules["fla"]=None; import runpy; sys.argv=["gdn_ref.py", ...]; runpy.run_path("gdn_ref.py", run_name="__main__")'
  gdn_ref.py capture --base B --lora L --data D --out real_acts.pt [--layers 0,14,28] [--min-len 744]
  gdn_ref.py test [--real real_acts.pt] [--lengths 1,17,64,100,744] [--json res.json] [--threads 16]
  gdn_ref.py e2e --base B --lora L --data D [--n 4] [--json res.json] [--threads 16]
"""
import argparse
import inspect
import json
import math
import os
import sys
import textwrap
import time

import torch
import torch.nn.functional as F
import torch.utils.checkpoint

HERE = os.path.dirname(os.path.abspath(__file__))
F64, F32, BF16 = torch.float64, torch.float32, torch.bfloat16


class Cfg:
    """Head layout of one Gated DeltaNet layer (Qwen3.5-4B: 16 k-heads, 32 v-heads, 128 x 128, conv kernel 4)."""

    def __init__(self, hk=16, hv=32, dk=128, dv=128, kernel=4, eps=1e-6, l2eps=1e-6):
        assert hv % hk == 0
        self.hk, self.hv, self.dk, self.dv, self.kernel, self.eps, self.l2eps = hk, hv, dk, dv, kernel, eps, l2eps
        self.kd, self.vd = hk * dk, hv * dv
        self.cd = 2 * self.kd + self.vd  # conv channels: q | k | v
        self.rep = hv // hk

    @staticmethod
    def of(tc):
        return Cfg(tc.linear_num_key_heads, tc.linear_num_value_heads, tc.linear_key_head_dim,
                   tc.linear_value_head_dim, tc.linear_conv_kernel_dim, tc.rms_norm_eps)

    def __repr__(self):
        return f"Cfg(hk={self.hk}, hv={self.hv}, dk={self.dk}, dv={self.dv}, kernel={self.kernel})"


def rt(x, dt):
    """x (working dtype) rounded through dt and back: the value a .to(dt) in transformers' code leaves."""
    return x if dt == x.dtype else x.to(dt).to(x.dtype)


def heads(cfg):
    return torch.arange(cfg.hv) // cfg.rep  # repeat_interleave: v-head h reads k-head h // rep


# ----------------------------------------------------------------------------------------------------------- forward
def prep_fwd(qkv, b, a, P, cfg, wd, hist=None):
    """conv + SiLU, split, l2norm, q scale, beta, g. qkv [B,T,cd], b/a [B,T,hv]; hist [B,K-1,cd] = the last K-1 conv
    inputs before this call (None: zeros, the training case)."""
    io = qkv.dtype
    B, T, _ = qkv.shape
    K = cfg.kernel
    x = qkv.to(wd)
    xp = torch.cat([x.new_zeros(B, K - 1, cfg.cd) if hist is None else hist.to(wd), x], 1)
    w = P["conv_w"].to(wd)  # [cd, K]
    u = xp[:, 0:T] * w[:, 0]  # the trainer's --fast-conv: four shifted products, added in this order
    for i in range(1, K):
        u = u + xp[:, i:i + T] * w[:, i]
    y = rt(F.silu(u), io)
    q = y[..., :cfg.kd].reshape(B, T, cfg.hk, cfg.dk)
    k = y[..., cfg.kd:2 * cfg.kd].reshape(B, T, cfg.hk, cfg.dk)
    v = y[..., 2 * cfg.kd:].reshape(B, T, cfg.hv, cfg.dv)
    rq = torch.rsqrt((q * q).sum(-1, keepdim=True) + cfg.l2eps)
    rk = torch.rsqrt((k * k).sum(-1, keepdim=True) + cfg.l2eps)
    qs = (q * rq) * cfg.dk ** -0.5
    kn = k * rk
    beta = rt(torch.sigmoid(b.to(wd)), b.dtype)  # b.sigmoid() runs in b's dtype
    sp = a.to(wd) + P["dt_bias"].to(wd)
    g = -P["A_log"].to(wd).exp() * F.softplus(sp)
    return dict(xp=xp, u=u, w=w, q=q, k=k, v=v, rq=rq, rk=rk, qs=qs, kn=kn, beta=beta, sp=sp, g=g)


def step(S, q, k, v, beta, alpha, out=True):
    """One token for all (batch, v-head): S [B,H,dk,dv] (state[k_dim, v_dim], transformers' convention). This is the
    canonical step (GDN_FUSED.md 4.3): decay, predict from the decayed state, write, read. The forward, the checkpoint
    recompute and the backward's replay all call it, so their states are bit-identical."""
    Sp = S * alpha[..., None, None]  # decay first
    p = torch.einsum("bhij,bhi->bhj", Sp, k)  # Sp^T k: what the decayed state predicts for k
    d = (v - p) * beta[..., None]  # delta
    S = Sp + k[..., :, None] * d[..., None, :]
    o = torch.einsum("bhij,bhi->bhj", S, q) if out else None  # read after the write
    return S, o, Sp, p, d


def rep_heads(pre, cfg):
    """q~, k^ repeated to the v-heads, v, beta, alpha = exp(g)."""
    idx = heads(cfg)
    return pre["qs"][:, :, idx], pre["kn"][:, :, idx], pre["v"], pre["beta"], pre["g"].exp()


def recur_fwd(pre, cfg, C, h0=None, keep=True):
    """Gated delta rule over the sequence. Returns o [B,T,hv,dv], the checkpoints [nseg,B,hv,dk,dv] (state before
    tokens 0, C, 2C, ...; empty when not keep) and the final state."""
    qr, kr, v, beta, alpha = rep_heads(pre, cfg)
    B, T = v.shape[:2]
    S = v.new_zeros(B, cfg.hv, cfg.dk, cfg.dv) if h0 is None else h0.to(v.dtype)
    ck, outs = [], []
    for t in range(T):
        if keep and t % C == 0:
            ck.append(S)
        S, o, *_ = step(S, qr[:, t], kr[:, t], v[:, t], beta[:, t], alpha[:, t])
        outs.append(o)
    return torch.stack(outs, 1), torch.stack(ck, 0) if ck else v.new_empty(0), S


def block_fwd(pre, cfg, bs, h0=None):
    """The same recurrence, bs tokens per pass over the state (a chunked form with a tiny chunk; bs = 1 is the
    recurrent form). Per block with start state S0, G_r = sum_{s<=r} g_s inside the block:
        (I + A) Delta = diag(beta) (V - exp(G) K S0),  A_rs = beta_r exp(G_r - G_s) k_r.k_s  (r > s),
        o_r = exp(G_r) S0^T q_r + sum_{s<=r} exp(G_r - G_s) (q_r.k_s) delta_s,
        S_end = exp(G_n) S0 + sum_s exp(G_n - G_s) k_s delta_s^T.
    Only exp of non-positive numbers appears (G_r - G_s <= 0 for r >= s, G_r <= 0), so strong decays underflow to the
    right limit 0 and nothing overflows. The triangular system is solved by forward substitution. Returns (o, S)."""
    qr, kr, v, beta, _ = rep_heads(pre, cfg)
    g = pre["g"]
    B, T = v.shape[:2]
    S = v.new_zeros(B, cfg.hv, cfg.dk, cfg.dv) if h0 is None else h0.to(v.dtype)
    outs = []
    for t0 in range(0, T, bs):
        t1 = min(T, t0 + bs)
        n = t1 - t0
        K, Q, V, be = kr[:, t0:t1], qr[:, t0:t1], v[:, t0:t1], beta[:, t0:t1]  # [B,n,H,*]
        G = g[:, t0:t1].cumsum(1)  # [B,n,H]
        eG = G.exp()
        diff = G[:, :, None, :] - G[:, None, :, :]  # [B,r,s,H] = G_r - G_s
        low = torch.ones(n, n, dtype=torch.bool).tril()  # s <= r
        D = diff.masked_fill(~low[None, :, :, None], float("-inf")).exp()  # exp(G_r - G_s), 0 above the diagonal
        KS = torch.einsum("bthi,bhij->bthj", K, S)  # S0^T k_r
        QS = torch.einsum("bthi,bhij->bthj", Q, S)
        kk = torch.einsum("brhi,bshi->brsh", K, K)
        qk = torch.einsum("brhi,bshi->brsh", Q, K)
        rhs = be[..., None] * (V - eG[..., None] * KS)
        dl = []
        for r in range(n):  # forward substitution
            x = rhs[:, r]
            for s in range(r):
                x = x - (be[:, r] * D[:, r, s] * kk[:, r, s])[..., None] * dl[s]
            dl.append(x)
        Dl = torch.stack(dl, 1)  # [B,n,H,dv]
        o = eG[..., None] * QS + torch.einsum("brsh,bshj->brhj", D * qk, Dl)
        outs.append(o)
        wn = (G[:, -1:] - G).exp()  # exp(G_n - G_s) <= 1
        S = eG[:, -1, :, None, None] * S + torch.einsum("bshi,bshj->bhij", K * wn[..., None], Dl)
    return torch.cat(outs, 1), S


def norm_fwd(o, z, w, cfg, wd, io):
    """Qwen3_5RMSNormGated on [B,T,hv,dv] with gate z, rounding as transformers does with input dtype io."""
    x = rt(o, io)  # core_attn_out.to(initial_dtype)
    r = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + cfg.eps)
    m = rt(x * r, io)  # hidden_states.to(input_dtype)
    wm = rt(w.to(wd) * m, torch.promote_types(w.dtype, io))  # self.weight * (...): bf16 * bf16 stays bf16
    out = rt(wm * F.silu(z.to(wd).reshape(x.shape)), io)
    return out, x


def gdn_forward(qkv, z, b, a, P, cfg, C=16, wd=F64, h0=None, hist=None, save=True):
    """The fused block. Returns (out [B,T,vd] in the io dtype, o_pre [B,T,hv,dv] in the io dtype (the norm input, saved
    for backward), checkpoints, final state). save=False: o_pre and the checkpoints come back empty (what the op
    returns when no backward will follow)."""
    io = qkv.dtype
    B, T = qkv.shape[:2]
    pre = prep_fwd(qkv, b, a, P, cfg, wd, hist)
    o, ck, S = recur_fwd(pre, cfg, C, h0, keep=save)
    out, x = norm_fwd(o, z, P["norm_w"], cfg, wd, io)
    return out.reshape(B, T, cfg.vd).to(io), x.to(io) if save else x.new_empty(0, dtype=io), ck, S


# ---------------------------------------------------------------------------------------------------------- backward
def norm_bwd(dout, x, z, w, cfg, wd, io):
    """dO (gradient at the core output) and dz; also the gradient at the norm weight's product (dout * silu(z), not
    rounded) and the rounded normalized value m, for the frozen weight's gradient. x = the saved norm input (already
    in io precision)."""
    x = x.to(wd)
    r = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + cfg.eps)
    wv = w.to(wd)
    m = rt(x * r, io)
    wm = rt(wv * m, torch.promote_types(w.dtype, io))
    zz = z.to(wd).reshape(x.shape)
    sg = torch.sigmoid(zz)
    dout = dout.to(wd).reshape(x.shape)
    dz = dout * wm * (sg * (1 + zz * (1 - sg)))
    gwm = dout * F.silu(zz)  # gradient at wm (the roundings pass it through)
    dm = gwm * wv  # gradient at the normalized value
    dx = r * dm - r ** 3 * x * (dm * x).mean(-1, keepdim=True)
    return dx, dz, gwm, m


def replay(S, qr, kr, v, beta, alpha, t0, t1, keep=True):
    """The backward's forward replay of tokens t0..t1-1 from the state before t0, with the forward's own step(): the
    states are bit-identical to the forward's. Returns the per-token (Sp, p, delta) (empty when not keep) and the state
    after token t1-1."""
    buf = []
    for t in range(t0, t1):
        S, _, Sp, p, d = step(S, qr[:, t], kr[:, t], v[:, t], beta[:, t], alpha[:, t], out=False)
        if keep:
            buf.append((Sp, p, d))
    return buf, S


def recur_bwd(dO, pre, ck, cfg, C, Cr=None, cols=None):
    """Backward of the recurrence, from the end. dS is the gradient at S_t from the later tokens.
    C: interval of the stored checkpoints ck. Cr (divides C; default C): replay segment. Inside a stored segment the
    states at multiples of Cr are regenerated first (a forward without output), then each replay segment, last first,
    is replayed from its start state (keeping the decayed states Sp_t, p_t, delta_t) and walked backwards.
    cols: width of the state's column blocks (default all dv). The recursion of dS, the replay, dv and the gradient at
    the initial state are separable by column; dq, dk, dg and dbeta sum over the columns, so each block writes partial
    sums and the partials are added in block order (fixed, so the result does not depend on scheduling).
    Returns the gradients at the repeated, scaled, normalized q and at the repeated normalized k ([B,T,hv,dk]), v,
    beta, g, and at the initial state."""
    Cr = Cr or C
    assert C % Cr == 0
    qr, kr, v, beta, alpha = rep_heads(pre, cfg)
    T = v.shape[1]
    cols = cols or cfg.dv
    dv, dh0, parts = torch.zeros_like(v), torch.zeros_like(ck[0]), []
    for j0 in range(0, cfg.dv, cols):
        j1 = min(cfg.dv, j0 + cols)
        vb, dOb, ckb = v[..., j0:j1], dO[..., j0:j1], ck[..., j0:j1]
        dS = torch.zeros_like(ckb[0])
        dq, dk = torch.zeros_like(qr), torch.zeros_like(kr)
        dbeta, dg = torch.zeros_like(beta), torch.zeros_like(beta)
        for s in reversed(range(ckb.shape[0])):
            t0, t1 = s * C, min(T, s * C + C)
            starts = list(range(t0, t1, Cr))
            sub = {t0: ckb[s]}
            for r0, r1 in zip(starts[:-1], starts[1:]):  # regenerate the replay segments' start states
                sub[r1] = replay(sub[r0], qr, kr, vb, beta, alpha, r0, r1, keep=False)[1]
            for r0 in reversed(starts):
                r1 = min(t1, r0 + Cr)
                buf = replay(sub[r0], qr, kr, vb, beta, alpha, r0, r1)[0]
                for t in reversed(range(r0, r1)):
                    Sp, p, d = buf[t - r0]
                    q, k, w = qr[:, t], kr[:, t], dOb[:, t]
                    bt, al = beta[:, t, :, None], alpha[:, t, :, None, None]
                    u = torch.einsum("bhij,bhi->bhj", dS, k) + (q * k).sum(-1, keepdim=True) * w  # dS_t^T k (d delta)
                    Spw = torch.einsum("bhij,bhj->bhi", Sp, w)
                    Spu = torch.einsum("bhij,bhj->bhi", Sp, u)
                    dq[:, t] = Spw + k * (d * w).sum(-1, keepdim=True)  # = S_t dO_t
                    dk[:, t] = torch.einsum("bhij,bhj->bhi", dS, d) + q * (w * d).sum(-1, keepdim=True) - bt * Spu
                    dg[:, t] = (dS * Sp).sum((-2, -1)) + (q * Spw).sum(-1) - bt[..., 0] * (u * p).sum(-1)  # <dSp,Sp>
                    dv[:, t, :, j0:j1] = bt * u
                    dbeta[:, t] = (u * (vb[:, t] - p)).sum(-1)
                    dS = al * (dS + q[..., :, None] * w[..., None, :]
                               - (bt[..., None] * k[..., :, None]) * u[..., None, :])
        parts.append((dq, dk, dbeta, dg))
        dh0[..., j0:j1] = dS
    tot = list(parts[0])
    for pt in parts[1:]:  # block order
        tot = [x + y for x, y in zip(tot, pt)]
    dq, dk, dbeta, dg = tot
    return dq, dk, dv, dbeta, dg, dh0


def prep_bwd(dqr, dkr, dv, dbeta, dg, pre, P, cfg):
    """Through head repetition, q scale, l2norm, SiLU, the causal conv, sigmoid and softplus. Also returns du (the
    gradient at the conv output) for the frozen conv weight's gradient."""
    B, T = dv.shape[:2]
    K = cfg.kernel
    dqs = dqr.reshape(B, T, cfg.hk, cfg.rep, cfg.dk).sum(3)
    dkn = dkr.reshape(B, T, cfg.hk, cfg.rep, cfg.dk).sum(3)
    q, k, rq, rk = pre["q"], pre["k"], pre["rq"], pre["rk"]
    dqh = dqs * cfg.dk ** -0.5
    dq = rq * dqh - rq ** 3 * (q * dqh).sum(-1, keepdim=True) * q
    dk = rk * dkn - rk ** 3 * (k * dkn).sum(-1, keepdim=True) * k
    dy = torch.cat([dq.reshape(B, T, cfg.kd), dk.reshape(B, T, cfg.kd), dv.reshape(B, T, cfg.vd)], -1)
    u = pre["u"]
    sg = torch.sigmoid(u)
    du = dy * (sg * (1 + u * (1 - sg)))
    w = pre["w"]
    dxp = du.new_zeros(B, T + K - 1, cfg.cd)
    for i in range(K):
        dxp[:, i:i + T] += du * w[:, i]
    beta, sp = pre["beta"], pre["sp"]
    db = dbeta * beta * (1 - beta)
    dsp = torch.where(sp > 20, torch.ones_like(sp), torch.sigmoid(sp))  # F.softplus: threshold 20, linear above
    da = dg * (-P["A_log"].to(sp.dtype).exp()) * dsp
    return dxp[:, K - 1:], db, da, dxp[:, :K - 1], du


def gdn_backward(dout, qkv, z, b, a, P, o_pre, ck, cfg, C=16, wd=F64, h0=None, hist=None, Cr=None, cols=None,
                 frozen=False):
    """Hand backward from the saved (inputs, o_pre, checkpoints). Returns a dict of gradients at qkv, z, b, a (in their
    dtypes), and at the initial state and the conv history (working dtype; the training op does not need them).
    Cr, cols: replay segment and column blocks of recur_bwd. frozen: also the gradients at the frozen parameters
    (working dtype), with the formulas of GDN_FUSED.md 4.6; the op does not compute them."""
    io = qkv.dtype
    B, T = qkv.shape[:2]
    assert o_pre.numel() > 0 and ck.numel() > 0, "backward without saved o_pre / checkpoints (forward ran with save=False)"
    pre = prep_fwd(qkv, b, a, P, cfg, wd, hist)
    dO, dz, gwm, m = norm_bwd(dout, o_pre, z, P["norm_w"], cfg, wd, io)
    dqr, dkr, dv, dbeta, dg, dh0 = recur_bwd(dO, pre, ck, cfg, C, Cr, cols)
    dqkv, db, da, dhist, du = prep_bwd(dqr, dkr, dv, dbeta, dg, pre, P, cfg)
    res = dict(qkv=dqkv.to(qkv.dtype), z=dz.reshape(B, T, cfg.vd).to(z.dtype), b=db.to(b.dtype), a=da.to(a.dtype),
               h0=dh0, hist=dhist)
    if frozen:
        xp = pre["xp"]
        res["conv_w"] = torch.stack([(du * xp[:, i:i + T]).sum((0, 1)) for i in range(cfg.kernel)], 1)  # [cd, K]
        res["A_log"] = (dg * pre["g"]).sum((0, 1))  # d g / d A_log = g
        res["dt_bias"] = da.sum((0, 1))  # d g / d dt_bias = d g / d a
        res["norm_w"] = (gwm * m).sum((0, 1, 2))  # wm = w * m: sum of dout * silu(z) * m
    return res


TRACE = []  # (save, grad mode inside forward) of each GDN.forward while tracing is on (tests)
TRACING = [False]


class GDN(torch.autograd.Function):
    """The reference as an autograd node (what the C++ op's Python wrapper does): forward saves the inputs, o_pre and
    the checkpoints; backward is gdn_backward. Runs with autocast off whatever the caller has.
    save comes from the caller (gdn() below): inside Function.forward grad mode is always off, so the wrapper decides
    before apply. With save False, o_pre and the checkpoints are saved as empty tensors, so the number of saved tensors
    does not depend on it."""

    @staticmethod
    def forward(ctx, qkv, z, b, a, conv_w, A_log, dt_bias, norm_w, h0, hist, cfg, C, wd, save, bopts):
        if TRACING[0]:
            TRACE.append({"save": save, "grad_enabled_inside_forward": torch.is_grad_enabled()})
        with torch.autocast("cpu", enabled=False):
            P = dict(conv_w=conv_w, A_log=A_log, dt_bias=dt_bias, norm_w=norm_w)
            out, o_pre, ck, _ = gdn_forward(qkv, z, b, a, P, cfg, C, wd, h0, hist, save)
        ctx.save_for_backward(qkv, z, b, a, conv_w, A_log, dt_bias, norm_w, h0, hist, o_pre, ck)
        ctx.meta = (cfg, C, wd, bopts or {})
        return out

    @staticmethod
    def backward(ctx, dout):
        qkv, z, b, a, conv_w, A_log, dt_bias, norm_w, h0, hist, o_pre, ck = ctx.saved_tensors
        cfg, C, wd, bopts = ctx.meta
        with torch.autocast("cpu", enabled=False):
            P = dict(conv_w=conv_w, A_log=A_log, dt_bias=dt_bias, norm_w=norm_w)
            g = gdn_backward(dout, qkv, z, b, a, P, o_pre, ck, cfg, C, wd, h0, hist, **bopts)
        n = ctx.needs_input_grad
        return (g["qkv"], g["z"], g["b"], g["a"], None, None, None, None,
                g["h0"].to(h0.dtype) if n[8] else None, g["hist"].to(hist.dtype) if n[9] else None,
                None, None, None, None, None)


def gdn(qkv, z, b, a, P, cfg, C=16, wd=F32, h0=None, hist=None, Cr=None, cols=None):
    """The Python wrapper of the op: decides whether to save for backward (grad mode on and some input needs a
    gradient; under non-reentrant checkpointing both passes say yes), then applies the autograd node."""
    save = torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in (qkv, z, b, a, h0, hist))
    bopts = {k: v for k, v in (("Cr", Cr), ("cols", cols)) if v is not None}
    return GDN.apply(qkv, z, b, a, P["conv_w"], P["A_log"], P["dt_bias"], P["norm_w"], h0, hist, cfg, C, wd, save,
                     bopts)


# ------------------------------------------------------------------------------------ transformers' fallback harness
def _mq():
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
    return mq


def trainer_fast_conv(hidden_states, weight, bias=None, activation=None, wd=F32, **kwargs):
    """train_personal.py's --fast-conv causal_conv1d_fn, verbatim except .float() -> .to(wd)."""
    from transformers.activations import ACT2FN
    k, n = weight.shape[-1], hidden_states.shape[-1]
    x, w = F.pad(hidden_states.to(wd), (k - 1, 0)), weight.to(wd)
    out = x[:, :, :n] * w[:, :1]
    for i in range(1, k):
        out = out + x[:, :, i:i + n] * w[:, i:i + 1]
    if bias is not None:
        out = out + bias.to(wd)[:, None]
    if activation is not None:
        out = ACT2FN[activation](out)
    return out.to(hidden_states.dtype)


def install_fast_conv():
    """What the trainer's --fast-conv does to transformers."""
    _mq().causal_conv1d_fn = lambda *a, **kw: trainer_fast_conv(*a, **kw)


_SRC = {}


def hf_fn(name, wd):
    """A transformers torch fallback function with its hard-coded torch.float32 replaced by wd (identity for fp32): the
    fallback computes in fp32 whatever its inputs are, so the fp64 tests need this copy."""
    if (name, wd) not in _SRC:
        mq = _mq()
        fn = getattr(mq, name)
        fn = getattr(fn, "__wrapped__", fn)
        src = textwrap.dedent(inspect.getsource(fn))
        src = "\n".join(l for l in src.splitlines() if not l.startswith("@"))
        assert "torch.float32" in src
        ns = dict(mq.__dict__)
        ns["_WD"] = wd
        exec(compile(src.replace("torch.float32", "_WD"), f"<{name}:{wd}>", "exec"), ns)
        _SRC[(name, wd)] = ns[fn.__name__]
    return _SRC[(name, wd)]


def hf_norm(hs, gate, weight, eps, wd):
    """Qwen3_5RMSNormGated.forward with torch.float32 -> wd."""
    input_dtype = hs.dtype
    h = hs.to(wd)
    variance = h.pow(2).mean(-1, keepdim=True)
    h = h * torch.rsqrt(variance + eps)
    h = weight * h.to(input_dtype)
    h = h * F.silu(gate.to(wd))
    return h.to(input_dtype)


def hf_block(qkv, z, b, a, P, cfg, wd=F32):
    """Qwen3_5GatedDeltaNet.forward between the projections and out_proj (no cache, the trainer's fast conv), with
    every hard-coded fp32 replaced by wd. With wd = fp32 it is the module's own computation (test_module checks that
    bit for bit, with and without autocast)."""
    B, T, _ = qkv.shape
    mixed = trainer_fast_conv(qkv.transpose(1, 2), P["conv_w"], None, "silu", wd).transpose(1, 2)
    q, k, v = torch.split(mixed, [cfg.kd, cfg.kd, cfg.vd], dim=-1)
    q, k = q.reshape(B, T, -1, cfg.dk), k.reshape(B, T, -1, cfg.dk)
    v = v.reshape(B, T, -1, cfg.dv)
    beta = b.sigmoid()
    g = -P["A_log"].to(wd).exp() * F.softplus(a.to(wd) + P["dt_bias"])
    if cfg.rep > 1:
        q, k = q.repeat_interleave(cfg.rep, dim=2), k.repeat_interleave(cfg.rep, dim=2)
    core, _ = hf_fn("torch_chunk_gated_delta_rule", wd)(q, k, v, g=g, beta=beta, initial_state=None,
                                                         output_final_state=False, use_qk_l2norm_in_kernel=True)
    core = hf_norm(core.reshape(-1, cfg.dv), z.reshape(-1, cfg.dv), P["norm_w"], cfg.eps, wd)
    return core.reshape(B, T, -1)


class Const(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.t = None

    def forward(self, x):
        return self.t


_MOD = {}


def module_block(qkv, z, b, a, P, tc, autocast):
    """The real Qwen3_5GatedDeltaNet module (projections stubbed to return the given tensors, out_proj = identity),
    run as the model runs it; under torch.autocast('cpu', bf16) when autocast (the trainer: bf16=True on CPU)."""
    mq = _mq()
    key = id(tc)
    if key not in _MOD:
        with torch.device("meta"):
            m = mq.Qwen3_5GatedDeltaNet(tc, 0)
        m.in_proj_qkv, m.in_proj_z, m.in_proj_b, m.in_proj_a = Const(), Const(), Const(), Const()
        m.out_proj = torch.nn.Identity()
        _MOD[key] = m
    m = _MOD[key]
    m.conv1d.weight = torch.nn.Parameter(P["conv_w"].unsqueeze(1), requires_grad=False)
    m.A_log = torch.nn.Parameter(P["A_log"], requires_grad=False)
    m.dt_bias = torch.nn.Parameter(P["dt_bias"], requires_grad=False)
    m.norm.weight = torch.nn.Parameter(P["norm_w"], requires_grad=False)
    m.in_proj_qkv.t, m.in_proj_z.t, m.in_proj_b.t, m.in_proj_a.t = qkv, z, b, a
    hs = torch.zeros(qkv.shape[0], qkv.shape[1], tc.hidden_size, dtype=qkv.dtype)
    with torch.autocast("cpu", dtype=BF16, enabled=autocast):
        return m(hs)


STATS = {"fused": 0, "fallback": 0}  # calls of the patched forward (install_fused), reset by the caller


def install_fused(C=16, wd=F32, strict=False):
    """The integration the C++ op will use: Qwen3_5GatedDeltaNet.forward replaced by projections -> fused op ->
    out_proj (PEFT's LoRA wrappers sit inside the projections, so they are kept). Cached calls (inference, the
    --detach-prompt prefix) keep the original forward until the cached path is wired; every call is counted in STATS
    so a run can log how many took the fallback, and strict raises on a fallback in train mode (a training run with
    --fused-gdn and no --detach-prompt must have none). Returns the original forward."""
    mq = _mq()
    orig = mq.Qwen3_5GatedDeltaNet.forward

    def forward(self, hidden_states, cache_params=None, attention_mask=None, **kwargs):
        if cache_params is not None:
            STATS["fallback"] += 1
            if strict and self.training:
                raise RuntimeError("fused GDN: cached call in train mode would take the Python fallback")
            return orig(self, hidden_states, cache_params=cache_params, attention_mask=attention_mask, **kwargs)
        STATS["fused"] += 1
        hs = mq.apply_mask_to_padding_states(hidden_states, attention_mask)
        cfg = Cfg(self.num_k_heads, self.num_v_heads, self.head_k_dim, self.head_v_dim, self.conv_kernel_size,
                  self.layer_norm_epsilon)
        P = dict(conv_w=self.conv1d.weight.squeeze(1), A_log=self.A_log, dt_bias=self.dt_bias, norm_w=self.norm.weight)
        o = gdn(self.in_proj_qkv(hs), self.in_proj_z(hs), self.in_proj_b(hs), self.in_proj_a(hs), P, cfg, C, wd)
        return self.out_proj(o)

    mq.Qwen3_5GatedDeltaNet.forward = forward
    return orig


# ----------------------------------------------------------------------------------------------------------- metrics
def err(x, ref):
    """Relative L2 error of x against ref (the check_aprime.py metric: ||x - ref|| / ||ref||), max abs error relative
    to max |ref|, and cosine."""
    x, ref = x.detach().double().flatten(), ref.detach().double().flatten()
    nr = float(ref.norm())
    return {"rel": float((x - ref).norm()) / max(nr, 1e-300),
            "maxrel": float((x - ref).abs().max()) / max(float(ref.abs().max()), 1e-300),
            "cos": float(x @ ref) / max(float(x.norm()) * nr, 1e-300)}


def gerr(gs, refs, keys=("qkv", "z", "b", "a")):
    """Per-input and combined gradient errors (combined = sqrt(sum ||g - ref||^2 / sum ||ref||^2) over the inputs,
    as check_aprime.py sums over modules)."""
    out, num, den = {}, 0.0, 0.0
    for k in keys:
        out[k] = err(gs[k], refs[k])["rel"]
        num += float((gs[k].double() - refs[k].double()).pow(2).sum())
        den += float(refs[k].double().pow(2).sum())
    out["all"] = (num / max(den, 1e-300)) ** 0.5
    return out


def fmt(e):
    return {k: (float(f"{v:.3e}") if isinstance(v, float) else v) for k, v in e.items()}


# ------------------------------------------------------------------------------------------------------------ inputs
def rand_params(cfg, gen, wd=F64):
    return dict(conv_w=(torch.randn(cfg.cd, cfg.kernel, generator=gen) * 0.5).to(wd),
                A_log=torch.empty(cfg.hv).uniform_(0.01, 2.0, generator=gen).log().to(wd),
                dt_bias=torch.empty(cfg.hv).uniform_(-6, 6, generator=gen).to(wd),
                norm_w=(1 + 0.1 * torch.randn(cfg.dv, generator=gen)).to(wd))


def rand_inputs(cfg, T, gen, stats=None, wd=F64, B=1):
    """Gaussian inputs: standard (stats None) or per-channel mean/std of real activations ("real-scale")."""
    def g(n, key, scale):
        x = torch.randn(B, T, n, generator=gen, dtype=F64)
        if stats is None:
            return (x * scale).to(wd)
        m, s = stats[key]
        return (m.double() + s.double() * x).to(wd)
    return g(cfg.cd, "qkv", 1.0), g(cfg.vd, "z", 1.0), g(cfg.hv, "b", 2.0), g(cfg.hv, "a", 2.0)


def real_layer(R, L):
    d = R["layers"][L]
    P = {k: d[k] for k in ("conv_w", "A_log", "dt_bias", "norm_w")}
    X = {k: d[k] for k in ("qkv", "z", "b", "a", "out", "dout")}
    return P, X


def sl(X, T):
    return {k: v[:, :T].contiguous() for k, v in X.items()}


def p64(P):
    return {k: v.double() for k, v in P.items()}


def leaf(*xs):
    return [x.detach().clone().requires_grad_(True) for x in xs]


# ------------------------------------------------------------------------------------------------------------- tests
class Rep:
    def __init__(self):
        self.rows, self.fails = [], []

    def add(self, name, ok, **kw):
        row = {"test": name, "ok": bool(ok), **kw}
        self.rows.append(row)
        if not ok:
            self.fails.append(name)
        print(("PASS " if ok else "FAIL ") + json.dumps(row, default=str), flush=True)


def autograd_grads(fn, xs, dout):
    xs = leaf(*xs)
    out = fn(*xs)
    out.backward(dout)
    return dict(zip(("qkv", "z", "b", "a"), [x.grad for x in xs])), out.detach()


def test_gradcheck(rep):
    """torch.autograd.gradcheck of the hand backward (fp64, small sizes; segment boundaries inside the sequence)."""
    gen = torch.Generator().manual_seed(1)
    for cfg in (Cfg(2, 4, 4, 3), Cfg(2, 2, 3, 5)):
        P = rand_params(cfg, gen)
        for T in (1, 5, 9):
            for with_state in (False, True):
                qkv, z, b, a = rand_inputs(cfg, T, gen)
                xs = leaf(qkv, z, b, a)
                h0 = hist = None
                if with_state:
                    h0, hist = leaf(torch.randn(1, cfg.hv, cfg.dk, cfg.dv, generator=gen, dtype=F64) * 0.3,
                                    torch.randn(1, cfg.kernel - 1, cfg.cd, generator=gen, dtype=F64))
                f = lambda q_, z_, b_, a_, h_=None, c_=None: gdn(q_, z_, b_, a_, P, cfg, 4, F64, h_, c_)
                args = tuple(xs) + ((h0, hist) if with_state else ())
                t0 = time.time()
                ok = torch.autograd.gradcheck(f, args, eps=1e-6, atol=1e-6, rtol=1e-5, raise_exception=False)
                rep.add("gradcheck", ok, cfg=repr(cfg), T=T, h0_hist=with_state, sec=round(time.time() - t0, 1))
    cfg = Cfg(2, 4, 4, 3)  # stored every 4, replayed in segments of 2, state in column blocks of 2
    P = rand_params(cfg, gen)
    xs = leaf(*rand_inputs(cfg, 9, gen))
    h0, hist = leaf(torch.randn(1, cfg.hv, cfg.dk, cfg.dv, generator=gen, dtype=F64) * 0.3,
                    torch.randn(1, cfg.kernel - 1, cfg.cd, generator=gen, dtype=F64))
    f = lambda q_, z_, b_, a_, h_, c_: gdn(q_, z_, b_, a_, P, cfg, 4, F64, h_, c_, Cr=2, cols=2)
    ok = torch.autograd.gradcheck(f, tuple(xs) + (h0, hist), eps=1e-6, atol=1e-6, rtol=1e-5, raise_exception=False)
    rep.add("gradcheck", ok, cfg=repr(cfg), T=9, h0_hist=True, C=4, Cr=2, cols=2)


def test_core_state(rep):
    """Recurrence core with a nonzero initial state against transformers' chunked and recurrent fallbacks (fp64)."""
    gen = torch.Generator().manual_seed(2)
    cfg = Cfg(4, 4, 16, 8)
    for T in (1, 17, 64, 100):
        q = torch.randn(1, T, 4, 16, generator=gen, dtype=F64)
        k = torch.randn(1, T, 4, 16, generator=gen, dtype=F64)
        v = torch.randn(1, T, 4, 8, generator=gen, dtype=F64)
        beta = torch.rand(1, T, 4, generator=gen, dtype=F64)
        g = -torch.rand(1, T, 4, generator=gen, dtype=F64) * 3
        h0 = torch.randn(1, 4, 16, 8, generator=gen, dtype=F64)
        kw = dict(g=g, beta=beta, initial_state=h0, output_final_state=True, use_qk_l2norm_in_kernel=True)
        oc, sc = hf_fn("torch_chunk_gated_delta_rule", F64)(q, k, v, **kw)
        orr, sr = hf_fn("torch_recurrent_gated_delta_rule", F64)(q, k, v, **kw)
        rq = torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6)
        rk = torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
        pre = dict(qs=q * rq * 16 ** -0.5, kn=k * rk, v=v, beta=beta, g=g)
        o, _, S = recur_fwd(pre, cfg, 16, h0)
        e = [err(o, oc)["maxrel"], err(S, sc)["maxrel"], err(o, orr)["maxrel"], err(S, sr)["maxrel"]]
        rep.add("core_with_h0", max(e) < 1e-12, T=T, o_vs_chunk=e[0], S_vs_chunk=e[1], o_vs_recurrent=e[2],
                S_vs_recurrent=e[3])


def test_hist(rep):
    """Conv history (the cached path: conv over [last K-1 inputs, new inputs]) equals the conv over the concatenated
    sequence, last T outputs."""
    gen = torch.Generator().manual_seed(3)
    cfg = Cfg(2, 4, 8, 8)
    P = rand_params(cfg, gen)
    qkv, z, b, a = rand_inputs(cfg, 30, gen)
    full = prep_fwd(qkv, b, a, P, cfg, F64)
    part = prep_fwd(qkv[:, 20:], b[:, 20:], a[:, 20:], P, cfg, F64, hist=qkv[:, 17:20])
    rep.add("conv_hist", torch.equal(full["u"][:, 20:], part["u"]))


def test_module(rep, cfg, tc, P, X, lengths, tag):
    """hf_block(fp32) is the module's computation, bit for bit, with and without autocast (bf16 io)."""
    for T in lengths:
        x = sl(X, T)
        for ac in (False, True):
            with torch.no_grad():
                ref = module_block(x["qkv"], x["z"], x["b"], x["a"], P, tc, ac)
                with torch.autocast("cpu", dtype=BF16, enabled=ac):
                    hb = hf_block(x["qkv"], x["z"], x["b"], x["a"], P, cfg, F32)
            rep.add("module_eq_hf_block", torch.equal(ref, hb), inputs=tag, T=T, autocast=ac)
    if "out" in X:  # the full model's GDN output on the whole sample (autocast) is reproduced exactly
        with torch.no_grad():
            ref = module_block(X["qkv"], X["z"], X["b"], X["a"], P, tc, True)
        rep.add("module_eq_captured", torch.equal(ref, X["out"]), inputs=tag, T=X["qkv"].shape[1],
                **fmt(err(ref, X["out"])))


def test_fwd(rep, cfg, P, xs, T, tag):
    """Forward equality: fp64 (hand recurrent vs transformers' chunked fallback in fp64) and fp32."""
    qkv, z, b, a = xs
    P64 = p64(P)
    with torch.no_grad():
        x64 = [t.double() for t in xs]
        r64 = gdn_forward(*x64, P64, cfg, 16, F64)[0]
        h64 = hf_block(*x64, P64, cfg, F64)
        e = err(r64, h64)
        rep.add("fwd_fp64_vs_hf", e["maxrel"] < 1e-12, inputs=tag, T=T, **fmt(e))
        P32 = {k: v.float() for k, v in P.items()}
        x32 = [t.float() for t in xs]
        r32 = gdn_forward(*x32, P32, cfg, 16, F32)[0]
        h32 = hf_block(*x32, P32, cfg, F32)
        e1, e2, e3 = err(r32, h32), err(r32, h64), err(h32, h64)
        rep.add("fwd_fp32_vs_hf", e1["rel"] < 1e-4, inputs=tag, T=T, ref_vs_hf=fmt(e1), ref_vs_fp64=fmt(e2),
                hf_vs_fp64=fmt(e3))


def test_bwd(rep, cfg, P, xs, dout, T, tag, autograd_a=True):
    """Hand backward (fp64) vs autograd of the recurrent forward (a) and of transformers' fallback in fp64; the
    checkpoint interval must not change a bit."""
    P64 = p64(P)
    x64 = [t.double() for t in xs]
    d64 = dout.double()
    t0 = time.time()
    hand = {}
    for C, Cr in ((16, None), (64, None), (1 if T <= 100 else 16, None), (64, 16)):
        hand[f"{C}/{Cr or C}"] = autograd_grads(
            lambda q_, z_, b_, a_: gdn(q_, z_, b_, a_, P64, cfg, C, F64, Cr=Cr), x64, d64)[0]
    t_hand = time.time() - t0
    h16 = hand["16/16"]
    same = all(torch.equal(h16[k], hc[k]) for hc in hand.values() for k in h16)
    rep.add("bwd_ckpt_interval_bitwise", same, inputs=tag, T=T, stored_over_replay=list(hand))
    cols = (cfg.dv + 1) // 2
    hcol = autograd_grads(lambda q_, z_, b_, a_: gdn(q_, z_, b_, a_, P64, cfg, 16, F64, cols=cols), x64, d64)[0]
    e = gerr(hcol, h16)
    rep.add("bwd_column_blocks", max(e.values()) < 1e-12, inputs=tag, T=T, cols=cols, rel=fmt(e))
    hand[16] = h16
    t0 = time.time()
    g_hf = autograd_grads(lambda q_, z_, b_, a_: hf_block(q_, z_, b_, a_, P64, cfg, F64), x64, d64)[0]
    e = gerr(hand[16], g_hf)
    rep.add("bwd_hand_vs_autograd_hf_fp64", e["all"] < 1e-10, inputs=tag, T=T, rel=fmt(e),
            sec_hand3=round(t_hand, 1), sec_hf=round(time.time() - t0, 1))
    if autograd_a:
        t0 = time.time()
        g_a = autograd_grads(lambda q_, z_, b_, a_: gdn_forward(q_, z_, b_, a_, P64, cfg, 16, F64)[0], x64, d64)[0]
        e = gerr(hand[16], g_a)
        rep.add("bwd_hand_vs_autograd_recurrent_fp64", e["all"] < 1e-11, inputs=tag, T=T, rel=fmt(e),
                sec=round(time.time() - t0, 1))


def test_trainer_dtype(rep, cfg, tc, P, X, T, tag):
    """bf16 io as the trainer sees it. Forward: the op's function (fp32 inside, rounding where transformers rounds)
    against the module without autocast (same roundings, fp32 inside) and with autocast (what the trainer runs today:
    the fallback's matmuls in bf16); everything against the fp64 evaluation of the same bf16 input values. Backward:
    gradient errors of each against the fp64 hand backward (no rounding)."""
    x = sl(X, T)
    xs = [x[k] for k in ("qkv", "z", "b", "a")]
    dout = x["dout"]
    P64 = p64(P)
    x64 = [t.double() for t in xs]
    truth_g, truth = autograd_grads(lambda q_, z_, b_, a_: gdn(q_, z_, b_, a_, P64, cfg, 16, F64), x64, dout.double())
    with torch.no_grad():
        ideal = gdn_forward(*xs, P, cfg, 16, F64)[0]  # bf16 roundings, exact inside
    op_g, op = autograd_grads(lambda q_, z_, b_, a_: gdn(q_, z_, b_, a_, P, cfg, 16, F32), xs, dout)
    na_g, na = autograd_grads(lambda q_, z_, b_, a_: module_block(q_, z_, b_, a_, P, tc, False), xs, dout)
    ac_g, ac = autograd_grads(lambda q_, z_, b_, a_: module_block(q_, z_, b_, a_, P, tc, True), xs, dout)
    P32 = {k: v.float() for k, v in P.items()}
    f32_g, f32 = autograd_grads(lambda q_, z_, b_, a_: module_block(q_, z_, b_, a_, P32, tc, False),
                                [t.float() for t in xs], dout.float())
    eq = (op == na)
    ulp = ((op.float() - na.float()).abs() / na.float().abs().clamp_min(1e-30)).max()
    fwd = {"op_vs_hf_noautocast": {"bitwise_equal_frac": round(float(eq.double().mean()), 6),
                                   "max_rel_diff": float(ulp), **fmt(err(op, na))},
           "vs_fp64": {"op(fp32 inside)": fmt(err(op, truth)), "hf_noautocast": fmt(err(na, truth)),
                       "hf_autocast(trainer today)": fmt(err(ac, truth)), "hf_fp32_model": fmt(err(f32, truth)),
                       "fp64_inside_bf16_io": fmt(err(ideal, truth))},
           "vs_fp64_inside_bf16_io": {"op": fmt(err(op, ideal)), "hf_noautocast": fmt(err(na, ideal)),
                                      "hf_autocast": fmt(err(ac, ideal))}}
    grads = {"op(fp32 inside)": fmt(gerr(op_g, truth_g)), "hf_noautocast": fmt(gerr(na_g, truth_g)),
             "hf_autocast(trainer today)": fmt(gerr(ac_g, truth_g)), "hf_fp32_model": fmt(gerr(f32_g, truth_g)),
             "op_vs_hf_autocast": fmt(gerr(op_g, ac_g))}
    ok = gerr(op_g, truth_g)["all"] <= 1.05 * gerr(ac_g, truth_g)["all"] and err(op, truth)["rel"] <= 1.05 * err(
        ac, truth)["rel"]
    rep.add("trainer_dtype", ok, inputs=tag, T=T, fwd=fwd, grad_rel_err_vs_fp64=grads)


def test_wrapper_save(rep):
    """The wrapper decides save before apply (grad mode is always off inside Function.forward, so deciding there would
    never save). Grad on: saves; no_grad, or no input needing a gradient: saves nothing (empty tensors, same count);
    non-reentrant checkpointing (determinism check on): both passes save and the gradients are bit-identical."""
    gen = torch.Generator().manual_seed(11)
    cfg = Cfg(2, 4, 4, 3)
    P = rand_params(cfg, gen)
    xs = rand_inputs(cfg, 9, gen)
    dout = torch.randn(1, 9, cfg.vd, generator=gen, dtype=F64)
    f = lambda q_, z_, b_, a_: gdn(q_, z_, b_, a_, P, cfg, 4, F64)
    traces = {}
    TRACING[0] = True
    try:
        TRACE.clear()
        g_plain, out_plain = autograd_grads(f, xs, dout)
        traces["grad_on"] = list(TRACE)
        TRACE.clear()
        with torch.no_grad():
            out_ng = f(*leaf(*xs))
        traces["no_grad"] = list(TRACE)
        TRACE.clear()
        f(*xs)
        traces["no_input_requires_grad"] = list(TRACE)
        TRACE.clear()
        g_ck, _ = autograd_grads(lambda *x: torch.utils.checkpoint.checkpoint(f, *x, use_reentrant=False), xs, dout)
        traces["checkpoint_non_reentrant"] = list(TRACE)
    finally:
        TRACING[0] = False
    ok = (traces["grad_on"] == [{"save": True, "grad_enabled_inside_forward": False}]
          and [r["save"] for r in traces["no_grad"]] == [False] and out_ng.grad_fn is None
          and [r["save"] for r in traces["no_input_requires_grad"]] == [False]
          and [r["save"] for r in traces["checkpoint_non_reentrant"]] == [True, True]
          and torch.equal(out_ng, out_plain) and all(torch.equal(g_plain[k], g_ck[k]) for k in g_plain))
    rep.add("wrapper_save", ok, **traces)


def strong_params(cfg, gen):
    """Strong decays: dt_bias ~ 20 (a + dt_bias straddles softplus's threshold), A = 1.85: g ~ -37 +- 8."""
    P = rand_params(cfg, gen)
    P["dt_bias"] = 20 + 0.5 * torch.randn(cfg.hv, generator=gen, dtype=F64)
    P["A_log"] = torch.full((cfg.hv,), math.log(1.85), dtype=F64)
    return P


def test_strong_decay(rep):
    """Strong decays (alpha down to ~1e-20) and saturated beta. The a-gradient is then tiny (1e-14 .. 1e-19).
    Oracle: autograd of the recurrent forward (a), per input. Autograd of transformers' chunked fallback has an absolute
    error floor there (cancellation), so against it the a-gradient is checked with an absolute tolerance scaled by the
    largest gradient of the four inputs; the other inputs with the usual relative bound."""
    gen = torch.Generator().manual_seed(12)
    for cfg in (Cfg(2, 4, 4, 3), Cfg(2, 2, 3, 5), Cfg(4, 8, 8, 8)):
        P = strong_params(cfg, gen)
        for T in (3, 17, 65):
            qkv, z, b, a = rand_inputs(cfg, T, gen)
            b = b * 3
            xs = [qkv, z, b, a]
            dout = torch.randn(1, T, cfg.vd, generator=gen, dtype=F64)
            hand = autograd_grads(lambda q_, z_, b_, a_: gdn(q_, z_, b_, a_, P, cfg, 4, F64), xs, dout)[0]
            rec = autograd_grads(lambda q_, z_, b_, a_: gdn_forward(q_, z_, b_, a_, P, cfg, 4, F64)[0], xs, dout)[0]
            hf = autograd_grads(lambda q_, z_, b_, a_: hf_block(q_, z_, b_, a_, P, cfg, F64), xs, dout)[0]
            e_rec = {k: err(hand[k], rec[k])["rel"] for k in hand}
            e_hf = {k: err(hand[k], hf[k])["rel"] for k in hand}
            scale = max(float(g.abs().max()) for g in hf.values())
            a_abs = float((hand["a"] - hf["a"]).abs().max()) / scale
            g = -P["A_log"].exp() * F.softplus(a + P["dt_bias"])
            ok = max(e_rec.values()) < 1e-12 and max(e_hf[k] for k in ("qkv", "z", "b")) < 1e-11 and a_abs < 1e-13
            rep.add("bwd_strong_decay", ok, cfg=repr(cfg), T=T, g_min=round(float(g.min()), 1),
                    frac_sp_gt20=round(float((a + P["dt_bias"] > 20).double().mean()), 3),
                    a_grad_absmax=float(f"{float(hand['a'].abs().max()):.2e}"), rel_vs_recurrent_autograd=fmt(e_rec),
                    rel_vs_hf_chunk_autograd=fmt(e_hf), a_absdiff_vs_hf_over_max_grad=float(f"{a_abs:.2e}"))


def test_block_form(rep, real=None):
    """block_fwd (bs tokens per pass over the state) equals the recurrent form in fp64: bs = 1, 4, 8, 16, lengths not
    multiples of bs, nonzero initial state, normal and strong decays. On a real layer (fp32 inside) both forms are
    compared with fp64."""
    gen = torch.Generator().manual_seed(13)
    cfg = Cfg(2, 4, 16, 8)
    for strong in (False, True):
        P = strong_params(cfg, gen) if strong else rand_params(cfg, gen)
        for T in (17, 100):
            qkv, z, b, a = rand_inputs(cfg, T, gen)
            pre = prep_fwd(qkv, b, a, P, cfg, F64)
            h0 = torch.randn(1, cfg.hv, cfg.dk, cfg.dv, generator=gen, dtype=F64) * 0.3
            o_r, _, S_r = recur_fwd(pre, cfg, 16, h0)
            e = {}
            for bs in (1, 4, 8, 16):
                o_b, S_b = block_fwd(pre, cfg, bs, h0)
                e[bs] = max(err(o_b, o_r)["maxrel"], err(S_b, S_r)["maxrel"])
            rep.add("block_form_fp64", max(e.values()) < 1e-12, strong=strong, T=T, g_min=round(float(pre["g"].min()), 1),
                    maxrel_by_bs={k: float(f"{v:.2e}") for k, v in e.items()})
    if real is not None:  # same q~, k^, v, beta, g values (from the fp32 prep), recurrence in fp32 vs fp64
        cfg, P, X, T, tag = real
        x = sl(X, T)
        p32_ = prep_fwd(x["qkv"], x["b"], x["a"], P, cfg, F32)
        p64_ = {k: v.double() for k, v in p32_.items()}
        o64 = recur_fwd(p64_, cfg, 16)[0]
        e = {"recurrent": fmt(err(recur_fwd(p32_, cfg, 16)[0], o64))}
        for bs in (8, 16):
            e[f"block{bs}"] = fmt(err(block_fwd(p32_, cfg, bs)[0], o64))
        rep.add("block_form_fp32_vs_fp64", all(v["rel"] < 1e-5 for v in e.values()), inputs=tag, T=T,
                g_min=round(float(p64_["g"].min()), 1), core_output_err=e)


def test_frozen_grads(rep):
    """The frozen parameters' gradient formulas of GDN_FUSED.md 4.6 (the op does not compute them) against autograd
    of the recurrent forward, fp64; one head above softplus's threshold."""
    gen = torch.Generator().manual_seed(14)
    for cfg in (Cfg(2, 4, 4, 3), Cfg(2, 2, 3, 5)):
        P = rand_params(cfg, gen)
        P["dt_bias"][0] = 21.0
        for T in (5, 33):
            xs = rand_inputs(cfg, T, gen)
            dout = torch.randn(1, T, cfg.vd, generator=gen, dtype=F64)
            Pl = {k: v.clone().requires_grad_(True) for k, v in P.items()}
            gdn_forward(*xs, Pl, cfg, 4, F64)[0].backward(dout)
            _, o_pre, ck, _ = gdn_forward(*xs, P, cfg, 4, F64)
            hand = gdn_backward(dout, *xs, P, o_pre, ck, cfg, 4, F64, frozen=True)
            e = {k: err(hand[k], Pl[k].grad)["rel"] for k in P}
            rep.add("frozen_param_grads", max(e.values()) < 1e-12, cfg=repr(cfg), T=T, rel=fmt(e))


def test_replay_states(rep, cfg, P, X, T, tag):
    """The backward's replay lands on the forward's checkpointed states bit for bit (fp32 inside, bf16 io): replaying
    each segment from its checkpoint ends exactly on the next checkpoint (and on the final state). The C++ op must pass
    the same test (its forward and replay kernels share one step function)."""
    x = sl(X, T)
    pre = prep_fwd(x["qkv"], x["b"], x["a"], P, cfg, F32)
    qr, kr, v, beta, alpha = rep_heads(pre, cfg)
    for C in (16, 64):
        _, ck, S = recur_fwd(pre, cfg, C)
        ok = True
        for s in range(ck.shape[0]):
            end = replay(ck[s], qr, kr, v, beta, alpha, s * C, min(T, s * C + C), keep=False)[1]
            ok = ok and torch.equal(end, ck[s + 1] if s + 1 < ck.shape[0] else S)
        rep.add("replay_states_bitwise", ok, inputs=tag, T=T, C=C, segments=ck.shape[0])


def bf16_ord(x):
    """bf16 values as integers in value order (adjacent bf16 values differ by 1; +0 and -0 are both 0)."""
    i = x.to(BF16).view(torch.int16).to(torch.int32)
    return torch.where(i < 0, -(i & 0x7FFF), i)


def ulps(x, y):
    d = (bf16_ord(x) - bf16_ord(y)).abs()
    return {"bitwise": round(float((d == 0).double().mean()), 6), "le1ulp": round(float((d <= 1).double().mean()), 7),
            "max_ulp": int(d.max()), "rel": float(f"{err(x, y)['rel']:.3e}")}


def test_bf16_spread(rep, cfg, P, X, T, tag):
    """How far two correct implementations with fp32 inside and bf16 io drift apart, to set the C++ op's acceptance
    thresholds: the reference (fp32 inside) against itself with fp64 inside (same six roundings), and against itself
    with the backward split into two column blocks (other fp32 sums); bf16 ulp distances of the output and of the four
    input gradients. Also how often a 1- or 2-ulp fp32 difference in SiLU or sigmoid (another expf) flips the bf16
    rounding at points 1 and 2."""
    x = sl(X, T)
    xs = [x[k] for k in ("qkv", "z", "b", "a")]
    runs = {}
    for name, wd, cols in (("fp32", F32, None), ("fp64", F64, None), ("fp32_cols64", F32, cfg.dv // 2)):
        g, out = autograd_grads(lambda q_, z_, b_, a_: gdn(q_, z_, b_, a_, P, cfg, 16, wd, cols=cols), xs, x["dout"])
        runs[name] = (out, g)
    res = {}
    o1, g1 = runs["fp32"]
    for other in ("fp64", "fp32_cols64"):
        o2, g2 = runs[other]
        res[f"fp32_vs_{other}"] = {"out": ulps(o1, o2), **{k: ulps(g1[k], g2[k]) for k in g1}}
    pre = prep_fwd(x["qkv"], x["b"], x["a"], P, cfg, F32)
    flips = {}
    for nm, val in (("silu_point1", F.silu(pre["u"])), ("sigmoid_point2", torch.sigmoid(x["b"].float()))):
        base, f, up, dn = val.to(BF16), {}, val, val
        for k in (1, 2):
            up = torch.nextafter(up, torch.full_like(up, float("inf")))
            dn = torch.nextafter(dn, torch.full_like(dn, float("-inf")))
            f[f"{k}ulp"] = float(f"{float(((up.to(BF16) != base) | (dn.to(BF16) != base)).double().mean()):.2e}")
        flips[nm] = f
    rep.add("bf16_io_spread", res["fp32_vs_fp64"]["out"]["bitwise"] > 0.99, inputs=tag, T=T, **res,
            flip_frac_fp32_ulps=flips)


def cmd_test(a):
    torch.set_num_threads(a.threads)
    install_fast_conv()
    rep = Rep()
    lengths = [int(x) for x in a.lengths.split(",")]
    t0 = time.time()
    test_gradcheck(rep)
    test_wrapper_save(rep)
    test_core_state(rep)
    test_hist(rep)
    test_strong_decay(rep)
    test_frozen_grads(rep)
    gen = torch.Generator().manual_seed(0)
    R = torch.load(a.real) if a.real else None
    if R is not None:
        from transformers import AutoConfig
        tc = AutoConfig.from_pretrained(R["base"])
        tc = getattr(tc, "text_config", tc)
        cfg = Cfg.of(tc)
        layers = sorted(R["layers"])
    else:
        tc, cfg, layers = None, Cfg(), []
    Pr = rand_params(cfg, gen)
    for T in lengths:  # synthetic: standard Gaussian inputs, random parameters
        xs = rand_inputs(cfg, T, gen)
        dout = torch.randn(1, T, cfg.vd, generator=gen, dtype=F64)
        test_fwd(rep, cfg, Pr, xs, T, "random")
        test_bwd(rep, cfg, Pr, xs, dout, T, "random", autograd_a=True)
    for L in layers:
        P, X = real_layer(R, L)
        stats = {k: (X[k].double().mean((0, 1)), X[k].double().std((0, 1))) for k in ("qkv", "z", "b", "a")}
        test_module(rep, cfg, tc, P, X, [17, 100, min(744, X["qkv"].shape[1])], "real")
        for T in lengths if L == layers[0] else [100, lengths[-1]]:
            T = min(T, X["qkv"].shape[1])
            x = sl(X, T)
            xs = [x[k] for k in ("qkv", "z", "b", "a")]
            test_fwd(rep, cfg, P, xs, T, f"real L{L}")
            test_bwd(rep, cfg, P, xs, x["dout"], T, f"real L{L}", autograd_a=(T <= 100 or L == layers[0]))
            if L == layers[0]:  # real-scale: Gaussian with the real per-channel mean/std, real parameters
                xr = rand_inputs(cfg, T, gen, stats)
                test_bwd(rep, cfg, P, xr, torch.randn(1, T, cfg.vd, generator=gen, dtype=F64) * float(
                    x["dout"].double().std()), T, f"realscale L{L}", autograd_a=False)
        for T in (100, min(744, X["qkv"].shape[1])):
            test_trainer_dtype(rep, cfg, tc, P, X, T, f"real L{L}")
        Tl = min(744, X["qkv"].shape[1])
        test_replay_states(rep, cfg, P, X, Tl, f"real L{L}")
        test_bf16_spread(rep, cfg, P, X, Tl, f"real L{L}")
    if R is not None:
        P, X = real_layer(R, 14 if 14 in R["layers"] else layers[0])
        test_block_form(rep, (cfg, P, X, min(744, X["qkv"].shape[1]), "real L14"))
    else:
        test_block_form(rep)
    res = {"fails": rep.fails, "n": len(rep.rows), "sec": round(time.time() - t0, 1), "rows": rep.rows}
    print(f"DONE {len(rep.rows)} checks, {len(rep.fails)} failed: {rep.fails}, {res['sec']} s")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1, default=str)


# ------------------------------------------------------------------------------------------- real activations, e2e
def load_model(base, lora, dtype):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(base, dtype=dtype, attn_implementation="sdpa")
    model.enable_input_require_grads()
    model = PeftModel.from_pretrained(model, lora, is_trainable=True)
    model.eval()
    return model


def encoded(a, tok):
    sys.path.insert(0, os.path.join(HERE, "..", "..", "finetune"))
    sys.path.insert(0, os.path.join(HERE, "..", ".."))
    from train_lora import encode
    rows = [json.loads(l)["messages"] for l in open(a.data, encoding="utf-8") if l.strip()]
    return rows, encode


def cmd_capture(a):
    """Inputs (bf16 projection outputs, LoRA included), output and output gradient of some GDN layers on one real
    sample, from the bf16 model with the night's adapter under CPU autocast (eval mode: no dropout)."""
    torch.set_num_threads(a.threads)
    from transformers import AutoTokenizer
    install_fast_conv()
    mq = _mq()
    tok = AutoTokenizer.from_pretrained(a.base)
    rows, encode = encoded(a, tok)
    best = None
    for i, m in enumerate(rows[:400]):
        p, ans = encode(m, tok)
        n = len(p) + len(ans)
        if n >= a.min_len and (best is None or n < best[0]):
            best = (n, i, p, ans)
    n, i, p, ans = best
    print(f"sample {i}: {len(p)} prompt + {len(ans)} answer = {n} tokens")
    model = load_model(a.base, a.lora, BF16)
    gd = {m.layer_idx: m for m in model.modules() if isinstance(m, mq.Qwen3_5GatedDeltaNet)}
    layers = [int(x) for x in a.layers.split(",")]
    store = {}
    for L in layers:
        g = gd[L]
        for name in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"):
            getattr(g, name).register_forward_hook(
                lambda mod, inp, out, L=L, name=name: store.__setitem__((L, name[8:]), out.detach().clone()))

        def nh(mod, inp, out, L=L):
            store[(L, "out")] = out.detach().clone()
            out.register_hook(lambda gr, L=L: store.__setitem__((L, "dout"), gr.detach().clone()))
        g.norm.register_forward_hook(nh)
    ids = torch.tensor([p + ans])
    t0 = time.time()
    with torch.autocast("cpu", dtype=BF16):
        logits = model(input_ids=ids, use_cache=False).logits[0, len(p) - 1:-1].float()
    loss = F.cross_entropy(logits, ids[0, len(p):])
    loss.backward()
    print(f"loss {loss.item():.4f}, {time.time() - t0:.1f} s")
    out = {"base": a.base, "lora": a.lora, "data": a.data, "sample": i, "tokens": n, "layers": {}}
    for L in layers:
        g = gd[L]
        T = ids.shape[1]
        d = {k: store[(L, k)] for k in ("qkv", "z", "b", "a")}
        d["out"] = store[(L, "out")].reshape(1, T, -1)
        d["dout"] = store[(L, "dout")].reshape(1, T, -1)
        d.update(conv_w=g.conv1d.weight.detach().squeeze(1).clone(), A_log=g.A_log.detach().clone(),
                 dt_bias=g.dt_bias.detach().clone(), norm_w=g.norm.weight.detach().clone())
        out["layers"][L] = d
        print(L, {k: (tuple(v.shape), str(v.dtype), round(float(v.float().abs().max()), 4)) for k, v in d.items()})
    torch.save(out, a.out)


def lora_grads(model):
    return {n: p.grad.detach().float().clone() for n, p in model.named_parameters() if "lora_" in n and p.grad is not None}


def cmd_e2e(a):
    """LoRA gradients of N samples with the fused reference in the model, against the fp32 model (check_aprime.py's
    metric). Variants: bf16 without autocast (check_aprime's 'bf16' row), bf16 under autocast with the fallback (the
    trainer today), bf16 under autocast with the fused op (fp32 inside), and the last again in train mode with
    non-reentrant gradient checkpointing per decoder layer (dropout off) to check the op under checkpointing."""
    torch.set_num_threads(a.threads)
    from transformers import AutoTokenizer
    install_fast_conv()
    tok = AutoTokenizer.from_pretrained(a.base)
    rows, encode = encoded(a, tok)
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
        return losses, lora_grads(model), round(time.time() - t0, 1)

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

    res = {}
    model = load_model(a.base, a.lora, BF16)
    for m in model.modules():  # dropout off for good (eval already disables it; the checkpointed run is in train mode)
        d = getattr(m, "lora_dropout", None)
        if isinstance(d, torch.nn.ModuleDict):
            for k in list(d.keys()):
                d[k] = torch.nn.Identity()
    runs = {}
    runs["bf16"] = run(model, False)
    print("bf16", runs["bf16"][0], runs["bf16"][2], flush=True)
    runs["bf16_autocast"] = run(model, True)
    print("bf16_autocast", runs["bf16_autocast"][0], runs["bf16_autocast"][2], flush=True)
    orig = install_fused(C=a.ckpt, strict=True)
    STATS.update(fused=0, fallback=0)
    runs["fused_autocast"] = run(model, True)
    calls = {"fused_autocast": dict(STATS)}
    print("fused_autocast", runs["fused_autocast"][0], runs["fused_autocast"][2], calls, flush=True)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    STATS.update(fused=0, fallback=0)
    runs["fused_autocast_ckpt"] = run(model, True)
    calls["fused_autocast_ckpt"] = dict(STATS)
    print("fused_autocast_ckpt", runs["fused_autocast_ckpt"][0], runs["fused_autocast_ckpt"][2], calls, flush=True)
    _mq().Qwen3_5GatedDeltaNet.forward = orig
    del model
    model = load_model(a.base, a.lora, F32)
    runs["fp32"] = run(model, False)
    print("fp32", runs["fp32"][0], runs["fp32"][2], flush=True)
    f32_l, f32_g, _ = runs["fp32"]
    for k, (l, g, sec) in runs.items():
        if k == "fp32":
            continue
        res[k] = {"loss": [round(x, 5) for x in l], "max_loss_diff_vs_fp32": round(max(abs(x - y) for x, y in zip(l, f32_l)), 5),
                  "vs_fp32": compare(f32_g, g), "vs_fp32_gdn_lora_only": compare(gdn_only(f32_g), gdn_only(g)),
                  "sec": sec}
    res["fused_vs_bf16_autocast"] = compare(runs["bf16_autocast"][1], runs["fused_autocast"][1])
    res["ckpt_vs_nockpt"] = {"bitwise": all(torch.equal(runs["fused_autocast"][1][n], g)
                                            for n, g in runs["fused_autocast_ckpt"][1].items()),
                             **compare(runs["fused_autocast"][1], runs["fused_autocast_ckpt"][1])}
    res["fp32"] = {"loss": [round(x, 5) for x in f32_l], "sec": runs["fp32"][2]}
    res["patched_forward_calls"] = calls  # fused / fallback (cached) calls of the patched GDN forward
    res["samples"] = [len(p) + len(q) for p, q in enc]
    print(json.dumps(res, indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--base", required=True)
    c.add_argument("--lora", required=True)
    c.add_argument("--data", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--layers", default="0,14,28")
    c.add_argument("--min-len", type=int, default=744)
    c.add_argument("--threads", type=int, default=16)
    t = sub.add_parser("test")
    t.add_argument("--real", default="")
    t.add_argument("--lengths", default="1,17,64,100,744")
    t.add_argument("--json", default="")
    t.add_argument("--threads", type=int, default=16)
    e = sub.add_parser("e2e")
    e.add_argument("--base", required=True)
    e.add_argument("--lora", required=True)
    e.add_argument("--data", required=True)
    e.add_argument("--n", type=int, default=4)
    e.add_argument("--ckpt", type=int, default=16)
    e.add_argument("--json", default="")
    e.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    {"capture": cmd_capture, "test": cmd_test, "e2e": cmd_e2e}[a.cmd](a)


if __name__ == "__main__":
    main()
