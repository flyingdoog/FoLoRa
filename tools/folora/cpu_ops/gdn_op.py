"""C3: the fused Gated DeltaNet op (C++, lib/gdn_op.cpp, built into lib/understudy_ops_{x86,arm}.so) as one autograd
node, and its integration into transformers' Qwen3_5GatedDeltaNet (GDN_FUSED.md 9.2). Self-contained: torch only
(transformers only for install_fused). Drop-in replacements for the Python reference:
  gdn(qkv, z, b, a, P, cfg, C=16, wd=None, h0=None, hist=None, Cr=None, cols=None, form=None)   ~ gdn_ref.gdn
  install_fused(C=16, strict=False, form=None, Cr=None, cols=None) -> original forward           ~ gdn_ref.install_fused
  fused_forward(self, hidden_states, cache_params=None, attention_mask=None, **kwargs)
      the replacement of Qwen3_5GatedDeltaNet.forward (same signature) that install_fused puts on the class
Trainer use (train_personal.py, next to --fast-conv; not wired yet):
    ap.add_argument("--fused-gdn", type=int, nargs="?", const=0, default=None)   # value: forward form, 0 or 8
    if a.fused_gdn is not None:                           # after the model and its LoRA wrappers are built
        sys.path.insert(0, <dir of gdn_op.py>)            # research/nputrain/cpu_ops (phone: wherever it is pushed)
        import gdn_op
        gdn_op.install_fused(C=16, strict=not a.detach_prompt, form=a.fused_gdn)
    each logged step: dict(gdn_op.STATS) (fused / fallback calls), then STATS.update(fused=0, fallback=0); strict
    raises on a fallback in train mode. It replaces the whole GDN block interior, so --fast-conv / --fast-gdn then only
    matter for cached (prefix) calls. Non-reentrant gradient checkpointing works as is (both passes save; tested).
    On the phone set UNDERSTUDY_OPS=<path of the aarch64 .so> unless it sits in lib/ next to gdn_op.py; optionally
    gdn_op.workspace_bytes(release=True) after training returns the workspace and the free checkpoint blocks.
Options: C (ckpt) the checkpoint interval, Cr (replay_seg) the replay segment (divides C), form the forward's form
(0: recurrent, the default; 4, 8 or 16: the b-token block form for both forward passes, fp32 128 x 128 heads only;
default from the environment variable GDN_FORM), cols (tests: > 0 forces the generic path with that column block).
The library: $UNDERSTUDY_OPS, else lib/understudy_ops_arm.so on aarch64, lib/understudy_ops_x86.so elsewhere.
"""
import os
import platform

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
F64, F32, BF16 = torch.float64, torch.float32, torch.bfloat16
FORM = int(os.environ.get("GDN_FORM", "0"))
STATS = {"fused": 0, "fallback": 0}  # calls of the patched forward (install_fused), reset by the caller
TRACE = []  # (save, grad mode inside forward) of each GDNOp.forward while TRACING[0] (tests)
TRACING = [False]
_LIB = [None]


def lib_path():
    p = os.environ.get("UNDERSTUDY_OPS")
    if p:
        return p
    arch = "arm" if platform.machine().lower() in ("aarch64", "arm64") else "x86"
    return os.path.join(HERE, "lib", f"understudy_ops_{arch}.so")


def ops(path=None):
    """torch.ops.nputrain, loading the library on first use."""
    if _LIB[0] is None:
        path = path or lib_path()
        torch.ops.load_library(path)
        _LIB[0] = path
    return torch.ops.nputrain


class Cfg:
    """Head layout of one Gated DeltaNet layer (same attributes as gdn_ref.Cfg)."""

    def __init__(self, hk=16, hv=32, dk=128, dv=128, kernel=4, eps=1e-6):
        assert hv % hk == 0
        self.hk, self.hv, self.dk, self.dv, self.kernel, self.eps = hk, hv, dk, dv, kernel, eps

    def __repr__(self):
        return f"Cfg(hk={self.hk}, hv={self.hv}, dk={self.dk}, dv={self.dv}, kernel={self.kernel})"


class GDNOp(torch.autograd.Function):
    """forward: gdn_fwd (saves the inputs, o_pre and the state checkpoints when save); backward: gdn_bwd, gradients for
    qkv, z, b, a only. save is decided by the caller before apply (grad mode is always off inside forward); with save
    False o_pre and the checkpoints are empty tensors, so the number of saved tensors does not depend on it (the
    non-reentrant checkpoint's determinism check)."""

    @staticmethod
    def forward(ctx, qkv, z, b, a, conv_w, A_log, dt_bias, norm_w, h0, hist, meta, save):
        if TRACING[0]:
            TRACE.append({"save": save, "grad_enabled_inside_forward": torch.is_grad_enabled()})
        hk, hv, dk, dv, eps, C, Cr, form, cols = meta
        out, o_pre, ck, _ = ops().gdn_fwd(qkv, z, b, a, conv_w, A_log, dt_bias, norm_w, hk, hv, dk, dv, eps, C, save,
                                          h0, hist, False, form, cols)
        ctx.save_for_backward(qkv, z, b, a, conv_w, A_log, dt_bias, norm_w, o_pre, ck, h0, hist)
        ctx.meta = meta
        return out

    @staticmethod
    def backward(ctx, dout):
        qkv, z, b, a, conv_w, A_log, dt_bias, norm_w, o_pre, ck, h0, hist = ctx.saved_tensors
        hk, hv, dk, dv, eps, C, Cr, form, cols = ctx.meta
        dqkv, dz, db, da = ops().gdn_bwd(dout.to(qkv.dtype).contiguous(), qkv, z, b, a, conv_w, A_log, dt_bias, norm_w,
                                         o_pre, ck, hk, hv, dk, dv, eps, C, Cr, h0, hist, cols)
        n = ctx.needs_input_grad
        return (dqkv if n[0] else None, dz if n[1] else None, db if n[2] else None, da if n[3] else None,
                None, None, None, None, None, None, None, None)


def gdn(qkv, z, b, a, P, cfg, C=16, wd=None, h0=None, hist=None, Cr=None, cols=None, form=None):
    """The fused block between the projections and out_proj: qkv [B, T, 2 hk dk + hv dv], z [B, T, hv dv] (or
    [B, T, hv, dv]), b, a [B, T, hv], all of one dtype (bf16: fp32 inside; fp32; fp64: fp64 inside); P: conv_w
    [conv_dim, K], A_log, dt_bias [hv], norm_w [dv]; cfg: hk, hv, dk, dv, eps. Returns out [B, T, hv dv] in the input
    dtype. h0 [B, hv, dk, dv] / hist [B, K - 1, conv_dim]: initial state and conv history (no gradients). wd (gdn_ref's
    working dtype) may be given but must match what the op uses (fp64 for fp64 inputs, else fp32)."""
    io = qkv.dtype
    acc = F64 if io == F64 else F32
    if wd is not None and wd != acc:
        raise ValueError(f"gdn_op: the op computes in {acc} for {io} inputs (asked for {wd})")
    if any(t.dtype != io for t in (z, b, a)):
        raise ValueError("gdn_op: qkv, z, b and a must have one dtype")
    if (h0 is not None and h0.requires_grad) or (hist is not None and hist.requires_grad):
        raise NotImplementedError("gdn_op: no gradients for h0 / conv history")
    save = torch.is_grad_enabled() and any(t.requires_grad for t in (qkv, z, b, a))
    meta = (cfg.hk, cfg.hv, cfg.dk, cfg.dv, float(cfg.eps), int(C), int(Cr or C), int(FORM if form is None else form),
            int(cols or 0))
    B, T = qkv.shape[:2]
    h0 = None if h0 is None else h0.detach().to(acc).contiguous()
    hist = None if hist is None else hist.detach().to(io).contiguous()
    return GDNOp.apply(qkv.contiguous(), z.reshape(B, T, -1).contiguous(), b.contiguous(), a.contiguous(),
                       P["conv_w"].contiguous(), P["A_log"].contiguous(), P["dt_bias"].contiguous(),
                       P["norm_w"].contiguous(), h0, hist, meta, save)


_OPTS = {"C": 16, "Cr": None, "form": None, "cols": None, "strict": False}
_ORIG = [None]


def fused_forward(self, hidden_states, cache_params=None, attention_mask=None, **kwargs):
    """Qwen3_5GatedDeltaNet.forward with the fused op: projections (PEFT's LoRA wrappers inside them are kept) -> op ->
    out_proj. Cached calls (inference, the --detach-prompt prefix) take the original forward until the cached path is
    wired (GDN_FUSED.md 9.2); every call is counted in STATS, and with strict a cached call in train mode raises."""
    if cache_params is not None:
        STATS["fallback"] += 1
        if _OPTS["strict"] and self.training:
            raise RuntimeError("fused GDN: cached call in train mode would take the Python fallback")
        return _ORIG[0](self, hidden_states, cache_params=cache_params, attention_mask=attention_mask, **kwargs)
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
    STATS["fused"] += 1
    hs = mq.apply_mask_to_padding_states(hidden_states, attention_mask)
    cfg = Cfg(self.num_k_heads, self.num_v_heads, self.head_k_dim, self.head_v_dim, self.conv_kernel_size,
              self.layer_norm_epsilon)
    P = dict(conv_w=self.conv1d.weight.squeeze(1), A_log=self.A_log, dt_bias=self.dt_bias, norm_w=self.norm.weight)
    o = gdn(self.in_proj_qkv(hs), self.in_proj_z(hs), self.in_proj_b(hs), self.in_proj_a(hs), P, cfg, _OPTS["C"],
            Cr=_OPTS["Cr"], form=_OPTS["form"], cols=_OPTS["cols"])
    return self.out_proj(o)


def install_fused(C=16, strict=False, form=None, Cr=None, cols=None):
    """Replace Qwen3_5GatedDeltaNet.forward by fused_forward (loads the library first, so a missing build fails here
    and not in the first step). Returns the original forward (assign it back to undo). cols: tests only."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
    ops()
    _OPTS.update(C=int(C), Cr=Cr, form=form, cols=cols, strict=bool(strict))
    if mq.Qwen3_5GatedDeltaNet.forward is not fused_forward:
        _ORIG[0] = mq.Qwen3_5GatedDeltaNet.forward
    mq.Qwen3_5GatedDeltaNet.forward = fused_forward
    f = FORM if form is None else form
    print(f"fused gdn: Qwen3_5GatedDeltaNet.forward -> gdn_op (C {C}, Cr {Cr or C}, form "
          f"{'recurrent' if f == 0 else f'block {f}'}, strict {strict}, library {_LIB[0]})")
    return _ORIG[0]


def workspace_bytes(release=False):
    """Bytes held by the op's persistent workspace (after freeing it with release)."""
    return int(ops().gdn_workspace(torch.empty(0), bool(release)))
