"""N6a: PEFT LoRA's adapter branch (dropout, lora_A, lora_B, scaling and the add to the frozen projection's output) as
one fused C++ op per projection call (lib/lora_op.cpp, built into lib/understudy_ops_{x86,arm}.so), its autograd node,
and install(model), which routes PEFT's lora.Linear layers through it (LORA_FUSED.md). Torch only (peft for install).
  LoraFn.apply(x, A, B, base, s, p, seed) -> y   x [M, K] bf16 or fp32, A [r, K] / B [N, r] fp32 (lora_A / lora_B
                                                 weights), base [M, N] in x's dtype (the frozen projection's output)
  install(model) -> number of patched layers;  uninstall(model)
  keep_mask_ref(M, K, p, seed)                   the op's dropout mask in int64 torch ops (bit for bit)
Trainer: train_personal.py --fused-lora, after the model, its LoRA wrappers and the NPU base layers exist:
    import lora_op; lora_op.install(model)
  The patched forward draws one seed per call from torch's global generator (as --fast-dropout's ChunkedDropout does),
  so a non-reentrant gradient-checkpointing recompute, which restores that generator, redraws the same mask: the
  recompute reproduces the forward bitwise. STATS counts fused / fallback calls (the trainer logs the change per logged
  step and LORA_STATS at the end). Falls back to PEFT's own forward in eval mode, with merged or disabled adapters, with
  more than one active adapter, for LoRA variants (DoRA, ...), without dropout (p = 0), for adapter weights that are
  not fp32, for inputs that are not bf16 / fp32 on the CPU, and when the base layer returns another dtype than x.
  Inside the op x and base stay in their dtype (bf16 under autocast) and A, B are the fp32 parameters: the branch is
  computed in fp32 and y rounded once (PEFT under bf16 autocast rounds dropout(x), A, B, both products, the scaled
  product and the sum to bf16), and its mask comes from a hash instead of torch's generator (same distribution).
The library: $UNDERSTUDY_OPS, else lib/understudy_ops_arm.so on aarch64, lib/understudy_ops_x86.so elsewhere (the same
file gdn_op.py loads; loading it twice is harmless).
"""
import functools
import math
import os
import platform
import types

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
STATS = {"fused": 0, "fallback": 0}  # calls of the patched forward; the caller reads (and may reset) it
SPLIT = os.environ.get("LORA_SPLIT", "1") != "0"  # NPU_OVERLAP: lora_h before the NPU result, lora_y after
TRACE = []  # tests: (seed, y, h) of every LoraFn.forward while TRACING[0]
TRACING = [False]
_LIB = [None]
M32 = 0xFFFFFFFF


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


# ------------------------------------------------------------------------------------------------ dropout mask
def _mul32(v, c):
    """(v * c) mod 2^32 for v holding uint32 values (int or int64 tensor) without overflowing int64."""
    lo, hi = c & 0xFFFF, c >> 16
    return (v * lo + ((v * hi) & 0xFFFF) * 65536) & M32


def lowbias32(v):
    """Wellons' lowbias32 on uint32 values (a Python int or an int64 tensor)."""
    v = v ^ (v >> 16)
    v = _mul32(v, 0x7FEB352D)
    v = v ^ (v >> 15)
    v = _mul32(v, 0x846CA68B)
    return v ^ (v >> 16)


def mask_key(seed):
    """The per-call key: lowbias32(lo32(seed) ^ lowbias32(hi32(seed))), seed taken as uint64."""
    s = int(seed) & ((1 << 64) - 1)
    return lowbias32((s & M32) ^ lowbias32(s >> 32))


def mask_threshold(p):
    """T: an element is kept when the top 16 bits of its hash are >= T (P(keep) = 1 - T / 65536)."""
    return math.floor(p * 65536.0 + 0.5)


def keep_mask_ref(M, K, p, seed, row0=0):
    """The op's keep mask for rows [row0, row0 + M) of an [*, K] input: element (i, k) is kept iff
    lowbias32((i K + k + key) mod 2^32) >> 16 >= T."""
    idx = (torch.arange(row0 * K, (row0 + M) * K, dtype=torch.int64) + mask_key(seed)) & M32
    return ((lowbias32(idx) >> 16) >= mask_threshold(p)).view(M, K)


# ------------------------------------------------------------------------------------------------ autograd node
class LoraFn(torch.autograd.Function):
    """y = base + s ((keep * x / (1 - p)) A^T) B^T. forward: lora_fwd, saves x, A, B and h = (keep * x / (1 - p)) A^T
    (fp32 [M, r]); backward: lora_bwd. Gradients for x (skipped when x needs none), A, B and base (= dy).
    pre (optional): called with dy before lora_bwd when base needs a gradient (npu_linear's NPU_OVERLAP: the frozen
    projection's backward for this dy starts on the NPU, and its own node, which runs after this one, collects it).
    hh (optional): (h, packed h) from lora_h, computed while base was still on the NPU; the forward then runs lora_y."""

    @staticmethod
    def forward(ctx, x, A, B, base, s, p, seed, pre=None, hh=None):
        if hh is None:
            y, h = ops().lora_fwd(x, A, B, base, s, p, seed)
        else:  # lora_h's (h, packed h), computed before base was in: lora_fwd's y, bit for bit
            h, hk = hh
            y = ops().lora_y(hk, B, base, s)
        ctx.save_for_backward(x, A, B, h)
        ctx.args = (s, p, seed)
        ctx.pre = pre
        if TRACING[0]:
            TRACE.append({"seed": seed, "y": y.detach().clone(), "h": h.clone()})
        return y

    @staticmethod
    def backward(ctx, dy):
        x, A, B, h = ctx.saved_tensors
        s, p, seed = ctx.args
        n = ctx.needs_input_grad
        if ctx.pre is not None and n[3]:
            ctx.pre(dy)
        dx, dA, dB = ops().lora_bwd(dy.to(x.dtype).contiguous(), x, A, B, h, s, p, seed, bool(n[0]))
        return (dx if n[0] else None, dA if n[1] else None, dB if n[2] else None, dy if n[3] else None,
                None, None, None, None, None)


# ------------------------------------------------------------------------------------------------ PEFT integration
def _fusable(self, x, args, kwargs):
    """The active adapter's name if this call of a PEFT lora.Linear can take the fused op, else None."""
    if args or kwargs or not self.training or self.disable_adapters or self.merged:
        return None
    act = self.active_adapters
    if len(act) != 1:
        return None
    name = act[0]
    if name not in self.lora_A or name in getattr(self, "lora_variant", {}) or getattr(self, "use_dora", {}).get(name):
        return None
    drop = self.lora_dropout[name]
    p = getattr(drop, "p", 0.0)
    if not drop.training or not (0.0 < p < 0.999):
        return None
    la, lb = self.lora_A[name], self.lora_B[name]
    if not (isinstance(la, torch.nn.Linear) and isinstance(lb, torch.nn.Linear)) or la.bias is not None \
            or lb.bias is not None or la.weight.dtype != torch.float32 or lb.weight.dtype != torch.float32 \
            or la.weight.shape[0] > 32:
        return None
    if x.device.type != "cpu" or x.dtype not in (torch.bfloat16, torch.float32) or x.numel() == 0 \
            or x.numel() > (1 << 32):
        return None
    return name


def _peft_lora(self, x, result, name):
    """PEFT's vanilla LoRA branch on top of the base layer's output (lora.Linear.forward, peft 0.21)."""
    dt = result.dtype
    la, lb = self.lora_A[name], self.lora_B[name]
    x = self._cast_input_dtype(x, la.weight.dtype)
    return (result + lb(la(self.lora_dropout[name](x))) * self.scaling[name]).to(dt)


def fused_forward(self, x, *args, **kwargs):
    """peft.tuners.lora.layer.Linear.forward through lora_op where it applies (see _fusable), PEFT's own otherwise."""
    name = _fusable(self, x, args, kwargs)
    if name is None:
        STATS["fallback"] += 1
        return type(self).forward(self, x, *args, **kwargs)
    bl = self.base_layer
    client = getattr(bl, "client", None)  # an NPU base layer (npu_linear.NpuBase) has one
    A, B = self.lora_A[name].weight, self.lora_B[name].weight
    s, p = float(self.scaling[name]), float(self.lora_dropout[name].p)
    k = x.shape[-1]
    hh = None
    if SPLIT and getattr(client, "overlap", False) and hasattr(ops(), "lora_h"):
        # NPU_OVERLAP: the projection's request goes out first and the branch's first half (h) runs while the NPU
        # computes it; lora_y adds the rest once the frozen output is in. NpuBase returns x's dtype and shape (no
        # fallback below), and it draws no random numbers, so drawing the seed before it changes nothing. The request
        # and lora_h take detached views (no autograd node): the graph is built in the waiting path's order, which
        # fixes the order in which the backward adds x's gradients (the result bits).
        seed = int(torch.randint(1 << 62, (1,)))  # global generator: a checkpoint recompute redraws the same seed
        xd = x.detach().reshape(-1, k).contiguous()
        client.fwd_start(bl.proj, xd)
        hh = ops().lora_h(xd, A.detach(), p, seed)
        base = bl(x)
        x2 = x.reshape(-1, k).contiguous()
    else:
        base = bl(x)
        if base.dtype != x.dtype or base.shape[:-1] != x.shape[:-1]:
            STATS["fallback"] += 1
            return _peft_lora(self, x, base, name)
        seed = int(torch.randint(1 << 62, (1,)))  # global generator: a checkpoint recompute redraws the same seed
        x2 = x.reshape(-1, k).contiguous()
    n = base.shape[-1]
    # counted before the call: a non-reentrant checkpoint ends its recompute by raising inside the last call's
    # save_for_backward, after the op ran
    STATS["fused"] += 1
    # an NPU base layer with an overlapping client: its backward starts before the LoRA gradients
    start = getattr(client, "bwd_start", None)
    pre = None if start is None else functools.partial(start, bl.proj, k_in=bl.in_features)
    y = LoraFn.apply(x2, A, B, base.reshape(-1, n).contiguous(), s, p, seed, pre, hh)
    return y.view(base.shape)


def install(model, verbose=True):
    """Route every PEFT lora.Linear of the model through fused_forward (an instance attribute; the class is untouched).
    Loads the library first, so a missing build fails here and not in the first step. Returns the number patched."""
    from peft.tuners.lora.layer import Linear
    if not hasattr(ops(), "lora_fwd"):
        raise RuntimeError(f"{_LIB[0]} has no lora_fwd: a build from before N6a (e.g. understudy_ops_arm_c3.so); use "
                           f"the library built from lib/lora_op.cpp (LORA_FUSED.md)")
    n = 0
    for m in model.modules():
        if isinstance(m, Linear) and "forward" not in m.__dict__:
            m.forward = types.MethodType(fused_forward, m)
            n += 1
    if verbose:
        knobs = "".join(f", {k}={os.environ[k]}" for k in ("LORA_OP_KC", "LORA_OP_NC") if os.environ.get(k))
        print(f"fused lora: {n} PEFT LoRA layers -> lora_op (library {_LIB[0]}, {torch.get_num_threads()} threads"
              f"{knobs})", flush=True)
    return n


def uninstall(model):
    """Undo install. Returns the number of layers restored."""
    n = 0
    for m in model.modules():
        f = m.__dict__.get("forward")
        if f is not None and getattr(f, "__func__", None) is fused_forward:
            del m.forward
            n += 1
    return n


def workspace_bytes(release=False):
    """Bytes held by the op's persistent workspace (after freeing it with release)."""
    return int(ops().lora_workspace(torch.empty(0), bool(release)))
