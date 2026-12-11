"""N6c: the vocabulary head (Qwen3.5-4B's tied, frozen embedding W [248320, 2560], bf16) on the few dozen answer rows
of --answer-logits as fused C++ ops (lib/head_op.cpp, built into lib/understudy_ops_{x86,arm}.so), its autograd node,
and install(model), which routes the model's output head through it (HEAD_FUSED.md). Torch only.
  HeadFn.apply(x, w, kernel=-1) -> logits   x [M, H] bf16, w [V, H] bf16 -> [M, V] fp32 (x w^T, fp32 accumulation, no
                                            rounding to bf16); backward: dx = g w in x's dtype, rounded once
  install(model, max_rows=256) -> the patched head;  uninstall(model)
  info() -> {"aarch64", "bf16", "ebf16", "fpcr_ebf", "kernel", "fpcr"}: what the library sees on this CPU
Trainer: train_personal.py --fused-head (supersedes --fast-head K), after the model exists:
    import head_op; head_op.install(model)
  Calls with at most max_rows rows (--answer-logits: the answer positions) run through the op under bf16 autocast (x is
  cast to bf16 as autocast casts F.linear's input); the logits come back in fp32, which the loss takes anyway
  (logits.float() is then a no-op), so the softmax sees the logits before any bf16 rounding and the loss gradient
  reaches the op in fp32. STATS counts fused / fallback calls and the rows taken (the trainer logs the change per
  logged step and HEAD_STATS at the end). Falls back to the head's previous forward (counted) for more rows, inputs that
  are not CPU tensors, a head weight that is not bf16 or that requires a gradient, and autocast to another dtype.
  The weight is frozen: no weight gradient is computed (HeadFn computes one with torch if it is ever asked to).
Kernels (HEAD_FUSED.md 3): -1 auto = 1 (BFMMLA) where the CPU has BF16 (aarch64; HEAD_OP_KERNEL=0 forces 0), else 0
(portable fp32). Kernel 1's backward rounds g to bf16 before its bf16 x bf16 products (today's path does the same);
kernel 0 keeps g in fp32.
The library: $UNDERSTUDY_OPS, else lib/understudy_ops_arm.so on aarch64, lib/understudy_ops_x86.so elsewhere (the file
gdn_op.py, lora_op.py and mlp_op.py load; loading it twice is harmless).
"""
import os
import platform
import types

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
STATS = {"fused": 0, "fallback": 0, "rows": 0}  # calls of the patched head; rows taken by the op
_LIB = [None]
_PATCH = "_head_op_patch"  # attribute on the patched head: (previous instance forward or None)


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


def info():
    """What the library sees: aarch64 build, BF16 / EBF16 in HWCAP2, FPCR.EBF set, the kernel -1 selects, FPCR."""
    r = int(ops().head_info(torch.empty(0)))
    return {"aarch64": bool(r & 1), "bf16": bool(r & 2), "ebf16": bool(r & 4), "fpcr_ebf": bool(r & 8),
            "kernel": (r >> 4) & 15, "fpcr": hex(r >> 32)}


class HeadFn(torch.autograd.Function):
    """logits = x w^T in fp32 (head_fwd); dx = g w (head_bwd) in x's dtype, summed in fp32 and rounded once. w is not
    saved beyond a reference (no copy). A weight gradient only if w requires one (torch, from the saved x)."""

    @staticmethod
    def forward(ctx, x, w, kernel=-1):
        y = ops().head_fwd(x, w, kernel)
        ctx.kernel, ctx.x_dtype = kernel, x.dtype
        ctx.save_for_backward(w, x if ctx.needs_input_grad[1] else None)
        return y

    @staticmethod
    def backward(ctx, g):
        w, x = ctx.saved_tensors
        dx = dw = None
        if ctx.needs_input_grad[0]:
            gg = g if g.dtype in (torch.float32, torch.bfloat16) else g.float()
            dx = ops().head_bwd(gg.contiguous(), w, ctx.x_dtype == torch.bfloat16, ctx.kernel)
            if dx.dtype != ctx.x_dtype:
                dx = dx.to(ctx.x_dtype)
        if ctx.needs_input_grad[1]:
            dw = (g.float().t() @ x.float()).to(w.dtype)
        return dx, dw, None


def _fusable(head, x, max_rows):
    """The dtype the op takes x in (bf16) if this call can go through the op, else None."""
    w = head.weight
    if x.device.type != "cpu" or w.device.type != "cpu" or w.dtype != torch.bfloat16 or w.requires_grad:
        return None
    if torch.is_autocast_enabled("cpu"):
        if torch.get_autocast_dtype("cpu") != torch.bfloat16:
            return None
    elif x.dtype != torch.bfloat16:
        return None
    if x.dtype not in (torch.bfloat16, torch.float32) or x.dim() < 1 or x.shape[-1] != w.shape[1]:
        return None
    if x.numel() == 0 or x.numel() > max_rows * x.shape[-1]:
        return None
    return torch.bfloat16


def install(model, max_rows=256, kernel=-1, verbose=True):
    """Give the model's output head (get_output_embeddings(): a bias-free nn.Linear, Qwen3.5's tied embedding) an
    instance forward through HeadFn for calls with at most max_rows rows; it replaces an earlier instance forward
    (--fast-head's), which then serves as the fallback. Loads the library first, so a missing build fails here and not
    in the first step. Returns the head."""
    if not hasattr(ops(), "head_fwd"):
        raise RuntimeError(f"{_LIB[0]} has no head_fwd: a build from before N6c (e.g. understudy_ops_arm_n6d.so); use "
                           f"the library built from lib/head_op.cpp (HEAD_FUSED.md)")
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    head = base.get_output_embeddings()
    if not isinstance(head, torch.nn.Linear) or head.bias is not None:
        raise RuntimeError(f"head_op: the output head must be a bias-free nn.Linear, is {head!r}")
    if _PATCH in head.__dict__:
        return head
    prev = head.__dict__.get("forward")
    fallback = prev if prev is not None else types.MethodType(type(head).forward, head)
    v, h = head.weight.shape

    def forward(x, *args, **kwargs):
        dt = None if (args or kwargs) else _fusable(head, x, max_rows)
        if dt is None:
            STATS["fallback"] += 1
            return fallback(x, *args, **kwargs)
        x2 = x.reshape(-1, h)
        STATS["fused"] += 1
        STATS["rows"] += x2.shape[0]
        with torch.autocast("cpu", enabled=False):
            y = HeadFn.apply(x2.to(dt).contiguous(), head.weight, kernel)
        return y.view(*x.shape[:-1], v)

    head.forward = forward
    setattr(head, _PATCH, prev)
    if verbose:
        knobs = "".join(f", {k}={os.environ[k]}" for k in ("HEAD_OP_KERNEL", "HEAD_OP_VT", "HEAD_OP_VC", "HEAD_OP_SV")
                        if os.environ.get(k))
        i = info()
        k = i["kernel"] if kernel < 0 else kernel
        emb = base.get_input_embeddings() if hasattr(base, "get_input_embeddings") else None
        print(f"fused head: {v} x {h} {str(head.weight.dtype).split('.')[-1]}, tied "
              f"{emb is not None and head.weight is emb.weight}, "
              f"{'trainable (falls back)' if head.weight.requires_grad else 'frozen'}, up to {max_rows} rows -> head_op "
              f"kernel {k} ({['fp32', 'BFMMLA', 'BFMMLA emulated'][k]}; cpu bf16 {i['bf16']}, ebf16 {i['ebf16']}, "
              f"fpcr {i['fpcr']}; library {_LIB[0]}, {torch.get_num_threads()} threads{knobs})"
              + ("; replaces --fast-head's forward" if prev is not None else ""), flush=True)
    return head


def uninstall(model):
    """Undo install (the earlier instance forward, if any, comes back). Returns True if the head was patched."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    head = base.get_output_embeddings()
    if _PATCH not in head.__dict__:
        return False
    prev = head.__dict__.pop(_PATCH)
    del head.forward
    if prev is not None:
        head.forward = prev
    return True


def workspace_bytes(release=False):
    """Bytes held by the op's persistent workspace (after freeing it with release)."""
    return int(ops().head_workspace(torch.empty(0), bool(release)))
