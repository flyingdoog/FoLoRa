"""N6d: the elementwise glue of Qwen3.5's decoder layers as fused C++ ops (lib/mlp_op.cpp, built into
lib/understudy_ops_{x86,arm}.so): SwiGLU between the MLP's projections, RMSNorm (Qwen3_5RMSNorm, frozen weight) and the
residual add fused into the norm after it, forward and backward; their autograd nodes; and install(model), which routes
Qwen3_5MLP, the decoder layers' two Qwen3_5RMSNorm and the final norm, and Qwen3_5DecoderLayer through them in training
mode (MLP_FUSED.md). Torch only (transformers for install).
  SwigluFn.apply(g, u) -> silu(g) * u                         g, u: one shape, bf16 or fp32
  RmsNormFn.apply(x, w, eps) -> y                             y = Qwen3_5RMSNorm(x) with weight w (no gradient for w)
  RmsNormResFn.apply(x, w, eps) -> (x, y)                     the residual passes through; its gradient is added to
                                                              the norm's input gradient in the backward
  AddRmsNormFn.apply(x, r, w, eps) -> (s, y)                  s = x + r (the residual stream), y = norm(s)
  install(model) -> {"mlp": n, "norm": n, "layer": n};  uninstall(model)
Every op computes in fp32 and rounds to the io dtype at exactly the points where the PyTorch reference under bf16
autocast holds a bf16 tensor (silu's output, the product, s, y; in the backward the gradient of silu's output, dg, du,
the norm's input gradient and its sum with the residual's), so fused and unfused training differ only where exp, a sum
over a row or the reciprocal square root differ in the last fp32 bit and that moves a bf16 rounding (MLP_FUSED.md 4).
Trainer: train_personal.py --fused-mlp (fused_mlp_wiring.patch), after the model, its LoRA wrappers and the NPU base
layers exist:
    import mlp_op; mlp_op.install(model)
  Non-reentrant gradient checkpointing: the ops are deterministic, so the recompute reproduces the forward bitwise.
  STATS counts fused op applications and fallbacks (the trainer logs the change per logged step and MLP_STATS at the
  end). The original forward runs (counted in STATS["fallback"]) in eval mode, for inputs that are not bf16 / fp32 CPU
  tensors, for norm weights that need a gradient, for an activation other than SiLU, and where the residual and the
  token mixer's output differ in dtype (the reference's add and norm then run, the norm through its own patch).
  install checks the source of the patched transformers code (Qwen3_5DecoderLayer.forward, Qwen3_5RMSNorm, Qwen3_5MLP,
  SiLUActivation) against the version this was written for (transformers 5.17.0) and leaves a part unpatched when it
  differs (MLP_OP_NO_SOURCE_CHECK=1 skips the check).
The library: $UNDERSTUDY_OPS, else lib/understudy_ops_arm.so on aarch64, lib/understudy_ops_x86.so elsewhere (the same
file gdn_op.py and lora_op.py load: one library carries the gdn, lora and mlp ops).
"""
import hashlib
import inspect
import os
import platform
import textwrap
import types

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
F32, BF16 = torch.float32, torch.bfloat16
# fused op applications by kind ("fused" = their sum) and calls of a patched module that took the original path; the
# caller reads (and may reset) it
STATS = {"fused": 0, "fallback": 0, "swiglu": 0, "rmsnorm": 0, "add_rmsnorm": 0}
TRACE = []  # tests: (kind, outputs) of every forward of the autograd nodes while TRACING[0]
TRACING = [False]
_LIB = [None]
# normalized source hashes of the transformers code the patches replace (transformers 5.17.0; _src_hash)
KNOWN = {"layer": {"17673e205cde7707"}, "norm": {"9c6898797f25da7f"}, "mlp": {"22fbc466920de39b"}}
SRC = {}  # part -> the hash found at install (for the message)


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


def _trace(kind, *ts):
    if TRACING[0]:
        TRACE.append((kind, [t.detach().clone() for t in ts]))


def _io(t, dtype):
    return None if t is None else t.to(dtype).contiguous()


# ------------------------------------------------------------------------------------------------ autograd nodes
class SwigluFn(torch.autograd.Function):
    """h = silu(g) * u (Qwen3_5MLP's act_fn(gate_proj(x)) * up_proj(x)). Saves g and u; the backward recomputes
    sigmoid(g) and silu(g) from g (one exp per element)."""

    @staticmethod
    def forward(ctx, g, u):
        h = ops().swiglu_fwd(g, u)
        ctx.save_for_backward(g, u)
        _trace("swiglu", h)
        return h

    @staticmethod
    def backward(ctx, dh):
        g, u = ctx.saved_tensors
        dg, du = ops().swiglu_bwd(_io(dh, g.dtype), g, u)
        n = ctx.needs_input_grad
        return dg if n[0] else None, du if n[1] else None


class RmsNormFn(torch.autograd.Function):
    """y = Qwen3_5RMSNorm(x): (x rsqrt(mean(x^2) + eps)) (1 + w) in fp32, rounded to x's dtype. w gets no gradient.
    Saves x, w and rstd (fp32, one per row)."""

    @staticmethod
    def forward(ctx, x, w, eps):
        y, rstd = ops().rmsnorm_fwd(x, w, eps)
        ctx.save_for_backward(x, w, rstd)
        ctx.set_materialize_grads(False)
        _trace("rmsnorm", y, rstd)
        return y

    @staticmethod
    def backward(ctx, dy):
        if dy is None or not ctx.needs_input_grad[0]:
            return None, None, None
        x, w, rstd = ctx.saved_tensors
        return ops().rmsnorm_bwd(_io(dy, x.dtype), x, w, rstd, None), None, None


class RmsNormResFn(torch.autograd.Function):
    """(res, y) = (x, norm(x)): a decoder layer's input_layernorm with the residual branch passed through it, so the
    backward receives the residual's gradient and adds it to the norm's input gradient in the same pass (as autograd's
    accumulation: dx = R(dres + R(norm's gradient)))."""

    @staticmethod
    def forward(ctx, x, w, eps):
        y, rstd = ops().rmsnorm_fwd(x, w, eps)
        ctx.save_for_backward(x, w, rstd)
        ctx.set_materialize_grads(False)
        _trace("rmsnorm", y, rstd)
        return x, y  # x as is: autograd returns a view of it whose gradient comes here

    @staticmethod
    def backward(ctx, dres, dy):
        if not ctx.needs_input_grad[0]:
            return None, None, None
        if dy is None:
            return dres, None, None
        x, w, rstd = ctx.saved_tensors
        return ops().rmsnorm_bwd(_io(dy, x.dtype), x, w, rstd, _io(dres, x.dtype)), None, None


class AddRmsNormFn(torch.autograd.Function):
    """(s, y) = (x + r, norm(x + r)): the decoder layer's residual add after the token mixer and post_attention_layernorm.
    s is rounded to the io dtype (the residual stream) and normalized as stored. Saves s, w and rstd; the backward
    returns one gradient for both summands: R(ds + R(norm's gradient)) (autograd's accumulation of s's two uses)."""

    @staticmethod
    def forward(ctx, x, r, w, eps):
        s, y, rstd = ops().add_rmsnorm_fwd(x, r, w, eps)
        ctx.save_for_backward(s, w, rstd)
        ctx.set_materialize_grads(False)
        _trace("add_rmsnorm", s, y, rstd)
        return s, y

    @staticmethod
    def backward(ctx, ds, dy):
        n = ctx.needs_input_grad
        if not (n[0] or n[1]):
            return None, None, None, None
        if dy is None:
            d = ds
        else:
            s, w, rstd = ctx.saved_tensors
            d = ops().rmsnorm_bwd(_io(dy, s.dtype), s, w, rstd, _io(ds, s.dtype))
        return d if n[0] else None, d if n[1] else None, None, None


def swiglu(g, u):
    return SwigluFn.apply(g.contiguous(), u.contiguous())


def rmsnorm(x, w, eps):
    return RmsNormFn.apply(x.contiguous(), w, float(eps))


def add_rmsnorm(x, r, w, eps):
    return AddRmsNormFn.apply(x.contiguous(), r.contiguous(), w, float(eps))


# ------------------------------------------------------------------------------------------------ module patches
def _io_dtype(t):
    return t.device.type == "cpu" and t.dtype in (BF16, F32)


def _norm_ok(norm, x):
    """True if this call of a Qwen3_5RMSNorm on x can take the op (frozen CPU weight, bf16 / fp32 CPU input)."""
    w = norm.weight
    return (_io_dtype(x) and x.numel() > 0 and _io_dtype(w) and w.dim() == 1 and w.shape[0] == x.shape[-1]
            and not (w.requires_grad and torch.is_grad_enabled()))


def _is_silu(act):
    from transformers.activations import SiLUActivation
    return type(act) is SiLUActivation or (type(act) is torch.nn.SiLU and not act.inplace)


def norm_forward(self, x):
    """Qwen3_5RMSNorm.forward through rmsnorm_fwd in training mode where _norm_ok, the original forward otherwise."""
    if not (self.training and _norm_ok(self, x)):
        STATS["fallback"] += 1
        return type(self).forward(self, x)
    STATS["fused"] += 1
    STATS["rmsnorm"] += 1
    return RmsNormFn.apply(x.contiguous(), self.weight, float(self.eps))


def mlp_forward(self, x):
    """Qwen3_5MLP.forward with the SwiGLU op between the projections (called in the original order: gate_proj, then
    up_proj, so their dropout seeds are drawn as before); the original forward in eval mode or for other inputs."""
    if not (self.training and x.device.type == "cpu" and x.numel() > 0):
        STATS["fallback"] += 1
        return type(self).forward(self, x)
    g = self.gate_proj(x)
    u = self.up_proj(x)
    if not (_io_dtype(g) and g.dtype == u.dtype and g.shape == u.shape and u.device.type == "cpu"):
        STATS["fallback"] += 1  # the projections already ran: the reference's math on their outputs
        return self.down_proj(self.act_fn(g) * u)
    # counted before the op: a non-reentrant checkpoint may end its recompute by raising inside a save_for_backward
    STATS["fused"] += 1
    STATS["swiglu"] += 1
    return self.down_proj(SwigluFn.apply(g.contiguous(), u.contiguous()))


def layer_forward(self, hidden_states, position_embeddings=None, attention_mask=None, position_ids=None,
                  past_key_values=None, **kwargs):
    """Qwen3_5DecoderLayer.forward (transformers 5.17.0) with input_layernorm as RmsNormResFn (the residual passes
    through it) and the residual add after the token mixer fused with post_attention_layernorm (AddRmsNormFn); the
    MLP is called as before (its own patch fuses SwiGLU) and the second residual add stays a torch add."""
    n1, n2 = self.input_layernorm, self.post_attention_layernorm
    if not (self.training and _norm_ok(n1, hidden_states)):
        STATS["fallback"] += 1
        return type(self).forward(self, hidden_states, position_embeddings, attention_mask=attention_mask,
                                  position_ids=position_ids, past_key_values=past_key_values, **kwargs)
    STATS["fused"] += 1
    STATS["rmsnorm"] += 1
    residual, hidden_states = RmsNormResFn.apply(hidden_states.contiguous(), n1.weight, float(n1.eps))

    # Token Mixer (as the original)
    if self.block_type == "linear_attention":
        hidden_states = self.linear_attn(
            hidden_states=hidden_states,
            cache_params=past_key_values,
            attention_mask=attention_mask,
            **kwargs,
        )
    elif self.block_type == "full_attention":
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            position_embeddings=position_embeddings,
            **kwargs,
        )

    if (hidden_states.dtype == residual.dtype and hidden_states.shape == residual.shape
            and hidden_states.device.type == "cpu" and _norm_ok(n2, residual)):
        STATS["fused"] += 1
        STATS["add_rmsnorm"] += 1
        residual, hidden_states = AddRmsNormFn.apply(residual, hidden_states.contiguous(), n2.weight, float(n2.eps))
    else:  # the reference's add (with its type promotion) and norm
        STATS["fallback"] += 1
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = n2(hidden_states)

    # Fully Connected
    hidden_states = self.mlp(hidden_states)
    hidden_states = residual + hidden_states
    return hidden_states


# ------------------------------------------------------------------------------------------------ install
def _src_hash(*fns):
    """sha1 of the functions' source, dedented, without blank and comment-only lines."""
    lines = []
    for fn in fns:
        for l in textwrap.dedent(inspect.getsource(fn)).splitlines():
            l = l.strip()
            if l and not l.startswith("#"):
                lines.append(l)
    return hashlib.sha1("\n".join(lines).encode()).hexdigest()[:16]


def source_check(mq=None):
    """{part: True if transformers' code for it is the version the patch replicates} (MLP_OP_NO_SOURCE_CHECK=1: all)."""
    from transformers.activations import SiLUActivation
    if mq is None:
        from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
    SRC.update(layer=_src_hash(mq.Qwen3_5DecoderLayer.forward),
               norm=_src_hash(mq.Qwen3_5RMSNorm.forward, mq.Qwen3_5RMSNorm._norm),
               mlp=_src_hash(mq.Qwen3_5MLP.forward, SiLUActivation.forward))
    if os.environ.get("MLP_OP_NO_SOURCE_CHECK") == "1":
        return {k: True for k in SRC}
    return {k: SRC[k] in KNOWN[k] for k in SRC}


_MINE = (norm_forward, mlp_forward, layer_forward)


def _patch(mod, fn):
    if "forward" in mod.__dict__:
        return False
    mod.forward = types.MethodType(fn, mod)
    return True


def install(model, verbose=True, layers=True):
    """Route the model's Qwen3_5MLP (SwiGLU), the decoder layers' input_layernorm / post_attention_layernorm and the
    text model's final norm (RMSNorm), and with layers=True each Qwen3_5DecoderLayer (residual add + norm) through the
    ops: instance attributes, the classes are untouched; attention's q_norm / k_norm and everything else stay as they
    are. Loads the library first, so a missing build fails here and not in the first step. Returns the counts."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
    if not hasattr(ops(), "swiglu_fwd"):
        raise RuntimeError(f"{_LIB[0]} has no swiglu_fwd: a build from before N6d (e.g. understudy_ops_arm_n6a.so); "
                           f"use the library built from lib/mlp_op.cpp (MLP_FUSED.md)")
    ok = source_check(mq)
    n = {"mlp": 0, "norm": 0, "layer": 0}
    for m in model.modules():
        if isinstance(m, mq.Qwen3_5MLP):
            if ok["mlp"] and _is_silu(m.act_fn) and _patch(m, mlp_forward):
                n["mlp"] += 1
        elif isinstance(m, mq.Qwen3_5DecoderLayer):
            norms = (m.input_layernorm, m.post_attention_layernorm)
            if ok["norm"]:
                n["norm"] += sum(_patch(x, norm_forward) for x in norms if type(x) is mq.Qwen3_5RMSNorm)
            if layers and ok["layer"] and ok["norm"] and all(type(x) is mq.Qwen3_5RMSNorm for x in norms) \
                    and _patch(m, layer_forward):
                n["layer"] += 1
        elif isinstance(m, mq.Qwen3_5TextModel):
            if ok["norm"] and type(m.norm) is mq.Qwen3_5RMSNorm and _patch(m.norm, norm_forward):
                n["norm"] += 1
    if verbose:
        bad = [f"{k} (source {SRC[k]})" for k, v in ok.items() if not v]
        print(f"fused mlp: {n['mlp']} MLP (SwiGLU), {n['norm']} RMSNorm, {n['layer']} decoder layers (residual add + "
              f"norm) -> mlp_op (library {_LIB[0]}, {torch.get_num_threads()} threads)"
              + (f"; NOT patched, transformers code differs from 5.17.0: {', '.join(bad)}" if bad else ""), flush=True)
    return n


def uninstall(model):
    """Undo install. Returns the number of modules restored."""
    k = 0
    for m in model.modules():
        f = m.__dict__.get("forward")
        if f is not None and getattr(f, "__func__", None) in _MINE:
            del m.forward
            k += 1
    return k
