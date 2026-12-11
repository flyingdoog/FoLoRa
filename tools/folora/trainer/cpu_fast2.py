"""C1 (research/nputrain PLAN_FULL.md): three more CPU overheads of a training step, removed without changing the function
or its gradients beyond rounding. Each has its own flag in train_personal.py and is installed next to --fast-conv and
--fast-dropout; research/nputrain/test_cpu_fast2.py checks them against the unpatched path and an exact reference, and
research/nputrain/bench_cpu_fast2.py times the alternatives on the device that runs them.

--fast-gdn [blocked|solve]: Gated DeltaNet's chunked delta rule (transformers' torch_chunk_gated_delta_rule, which a CPU
  without flash-linear-attention runs) with the same arithmetic in the same precisions, minus its CPU overheads: the
  per-chunk slices and slice assignments (autograd zero-fills a full-size gradient for every chunk of every tensor,
  quadratic in the number of chunks), the two triangular solves per layer on one matrix (PyTorch solves a batch one
  matrix at a time; here one inverse, applied as batched products, with solve_triangular's backward), and per-chunk
  casts. The inverse is built from batched products (blocked) or by one solve against the identity (solve).
--fast-lora-cast: PEFT casts each LoRA layer's input to the fp32 adapter dtype and bf16 autocast casts it straight back
  for lora_A. Skipped where that round trip provably changes nothing (see _cast_input_dtype).
--fast-head K: the vocabulary head (tied, frozen 248320 x 2560 embedding) as K products over vocabulary slices, for the
  few dozen rows of --answer-logits. Its input gradient dX = dlogits W reduces over 248k rows for ~40 answer rows, which
  ran at 46 GFLOP/s on the phone; as a batched product over K slices summed in fp32 it parallelizes over the slices. No
  weight gradient is computed.
"""
import contextlib
import types

import torch
import torch.nn.functional as F

# ---------------------------------------------------------------- --fast-gdn


def _invert_unit_lower(a, seed=4):
    """(I + strictly_lower(a))^-1 for a batch of C x C matrices (C a power of two). The 4 x 4 diagonal blocks come
    first, from the nilpotent series (I + N)^-1 = (I - N)(I + N^2) (N^4 = 0) in batched 4 x 4 products; then each pass
    doubles the inverted diagonal blocks, [[A1, 0], [A21, A2]]^-1 = [[T1, 0], [-T2 A21 T1, T2]] with T1, T2 the
    inverses of A1, A2. Batched products instead of PyTorch's batched triangular solve, which runs one single-matrix
    BLAS solve after another (20 GFLOP/s on the phone). The 4 x 4 seed skips the passes on 1 x 1 and 2 x 2 blocks, whose
    strided copies cost more than their products (x86, 8 threads: 1.8 instead of 3.3 ms). Larger seeds are faster but
    lose accuracy: the series forms N^4, N^8 explicitly, and where keys are correlated (deep layers: entries of N near
    1) these grow and cancel. On real inputs a 16 x 16 seed had 80 times the doubling's error, a 4 x 4 seed the same."""
    c = a.shape[-1]
    a = a.reshape(-1, c, c).contiguous()
    n, b0 = a.shape[0], min(seed, c)

    def diag_blocks(x, s):  # the diagonal s x s blocks of x, as a view [n, c // s, s, s]
        return x.view(n, c // s, s, c // s, s).diagonal(dim1=1, dim2=3).permute(0, 3, 1, 2)

    nil = diag_blocks(a, b0).tril(-1).reshape(-1, b0, b0)
    t0, p = torch.eye(b0, dtype=a.dtype, device=a.device) - nil, nil
    for _ in range(b0.bit_length() - 2):  # (I - N), then a factor (I + N^(2^j)) for each 2 <= 2^j < b0
        p = p @ p
        t0 = t0 + t0 @ p
    t = torch.zeros_like(a)
    diag_blocks(t, b0).copy_(t0.view(n, c // b0, b0, b0))
    s = 2 * b0
    while s <= c:
        h, ab, tb = s // 2, diag_blocks(a, s), diag_blocks(t, s)  # tb is a view of t: written in place
        tb[..., h:, :h] = -(tb[..., h:, h:] @ (ab[..., h:, :h] @ tb[..., :h, :h]))
        s *= 2
    return t


class _UT(torch.autograd.Function):
    """(U, W) = T (Vb, Kb) with T = (I + strictly_lower(A))^-1, in fp32: what the original's two
    solve_triangular(A, ., upper=False, unitriangular=True) calls return. The backward is solve_triangular's with T
    applied instead of solved against: dVb = T^T dU, dKb = T^T dW, dA = strictly_lower(-(dVb U^T + dKb W^T)).
    inverse: "blocked" (_invert_unit_lower, batched products) or "solve" (one solve against the identity)."""

    @staticmethod
    def forward(ctx, a, vb, kb, inverse):
        with torch.autocast(a.device.type, enabled=False):
            if inverse == "blocked":
                t = _invert_unit_lower(a).view(a.shape)
            else:
                t = torch.linalg.solve_triangular(a, torch.eye(a.shape[-1], dtype=a.dtype, device=a.device),
                                                  upper=False, unitriangular=True)
            u, w = t @ vb, t @ kb
        ctx.save_for_backward(t, u, w)
        return u, w

    @staticmethod
    def backward(ctx, du, dw):
        t, u, w = ctx.saved_tensors
        with torch.autocast(t.device.type, enabled=False):
            tt = t.mT
            dvb, dkb = tt @ du, tt @ dw
            da = (dvb @ u.mT).add_(dkb @ w.mT).neg_().tril_(-1)
        return da, dvb, dkb, None


def chunk_gated_delta_rule(query, key, value, g, beta, chunk_size=64, initial_state=None, output_final_state=False,
                           use_qk_l2norm_in_kernel=False, inverse="blocked", **kwargs):
    """Drop-in for transformers' torch_chunk_gated_delta_rule (5.17, modeling_qwen3_5.py), same arguments and results.

    Same arithmetic and precisions: inputs to fp32, l2norm and the 1/sqrt(dk) scale in fp32, chunks of 64, the
    within-chunk decay masks, the UT system (I + strictly_lower(beta K K^T * decay)) solved in fp32; the matrix products
    the original writes with `@` run in the autocast dtype when autocast is on (bf16 in training) and in fp32 otherwise,
    the elementwise work in fp32. What changes:
    - the two solves on the UT system become one inverse T, applied to beta V and to the decayed beta K in fp32 (_UT);
    - the chunk loop takes its operands from unbind of chunk-major tensors (each chunk's operand is one dense block) and
      returns its outputs through one cat (no per-chunk select or slice assignment, whose backward zero-fills full
      tensors);
    - products that share an operand run as one product on stacked rows (beta K and Q against K^T; the chunk's state
      reads K_cumdecay S and Q S; the chunk's attention and state update against v_new), so each shared operand is
      cast once and its gradient is one product, rounded once (the original rounds two and adds them in fp32);
    - the chunk outputs stay in the product dtype (the original rounds them there, then stores them in fp32 and casts
      back); the zero initial state's products and the discarded final state update are skipped.
    The results are therefore not bitwise the original's: they differ at rounding level. Against an fp64 evaluation
    on real layer inputs, bf16 outputs and gradients are as accurate as the original's or better; in fp32 the outputs
    are as accurate, and the value and beta gradients, which pass through T applied as a product rather than a
    solve, carry 1.3 and 1.15 times the original's ~7e-7 error (up to 1.5 times in a layer).
    inverse: "blocked" or "solve" (_UT); chunk sizes that are not a power of two use "solve".
    """
    from transformers.models.qwen3_5.modeling_qwen3_5 import l2norm

    f32, dt, dev = torch.float32, query.dtype, query.device.type
    amp = torch.is_autocast_enabled(dev)
    mm = torch.get_autocast_dtype(dev) if amp else f32  # what the original's `@` computes in
    exact = torch.autocast(dev, enabled=False) if amp else contextlib.nullcontext()
    b, length, _, dk = key.shape
    h, dv = value.shape[-2:]
    c = chunk_size

    q, k, v, beta, g = [x.transpose(1, 2).to(f32, memory_format=torch.contiguous_format)
                        for x in (query, key, value, beta, g)]
    if use_qk_l2norm_in_kernel:
        q, k = l2norm(q, dim=-1, eps=1e-6), l2norm(k, dim=-1, eps=1e-6)
    q = q * dk ** -0.5
    pad = (c - length % c) % c
    q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
    beta, g = (F.pad(x, (0, pad)) for x in (beta, g))
    n = (length + pad) // c
    v_beta, k_beta = v * beta[..., None], k * beta[..., None]
    q, k, k_beta, v_beta = (x.reshape(b, h, n, c, x.shape[-1]) for x in (q, k, k_beta, v_beta))
    g = g.reshape(b, h, n, c).cumsum(-1)  # log of the decay since the chunk start
    upper = torch.ones(c, c, dtype=torch.bool, device=q.device).triu(1)
    decay = (g[..., :, None] - g[..., None, :]).masked_fill(upper, float("-inf")).exp()
    ut, attn = (torch.cat([k_beta, q], -2).to(mm) @ k.transpose(-1, -2).to(mm)).split(c, -2)
    ut, attn = ut * decay, attn * decay
    eg = g.exp()[..., None]
    with exact:  # the original solves in fp32 (solve_triangular is not an autocast op)
        u, w = _UT.apply(ut, v_beta, k_beta * eg, inverse if c & (c - 1) == 0 else "solve")
    # per chunk (unbind(0) of [n, b, h, ., .]): K_cumdecay and decayed Q [2c, dk]; attention and decayed K^T [c + dk, c]
    reads = torch.cat([w.movedim(2, 0), (q * eg).movedim(2, 0)], -2).to(mm).unbind(0)
    k = k * (g[..., -1:] - g).exp()[..., None]
    writes = torch.cat([attn.movedim(2, 0), k.transpose(-1, -2).movedim(2, 0)], -2).to(mm).unbind(0)
    chunk_decay = g[..., -1].exp()[..., None, None].unbind(2)
    u = u.unbind(2)

    s = None if initial_state is None else initial_state.to(device=q.device, dtype=f32)
    outs = []
    for i in range(n):
        if s is None:  # zero state: nothing to read
            v_new, o = u[i], None
        else:
            ws, o = (reads[i] @ s.to(mm)).split(c, -2)
            v_new = u[i] - ws
        if i == n - 1 and not output_final_state:  # the last state update is discarded
            r = writes[i][..., :c, :] @ v_new.to(mm)
        else:
            r, kv = (writes[i] @ v_new.to(mm)).split([c, dk], -2)
            s = kv.to(f32) if s is None else s * chunk_decay[i] + kv
        outs.append(r if o is None else o + r)
    out = torch.cat([x.transpose(1, 2) for x in outs], 1)[:, :length]  # [b, length, h, dv]
    return out.to(dt, memory_format=torch.contiguous_format), s if output_final_state else None


def install_fast_gdn(inverse="blocked"):
    """Route the Gated DeltaNet layers to chunk_gated_delta_rule. Qwen3_5GatedDeltaNet.forward looks the function up as
    a module global at call time (the class decorator use_kernelized_func is a no-op without the `kernels` package), as
    for --fast-conv's causal_conv1d_fn. Returns a function that restores the original."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq

    assert inverse in ("blocked", "solve"), inverse
    old, rule = mq.torch_chunk_gated_delta_rule, chunk_gated_delta_rule

    def patched(*args, **kw):
        return rule(*args, inverse=inverse, **kw)

    mq.torch_chunk_gated_delta_rule = patched
    print(f"fast gdn: chunked delta rule replaced (inverse: {inverse})")
    return lambda: setattr(mq, "torch_chunk_gated_delta_rule", old)


# ---------------------------------------------------------------- --fast-lora-cast


def _dropout_dtype_exact(d, training=None):
    """True if d gives the same bf16 values for a bf16 input as for its fp32 copy rounded to bf16 afterwards (forward
    and backward): identity, or train_personal's ChunkedDropout (x masked, times an fp32 scale: the bf16 kernel computes
    the product in fp32 and rounds once). nn.Dropout in training draws a bf16 mask scaled by 1/(1-p) rounded to bf16.
    training: judge d as if in that mode (default: its current mode)."""
    training = d.training if training is None else training
    return (isinstance(d, torch.nn.Identity) or not training or getattr(d, "p", None) == 0
            or getattr(d, "dtype_exact", False))


def _cast_input_dtype(self, x, dtype):
    """PEFT's LoraLayer._cast_input_dtype, minus the cast when it is a round trip: under autocast with x already in
    the autocast dtype, an fp32 adapter (PEFT upcasts bf16 adapters), vanilla LoRA and a dtype-exact dropout, lora_A's
    autocast cast returns x's own values, so x reaches lora_A unchanged, and the gradient is rounded to bf16 once
    either way."""
    if x is not None and dtype == torch.float32 and x.dtype != dtype and not self.lora_variant:
        dev = x.device.type
        if (torch.is_autocast_enabled(dev) and torch.get_autocast_dtype(dev) == x.dtype
                and all(_dropout_dtype_exact(self.lora_dropout[a]) for a in self.active_adapters
                        if a in self.lora_dropout)):
            return x
    return type(self)._cast_input_dtype(self, x, dtype)


def install_fast_lora_cast(model):
    """Give every PEFT LoRA Linear the guarded cast; returns a function that restores PEFT's. Reports how many layers
    can skip the cast in training (the others keep it: nn.Dropout with p > 0, i.e. no --fast-dropout)."""
    from peft.tuners.lora.layer import Linear

    layers = [m for m in model.modules() if isinstance(m, Linear)]
    for m in layers:
        m._cast_input_dtype = types.MethodType(_cast_input_dtype, m)
    n_train = sum(all(_dropout_dtype_exact(d, training=True) for d in m.lora_dropout.values()) for m in layers)
    print(f"fast lora cast: {len(layers)} LoRA layers, {n_train} of them skip the cast in training")

    def undo():
        for m in layers:
            del m._cast_input_dtype
    return undo


# ---------------------------------------------------------------- --fast-head


class _VocabSplitLinear(torch.autograd.Function):
    """x W^T with W [V, H] in K vocabulary slices: the forward as one batched product (the same dot products over H;
    in bf16 the logits equal F.linear's bitwise with x86 oneDNN, another GEMM's blocking may round differently), the
    input gradient as K partial products dlogits[:, slice] W[slice] in one batched product, summed in fp32; the weight
    gradient only if W requires it. CPU GEMMs have no fp32 output for bf16 operands (aten::bmm.dtype is not implemented
    for CPU), so each partial is rounded to bf16 before the sum: about one more bf16 rounding of dX than F.linear's."""

    @staticmethod
    def forward(ctx, x, w, k):
        v, hd = w.shape
        c = v // k
        ctx.k, ctx.x_dtype = k, x.dtype
        ctx.save_for_backward(x if ctx.needs_input_grad[1] else None, w)
        x2 = x.reshape(-1, hd)
        out = torch.bmm(x2.expand(k, *x2.shape), w.view(k, c, hd).transpose(1, 2))  # [k, m, c]
        return out.transpose(0, 1).reshape(*x.shape[:-1], v)

    @staticmethod
    def backward(ctx, grad):
        x, w = ctx.saved_tensors
        k, (v, hd) = ctx.k, w.shape
        c = v // k
        g = grad.reshape(-1, v)
        dx = dw = None
        if ctx.needs_input_grad[0]:
            parts = torch.bmm(g.reshape(-1, k, c).transpose(0, 1), w.view(k, c, hd))  # [k, m, hd]
            dx = parts.sum(0, dtype=torch.float32).to(ctx.x_dtype).view(*grad.shape[:-1], hd)
        if ctx.needs_input_grad[1]:
            dw = g.t() @ x.reshape(-1, hd)
        return dx, dw, None


def install_fast_head(model, k, max_rows=256):
    """Run the model's output head (a bias-free nn.Linear) through _VocabSplitLinear with K slices (V % K == 0) when it
    gets at most max_rows rows (--answer-logits: the answer positions); with more rows the head runs as before (its
    product is then well parallelized, and the sliced forward's reordering copy of the logits would cost a second
    logits tensor). Under autocast the operands are cast as autocast casts F.linear's, and the function runs in that
    dtype. Returns a function that restores the head."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    head = base.get_output_embeddings()
    assert head.bias is None and head.weight.shape[0] % k == 0, (head, k)

    def forward(x):
        w, dev = head.weight, x.device.type
        if x.numel() > max_rows * x.shape[-1]:
            return F.linear(x, w)
        if not torch.is_autocast_enabled(dev):
            return _VocabSplitLinear.apply(x, w, k)
        dt = torch.get_autocast_dtype(dev)
        with torch.autocast(dev, enabled=False):
            return _VocabSplitLinear.apply(x.to(dt), w.to(dt), k)

    head.forward = forward
    print(f"fast head: {head.weight.shape[0]} x {head.weight.shape[1]} in {k} slices for up to {max_rows} rows, "
          f"weight {'trainable' if head.weight.requires_grad else 'frozen: no weight gradient'}")
    return lambda: delattr(head, "forward")
