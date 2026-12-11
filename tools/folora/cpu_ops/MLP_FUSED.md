# N6d: fused SwiGLU, RMSNorm and residual add (mlp_op)

The elementwise work between the projections of every Qwen3.5 decoder layer becomes three fused C++ ops on the CPU,
forward and backward: SwiGLU in the MLP, RMSNorm (the decoder layers' two norms and the final norm) and the residual add
after the token mixer, fused into the post-attention norm. On the phone (OnePlus 15, one 744-token step with fused GDN
and fused LoRA, 14.4 s) this glue cost about 1.2 s in many small PyTorch ops: `silu` 0.235 s, the SwiGLU `mul` 0.144 s,
`silu_backward` 0.135 s and the backward's two products (~0.14 s, estimated), ~0.3 s of `pow` / `mean` / `rsqrt` / `mul`
in the norms, and 0.27 s of residual `add` / `add_`. Files:

- `lib/mlp_op.cpp`: the ops, a `STABLE_TORCH_LIBRARY_FRAGMENT(nputrain, …)` next to gdn_op.cpp's and lora_op.cpp's,
  built into `lib/understudy_ops_{x86,arm}.so` by `lib/build.sh` (the other three objects are byte-identical to N6a's).
- `mlp_op.py`: the autograd nodes, `install(model)` / `uninstall(model)`, `STATS`.
- `test_mlp_op.py`: tests, timing, cross-platform digests; `results/mlp_*`: this note's results.
- `fused_mlp_wiring.patch`: `--fused-mlp` for `research/personalize/train_personal.py` at nputrain HEAD (the trainer in
  the working tree stays as tonight's run expects it); `mlp_wiring_test.sh`: its test on the 5090 (section 8).
- `../phone/prof_npu.py`: counts `nputrain::swiglu*` / `rmsnorm*` / `add_rmsnorm*` as "fused MLP / norm operators"
  (it put every non-LoRA `nputrain::` op under GDN).

## 1. Interface

```
nputrain::swiglu_fwd(Tensor g, Tensor u) -> Tensor                                   h
nputrain::swiglu_bwd(Tensor dh, Tensor g, Tensor u) -> (Tensor, Tensor)              dg, du
nputrain::rmsnorm_fwd(Tensor x, Tensor w, float eps) -> (Tensor, Tensor)             y, rstd
nputrain::add_rmsnorm_fwd(Tensor x, Tensor r, Tensor w, float eps) -> (Tensor, Tensor, Tensor)   s, y, rstd
nputrain::rmsnorm_bwd(Tensor dy, Tensor x, Tensor w, Tensor rstd, Tensor? dres=None) -> Tensor   dx
nputrain::mlp_simd(Tensor x) -> int                                                  1 = NEON build (tests)
```

g, u, dh: one shape, bf16 or fp32. x, r, dy, dres: one shape [..., D], bf16 or fp32; w [D] bf16 or fp32 (used as
1 + float(w), as Qwen3_5RMSNorm); rstd fp32, one per row. Outputs are new tensors in the io dtype. With R() the rounding
to the io dtype (bf16: to nearest even, NaN → 0x7fc0, as c10; fp32: none):

| op | computes (fp32 inside) | PyTorch reference it replaces |
|---|---|---|
| swiglu_fwd | a = R(g / (1 + exp(−g))), h = R(a · u) | `SiLUActivation(g) * u` |
| swiglu_bwd | s = 1 / (1 + exp(−g)); da = R(dh · u); du = R(dh · a); dg = R((da · s) · (1 + g · (1 − s))) | MulBackward0, SiluBackward0 |
| rmsnorm_fwd | rstd = 1 / sqrt(Σx² / D + eps); y = R((x · rstd) · (1 + w)) | `Qwen3_5RMSNorm.forward` |
| add_rmsnorm_fwd | s = R(x + r), then rmsnorm_fwd(s) | `residual + hidden_states`, the norm |
| rmsnorm_bwd | dn = dy · (1 + w); c = rstd³ · Σ(dn · x) / D; dx = R(rstd · dn − c · x); with dres: dx = R(dres + R(…)) | the norm's autograd graph, autograd's bf16 sum of the residual's two gradients |

Python (`mlp_op.py`):

- `SwigluFn.apply(g, u)`: saves g, u; the backward recomputes the exp (one per element).
- `RmsNormFn.apply(x, w, eps)`: saves x, w, rstd. w gets no gradient (frozen).
- `RmsNormResFn.apply(x, w, eps) -> (x, y)`: input_layernorm with the residual passed through it (returned as is, so
  autograd hands it the residual's gradient): its backward is `rmsnorm_bwd(dy, x, w, rstd, dres)`, which also does the
  accumulation autograd did in bf16.
- `AddRmsNormFn.apply(x, r, w, eps) -> (s, y)`: saves s, w, rstd; one gradient `R(ds + R(norm's))` for both summands.
- `install(model, verbose=True, layers=True)`: instance `forward`s (the classes are untouched) for every `Qwen3_5MLP`
  whose activation is SiLU, the `input_layernorm` / `post_attention_layernorm` of every `Qwen3_5DecoderLayer`, the
  `Qwen3_5TextModel`'s final `norm`, and (layers=True) every `Qwen3_5DecoderLayer`. Prints `fused mlp: <n> MLP
  (SwiGLU), <n> RMSNorm, <n> decoder layers (residual add + norm) -> mlp_op (library …)` and returns the counts (4B:
  32, 65, 32). Attention's q_norm / k_norm, the GDN's gated norm, attention, GDN, the LoRA branch, the NPU client and
  the head are not touched. `uninstall(model)` restores the modules.
- `STATS = {"fused", "fallback", "swiglu", "rmsnorm", "add_rmsnorm"}`: op applications by kind ("fused" is their sum)
  and calls of a patched module that took the original path. Counted before the op (a non-reentrant checkpoint ends its
  recompute by raising inside a save_for_backward). Per 744-token micro-batch with checkpointing: swiglu 64, rmsnorm 65,
  add_rmsnorm 64, fused 193, fallback 0.
- Fallbacks (original forward, counted): eval mode (the `--detach-prompt` prefix), inputs that are not bf16 / fp32 CPU
  tensors, a norm weight that needs a gradient, a non-SiLU activation (not patched at all), and in the decoder layer a
  token-mixer output whose dtype differs from the residual's (fp32 model under autocast: the reference's add with its
  type promotion, then the norm through its own patch).
- `install` hashes the source of `Qwen3_5DecoderLayer.forward`, `Qwen3_5RMSNorm.forward` + `_norm`, `Qwen3_5MLP.forward`
  + `SiLUActivation.forward` (comment and blank lines dropped) and patches a part only if its hash is the one of
  transformers 5.17.0 (the 5090's and the phone's wheel: modeling_qwen3_5.py md5 2e75902a… on both); otherwise it
  leaves that part alone and says so. `MLP_OP_NO_SOURCE_CHECK=1` skips the check.
- Library: `$UNDERSTUDY_OPS`, else `lib/understudy_ops_arm.so` on aarch64 and `lib/understudy_ops_x86.so` elsewhere: the
  file gdn_op.py and lora_op.py load (one library carries understudy, gdn, lora and mlp ops). `install` fails at once if
  the library has no `swiglu_fwd` (e.g. `understudy_ops_arm_n6a.so`).

## 2. The decoder layer

```
transformers (per layer)                         fused
residual = h                                     res, n1 = RmsNormResFn(h, w1)          # res is h
n1 = input_layernorm(h)                          a = mixer(n1)                          # unchanged (GDN / attention)
a = mixer(n1)                                    s, n2 = AddRmsNormFn(res, a, w2)
s = residual + a                                 m = mlp(n2)                            # gate, up, SwigluFn, down
n2 = post_attention_layernorm(s)                 return s + m                           # torch add, as before
m = down(silu(gate(n2)) * up(n2))
return s + m
```

The patched layer forward replicates transformers 5.17.0's (the mixer call and its arguments verbatim). The second
residual add (s + m) stays a torch add: fusing it into the next layer's norm would move work across the checkpoint
boundary, and a non-reentrant checkpoint's recompute stops after the layer's last saved tensor (down_proj's LoRA), so
that add is not recomputed (32 calls per step). The MLP calls gate_proj before up_proj as the original, so the LoRA
dropout seeds (lora_op, ChunkedDropout) are drawn in the same order.

## 3. Kernels

- One parallel region per op on torch's pool: `parallel_for(0, nthreads, 1)` starts the workers, each takes fixed-size
  tasks from an atomic counter (GDN_FUSED.md 7). SwiGLU: tasks of 16384 elements (419 for [744, 9216]); norms: tasks of
  max(1, min(256, 16384 / D)) whole rows (6 rows for D = 2560, 124 tasks for 744 rows). All checks before the region,
  workers `noexcept`, no workspace.
- 4-lane vectors: NEON intrinsics on aarch64, GCC vector extensions with SSE4.1 / FMA on x86 (lora_op.cpp's scheme).
  bf16 is read by a shift and rounded with c10's integer round-to-nearest-even.
- exp: gdn_op.cpp's `vexpf` (Cephes polynomial, Cody-Waite reduction, explicit fma, ~1 ulp; clamping and a two-step
  2^n for the subnormal and overflow ranges; NaN stays NaN). SiLU and sigmoid by torch's formulas, with true divisions.
- A row's sums (Σx², Σ dn·x): 4 accumulators of 4 lanes over 16-element chunks (element k in lane k mod 16, fma), the
  last chunk zero padded, then (A0 + A1) + (A2 + A3) and (l0 + l1) + (l2 + l3). mean = sum / D, rstd = 1 / sqrt(var + eps)
  (torch's mean is sum / D; torch.rsqrt on aarch64 is `sqrt().reciprocal()`, so the op matches the phone's).
- Partial vectors and chunks go through zero-padded copies, so every element takes the same operations wherever it falls:
  results do not depend on the shape split, the thread count or the schedule.
- aarch64 objdump (GCC 12, `-O3 -march=armv8.2-a+fp16+dotprod -ffp-contract=off`): no stack access in any hot loop
  (only the tail copies use the stack). Per 16 elements: SwiGLU forward 220 instructions (bf16) / 156 (fp32), 4 fdiv;
  backward 316 / 200, 8 fdiv; the norms' row loops 50–100 instructions per 16 elements.

## 4. Numerics

- **The rounding points are the reference's.** Under the trainer's bf16 autocast every op here reads and writes bf16
  tensors and computes in fp32; the op rounds exactly where the PyTorch graph holds a bf16 tensor: silu's output, the
  product, s, y; in the backward silu's output gradient, dg, du, the norm's input gradient and its sum with the residual's
  gradient. Everything between is fp32, as in the reference (Qwen3_5RMSNorm upcasts, uses (1 + w) and casts back after
  the product). So fused and unfused differ only where an fp32 intermediate differs in its last bits and that moves a
  bf16 rounding.
- **Where the fp32 intermediates differ**: exp (Cephes here; Sleef u10 in x86 torch and in the aarch64 wheel if built with
  Sleef, else glibc), the order of a row's sums (torch's vectorized reduction order differs between its own x86 and NEON
  builds), x86 torch's AVX-512 `rsqrt` (equal to 1 / sqrt in 99.36% of values; aarch64 torch's is 1 / sqrt), and
  torch's compiler may contract `1 + x(1 − s)` into an fma (x86 torch's fp32 silu_backward matches the contracted form in
  96.6% of elements and the uncontracted one in 75.6%, the rest from its exp; rounded to bf16 both match 100%).
- **Measured against torch (x86, bf16, every model shape)**: SwiGLU h, dg, du bitwise equal in 100% of elements; norms:
  y ≥ 99.989%, dx ≥ 99.994%, dx + dres ≥ 99.997%, the add's s 100%; every other element 1 bf16 ulp off (2 for
  R(dres + R(dx)): a 1-ulp difference in the inner R(dx) followed by ties to even in opposite directions; the reference
  rounds the same way).
- **Determinism**: every element is computed by one task with fixed operations: bitwise equal over 1, 2, 3, 8 threads and
  repeats. The checkpoint recompute reproduces the forward bitwise (tested, section 5).
- **x86 = aarch64**: explicit fma in the same order on both ISAs, `-ffp-contract=off`, the same integer rounding and the
  same exp. `test_mlp_op.py digest --compare results/mlp_digest_x86.json` checks it on the phone (24 cases: 10 SwiGLU, 14
  norm / add-norm with zero, tiny (1e-30) and huge (1e20, x² overflows) rows; SwiGLU with g up to ±110 for exp's
  clamping, overflow and subnormal paths). x86 has no DAZ/FTZ in torch's worker threads (checked: subnormal inputs kept).
- **Unsure**: (1) whether the phone's torch silu uses Sleef or glibc expf: it only changes how often a bf16 silu output
  differs by 1 ulp from the unfused run (x86: 0 of 18.9 M elements); (2) the bf16 noise of a step: any last-bit change of one
  op (e.g. another fp32 order of RMSNorm's sum) moves bf16 LoRA gradients by ~1–2.5e-2 (normwise max) in these tests;
  fused vs unfused sits at that floor (section 5).

## 5. Tests (5090, x86, 8 threads; `results/mlp_all.{log,json}`, `results/mlp_model_real.{log,json}`)

`test_mlp_op.py all`: **PASS** (unit 68/68, det 8/8, model all).

- **unit**: SwiGLU [M, 9216], RMSNorm and add + RMSNorm [M, 2560], M ∈ {1, 7, 33, 744, 2048}, plus odd shapes (D or the
  element count not a multiple of 4 / 16: 1, 5, 37, 100, 4099, 3-D), × {fp32, bf16}, against (a) an fp64 evaluation with
  the same rounding points and (b) the transformers modules through autograd under bf16 autocast. fp32: max |op − ref| /
  max |ref| ≤ 3.2e-7 (spec) and ≤ 2.1e-7 (torch) for every output (limit 1e-5); rstd 2.9e-7. bf16: at most 1 ulp (2 for
  the residual sum) and ≥ 99.989% bitwise equal against both references. Empty inputs; 7 bad-argument cases raise. Rows
  of D < 4 are not checked for dx (the gradient is mostly cancellation: D = 1 gives dn · rstd · eps / (x² + eps)).
- **det**: 4 shape sets (744 and 2048 rows, odd and 3-D shapes) × 2 dtypes, all ops, threads 8, 1, 2, 3, 8: 8/8 bitwise.
- **model**: a small Qwen3.5 from the real config class (4 layers: 3 GDN + 1 attention; hidden 136, MLP 344, so the
  partial-chunk paths run; synthetic weights at O(1) activations, nonzero norm weights), PEFT LoRA r 16 on all 12 targets,
  `enable_input_require_grads`, non-reentrant gradient checkpointing, 97 tokens; and with Qwen3.5-4B's widths (`--real`:
  2560 / 9216, 16 × 256 attention heads, 16 / 32 × 128 GDN heads, 4 layers, 744 tokens). Fused vs unfused, next to the
  noise floor (unfused with RMSNorm's mean summed in another fp32 order, against unfused):

| model | variant | loss rel. diff (floor) | LoRA grads max / median (floor) |
|---|---|---|---|
| small | bf16 autocast, PEFT dropout | 2.1e-7 (2.1e-7) | 1.1e-2 / 5.4e-3 (1.1e-2 / 5.5e-3) |
| small | bf16 autocast, lora_op | **bitwise** (bitwise) | **62/62 bitwise** |
| small | fp32 | **bitwise** | 1.9e-5 / 2.3e-6 (2.1e-5 / 2.2e-6) |
| small | fp32 model under autocast | 3.2e-5 (3.2e-5) | 1.4e-2 / 6.6e-3 (1.2e-2 / 6.6e-3) |
| 4B widths | bf16 autocast, PEFT dropout | 7.0e-5 (7.0e-5) | 2.6e-2 / 1.6e-2 (2.1e-2 / 1.25e-2) |
| 4B widths | bf16 autocast, lora_op | 3.7e-5 (5.4e-5) | 2.3e-2 / 1.4e-2 (1.9e-2 / 1.1e-2) |
| 4B widths | fp32 | **bitwise** | 1.9e-5 / 4.2e-6 (1.8e-5 / 3.9e-6) |
| 4B widths | fp32 model under autocast | 3.1e-5 (1.4e-5) | 2.2e-2 / 1.3e-2 (2.6e-2 / 1.2e-2) |

  In the small bf16 model every norm output of the forward is bitwise the unfused one except one element of the final
  norm (1 ulp); the floor run, one changed sum order, moves the gradients as much. Also: STATS = 6 per layer + 1 (25),
  0 fallbacks; the checkpoint recompute gives every op's outputs bitwise equal to the forward's, in reverse layer order;
  the fused model with and without checkpointing is bitwise equal (bf16; torch's own fp32 path is not, fused or not);
  `layers=False` (norms and SwiGLU only) is as close; fp32 model under autocast: the 8 add + norm calls fall back as
  designed.
- **fallbacks**: eval mode (all 17 patched calls take the original forward: logits bitwise equal to the unpatched
  model); a norm weight that needs a gradient (that norm or layer falls back, the weight gets its gradient, the run
  equals the unfused one within the floor); a GELU MLP is not patched; uninstall restores all 13 modules; the source
  check passes on transformers 5.17.0.

## 6. x86 timings (`results/mlp_bench.{log,json}`)

M = 744, bf16, 8 threads, shared Xeon 8470Q under load (load average 27–37), medians of 15; ms per call. torch: the
transformers modules through autograd under bf16 autocast; fused: the autograd nodes; op: the raw ops. The layer glue is
one decoder layer's n1 = norm1(h), s = h + a, n2 = norm2(s), silu(g) · u, s + m and its backward from the four upstream
gradients (mixer and projections replaced by leaves): 64 forwards (forward + recompute) and 32 backwards per step.

| what | per step (fwd, bwd) | torch fwd / bwd | fused fwd / bwd | op fwd / bwd |
|---|---|---|---|---|
| SwiGLU [744, 9216] | 64, 32 | 1.71 / 2.52 | 2.63 / 3.84 | 2.60 / 3.74 |
| RMSNorm [744, 2560] | 1, 1 | 0.59 / 1.47 | 0.21 / 0.28 | 0.20 / 0.23 |
| layer glue | 64, 32 | 2.84 / 5.93 | 3.00 / 4.27 | |
| **one 744-token step** | | **0.374 s** | **0.329 s** | |

- On x86 PyTorch's SwiGLU runs AVX-512 kernels (16 lanes, Sleef exp) and beats the op's 4-lane code, which mirrors the
  NEON code instruction for instruction (it is not tuned for AVX-512); the norms are 3–5x faster fused, and the backward
  of the layer glue (two norms with the residual sums) 28% faster. On the phone PyTorch runs 4-lane NEON code too and
  its per-call times are 3–4x x86's (silu 3.7 ms, the bf16 mul 2.25 ms per [744, 9216] call), so these x86 times say
  little about the phone's. From the instruction counts (section 3) a SwiGLU forward should take ~1–1.5 ms and its
  backward ~2–2.5 ms on the phone's 8 cores, against ~6 and ~8.7 ms now: about 0.5 s per step from SwiGLU, ~0.25 s from
  the norms and ~0.15 s from the residual adds, i.e. 0.8–1 s of the 14.4 s step.
- Fused and unfused layer glue agree bitwise in n1 99.9991%, n2 99.998%, the SwiGLU product and s + m 100%, and in the
  five input gradients 99.997–100%.

## 7. gdn_op and lora_op unchanged (`results/mlp_unchanged/`)

- gdn_op.cpp's, lora_op.cpp's and understudy_ops.cpp's compile lines are unchanged; their objects are byte-identical to a
  build of nputrain HEAD's sources (`gdn_op_x86.o` 3a6784dd…, `gdn_op_arm.o` 3826ae34…, `lora_op_x86.o` 6cc612d6…,
  `lora_op_arm.o` da81c6cd…, `understudy_ops_{x86,arm}.o` fc7a80a6… / a592764f…). That HEAD build reproduces the phone's
  N6a library exactly (`understudy_ops_arm.so` 04c6b5b2…, x86 73ae41f3…).
- `test_lora_op.py digest` and `gdndigest` with the new x86 library: bitwise equal to the HEAD library's at 8, 1 and 3
  threads (14/14 and 8/8 each), and to N6a's committed `results/lora_digest_x86.json` / `gdn_digest_base.json`.
- `lib/test_load.py`: OK. `test_gdn_op.py load`: OK (6.8e-16). `test_gdn_op.py unit` (synthetic): 38 checks, 0 failed.

## 8. Trainer: `--fused-mlp` (`fused_mlp_wiring.patch`)

`git apply research/nputrain/cpu_ops/fused_mlp_wiring.patch` (against train_personal.py at nputrain HEAD, which has
`--fused-gdn` and `--fused-lora`; `git apply --check` passes). As `--fused-lora`: `--fused-mlp` (store_true, default
None so that `run_args.json` of earlier runs still match for `--resume auto`), finds mlp_op.py next to the trainer or in
../nputrain/cpu_ops, calls `mlp_op.install(model)` after the LoRA wrappers, the NPU base layers and lora_op exist, adds
`"mlp": {"fused": .., "fallback": .., "swiglu": .., "rmsnorm": .., "add_rmsnorm": ..}` (since the last logged step) to
each `--step-log` line and prints `MLP_STATS {...}` at the end. Without the flag nothing else changes.

Tested on the 5090 (`mlp_wiring_test.sh`, `results/mlp_wiring.log`) on copies of the trainer with lora_wiring_tiny.py's
tiny random Qwen3.5 (3 GDN + 1 attention layer, hidden 64), bs 1, grad-accum 2, 3 steps, gradient checkpointing:

- `--fused-mlp`: 4 MLP, 9 RMSNorm, 4 layers patched; per step `"mlp": {"fused": 50, "fallback": 0, "swiglu": 16,
  "rmsnorm": 18, "add_rmsnorm": 16}` (2 micro-batches × 25). The same with `--fused-lora`, with `--fast-dropout 4
  --fast-lora-cast`, and with `--fused-gdn --fused-lora` (all three ops in one library). `--detach-prompt 8`: 26 fused
  + 34 fallback per step (the prompt pass runs in eval mode).
- Losses: steps 1–2 bitwise equal to the unpatched trainer with and without the flag; step 3 differs at 8e-6–4e-5, as
  two runs of the unpatched trainer differ from each other there (7.8e-5; this CPU path is not run-to-run reproducible
  at step 3, N6a saw the same).
- `--resume auto`: the patched trainer resumes a checkpoint written by the unpatched trainer; with `--fused-mlp` it
  refuses (`fused_mlp` differs), as it should.

## 9. On the phone, first

1. Library: `lib/understudy_ops_arm.so` (md5 9d3bd7ff8fb035de9a0b3324375066cc; carries understudy, gdn, lora and mlp
   ops; gdn and lora code identical to N6a's; 66 C-shim imports, the 64 of N6a's library plus aoti_torch_is_defined and
   aoti_torch_new_uninitialized_tensor, both in the aarch64 wheel's libtorch_cpu.so). Point `UNDERSTUDY_OPS` at it:
   gdn_op, lora_op and mlp_op must load one file (two libraries both registering `nputrain` fail).
2. `python test_mlp_op.py digest --compare results/mlp_digest_x86.json --threads 8` (torch only, ~2 s): expect `DIGEST
   PASS 24/24`, the NEON build bitwise equal to x86. This is the first run of the NEON code (compiled and inspected, not
   run). Then `test_lora_op.py digest --compare results/lora_digest_x86.json` (14/14) and `gdndigest` against the N6a
   library on the phone (`--lib understudy_ops_arm_n6a.so --out`, then the new one `--compare`: 8/8).
3. `python test_mlp_op.py unit --quick`, `det`, `model` (transformers + peft; `unit` without `--quick` builds fp64
   references up to 2048 × 9216). On the phone the "torch" comparisons measure agreement with its NEON / Sleef kernels.
4. `python test_mlp_op.py bench --threads 8`: SwiGLU, RMSNorm and the layer glue, fused vs PyTorch on the phone's cores.
5. Trainer with the patch: `--fused-mlp` next to `--fused-lora` / `--fused-gdn`; expect `fused mlp: 32 MLP (SwiGLU), 65
   RMSNorm, 32 decoder layers`, per step `"mlp": {"fused": 193 × grad_accum, "fallback": 0, …}` (with `--detach-prompt`,
   no checkpointing: 97 fused + 129 fallback per micro-batch, the prompt pass in eval mode), `MLP_STATS` at the end;
   the profile shows `nputrain::swiglu_*`, `rmsnorm_*`, `add_rmsnorm_fwd` (prof_npu.py: "fused MLP / norm operators")
   instead of silu, the SwiGLU mul, pow / mean / rsqrt and the residual adds. Losses are not bitwise the unfused run's
   (last-bit rounding, section 4); compare trajectories, and time ABBA as for N6a.

## 10. Open issues

- No ARM timing yet; the estimate above comes from instruction counts and the phone's profile.
- Outputs are fresh tensors (h 13.7 MB per SwiGLU forward, dg + du per backward); PyTorch's path allocates more of them.
  If the phone shows page faults on these, an output pool (as gdn_op's checkpoint blocks) would remove them.
- The second residual add (s + m, 32 calls per step) stays in torch (section 2).
- On x86 the SwiGLU is slower than PyTorch's AVX-512 kernels (section 6); a 16-lane x86 path with the same per-lane
  operations would keep the digests valid but only matters for x86.
