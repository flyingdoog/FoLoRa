# N6a: the fused LoRA op (lora_op)

PEFT's LoRA branch of one projection call (dropout, lora_A, lora_B, scaling, the add to the frozen output) becomes one
C++ op on the CPU, forward and backward. On the phone (OnePlus 15, one 744-token example, 24.95 s) that branch cost
about 3.4 s of bf16 `aten::mm`, 1.6 s of dropout application, ~2.3–2.5 s of mask drawing in the forward and again in
the recompute, and 1.5–2 s of scaling, adds and casts. Files:

- `lib/lora_op.cpp`: the ops, a `STABLE_TORCH_LIBRARY_FRAGMENT(nputrain, …)` next to gdn_op.cpp's definition, built
  into `lib/understudy_ops_{x86,arm}.so` by `lib/build.sh`.
- `lora_op.py`: `LoraFn` (autograd node), `install(model)` / `uninstall(model)` for PEFT's `lora.Linear`, `STATS`,
  and `keep_mask_ref` (the mask in int64 torch ops).
- `test_lora_op.py`: tests, benchmark, cross-platform digests. `results/lora_*`: this note's results.
- `fused_lora_wiring.patch`: `--fused-lora` for `research/personalize/train_personal.py`, kept as a patch so the
  trainer in the working tree stays as tonight's phone run expects it; `lora_wiring_test.sh` + `lora_wiring_tiny.py`:
  its test on the 5090 (section 8).

## 1. Interface

```
nputrain::lora_fwd(Tensor x, Tensor A, Tensor B, Tensor base, float s, float p, int seed) -> (Tensor, Tensor)
nputrain::lora_bwd(Tensor dy, Tensor x, Tensor A, Tensor B, Tensor h, float s, float p, int seed,
                   bool need_dx=True) -> (Tensor, Tensor, Tensor)
nputrain::lora_keep(Tensor x, float p, int seed) -> Tensor          # tests: the keep mask, bool [M, K]
nputrain::lora_workspace(Tensor x, bool release) -> int             # bytes held by the op's workspace
```

x [M, K] bf16 or fp32, A [r, K] fp32 (lora_A.weight), B [N, r] fp32 (lora_B.weight), base [M, N] in x's dtype,
1 ≤ r ≤ 32, M·K ≤ 2^32, 0 ≤ p < 1. With inv = fp32(1 / (1 − p)):

- forward: h = ((keep ⊙ x) Aᵀ) · inv, fp32 [M, r], returned and saved; y = rnd(base + s · (h Bᵀ)), computed in fp32
  and rounded once to base's dtype.
- backward: dhs = (s · (dy B)) · inv; dB = s · (dyᵀ h) [N, r]; dA = dhsᵀ (keep ⊙ x) [r, K]; dx = keep ⊙ (dhs A)
  [M, K] in x's dtype (an empty tensor when `need_dx` is false: then dA and dB are bitwise the same).

`LoraFn.apply(x, A, B, base, s, p, seed)` saves x, A, B, h and returns gradients for x (skipped when x needs none),
A, B and base (= dy). `install(model)` gives every `peft.tuners.lora.layer.Linear` an instance `forward`:
`base = self.base_layer(x)`, then `seed = int(torch.randint(1 << 62, (1,)))` from torch's global generator, then
`LoraFn` on the 2-D views, reshaped back. p comes from `lora_dropout[name].p` (nn.Dropout or train_personal's
ChunkedDropout), s from `scaling[name]`. PEFT's own forward runs instead (counted in `STATS["fallback"]`) in eval
mode, with merged or disabled adapters, with more than one active adapter, for LoRA variants (DoRA, …), without
dropout (p = 0), for adapter weights that are not fp32, for inputs that are not bf16/fp32 CPU tensors, and when the
base layer returns another dtype than x (then PEFT's vanilla branch is added to that output). Under autocast x and
base stay bf16 inside the op; A and B are the fp32 parameters. `install` fails at once if the library has no
`lora_fwd` (e.g. `understudy_ops_arm_c3.so`).

Library: `$UNDERSTUDY_OPS`, else `lib/understudy_ops_arm.so` on aarch64 and `lib/understudy_ops_x86.so` elsewhere
(the same file gdn_op.py loads; one library carries both ops). Tuning, read once at load:
`LORA_OP_KC` (B3's x columns per task, multiple of 8, default 64; changes no result) and `LORA_OP_NC` (B1's smallest
dy column block, multiple of 4, default 128; changes only the grouping of dh's partial sums, i.e. dx and dA's
rounding). Neither depends on the thread count.

## 2. Dropout mask

```
lowbias32(v):  v ^= v >> 16;  v *= 0x7feb352d;  v ^= v >> 15;  v *= 0x846ca68b;  v ^= v >> 16      (uint32)
key          = lowbias32(lo32(seed) ^ lowbias32(hi32(seed)))                                     (seed as uint64)
keep(i, k)   = (lowbias32(uint32(i·K + k) + key) >> 16) >= T,   T = floor(p · 65536 + 0.5)
```

P(keep) = 1 − T/65536: 0.949997 for p = 0.05 (scale 1/(1 − p), so E[keep/(1 − p)] = 0.999997). The mask is never
stored: the kernels hash 4 lanes at a time (2 vector multiplies, 6 shifts/xors, 1 compare per 4 elements).
`lora_op.keep_mask_ref(M, K, p, seed)` reproduces it bit for bit with int64 torch ops (the 32-bit multiplies split
into 16-bit halves). One seed per call from the global generator, as ChunkedDropout draws: a non-reentrant
checkpoint recompute restores the generator, redraws the same seed and recomputes the forward bitwise.

## 3. Kernels

Each pass is one parallel region on torch's pool: `parallel_for(0, nthreads, 1)` starts the workers, each takes
fixed-size tasks from an atomic counter (as gdn_op.cpp, GDN_FUSED.md 7: no core is assumed fast), every task writes
its own outputs, workers are `noexcept` and all checks happen before the first region. rp = r padded to 16 (or 32).

| pass | tasks | work |
|---|---|---|
| F0 | 512 rows of Aᵀ / 64 groups of Bᵀ | panels Aᵀ [K][rp], Bᵀ in 8-column groups [N/8][rp][8] |
| F1 | 8 rows of x | x masked chunk by chunk (512 columns) into a per-worker scratch, then 4 × rp register tiles over k (64 FMLA by element per 4 k, 20 loads); h · inv; h also packed [M/8][rp][8] |
| F2 | 32 rows × 256 columns of y | 8 × 8 register tiles over j (16 accumulators, 64 FMLA per 4 j, 16 loads), y = fma(acc, s, base), one rounding to bf16 (round to nearest even, NaN → 0x7fc0, as c10) |
| B1 | NC = 128 columns of dy (doubled until the dh partial sums fit in 4 MiB) | per 64-row sub-tile: dh partials over the task's columns (4-row tiles), dBᵀ over the rows (16 accumulators, 16 FMLA per row); dB complete per column |
| B2 | 8 rows | dhs = (s · Σ partials in task order) · inv; also packed [M/8][rp][8] |
| B3 | KC = 64 columns of x | per 64-row sub-tile: keep lanes + masked x into scratch, dx from 8 × 8 tiles over j (masked, rounded once), dAᵀ columns over the rows; dA complete per column |

x, dy and base are read as bf16 directly (shift by 16). The aarch64 build uses NEON intrinsics; x86 uses GCC vector
extensions with FMA3/SSE4.1 for the same operations (x86 only: the column tiles broadcast the scalar from memory,
as a lane broadcast there costs a shuffle per FMA; the same products). I checked the aarch64 objdump of every hot
loop: no accumulator spills (F1, F2, B1's two loops and B3's dA loop have no stack access at all; B3's dx loop
reloads one pointer per 64 FMLA). The first build stored the 8 × 8 tiles' accumulators to the stack every j step
because a partial-tile epilogue indexed them at run time; fixed. Workspace: one grow-only arena
(panels, packed h/dhs, ≤ 4 MiB of partials, per-worker scratch), `lora_op.workspace_bytes()`.

## 4. Numerics and determinism

- The task decomposition depends only on the shapes and every sum has a fixed order, so results are bitwise the
  same for any thread count and schedule, and on every call (tested: 1, 2, 3, 8 threads and repeats).
- All multiply-adds are explicit fused multiply-adds in the same order on both ISAs, and lora_op.cpp is compiled with
  `-ffp-contract=off` on both (no speed lost: the kernels use explicit FMAs). So the aarch64 build should give the x86
  build's numbers bitwise; `test_lora_op.py digest --compare results/lora_digest_x86.json` checks that on the phone
  (14 cases, hash-generated inputs, SHA-1 of y, h, dx, dA, dB and the mask).
- Against PEFT under bf16 autocast (which rounds dropout(x), A, B, both products, the scaled product and the sum to
  bf16), the op is more accurate: the branch is fp32 and y is rounded once; and its mask is another random stream
  with the same distribution. So it is not bitwise PEFT, by design.
- h accumulates over K sequentially in fp32: relative error up to 4.3e-6 at K = 9216 (fp64 truth), well inside what
  training needs (PEFT's bf16 path is ~1e-2).

## 5. Tests (5090, x86, 8 threads; `results/lora_all.{log,json}`)

`test_lora_op.py all`: **PASS** (unit 88/88, mask 36/36 bitwise, det 12/12, PEFT all).

- **unit**: 7 model shapes (K, N) ∈ {(2560, 8192), (2560, 4096), (2560, 32), (4096, 2560), (2560, 1024),
  (2560, 9216), (9216, 2560)} × M ∈ {1, 7, 33, 744, 2048} × {fp32, bf16}, plus 9 odd shapes / ranks (r = 1, 3, 4, 8,
  20, 32; K % 8 ≠ 0, N % 4 ≠ 0; every padding and tail path) × 2 dtypes, against an fp64 reference built from the same
  mask: 88/88. Worst max|op − ref| / max|ref|: fp32 inputs y 2.6e-6, h 4.3e-6, dx 4.5e-7, dA 1.8e-6, dB 3.3e-6
  (limit 1e-5); bf16 inputs h 4.1e-6, dA 2.2e-6, dB 2.5e-6, y 3.5e-3 and dx 3.5e-3 (one bf16 rounding; at most 0.66
  and 0.52 bf16 ulp from the fp64 value, limit 1). Empty batch, `need_dx=False` (dA, dB bitwise unchanged): pass.
- **mask**: `lora_keep` bitwise equal to `keep_mask_ref` for 6 shapes × 6 seeds (0, 1, 12345, 2^62 − 1, −5, 2^40):
  36/36. Keep rate on 2048 × 9216: p = 0 → 1.0, 0.05 → 0.950016 (q = 0.949997), 0.1 → 0.899989, 0.5 → 0.500049; every
  row and column within 5.5 σ. Agreement of neighbours (k, k+1), (i, i+1), seeds (s, s+1), (k, k + K/2) against two
  independent masks: −1.4, −2.7, −2.0, −0.2 σ.
- **det**: 6 shapes × 2 dtypes, threads 8, 1, 2, 3, 8: all outputs bitwise equal: 12/12.
- **peft** (a two-block residual model, LoRA r = 16 on five Linear layers, B randomized): fused vs a reference that
  computes the same math in fp64 with the same seed draws: fp32 model: loss 4.8e-7, worst LoRA grad 7.0e-7, input grad
  4.3e-7; bf16 model under autocast: 7.4e-4, 2.3e-3, 3.3e-3. With non-reentrant checkpointing: all 4 recomputed calls
  have the forward's seed, y and h bitwise; loss and every gradient bitwise equal to the run without checkpointing.
  ChunkedDropout as the dropout module: same. Fallbacks (eval, p = 0, disabled adapter, merged, two active adapters,
  bf16 adapter weights): PEFT's own forward runs, outputs bitwise equal to unpatched PEFT.

Note: a non-reentrant checkpoint ends its recompute by raising inside the last call's `save_for_backward`, so
`STATS["fused"]` is counted before the op runs.

## 6. x86 timings (`results/lora_bench.{log,json}`)

One forward and one backward of the LoRA branch at M = 744, 8 threads, through a real PEFT `lora.Linear` (the base
layer returns a fixed bf16 tensor, so only the LoRA side is timed), bf16 autocast as in the trainer; shared Xeon
8470Q under load, medians of 9. PEFT: stock nn.Dropout; PEFT-cf: ChunkedDropout(8) and no fp32 cast of x
(`--fast-dropout 8 --fast-lora-cast`); fused: the patched layer (PEFT forward + autograd + op); op: the raw ops.

| K → N | count | PEFT fwd / bwd ms | PEFT-cf fwd / bwd | fused fwd / bwd | op fwd / bwd |
|---|---|---|---|---|---|
| 2560 → 8192 | 32 | 12.89 / 3.62 | 7.33 / 2.74 | 1.57 / 2.54 | 1.40 / 2.24 |
| 2560 → 4096 | 24 | 12.07 / 1.53 | 7.76 / 2.03 | 1.07 / 1.92 | 0.87 / 1.64 |
| 2560 → 32 | 48 | 11.46 / 0.96 | 7.52 / 1.86 | 0.61 / 1.16 | 0.38 / 1.03 |
| 4096 → 2560 | 32 | 18.59 / 2.05 | 11.72 / 3.19 | 1.12 / 2.13 | 0.87 / 1.76 |
| 2560 → 1024 | 16 | 11.27 / 1.06 | 7.28 / 1.56 | 0.67 / 1.57 | 0.48 / 1.10 |
| 2560 → 9216 | 64 | 12.73 / 2.54 | 8.54 / 2.94 | 5.72 / 2.59 | 1.47 / 2.11 |
| 9216 → 2560 | 32 | 44.53 / 7.35 | 26.90 / 8.03 | 2.16 / 4.47 | 1.51 / 3.06 |
| **248 projections, s** | | 4.27 / 0.68 | 2.68 / 0.80 | 0.59 / 0.58 | 0.26 / 0.47 |
| **step (2 fwd + bwd), s** | | **9.21** | **6.16** | **1.76** | **0.99** |

- On x86, PEFT's forward is dominated by drawing the dropout mask (as on the phone); its backward runs on AMX bf16
  here, which the phone does not have (there the products ran at 30–90 GFLOPS). The op uses 128-bit vectors on x86
  (it mirrors the NEON code; not tuned for AVX-512): its x86 times say little about the phone's.
- 2560 → 9216 fused forward (5.7 ms vs 1.5 ms for the raw op): page faults of the fresh 13.7 MB output in this harness
  (~7,300 minor faults per call when glibc gives the previous output back between calls, ~4.5 ms). PEFT's path
  allocates three such [M, N] tensors per call.
- Per-call Python/autograd overhead (tiny shape): fused layer forward 48 µs vs PEFT 58 µs, forward + backward 130 µs vs
  157 µs; the raw op call 11 µs.

## 7. gdn_op unchanged

- gdn_op.cpp's compile lines are unchanged; `obj/gdn_op_x86.o` (3a6784dd…) and `obj/gdn_op_arm.o` (3826ae34…) are
  byte-identical to a build of HEAD's sources. (The HEAD build's arm library, 6e4d8f54…, is byte-identical to the
  PC's `understudy_ops_arm_c3.so`.)
- `test_lora_op.py gdndigest`: gdn_fwd / gdn_bwd (out, o_pre, checkpoints, final state, dqkv, dz, db, da) on 8
  synthetic cases (fp32 and bf16, T = 17 to 744, forms 0, 8, 16) from the new library bitwise equal to HEAD's library,
  at 8, 1 and 3 threads (`results/gdn_digest_base.json`).
- `lib/test_load.py`: OK. `test_gdn_op.py load`: OK (6.8e-16). `test_gdn_op.py unit` (synthetic only, no `--real`):
  38 checks, 0 failed (`results/gdn_unit_new.log`).
- The aarch64 library imports 64 torch C-shim symbols, all defined in libtorch_cpu 2.12.1 (checked against the x86
  wheel of the same version); glibc / libstdc++ version needs as for the C3 build.

## 8. Trainer: `--fused-lora` (`fused_lora_wiring.patch`)

`git apply research/nputrain/cpu_ops/fused_lora_wiring.patch` (against train_personal.py at 6905cd7; `git apply
--check` passes on the working tree). It adds `--fused-lora` (store_true, default None so that `run_args.json` of
earlier runs still match for `--resume auto`), finds lora_op.py next to the trainer or in ../nputrain/cpu_ops (as
`--fused-gdn` finds gdn_op.py), calls `lora_op.install(model)` after the LoRA wrappers, `--fast-dropout`,
`--fast-lora-cast` and the NPU base layers exist (it prints `fused lora: <n> PEFT LoRA layers -> lora_op (...)`),
adds `"lora": {"fused": .., "fallback": ..}` (calls since the last logged step) to each `--step-log` line and prints
`LORA_STATS {...}` at the end. Without the flag nothing else changes.

Tested on the 5090 (`lora_wiring_test.sh`, `results/lora_wiring.log`) on copies of the trainer with a tiny random
Qwen3.5 (`lora_wiring_tiny.py`: 3 Gated DeltaNet layers + 1 attention layer, all 12 target kinds, 31 LoRA
projections), a word-level tokenizer built in memory and synthetic chats; bs 1, grad-accum 2, 3 steps, non-reentrant
gradient checkpointing as in the trainer:
- `--fused-lora`: 31 layers patched; 124 fused calls per step (2 micro-batches × 31 × forward + recompute), 0 fallbacks.
  Same with `--fast-dropout 4 --fast-lora-cast`. With `--detach-prompt 8`: 62 fused + 62 fallback per step (the
  prompt pass runs in eval mode).
- Without the flag: steps 1–2 bitwise equal to the unpatched trainer; step 3 differs at 1e-5, as two runs of the
  unpatched trainer differ from each other there (this CPU training path is not run-to-run reproducible).
- `--resume auto`: the patched trainer resumes a checkpoint written by the unpatched trainer; with `--fused-lora` it
  refuses (`fused_lora` differs), as it should.

## 9. On the phone, first

1. Library: `lib/understudy_ops_arm.so` (md5 04c6b5b2f80c0d922d393f789a92467c; carries understudy, gdn and lora ops;
   gdn code identical to the C3 build). Point `UNDERSTUDY_OPS` at it (the night scripts push `understudy_ops_arm_c3.so`
   as `$P/c3op/understudy_ops_arm.so`; that one has no lora ops, and `install` says so).
2. `python test_lora_op.py digest --compare results/lora_digest_x86.json --threads 6` (torch only, < 1 s): expect
   `DIGEST PASS 14/14`, the NEON build bitwise equal to x86. This is the only check of the NEON code path so far
   (it compiles, and its loops were inspected, but it has not run).
3. `python test_lora_op.py unit --quick`, `det`, `mask`, `peft` (peft needs peft + torch; `unit` without `--quick`
   builds fp64 references up to 2048 × 9216: a few GB).
4. `python test_lora_op.py bench --threads 6` (or 8): per-shape fused vs PEFT on the phone's cores. If B1/B3 look
   unbalanced on uneven cores, try `LORA_OP_KC=128` or `LORA_OP_NC=64` (env, read at load).
5. Trainer with the patch: `--fused-lora`; expect `fused lora: 248 PEFT LoRA layers`, per step
   `"lora": {"fused": 496 × grad_accum, "fallback": 0}` with gradient checkpointing (with `--detach-prompt`: 248 fused
   + 248 fallback per micro-batch), `LORA_STATS` at the end; the profiler shows `nputrain::lora_fwd` / `lora_bwd`
   instead of the LoRA `aten::mm`, dropout and elementwise ops. Losses are not bitwise PEFT's (another mask stream,
   fp32 branch); compare trajectories.

## 10. Open issues

- No ARM timing yet; the estimate (from the instruction counts of the inner loops) is ~0.5–1 s per 744-token step
  for all LoRA work on 8 cores, against ~10 s now.
- y is a new tensor, as specified. Writing y into `base` in place (the base layer's output is fresh: nn.Linear,
  NpuBase, StubBase) would save one [M, N] allocation per call (`ctx.mark_dirty`, pass the N-D tensors to keep it a
  non-view); worth it if the phone shows page faults on the outputs.
- B1 has 8 tasks for N = 1024 (k_proj, v_proj) and 1 for N = 32 (cheap); with uneven cores `LORA_OP_NC=64` halves
  the tasks (changes dx / dA rounding only).
- History: commit 170dfe6 (another session's RESULTS.md commit) also carries part of this work's lora_op.cpp /
  test_lora_op.py changes, made while that commit was being created; the tree at the N6a commits is consistent.
