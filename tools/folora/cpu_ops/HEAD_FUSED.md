# N6c: the fused vocabulary head (head_op)

Qwen3.5-4B's output head is the tied, frozen input embedding W [248320, 2560]. With `--answer-logits` it runs on the
~15–60 answer positions of each sample, and on the phone (OnePlus 15, one 744-token example with fused GDN, LoRA and
MLP, 14.4 s) it still cost 1.53 s, almost all of it `aten::bmm` of `--fast-head 32`'s sliced products: forward
[32, 38, 2560] × [32, 2560, 7760] and input gradient [32, 38, 7760] × [32, 7760, 2560], ~48 GFLOP each at ~70 GFLOP/s.
Small M is the case PyTorch's ARM GEMMs handle badly. head_op computes both products directly from W's rows, reading W
once per pass (1.27 GB), with BFMMLA (bf16 × bf16 → fp32 2×2×4 blocks) where the CPU has BF16.

The weight is bf16 in the trainer (`from_pretrained(dtype=torch.bfloat16)`; tied: `lm_head.weight is
embed_tokens.weight`; frozen by PEFT), so `w.to(dt)` in `install_fast_head` returns W itself (`w.to(bf16) is w`, checked
in `test_head_op.py model`): no per-call copy from there. The 1.53 s is the bmm itself (and whatever it does with its
transposed second operand inside; the profile counts that as bmm).

Files:

- `lib/head_op.cpp`: the ops, a `STABLE_TORCH_LIBRARY_FRAGMENT(nputrain, …)` next to gdn_op's, lora_op's and mlp_op's,
  built into `lib/understudy_ops_{x86,arm}.so` by `lib/build.sh` (the other four objects are byte-identical to N6d's).
- `head_op.py`: `HeadFn` (autograd node), `install(model)` / `uninstall(model)`, `STATS`, `info()`.
- `test_head_op.py`: tests, timing, cross-platform digests; `results/head_*`: this note's results.
- `fused_head_wiring.patch`: `--fused-head` for `research/personalize/train_personal.py` at nputrain HEAD (432f199);
  `fused_head_wiring_on_mlp.patch`: the same on top of `fused_mlp_wiring.patch` (both patches against HEAD touch the
  same lines, so they do not stack); `head_wiring_test.sh` + `head_wiring_tiny.py`: their test on the 5090 (section 7).
- `../phone/prof_npu.py`: counts `nputrain::head_*` under "vocabulary head" (it put every unknown `nputrain::` op under
  GDN).

## 1. Interface

```
nputrain::head_fwd(Tensor x, Tensor w, int kernel=-1) -> Tensor                 y = x wᵀ          [M, V] fp32
nputrain::head_bwd(Tensor g, Tensor w, bool bf16_out=False, int kernel=-1) -> Tensor   dx = g w   [M, H] fp32 / bf16
nputrain::head_info(Tensor x) -> int       bit 0 aarch64 build, 1 HWCAP2_BF16, 2 HWCAP2_EBF16, 3 FPCR.EBF set,
                                           bits 4–7 the kernel -1 selects, bits 32–62 FPCR
nputrain::head_workspace(Tensor x, bool release) -> int                         bytes held by the workspace
```

x [M, H] bf16, w [V, H] bf16, g [M, V] fp32 or bf16. dx is summed in fp32 over all V and rounded once (to nearest even)
when `bf16_out`. No weight gradient. Kernels:

| kernel | where | forward | backward |
|---|---|---|---|
| 0 portable | everywhere; the default without BF16 | bf16 widened to fp32 (exact), fma in a fixed order | g in fp32, fma in a fixed order |
| 1 BFMMLA | the default where the CPU has BF16 (aarch64); x86: the same kernel with the instruction emulated (tests) | `vbfmmlaq_f32` | g rounded to bf16 (as today's path does), then BFMMLA |
| 2 model | everywhere, tests | BFMMLA's arithmetic in scalar code, in kernel 1's order | the same |

Logits in fp32, not bf16: the loss takes `out.logits.float()` anyway (a no-op on fp32), so the softmax sees logits
without a bf16 rounding (today's are off by up to 0.06 at |logit| ≈ 20), the loss gradient reaches the op in fp32
instead of being rounded to bf16 by the cast's backward, and the call allocates one fp32 [M, V] tensor instead of a
bf16 one, its reordered copy and the fp32 cast. Exactness to today's path is not kept (it cannot be: today's logits
carry bf16 rounding); the end-to-end test (section 4) shows the fused head is closer to an fp64 head than today's.

Python (`head_op.py`):

- `HeadFn.apply(x, w, kernel=-1)`: forward `head_fwd`; backward `head_bwd(g, w, bf16_out = x is bf16)`, dx in x's dtype.
  Saves only a reference to w. If w ever requires a gradient, it is computed with torch (`gᵀ x`).
- `install(model, max_rows=256, kernel=-1)`: gives `get_output_embeddings()` (a bias-free nn.Linear) an instance
  `forward`. Calls with ≤ max_rows rows go through HeadFn: under CPU autocast to bf16 x is cast to bf16 (as autocast
  casts F.linear's input), without autocast x must be bf16 already. The previous forward runs (counted in
  `STATS["fallback"]`) for more rows, non-CPU tensors, a weight that is not bf16 or requires a gradient, autocast to
  another dtype, or extra arguments. An existing instance forward (`--fast-head`'s) is replaced and becomes the
  fallback; `uninstall` restores it. Eval / no-grad calls within max_rows also take the op (forward only).
  `install` prints `fused head: 248320 x 2560 bfloat16, tied True, frozen, up to 256 rows -> head_op kernel 1 (BFMMLA;
  cpu bf16 True, ebf16 …, fpcr 0x0; library …)` and fails at once if the library has no `head_fwd`.
- `STATS = {"fused", "fallback", "rows"}`: patched calls through the op, calls that fell back, rows taken.
- `info()`: head_info decoded. `workspace_bytes(release=False)`.

Library: `$UNDERSTUDY_OPS`, else `lib/understudy_ops_arm.so` on aarch64 and `lib/understudy_ops_x86.so` elsewhere (the
file gdn_op, lora_op and mlp_op load; one library carries all five op families). Knobs, read once when the library
loads: `HEAD_OP_KERNEL=0` makes kernel -1 select the portable kernel; `HEAD_OP_VT` (forward vocabulary rows per task,
multiple of 8, default 64) and `HEAD_OP_SV` (backward sub-chunk rows, multiple of 4, default 256) change no result;
`HEAD_OP_VC` (backward chunk rows, multiple of 256, default from V) changes the grouping of dx's partial sums.

## 2. Kernels

Each pass is one parallel region on torch's pool, `parallel_for(0, nthreads, 1)` starting the workers and tasks taken
from an atomic counter (GDN_FUSED.md 7: no core is assumed fast); every task writes its own outputs, workers are
`noexcept`, all checks happen before the first region. Workspace: one grow-only arena.

**Forward.** x is packed once per call (kernel 1: row pairs interleaved by 4 columns, `[M/2][H/4][2·4]`, zero padded;
kernel 0: fp32). Tasks are 64 vocabulary rows. Per 8 rows (kernel 0: 4) W is read once, front to back, into a per-worker
operand buffer (kernel 1: rows paired and interleaved by 4 columns, BFMMLA's second-operand order, 40 KB; kernel 0:
widened to fp32), then every tile of x rows runs against it: kernel 1 tiles of 4 row pairs × 4 vocabulary pairs (16
accumulators of 2×2, 2 k-steps of 4 columns per iteration: 32 BFMMLA, 16 loads); kernel 0 tiles of 4 × 4 rows, lane l
accumulating the columns h ≡ l (mod 4), then (l0 + l1) + (l2 + l3). Logits are written once.

**Backward.** The rows of g in groups of up to 64; per group, tasks are chunks of VC vocabulary rows (VC = V/64 rounded
up to a multiple of 256, within 256–4096: 4096 and 61 chunks for the real head; from V only). A chunk accumulates its
rows into its own partial dx in fp32, sub-chunk by sub-chunk of 256 rows: W's rows are read 4 at a time, front to back,
and laid out by 8-column tiles (kernel 1: each 4 × 8 block transposed with 8 zips into BFMMLA operands for 4 column
pairs; kernel 0: plain 16-byte pieces), g's rows are packed (kernel 1: rounded to bf16 in row pairs; kernel 0: fp32 by
row quads); then per 8-column tile, tiles of 5 row pairs (kernel 1: 20 accumulators, 1 BFMMLA per accumulator per 4
rows) or 8 rows (kernel 0: 16 accumulators, 64 fma per 4 rows) run over the sub-chunk, continuing the partial from the
previous sub-chunk. A second region adds the partials in chunk order and rounds once. Partials: 61 × M × 2560 × 4 bytes
(24 MB at M = 38), per-worker buffers 1.3 MB; the arena keeps them after the call (~35 MB at M = 38 with 8 workers;
`head_op.workspace_bytes(release=True)` frees it). W is never copied.

**Code (aarch64 object, GCC 12, `-O3 -ffp-contract=off -fno-schedule-insns -march=armv8.2-a+fp16+dotprod+bf16`;
`results/head_arm_loops.txt`).** The only BF16-extension instructions in the object are 180 `bfmmla`, all in kernel 1's
forward task and backward task (no `bfcvt`/`bfdot`/`bfmlal` anywhere: compiling the file with +bf16 put no BF16
instruction into the paths that run without BF16). Inner loops, no stack access in any: forward 4 × 4 tile 47
instructions for 32 `bfmmla`; backward 5-pair tile 32 instructions for 20 `bfmmla`; kernel 0 forward 28 for 16 `fmla`,
backward 87 for 64 `fmla`. Without `-fno-schedule-insns` GCC added 6 register moves to the forward's main loop (as in
gdn_op); with it, none (the 2- and 3-pair remainder tiles keep a few).

**Expected phone time** (M = 38, padded to 40): per pass 1.59 G `bfmmla` (25 G multiply-adds) and 1.27 GB of W. At one
`bfmmla` per cycle per core (8 cores, ~3.5 GHz) that is ~57 ms per pass, at two ~28 ms, against a memory floor of
~25–40 ms; kernel 0 needs 48 GFLOP per pass, ~60–120 ms at 4 fp32 FMA pipes per core. So forward + input gradient
should take 0.06–0.25 s, against ~1.4 s now. Oryon's BFMMLA throughput is not documented; the phone's bench decides.

## 3. Numerics

- **Kernel 0** sums exact products (bf16 × bf16 is exact in fp32) with fma in a fixed order. Against fp64 on the real
  head (synthetic W ~ N(0, 0.02²), x ~ N(0, 16): logits up to ~22): logits max |error| 1.1e-5 (4.7e-7 of the largest),
  dx in fp32 1.5e-6 of the largest; dx rounded to bf16: at most 0.53 bf16 ulp from the fp64 value, 99.97% equal to it
  rounded. Today's head: logits off by up to 0.062 (bf16), dx normwise 2.7–3.2e-3 against kernel 0's 1.66e-3 (which
  is the one final rounding). It is the "spec": bitwise the same on x86 and aarch64 (explicit fma in the same order on
  both ISAs, `-ffp-contract=off`), checked by the digest.
- **BFMMLA** (Arm ARM `BFMatMulAdd` / `BFDotAdd` with FPCR.EBF = 0, Linux's default): per element of the 2×2 block,
  s = RO(s + RO(a0·b0 + a1·b1)), then s = RO(s + RO(a2·b2 + a3·b3)), where the products are exact, RO is round-to-odd
  (truncate, set the last bit if inexact: error bound 1 ulp instead of ½, unbiased on average), denormal inputs and
  results are flushed to zero (tininess before rounding), NaNs become the default NaN and overflow gives infinity;
  FPCR's rounding mode is ignored. With FEAT_EBF16 and FPCR.EBF = 1 the instruction would instead fuse the two products
  and round to nearest; nobody sets EBF, and `head_info` reports both HWCAP2_EBF16 and FPCR. So bitwise x86 = ARM is
  not possible between kernel 1 and kernel 0 (different arithmetic); kernel 1 is compared with kernel 0 and fp64 with a
  tolerance, and bitwise only with kernel 2, the scalar model of the instruction above (products and sums computed
  exactly in double, rounded to odd at 53 and then 24 bits, which equals rounding to odd at 24 bits; QEMU's
  `bfdotadd`). Kernel 1's x86 build runs the real kernel's tiling with the instruction emulated: equal to kernel 2
  bitwise on all shapes, so kernel 1 on the phone must equal kernel 2 bitwise if the hardware follows the pseudocode.
- **BFMMLA's error** (kernel 2 on the real head, M = 38, `results/head_bfmmla.*`): logits max |error| 4.6e-5 (2.1e-6
  of the largest), median 5.2 fp32 ulps of each logit (kernel 0: 2.0), mean relative bias −4e-8: round-to-odd and two
  roundings per 4 products cost ~2.5× kernel 0's error and stay ~1,300× below today's bf16 logits. dx against the exact
  gradient of the bf16-rounded g: 2.4e-6 of the largest (normwise 9.8e-7); in bf16 ≤ 0.507 ulp, 99.95% equal to the
  rounded exact value.
- **g in kernel 1** is rounded to bf16 before the products (as today: the gradient of `.float()` casts it to bf16),
  so its dx carries g's rounding: on the real head at M = 38 (kernel 2, `results/head_unit_k2_real.log`) dx in fp32 is
  1.6e-3 off normwise from the fp32-g gradient but 2.5e-6 from the bf16-g one; dx in bf16 is 2.3e-3 off normwise
  (kernel 0: 1.66e-3, today's head: 2.85e-3). Kernel 0 keeps g in fp32. A split g = g_hi + g_lo (two BFMMLA passes)
  would remove the difference at twice the compute; not needed at today's accuracy (section 9).
- **Determinism**: the decomposition depends only on the shapes and every sum has a fixed order: bitwise the same for
  any thread count and schedule, and on every call.

## 4. Tests (5090, x86, 8 threads; `results/head_all.{log,json}`, `head_model*.{log,json}`, `head_bfmmla.*`)

`test_head_op.py all`: **PASS** (unit, emul, det, model); `digest`, `bfmmla`, `model --with-ops`, `model --real`,
`model --real --with-ops`: **PASS** (`results/head_final_sanity.log`: emul, unit --quick, det and the digest
comparison rerun with the committed test file).

- **unit**: the real head shape (W 248320 × 2560 synthetic) for M ∈ {1, 7, 38, 64, 256}, kernel 0 on x86 (kernel 1 too
  on a BF16 CPU), against fp64 and against today's head (cpu_fast2._VocabSplitLinear, K = 32, bf16 operands, g rounded
  to bf16): 5/5 (numbers in section 3; every M "at least as accurate as today" for the logits and dx). 8 odd shapes
  (H % 8 = 1…7 and 0, V % 8 ≠ 0, M odd, M = 65 and 70 (two row groups), several chunks) × kernels 0, 1, 2 against fp64
  (fp32 outputs ≤ 1.3e-6 of the largest, bf16 dx ≤ 0.505 ulp) and kernel 1 = kernel 2 bitwise: 8/8. Empty batch; 6 bad
  arguments raise.
- **emul**: kernel 1 against kernel 2, logits, dx (fp32 and bf16 out) and dx from a bf16 g, on 13 shapes (the odd ones,
  38 × 4096 × 2560, 64 × 2048 × 2560, 130 × 1024 × 264 (three groups), 7 × 8192 × 2560, 17 × 3000 × 136; every third
  with tiny g values at 1e-38 that the instruction flushes): 13/13 bitwise (x86: instruction emulated).
- **bfmmla**: kernel 2 on the real head at M = 38 (30 s forward, 55 s backward on 8 x86 threads): the numbers in
  section 3; logits ≤ 1e-5 relative and bf16 dx ≤ 1 ulp: pass.
- **det**: kernel 0 on the real head (M 38) and kernels 0, 1, 2 on two odd shapes, threads 8, 1, 2, 3, 8: 6/6 bitwise.
- **digest**: SHA-1 of kernels 0 and 2 (logits, dx fp32, dx bf16, dx from bf16 g) on 6 hash-generated cases
  (`results/head_digest_x86.json`); kernel 1 equals kernel 2 in the 5 cases it ran on x86 (the 38 × 8192 × 2560 case is
  skipped there: emulated, slow); a 3-thread rerun equals the file.
- **model** (`model_fallbacks` included): a small Qwen3.5 from the real config class (3 GDN + 1 attention layers,
  hidden 132 so the column tails run, V 4128, tied embeddings, synthetic weights), PEFT LoRA r 16 on all 12 targets with
  random B, `enable_input_require_grads`, non-reentrant gradient checkpointing, the `--answer-logits` loss under bf16
  autocast, 2 micro-batches; and `--real`: Qwen3.5-4B's widths (2560, V 248320, 1 GDN + 1 attention layer), 744
  tokens, 38 answer tokens. Variants: fused head, today's head (K = 32 and K = 16), and an fp64 head (logits rounded
  once to fp32, dx once to bf16):

| model | fused vs fp64 head: loss / LoRA grads | today's vs fp64 head | fused vs today | today K=16 vs K=32 (grads) |
|---|---|---|---|---|
| small | 1.0e-7 / 2.4e-3 | 8.8e-4 / 6.4e-3 | 8.8e-4 / 6.4e-3 | 3.5e-3 |
| small, + gdn, lora, mlp ops | 9.6e-8 / **bitwise** | 5.5e-4 / 5.9e-3 | 5.5e-4 / 5.9e-3 | 2.7e-3 |
| 4B widths | **equal** / 3.8e-3 | 2.8e-5 / 7.7e-3 | 2.8e-5 / 7.6e-3 | 6.7e-3 |
| 4B widths, + ops | **equal** / 2.2e-3 | 5.6e-6 / 7.1e-3 | 5.6e-6 / 7.1e-3 | 6.0e-3 |

  (loss: relative difference, max over micro-batches; grads: normwise relative error of the flat LoRA gradient.) The
  fused head is closer to the fp64 head than today's in every case; its remaining gradient difference is the bf16
  noise floor of the model's backward (a 1-ulp change in ~0.03% of dx's elements, as two of today's slicings differ by
  as much). Per micro-batch STATS = 1 fused call (the head is outside the checkpointed layers), 0 fallbacks, logits in
  fp32.
  `--with-ops`: gdn_op (strict), lora_op and mlp_op installed in the same model from the same library.
  Fallbacks: more rows than max_rows and a weight that requires a gradient take the previous forward, bitwise equal to
  the unpatched head (x86 torch's bf16 linear on the full head itself rounds differently when the weight requires a
  gradient, so that case compares like with like); eval within max_rows takes the op (fp32 logits within the bf16
  head's rounding); on top of `--fast-head` it replaces it and uninstall restores it.

## 5. x86 timings (`results/head_bench.{log,json}`)

One forward + one backward, W 248320 × 2560 bf16, 8 threads, shared Xeon 8470Q under load, medians of 7, ms:

| M | op kernel 0 fwd / bwd | fused head (autograd) | _VocabSplitLinear K=32 | F.linear (autocast) |
|---|---|---|---|---|
| 38 | 174.2 / 212.1 (277 / 228 GFLOP/s) | 172.2 / 216.9 | 27.7 / 33.0 | 27.5 / 45.7 |
| 128 | 492.6 / 643.9 (330 / 253 GFLOP/s) | 483.2 / 642.6 | 48.1 / 59.9 | 41.8 / 49.7 |

On x86 torch runs bf16 products on AMX (1–4 TFLOP/s here), which the phone does not have (there the same products
ran at ~70 GFLOP/s). Kernel 0 uses 4-lane vectors mirroring the NEON code and runs near the Xeon's 128-bit FMA peak
for 8 cores; these times say nothing about the phone's. Kernel 1 is not timed on x86 (its instruction is emulated
there). The autograd wrapper adds nothing measurable.

## 6. gdn_op, lora_op, mlp_op unchanged (`results/head_unchanged/`)

- Their compile lines are unchanged; `gdn_op_{x86,arm}.o` (3a6784dd… / 3826ae34…), `lora_op_{x86,arm}.o` (6cc612d6… /
  da81c6cd…), `mlp_op_{x86,arm}.o` (d5e8042c… / 742bba1f…) and `understudy_ops_{x86,arm}.o` (fc7a80a6… / a592764f…) are
  byte-identical to a build of nputrain HEAD's sources (`n6c/base`), which reproduces N6d's libraries exactly
  (`understudy_ops_arm.so` 9d3bd7ff…, x86 5f9d89ba…).
- With the new x86 library at 8, 1 and 3 threads: `test_lora_op.py digest` 14/14, `gdndigest` 8/8 and
  `test_mlp_op.py digest` 24/24 bitwise equal to the committed `lora_digest_x86.json`, `gdn_digest_base.json`,
  `mlp_digest_x86.json`; `lib/test_load.py` OK; `test_gdn_op.py load` OK (6.8e-16).
- The aarch64 library imports the same 66 torch C-shim symbols as N6d's (identical stub list) and one more glibc
  function, `getauxval` (glibc ≥ 2.16); same NEEDED entries and glibc / libstdc++ versions.

## 7. Trainer: `--fused-head` (`fused_head_wiring.patch`)

`git apply research/nputrain/cpu_ops/fused_head_wiring.patch` (against train_personal.py at nputrain HEAD 432f199,
which has `--fused-gdn` and `--fused-lora`; `git apply --check` passes). As `--fused-lora`: `--fused-head` (store_true,
default None so that `run_args.json` of earlier runs still match for `--resume auto`), finds head_op.py next to the
trainer or in ../nputrain/cpu_ops, calls `head_op.install(model)` after the LoRA wrappers, the NPU base layers and
lora_op exist, adds `"head": {"fused": .., "fallback": .., "rows": ..}` (since the last logged step) to each
`--step-log` line and prints `HEAD_STATS {...}` at the end. It supersedes `--fast-head K`: with both, cpu_fast2's head
is not installed and the trainer prints `note: --fused-head supersedes --fast-head K`. Without the flag nothing else
changes. With `--fused-mlp` as well, apply `fused_mlp_wiring.patch` and then `fused_head_wiring_on_mlp.patch` (the
same wiring placed after the MLP lines; the two patches against HEAD touch the same lines).

Tested on the 5090 (`head_wiring_test.sh`, `results/head_wiring.log`) on copies of the trainer with a tiny random
Qwen3.5 with tied embeddings (`head_wiring_tiny.py`: lora_wiring_tiny's model, vocabulary 320), bs 1, grad-accum 2,
3 steps, gradient checkpointing:
- Without the flag (`--answer-logits --fast-head 32`): steps 1–2 bitwise equal to the unpatched trainer; step 3
  differs at 2e-5, as two runs of the unpatched trainer differ there (4.2e-5).
- `--answer-logits --fused-head`: `fused head: 320 x 64 bfloat16, tied True, frozen, …`; per step `"head": {"fused": 2,
  "fallback": 0, "rows": 12}`; losses within 1.2e-3 of the unpatched run (step 1: 4.9e-5; later steps follow from the
  first update's different gradient). With `--fast-head 32` too: the note, the same losses (steps 1–2 bitwise). With
  `--fused-lora --fused-gdn`: all three ops, 0 fallbacks. Without `--answer-logits` (TailLossTrainer, 65 rows) and with
  `--detach-prompt 8` (the prefix pass in eval mode takes the op too: 4 calls per step): fused, 0 fallbacks.
- `tree2` (`fused_mlp_wiring.patch` + `fused_head_wiring_on_mlp.patch`): `--fused-head --fused-mlp --fused-lora
  --fused-gdn` runs all four ops, 0 fallbacks.
- `--resume auto`: the patched trainer resumes a checkpoint of the unpatched one; with `--fused-head` it refuses
  (`fused_head` differs), as it should.

## 8. On the phone, first

1. Library: `lib/understudy_ops_arm.so` (md5 990e90e080deeed26a9e0318e67f0834; understudy, gdn, lora, mlp and head ops;
   gdn, lora and mlp code byte-identical to N6d's). Point `UNDERSTUDY_OPS` at it (gdn_op, lora_op, mlp_op and head_op
   must load the same file: two libraries both registering `nputrain` fail). `python -c "import head_op;
   print(head_op.info())"` from cpu_ops: expect `aarch64 True, bf16 True, kernel 1`, `fpcr 0x0` (and whether the CPU
   reports `ebf16`).
2. `python test_head_op.py digest --compare results/head_digest_x86.json --threads 8` (~1 min: kernel 2 is scalar).
   Expect `DIGEST PASS … 6/6 (kernels 0 and 2)`: the NEON portable kernel and the scalar BFMMLA model compute x86's
   numbers bitwise; and `kernel 1 = reference kernel 2: 6/6`, `kernel 1 (BFMMLA) vs kernel 2 … 6/6`: the hardware
   rounds as modelled. This is the first run of the NEON and BFMMLA code (compiled and inspected; the BFMMLA kernel's
   tiling is tested on x86 with the instruction emulated, not its hardware arithmetic).
   If kernels 0/2 match but kernel 1 does not: the instruction's rounding differs from the model (e.g. EBF, or
   round-to-nearest); run `emul` (it prints the fraction equal and max difference) and `bfmmla` (the error against
   fp64 must still be ≤ 1e-5 relative); kernel 1 stays usable if `unit` passes.
3. `python test_head_op.py bench --threads 8` (W 1.27 GB plus ~0.5 GB): op_k1 / op_k0 vs vsl_k32 and F.linear at
   M = 38 and 128. Target: fused forward + backward < 0.4 s at M = 38 (now ~1.4 s). If kernel 0 beats kernel 1, set
   `HEAD_OP_KERNEL=0`. If the backward looks unbalanced on the uneven cores: `HEAD_OP_VC=2048` (122 chunks instead of
   61, 47 MB of partials; changes dx's rounding grouping only).
4. `python test_head_op.py emul`, `unit --quick`, `det`, `bfmmla` (unit and bfmmla build fp64 references of the full
   head: several GB, phone idle).
5. Trainer with the patch: `--fused-head` (it replaces `--fast-head 32`); expect the `fused head: 248320 x 2560
   bfloat16, tied True, frozen, up to 256 rows -> head_op kernel 1 (BFMMLA; …)` line, per step `"head": {"fused":
   grad_accum, "fallback": 0, "rows": answer tokens}`, `HEAD_STATS` at the end; the profile shows
   `nputrain::head_fwd` / `head_bwd` under "vocabulary head" (prof_npu.py) instead of the 32-slice `aten::bmm`. Losses
   are not bitwise today's (fp32 logits); compare trajectories and time ABBA as for N6a / N6d.

## 9. Open issues

- No ARM run yet; the times in section 2 are estimates from instruction counts and an unknown BFMMLA throughput.
- Kernel 1 rounds g to bf16 (like today's path). If its dx accuracy ever matters more, g = g_hi + g_lo in two BFMMLA
  passes (rows interleaved as a pair) gives ~fp32 accuracy at twice the compute.
- The backward's transposition pass writes its 1.3 MB buffer with a 4 KB stride (one 64-byte line per write, rows read
  front to back); if the phone shows the backward far above the forward, try `HEAD_OP_SV=128` or reordering that pass.
- The forward's 2- and 3-pair remainder tiles keep 8 and 4 register moves per loop (GCC's register allocation); they
  run for M ≡ 3–6 (mod 8) only on the last row pairs.
- Logits are a fresh fp32 [M, V] tensor per call (37.7 MB at M = 38: ~9,000 page faults); today's path allocates more.
- M > 64 sweeps W once per 64 rows in the backward (M = 256: 4 sweeps). Eval / no-grad calls within 256 rows (the
  `--detach-prompt` prefix pass on short prompts) return fp32 logits that are discarded (twice bf16's memory).
- The x86 path is 4-lane and not tuned (it exists for tests); x86 torch on AMX is 6–10× faster there.
