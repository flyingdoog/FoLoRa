# tools/folora: the training runtime

On the phone, FoLoRa runs as two processes, because PyTorch needs glibc while the Hexagon backend is built for Android's
bionic libc:

- **`npu-gemm-server`** (`server/`, C++, bionic, ggml with the Hexagon backend) loads the frozen projection weights
  straight from the Hugging Face safetensors, converts each to F16 or Q8_0 (`--type-rule`), and keeps them on the NPU.
  It serves two products: forward y = x·Wᵀ (`MUL_MAT`) and input gradient dx = dy·W (`OUT_PROD`, added to
  `ggml/src/ggml-hexagon` in this fork). Before it listens, it checks every shape it will serve against the CPU
  backend and probes fp16 overflow handling.
- **The trainer** (`trainer/train_personal.py`, PyTorch under a glibc Python) replaces every frozen projection with an
  `NpuBase` module (`trainer/npu_linear.py`), which sends activations through shared memory over a Unix socket. LoRA,
  Gated DeltaNet, attention, the vocabulary head and the optimizer stay on the CPU, with fused operators from
  `cpu_ops/`.

`server/supervise.sh` runs both, restarts them after a crash (a DSP error aborts the server), and the trainer resumes
from its newest checkpoint.

## Layout

| Path | Contents |
|---|---|
| `scripts/build_npu.sh` | builds the ggml libraries, the v79/v81 skels and `npu-gemm-server` (x86_64 Linux, NDK r28b, Hexagon SDK 6.6.0.0) |
| `scripts/phone_setup.sh` | puts the Python environment, NPU libraries, server and training code on the phone over adb |
| `scripts/train.sh` | one training run on the phone, the paper's final configuration |
| `server/npu-gemm-server.cpp` | the NPU server; its header comment documents the protocol, startup self-check and overflow flags |
| `server/CMakeLists.txt` | builds the server for a desktop backend (CPU, CUDA) against this tree, for development |
| `server/supervise.sh` | crash supervisor (POSIX sh) |
| `server/test_*.py`, `test_supervise.sh` | protocol, gradient, overlap and supervisor tests against a desktop server |
| `trainer/train_personal.py` | the LoRA trainer; its docstring lists every option |
| `trainer/npu_linear.py` | the NPU client: frozen projections as `NpuBase`, overflow-row rescaling, NPU/CPU overlap |
| `trainer/prefix_states.py`, `cpu_fast.py`, `cpu_fast2.py` | prompt-prefix states and the earlier CPU fast paths (still selectable) |
| `trainer/py.sh`, `wheels.json` | the glibc Python launcher for Android and the pinned package versions |
| `train_lora.py` | tokenization, answer-only loss and length grouping (imported by the trainer) |
| `cpu_ops/` | fused CPU operators: Python wrappers (`*_op.py`), C++ sources and build (`lib/`), reference (`gdn_ref.py`) and tests (`test_*_op.py`); design notes `LORA_FUSED.md`, `MLP_FUSED.md`, `HEAD_FUSED.md` |
| `lamp/` | LaMP data preparation (`make_lamp2.py`, `make_lamp_tasks.py`), evaluation (`eval_lamp2.py`, `eval_lamp_tasks.py`), per-step loss comparison (`lt_compare.py`) and merging of evaluations (`lt_merge.py`) |
| `reference/` | per-step logs (`steps.jsonl`) and adapter md5 of the paper's LaMP-1/3/7 runs on Qwen3.5-4B, on both phones (`lt*-P1`: OnePlus 13T, `lt*-P2`: OnePlus 15) and on a GPU with two dropout seeds (`gpu/`) |

Kernel benchmarks and Hexagon simulator harnesses for `OUT_PROD` are in [`tools/nputrain/`](../nputrain/), and the
operator tests in `test-backend-ops -o OUT_PROD`.

## The final configuration

`scripts/train.sh` writes these two commands into the run directory and starts `supervise.sh` on them, as in the
paper's runs:

```bash
# server: GDN projections F16, attention and MLP Q8_0, token buckets up to 2048
npu-gemm-server --model <model> --names <projection list> --socket @folora-npu-gemm-<run> --dev HTP0 \
    --type-rule linear_attn=f16,default=q8_0 --max-tokens 2048 --probe-strict
# trainer: fresh LoRA r16 on every projection, one epoch, batch 1 x 8, lr 1e-4, seed 0, answer-only loss
NPU_TIMEOUT=900 NPU_BWD= NPU_FAST=1 NPU_OVERLAP=1 UNDERSTUDY_OPS=<understudy_ops_arm.so> nice -n 5 \
  py.sh train_personal.py --base <model> --train-file <records> --init-lora= --bs 1 --grad-accum 8 --workers 0 \
    --epochs 1 --seed 0 --answer-logits --fast-dropout 8 --attn eager --fast-conv --fused-gdn 0 --fast-lora-cast \
    --fused-lora --fused-head --npu @folora-npu-gemm-<run> --npu-names <projection list> \
    --save-steps 1 --save-total 3 --resume auto --out <run>/out --step-log <run>/steps.jsonl
```

`--fused-gdn 0` applies only to models with Gated DeltaNet (Qwen3.5). Without `--npu`, the same trainer runs on a GPU
or CPU with PyTorch alone. The GPU references in `reference/gpu/` were trained in bf16 on the same batches with a
variant of this trainer that only changes how LoRA dropout masks are seeded.

## Data

`lamp/make_lamp_tasks.py` (LaMP-1, 3, 7) and `lamp/make_lamp2.py` (LaMP-2) are deterministic. The files used in the
paper have these md5 sums:

| File | md5 |
|---|---|
| `LaMP_1/train_k2.jsonl` | `c7a469a2f93c666be8e2def56338408a` |
| `LaMP_3/train_k2.jsonl` | `8a9935c43808037fb063c013f49ac1d2` |
| `LaMP_7/train_k2.jsonl` | `acfe87103cf8809ebc299d6f1647cc80` |
| `LaMP_1/dev_k2.jsonl` | `c364360afdd467e62cd3f399ca85c043` |
| `LaMP_3/dev_k2.jsonl` | `e3796c2615219a43cc9d722e0b5bcaa7` |
| `LaMP_7/dev_k2.jsonl` | `c51af33f7b03910816e998b678561379` |
| `LaMP_2_chat/train_k2.jsonl` | `bdbd587ba3c6481c6cda0544109112bb` |
| `LaMP_2_chat/dev_k2.jsonl` | `2043c2c9cda44a4f04b4827235ac5793` |

The nightly-personalization data of the paper (labels collected on users' phones) is not released.

## Reference runs (Qwen3.5-4B, LaMP-1/3/7)

| Run | Steps | Tokens | Hours | tok/s | Adapter md5 |
|---|---|---|---|---|---|
| LaMP-1, OnePlus 13T | 1,033 | 1,200,150 | 7.76 | 43.0 | `b9ed3d4b…` |
| LaMP-1, OnePlus 15 | 1,033 | 1,200,150 | 8.08 | 41.3 | `12cb7f4b…` |
| LaMP-3, OnePlus 13T | 388 | 1,199,430 | 6.46 | 51.6 | `a63ad5f0…` |
| LaMP-3, OnePlus 15 | 388 | 1,199,430 | 6.89 | 48.3 | `16c14a64…` |
| LaMP-7, OnePlus 13T | 977 | 1,199,567 | 7.79 | 42.8 | `10522f7a…` |
| LaMP-7, OnePlus 15 | 977 | 1,199,567 | 8.21 | 40.6 | `c4fab347…` |

All runs had a clip-on fan and a charger. `python lamp/lt_compare.py <task> <run dir> ...` prints these numbers and
the mean per-step loss difference to each GPU seed.
