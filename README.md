# FoLoRa: first-order LoRA training with phone NPUs

[![arXiv](https://img.shields.io/badge/arXiv-2610.24816-b31b1b)](https://arxiv.org/abs/2610.24816)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Based on Tandem](https://img.shields.io/badge/based%20on-Tandem-informational)](https://github.com/flyingdoog/tandem)

FoLoRa trains LoRA adapters for LLMs with ordinary backpropagation on a phone, using the Hexagon NPU of Snapdragon
phones. The NPU runs the three products with the frozen weights: the forward pass, the activation recomputation and the
input gradient. The CPU keeps the training graph, the adapters and the optimizer. It is a fork of
[Tandem](https://github.com/flyingdoog/tandem), our llama.cpp fork for serving on mobile NPUs, with an input-gradient
kernel added to the Hexagon backend and the training runtime in [`tools/folora/`](tools/folora/).

Paper: [First-Order LoRA Training with Phone NPUs](https://arxiv.org/abs/2610.24816) (arXiv 2610.24816).

The workload is nightly personalization: the labels a phone agent collects during the day become one LoRA update of its
on-device model overnight. For Qwen3.5-4B (hybrid Gated DeltaNet and attention), LoRA rank 16 on every projection, with
the loss on the answers only, one night of 1.48M tokens takes

- **7.8 hours** on a OnePlus 13T (Snapdragon 8 Elite), where the phone's CPU would need about **70 hours**,
- **0.23 J per token**, against 0.71 J for the same step with every CPU operator fused,
- the **same accuracy as training on a GPU**: on LaMP-2, adapters trained on the phone are within 1 point of two GPU
  training seeds for Qwen3.5-2B, Qwen3-4B and Llama-3.2-3B,
- **bit-identical results** when the run is interrupted and resumed, with or without NPU/CPU overlap.

## How it works

| Part | Where | What it does |
|---|---|---|
| Frozen-weight products on the NPU | `npu-gemm-server` (Hexagon backend) | holds the frozen projections on the NPU and serves forward (`MUL_MAT`) and input-gradient (`OUT_PROD`, dx = dy·W) products to the trainer over shared memory |
| Input gradient without a transposed copy | `ggml-hexagon` `OUT_PROD` | reuses the resident weight tiles and the forward's dequantizer, so the backward needs no second, transposed copy of the weights; the fp16 weights it uses are bit-identical to the forward's |
| Precision by gradient sensitivity | server | Gated DeltaNet projections in F16, attention and MLP in Q8_0 (about 4.7 GB for Qwen3.5-4B); a per-row range guard flags fp16 overflows, which the client rescales and resends |
| Fused CPU operators | `tools/folora/cpu_ops/` | Gated DeltaNet (with a hand-written backward), the LoRA branch, the MLP and the vocabulary head as fused C++ ops |
| NPU/CPU overlap | `tools/folora/trainer/npu_linear.py` | the adapter's CPU work runs while the NPU computes the frozen product |
| Background training | `tools/folora/server/supervise.sh` | checkpoints every step, restarts the server and trainer after a crash, and resumes bit-for-bit, so a night can pause for the user or for heat |

## Results

![Time per training step of 8 records (3,431 tokens) on a OnePlus 13T: PyTorch on the CPU 361 s, fused CPU operators without the NPU 251 s, FoLoRa 62 s; energy per token on a OnePlus 15: 0.90, 0.71 and 0.23 J](docs/folora/step-cost.svg)

One optimizer step of Qwen3.5-4B with LoRA rank 16 on every projection, 8 records of 3,431 tokens in total, 8 CPU
threads. Offloading the frozen-weight products to the NPU makes a step 4.0× faster than the best CPU-only code (5.8×
faster than PyTorch on the CPU), at less than a third of the energy per token.

![LaMP-2 dev accuracy. Qwen3.5-2B: base 31.8%, MeZO 37.9%, FoLoRa 59.0%, GPU 59.0 and 58.0%. Qwen3-4B: 36.9, 37.0, 57.5, 58.2, 57.7%. Llama-3.2-3B: 32.2, 34.8, 61.1, 61.3, 61.1%](docs/folora/lamp2-accuracy.svg)

Adapters trained on the phone are as accurate as the same recipe trained on a GPU with two dropout seeds, on a hybrid
(Qwen3.5) and two dense models. Zeroth-order training (MeZO, the best adapter of a learning-rate and step sweep) gains at
most 6 points over the base model, against 21–29 points for backpropagation.

![Training loss per step of LaMP-3 on Qwen3.5-4B, moving mean of 15 steps: the two phones and the two GPU seeds follow the same curve](docs/folora/loss-lamp3.svg)

Per-step training loss over one epoch of LaMP-3 (Qwen3.5-4B, 1.2M tokens): on both phones it stays as close to the GPU
runs as the two GPU seeds are to each other. The logs are in [`tools/folora/reference/`](tools/folora/reference/).

| | |
|---|---|
| **Time** | One night of nightly personalization (882 records × 2 epochs, 1,483,048 tokens, 222 steps): 7.82 h on a OnePlus 13T (Snapdragon 8 Elite, Hexagon v79), 8.57 h on a OnePlus 15 (Snapdragon 8 Elite Gen 5, Hexagon v81), about 70 h on the phone's CPU with PyTorch |
| **Energy** | 0.23 J per token on the NPU path, 0.71 J with every CPU operator fused (no NPU) |
| **Accuracy, nightly personalization** | next-day accuracy of the night's adapter: 103 of 175 trained on the phone, 108 and 102 on a GPU |
| **Accuracy, LaMP-2** | dev accuracy, phone against two GPU seeds: Qwen3.5-2B 58.96% (GPU 58.96 / 57.95%), Qwen3-4B 57.51% (58.24 / 57.66%), Llama-3.2-3B 61.13% (61.27 / 61.13%); base models 31.8%, 36.9%, 32.2% |
| **Phone GPU** | the open LoRA trainer for phone GPUs (QVAC Fabric, Vulkan) is 13–19× slower on the same phones, and on LaMP-2's conversations the Adreno 830 loses its Vulkan device |
| **Forward-only training** | zeroth-order MeZO reaches at most 35–38% on LaMP-2, against 32–37% for the base models and 58–61% for backpropagation, and 500 of its steps take longer on the phone than one epoch of backpropagation |
| **Reproducibility** | all 222 per-step losses and the adapter (md5 `9be53944…`) are bit-identical across both phones, with and without overlap, and across interruptions |

Every whole-night run used a clip-on fan and a charger. Without a fan, the phone reaches thermal throttling within
about 18 minutes at full load; a thermostat that pauses training keeps 57% of the fan-cooled speed.

## Quick start

The steps below train Qwen3.5-4B on LaMP-3, a public personalization task, as in the reference runs in
[`tools/folora/reference/`](tools/folora/reference/) (about 1.2M tokens, 6.5–7 hours on either phone). See
[`tools/folora/README.md`](tools/folora/README.md) for every component.

**Requirements.** A phone with a Snapdragon 8 Elite (Hexagon v79) or Snapdragon 8 Elite Gen 5 (Hexagon v81) and 16 GB of
memory; FoLoRa was tested on a OnePlus 13T and a OnePlus 15, and root access is not needed. An x86_64 Linux host with
the Android NDK r28b and the Hexagon SDK 6.6.0.0 (Qualcomm's developer site), and an aarch64 cross g++-12 for the CPU
operators. Tested models: Qwen3.5 0.8B, 2B and 4B, Qwen3-4B, Llama-3.2-3B-Instruct.

**Build** the Hexagon libraries, the NPU skels and `npu-gemm-server` from this tree, and the fused CPU operators:

```bash
export ANDROID_NDK_ROOT=/opt/android-ndk-r28b HEXAGON_SDK_ROOT=/opt/hexagon/6.6.0.0
bash tools/folora/scripts/build_npu.sh build-folora
bash tools/folora/cpu_ops/lib/build.sh arm          # needs torch 2.12.1 on the host for the headers
```

**Prepare the data.** Download LaMP (user-based split) from [lamp-benchmark.github.io](https://lamp-benchmark.github.io)
and convert it into chat records with two retrieved profile items per question:

```bash
python tools/folora/lamp/make_lamp_tasks.py /path/to/LaMP lamp 2      # -> lamp/LaMP_{1,3,7}/train_k2.jsonl, dev_k2.jsonl
```

**Set up the phone** (everything under `/data/local/tmp/folora`): a glibc Python environment with PyTorch, the NPU
libraries and server, and the training code; then push the model and data:

```bash
DL=/path/to/downloads NPU=build-folora bash tools/folora/scripts/phone_setup.sh all
adb push /path/to/Qwen3.5-4B /data/local/tmp/folora/models/Qwen3.5-4B
adb push lamp/LaMP_3 /data/local/tmp/folora/lamp/LaMP_3
```

**Train** with the phone on a charger. The run continues after adb disconnects and resumes from its last checkpoint
when started again under the same name:

```bash
adb shell "cd /data/local/tmp/folora && nohup sh train.sh lt3 models/Qwen3.5-4B lamp/LaMP_3/train_k2.jsonl \
    > /dev/null 2>&1 &"
adb shell "tail -1 /data/local/tmp/folora/runs/lt3/steps.jsonl"     # progress: seconds, tokens and loss per step
```

**Compare** the per-step loss with the reference runs on both phones and the two GPU seeds, and evaluate the adapter
(`runs/lt3/out`) on a GPU:

```bash
adb pull /data/local/tmp/folora/runs/lt3 .
python tools/folora/lamp/lt_compare.py 3 lt3 tools/folora/reference/lt3-P1
python tools/folora/lamp/eval_lamp_tasks.py 3 /path/to/Qwen3.5-4B lamp/LaMP_3/dev_k2.jsonl \
    lamp/LaMP_3/dev_gold.json eval.json phone=lt3/out
```

**Notes.**

- Use a fast charger. A computer's USB port does not supply the ~13 W of training, and on battery with the screen off
  the phone parks its prime cores and each step runs about 4× slower.
- The server keeps about 4.7 GB resident for Qwen3.5-4B, and the trainer needs about 2.5 GB more; close other apps first.
  Qwen3.5-9B does not fit in 16 GB with the trainer.
- Losses match the reference runs bit-for-bit on the same phone generation. Between the two NPU generations they can
  differ from an early step on (the cause is not identified), while both stay as close to the GPU references as the
  GPU seeds are to each other.

## Citation

If you use FoLoRa in your research, please cite [our paper](https://arxiv.org/abs/2610.24816):

```bibtex
@misc{zheng2026firstorderloratrainingphone,
      title={First-Order LoRA Training with Phone NPUs},
      author={Xu Zheng and Wei Cheng and Zhuomin Chen and Dongkuan Xu and Mo Sha and Jingchao Ni and Dongsheng Luo},
      year={2026},
      eprint={2610.24816},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2610.24816},
}
```

## License

MIT, like llama.cpp and Tandem; FoLoRa's changes are released under the same license. FoLoRa is built on
[Tandem](https://github.com/flyingdoog/tandem) ([README-tandem.md](README-tandem.md)) and llama.cpp
([README-llama.cpp.md](README-llama.cpp.md)).
