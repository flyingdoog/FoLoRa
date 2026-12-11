"""One simulated night of on-device personalization: a small LoRA on top of the factory model (ft4v5nt merged, bf16),
trained on the user's day files plus replayed general data from the factory mixture (sft_mix5nt).

Reuses research/finetune/train_lora.py (tokenization, answer-only loss, length grouping) unchanged; runs on the GPU
server from aios-ft/personalize (train_lora.py sits one directory up).

usage: python train_personal.py --days days/all/day01.jsonl[,day02...] --out runs/<name>/day01
         [--init-lora runs/<name>/day00]  (method A: keep training last night's adapter)
         [--n-user 0] [--replay 1.0] [--rank 16] [--top-layers 0] [--lr 1e-4] [--epochs 2] [--bs 8] [--max-steps 0]
         [--seed 0]
--top-layers K: adapt only the last K of the 32 layers (layer 31 is full attention, so K=1 needs no Gated DeltaNet
backward: the phone could run layers 0-30 as plain NPU inference and train one layer).
--n-user N: per day file, keep whole tasks until >= N records (0 = all); --replay R: add R x (user records) general
lines. --hist <earlier day files> [--hist-ratio 1.0]: also rehearse that many of the user's earlier records (method H);
replay is then R x (today + rehearsed).
Writes the adapter and <out>/stats.json (records, train tokens, optimizer steps, seconds).
E4 (the same night on the phone's CPU): --dump-train <f> writes the night's composed records and exits; --train-file <f>
trains on them in the same order; --bs 1 --grad-accum 8 keeps the batch of 8 in less memory; --subset N trains N whole
optimizer batches spread over the night; --step-log <f> records wall time, loss, tokens and peak memory per step.
--detach-prompt M (with --bs 1): no backpropagation through the prompt. The prompt except its last M tokens runs once
without gradients and fills the cache (KV for attention, conv and recurrent state for Gated DeltaNet), as inference
would; only the last M prompt tokens and the answer run with gradients. The adapter still shapes how the whole prompt
is read in the forward pass, but learns only from the answer positions: training costs one inference pass over the
prompt instead of three passes.
NPU training (phase A, research/nputrain): --dump-prefixes <f> (with --detach-prompt M) writes every sample's prompt
prefix (all but the last M prompt tokens) as "<key> <n> <ids>" lines for prefix-export, which runs them through llama.cpp
(on the phone: the NPU) and saves the states; --prefix-states <dir> then continues every sample from its saved state
instead of computing the prefix (the prefix is read by whatever model produced the states: the deployed GGUF).
A' (research/nputrain): --npu stub|names|<socket> moves the frozen projections' matmuls out of PyTorch (npu_linear.py).
--fast-dropout K, --answer-logits, --attn eager, --fast-conv: the same update without four CPU overheads (dropout masks
drawn on K threads, a different random stream with the same distribution; the vocabulary head on the answer positions
only; attention through plain matrix products instead of PyTorch's CPU flash-attention backward, slow on ARM; Gated
DeltaNet's causal convolution as shifted multiply-adds).
--fused-gdn [FORM] (research/nputrain/cpu_ops/gdn_op.py, C3): Gated DeltaNet's layer interior (convolution, gates,
delta rule, gated norm) as one fused C++ op with a hand-written backward; more accurate than the bf16 fallback.
--fused-lora (research/nputrain/cpu_ops/lora_op.py, N6a): PEFT's LoRA branch (dropout, lora_A, lora_B, scaling and the
add to the frozen projection's output) as one fused C++ op per projection call, forward and backward, computed in fp32
and rounded once; the dropout mask comes from a hash of a seed drawn per call from the global generator (the same
distribution, another random stream; a checkpoint recompute redraws it). --fast-dropout and --fast-lora-cast then only
matter for the calls that fall back to PEFT (eval mode, the --detach-prompt prefix).
--fused-head (research/nputrain/cpu_ops/head_op.py, N6c): the vocabulary head (the tied, frozen embedding) on up to 256
rows (--answer-logits: the answer positions) as fused C++ ops, forward and input gradient, each reading the weight once
(BFMMLA where the CPU has BF16); the logits come out in fp32 (the loss takes them in fp32 anyway, now without a bf16
rounding first) and the input gradient is summed in fp32 and rounded once. Supersedes --fast-head K.
Crash recovery: --save-steps N checkpoints every N optimizer steps (adapter, optimizer, scheduler, RNG states, step) and
--resume auto continues from the newest one (research/nputrain/npu_gemm/supervise.sh restarts a crashed npu-gemm-server
and the trainer with it).
--fast-gdn [blocked|solve], --fast-lora-cast, --fast-head K (cpu_fast2.py): the same function and gradients, up to
rounding, with three more CPU overheads removed (Gated DeltaNet's chunk loop without per-chunk slice gradients and with
one inverse applied as batched products instead of two triangular solves, which PyTorch runs one matrix at a time; no
LoRA input cast where it is a bf16 round trip, which needs --fast-dropout in training; the vocabulary head's input
gradient as K products over vocabulary slices, for the answer rows of --answer-logits).
"""
import argparse
import json
import os
import random
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, DataCollatorForSeq2Seq, TrainerCallback
from peft import LoraConfig, PeftModel, get_peft_model

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from train_lora import TAIL, SFTData, TailLossTrainer, length_grouped  # noqa: E402

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj",
           "gate_proj", "up_proj", "down_proj"]  # as train_lora.py


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l)["messages"] for l in f if l.strip()]


def cache_for_backward(cache):
    """The cache writes a Gated DeltaNet layer's new recurrent state into the old tensor in place (copy_, kept for CUDA
    graphs). In a pass with gradients on top of a cached prefix, the old state is an input of the graph, so the write
    has to replace the tensor instead (the conv-state write is harmless: its old value only feeds a concatenation)."""
    for layer in getattr(cache, "layers", []):
        if hasattr(layer, "recurrent_states"):
            def assign(recurrent_states, state_idx=0, _layer=layer, **kwargs):
                _layer.recurrent_states[state_idx] = recurrent_states
                return recurrent_states
            layer.update_recurrent_state = assign
    return cache


class ChunkedDropout(torch.nn.Module):
    """--fast-dropout K: LoRA dropout with the same probability, its mask drawn in K chunks on K threads with one
    generator each. PyTorch draws a CPU dropout mask on one thread (Mersenne Twister, one double per element), which on
    a phone costs as much as a good share of the matrix products. The chunk seeds come from the global generator, so a
    gradient-checkpointing recompute, which restores that generator, redraws the same mask. The mask stays bool and
    selects (torch.where; x * mask would materialize the mask in x's dtype in the forward and again in the backward),
    then the scale 1 / (1 - p) rounds once from the fp32 product whether x comes in bf16 or in fp32 (dtype_exact:
    cpu_fast2's --fast-lora-cast relies on it)."""

    pool = None
    dtype_exact = True

    def __init__(self, p, k):
        super().__init__()
        self.p, self.k = p, k
        self.gens = [torch.Generator() for _ in range(k)]
        if ChunkedDropout.pool is None:
            from concurrent.futures import ThreadPoolExecutor
            ChunkedDropout.pool = ThreadPoolExecutor(k)

    def mask(self, shape):
        """The keep mask (bool), seeded from the global generator."""
        seed = int(torch.randint(1 << 62, (1,)))
        keep = torch.empty(shape, dtype=torch.bool)
        flat, n, k = keep.view(-1), keep.numel(), self.k

        def fill(i):
            self.gens[i].manual_seed(seed + i)
            flat[i * n // k:(i + 1) * n // k].bernoulli_(1 - self.p, generator=self.gens[i])

        list(ChunkedDropout.pool.map(fill, range(k)))
        return keep

    def forward(self, x):
        if not self.training or self.p == 0:
            return x
        return torch.where(self.mask(x.shape), x, 0).mul_(1 / (1 - self.p))


class AnswerLogitsTrainer(TailLossTrainer):
    """--answer-logits: TailLossTrainer's loss with the vocabulary head run only on the positions that predict answer
    tokens, gathered into one contiguous block. The last TAIL + 1 positions, a strided slice of the hidden states, make
    PyTorch's CPU matmul copy the 1.3 GB head weight on every forward pass, and the head on 65 positions costs four times
    the head on a 15-token answer."""

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        import torch.nn.functional as F
        labels = inputs.pop("labels")
        cols = (labels != -100).any(0).nonzero().flatten()
        cols = cols[cols >= labels.shape[1] - TAIL]  # the answer tokens TailLossTrainer scores
        out = model(**inputs, logits_to_keep=cols - 1)  # position j predicts token j + 1
        tgt = labels[:, cols]
        mask = tgt != -100
        loss = F.cross_entropy(out.logits.float()[mask], tgt[mask], reduction="sum")
        loss = loss / (num_items_in_batch if num_items_in_batch is not None else mask.sum())
        return (loss, out) if return_outputs else loss


class CkptBudget:
    """--ckpt-budget-mb: per micro-batch, as many decoder layers as fit in the budget run without gradient checkpointing
    (their activations stay until the backward, which then needs no recompute), at kb_per_token KB per layer and token;
    the rest stay checkpointed. Gated DeltaNet layers go first (their activations grow linearly with the length, eager
    full attention's probabilities with its square). The arithmetic is the same either way (the recompute restores the
    random generators, so the dropout masks match): only time and memory change. With reserve_mb, the budget of a
    micro-batch is also at most MemAvailable minus reserve_mb, read before its forward pass (the previous micro-batch's
    activations are freed by then), so long samples on a full phone fall back to checkpointing every layer."""

    def __init__(self, model, budget_mb, kb_per_token, reserve_mb=None):
        from transformers.modeling_layers import GradientCheckpointingLayer
        # the language model's decoder layers (a vision tower's blocks have `attn`, not `self_attn` / `linear_attn`)
        layers = [m for m in model.modules() if isinstance(m, GradientCheckpointingLayer) and hasattr(m, "mlp")
                  and (hasattr(m, "linear_attn") or hasattr(m, "self_attn"))]
        self.order = sorted(layers, key=lambda m: 0 if hasattr(m, "linear_attn") else 1)  # stable: depth order inside
        self.budget, self.kb, self.reserve = budget_mb * 1024, kb_per_token, reserve_mb
        self.on = None  # the layers the Trainer checkpointed (it enables checkpointing when training starts)
        self.kept = []  # layers kept per micro-batch since the last logged step
        self.avail = []  # MemAvailable (MB) when each was decided, with reserve_mb
        model.register_forward_pre_hook(self.hook, with_kwargs=True)
        print(f"ckpt budget: {budget_mb:.0f} MB at {kb_per_token:.0f} KB per layer and token"
              + (f", at most MemAvailable - {reserve_mb:.0f} MB" if reserve_mb is not None else "")
              + f", {len(layers)} layers ({sum(hasattr(m, 'linear_attn') for m in layers)} Gated DeltaNet first)")

    @staticmethod
    def avail_kb():
        try:
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1])
        except OSError:
            pass
        return None

    def hook(self, module, args, kwargs):
        ids = kwargs.get("input_ids", args[0] if args else None)
        if ids is None or not module.training:
            return
        if self.on is None:
            self.on = [m.gradient_checkpointing for m in self.order]
        b = self.budget
        if self.reserve is not None:
            av = self.avail_kb()
            if av is not None:
                b = min(b, max(0.0, av - self.reserve * 1024))
                self.avail.append(round(av / 1024))
        k = min(len(self.order), int(b // (ids.numel() * self.kb)))
        for i, m in enumerate(self.order):
            m.gradient_checkpointing = self.on[i] and i >= k
        self.kept.append(k)


def fast_causal_conv():
    """--fast-conv: Gated DeltaNet's causal depthwise convolution (kernel 4) as four shifted multiply-adds in fp32
    instead of F.conv1d, whose CPU kernel takes about 160 ms per layer on a phone for a few MFLOP of work. Same
    function (zero history before the first position), accumulated in fp32."""
    import torch.nn.functional as F
    from transformers.activations import ACT2FN
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq

    def causal_conv1d_fn(hidden_states, weight, bias=None, activation=None, **kwargs):
        k, n = weight.shape[-1], hidden_states.shape[-1]
        x, w = F.pad(hidden_states.float(), (k - 1, 0)), weight.float()
        out = x[:, :, :n] * w[:, :1]
        for i in range(1, k):
            out = out + x[:, :, i:i + n] * w[:, i:i + 1]
        if bias is not None:
            out = out + bias.float()[:, None]
        if activation is not None:
            out = ACT2FN[activation](out)
        return out.to(hidden_states.dtype)

    mq.causal_conv1d_fn = causal_conv1d_fn


def fast_dropout(model, k):
    n = 0
    for m in model.modules():
        d = getattr(m, "lora_dropout", None)
        if d is not None and "default" in d and isinstance(d["default"], torch.nn.Dropout) and d["default"].p > 0:
            d["default"] = ChunkedDropout(d["default"].p, k)
            n += 1
    print(f"fast dropout: {n} LoRA modules, {k} threads")


class DetachPromptTrainer(TailLossTrainer):
    """--detach-prompt: the prompt prefix fills the cache without gradients; the last `margin` prompt tokens and the
    answer run with gradients on top of it. One example per micro-batch (no padding)."""

    margin = 16
    prefix_sec = 0.0  # time in the prompt pass since the last logged step (StepLog reads and resets it)
    stale = None  # --detach-stale: "fixed" (the night's starting adapter, loaded as adapter "fixed") or "base" (night 1)
    states_dir = None  # --prefix-states: the prefix comes from llama.cpp's saved state (prefix_states.py)
    text_cfg = None

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        import torch.nn.functional as F
        labels = inputs.pop("labels")
        ids = inputs["input_ids"]
        assert ids.shape[0] == 1, "--detach-prompt trains one example per micro-batch (--bs 1)"
        n_answer = int((labels[0] != -100).sum())
        cut = max(1, ids.shape[1] - n_answer - self.margin)
        t_prefix = time.time()
        if self.states_dir:
            from prefix_states import load_cache, prefix_key
            cache = load_cache(os.path.join(self.states_dir, prefix_key(ids[0, :cut].tolist()) + ".bin"), self.text_cfg,
                               dtype=torch.bfloat16, device=ids.device)
            DetachPromptTrainer.prefix_sec += time.time() - t_prefix
            return self._tail_loss(model, ids, labels, cut, cache, num_items_in_batch, return_outputs)
        was_training = model.training
        model.eval()  # the prompt is read as inference reads it: no LoRA dropout (the phone's NPU pass has none)
        try:
            with torch.no_grad():
                if self.stale == "fixed":  # the prompt as the deployed model reads it
                    model.set_adapter("fixed")
                    try:
                        cache = model(input_ids=ids[:, :cut], use_cache=True).past_key_values
                    finally:
                        model.set_adapter("default")
                elif self.stale == "base":
                    with model.disable_adapter():
                        cache = model(input_ids=ids[:, :cut], use_cache=True).past_key_values
                else:
                    cache = model(input_ids=ids[:, :cut], use_cache=True).past_key_values
        finally:
            if was_training:
                model.train()
        DetachPromptTrainer.prefix_sec += time.time() - t_prefix
        return self._tail_loss(model, ids, labels, cut, cache, num_items_in_batch, return_outputs)

    def _tail_loss(self, model, ids, labels, cut, cache, num_items_in_batch, return_outputs):
        import torch.nn.functional as F
        out = model(input_ids=ids[:, cut:], past_key_values=cache_for_backward(cache), use_cache=True)
        logits = out.logits[:, :-1].float()  # position j predicts token j + 1
        tgt = labels[:, cut + 1:]
        mask = tgt != -100
        loss = F.cross_entropy(logits[mask], tgt[mask], reduction="sum")
        loss = loss / (num_items_in_batch if num_items_in_batch is not None else mask.sum())
        return (loss, out) if return_outputs else loss


class StepLog(TrainerCallback):
    """E4: one line per logged optimizer step with its wall time, tokens, loss and the peak resident memory so far
    (time - mono growing means the phone suspended)."""

    lora = None  # --fused-lora: the lora_op module (its STATS are logged per step)
    ckpt = None  # --ckpt-budget-mb: the CkptBudget (layers kept per micro-batch are logged per step)
    head = None  # --fused-head: the head_op module (its STATS are logged per step)

    def __init__(self, path, items, eff):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.f, self.items, self.eff = open(path, "a", encoding="utf-8"), items, eff
        self.n = (len(items) + eff - 1) // eff
        self.last = self.sec = None
        self.lora_last = {}
        self.head_last = {}

    def on_train_begin(self, args, state, control, **kw):
        self.last = time.time()

    def on_step_end(self, args, state, control, **kw):
        now = time.time()
        self.sec, self.last = now - self.last, now

    def on_log(self, args, state, control, logs=None, **kw):
        if not logs or "loss" not in logs or self.sec is None:
            return
        import resource
        b = (state.global_step - 1) % self.n
        tokens = sum(len(p) + len(q) for p, q in self.items[b * self.eff:(b + 1) * self.eff])
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20  # KB -> GB on Linux
        rec = {"step": state.global_step, "sec": round(self.sec, 2), "tokens": tokens, "loss": logs["loss"],
               "lr": logs.get("learning_rate"), "peak_gb": round(peak, 2), "time": round(time.time(), 1),
               "mono": round(time.monotonic(), 1)}
        if DetachPromptTrainer.prefix_sec:  # --detach-prompt: the prompt passes; the rest is the tail and the update
            rec["prefix_sec"] = round(DetachPromptTrainer.prefix_sec, 2)
            DetachPromptTrainer.prefix_sec = 0.0
        if StepLog.lora is not None:  # --fused-lora: fused / fallback calls of the LoRA op since the last logged step
            now = dict(StepLog.lora.STATS)
            rec["lora"] = {k: v - self.lora_last.get(k, 0) for k, v in now.items()}
            self.lora_last = now
        if StepLog.ckpt is not None:  # --ckpt-budget-mb: layers run without checkpointing, per micro-batch
            rec["ckpt_kept"], StepLog.ckpt.kept = StepLog.ckpt.kept, []
            if StepLog.ckpt.avail:
                rec["ckpt_avail_mb"], StepLog.ckpt.avail = StepLog.ckpt.avail, []
        if StepLog.head is not None:  # --fused-head: fused / fallback calls and rows of the head op since the last log
            now = dict(StepLog.head.STATS)
            rec["head"] = {k: v - self.head_last.get(k, 0) for k, v in now.items()}
            self.head_last = now
        self.f.write(json.dumps(rec) + "\n")
        self.f.flush()


class StopAfter(TrainerCallback):
    """--stop-after N: end training after N optimizer steps, keeping the learning-rate schedule of the whole run (so the
    first N steps match a full run's, unlike --max-steps)."""

    def __init__(self, n):
        self.n = n

    def on_step_end(self, args, state, control, **kw):
        if state.global_step >= self.n:
            control.should_training_stop = True


class ProfileSteps(TrainerCallback):
    """E4: torch.profiler over the first N optimizer steps; writes the operators by self CPU time, overall and by input
    shape (where a phone's training step spends its time: frozen-weight matmuls, Gated DeltaNet, attention, LoRA)."""

    def __init__(self, path, steps):
        self.path, self.steps, self.prof = path, steps, None

    def on_train_begin(self, args, state, control, **kw):
        from torch.profiler import ProfilerActivity, profile
        self.prof = profile(activities=[ProfilerActivity.CPU], record_shapes=True)
        self.prof.__enter__()

    def on_step_end(self, args, state, control, **kw):
        if self.prof is None or state.global_step < self.steps:
            return
        self.prof.__exit__(None, None, None)
        # Post-processing holds every recorded operator in memory: on a phone, profile one or two examples (--grad-accum
        # 1), not a batch of eight, whose events exhausted the memory left beside training and rebooted both phones.
        ka, kas = self.prof.key_averages(), self.prof.key_averages(group_by_input_shape=True)
        with open(self.path, "w", encoding="utf-8") as f:
            f.write(f"profiled optimizer steps: {self.steps}\n\n")
            f.write(ka.table(sort_by="self_cpu_time_total", row_limit=60))
            f.write("\n\nBY INPUT SHAPE\n")
            f.write(kas.table(sort_by="self_cpu_time_total", row_limit=60))
        # every operator by input shape, for attributing the time offline (frozen matmuls, LoRA, Gated DeltaNet, ...)
        rows = [{"name": e.key, "shapes": str(e.input_shapes), "count": e.count, "self_us": e.self_cpu_time_total,
                 "total_us": e.cpu_time_total} for e in kas]
        with open(os.path.splitext(self.path)[0] + "_ops.json", "w", encoding="utf-8") as f:
            json.dump(rows, f)
        self.prof = None


def read_day(path, n, seed):
    """A day's records; with n > 0 only whole tasks (episodes) in random order until >= n records, i.e. a user who
    did fewer tasks that day (not fewer steps of every task)."""
    with open(path, encoding="utf-8") as f:
        recs = [json.loads(l) for l in f if l.strip()]
    if not n or n >= len(recs):
        return [r["messages"] for r in recs]
    eps = sorted({r["episode"] for r in recs})
    random.Random(f"{seed}:{path}").shuffle(eps)
    keep, count = set(), 0
    for e in eps:
        if count >= n:
            break
        keep.add(e)
        count += sum(r["episode"] == e for r in recs)
    return [r["messages"] for r in recs if r["episode"] in keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(HERE, "base-v5nt"))
    ap.add_argument("--replay-data", default=os.path.join(HERE, "..", "sft_mix5nt", "train_high.jsonl"))
    ap.add_argument("--days", default="", help="required unless --train-file")
    ap.add_argument("--out", required=True)
    ap.add_argument("--init-lora", default="")
    ap.add_argument("--n-user", type=int, default=0)
    ap.add_argument("--hist", default="", help="earlier day files to rehearse (method H)")
    ap.add_argument("--hist-ratio", type=float, default=1.0, help="rehearsed records per record of today")
    ap.add_argument("--replay", type=float, default=1.0)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--top-layers", type=int, default=0, help="LoRA only in the last K decoder layers (0 = all)")
    ap.add_argument("--targets", default="", help="comma-separated subset of TARGETS for a fresh LoRA (default: all of "
                    "them); with --npu, --npu-frozen runs the frozen projections left without a LoRA on the NPU too")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    # E4 (training on the phone's CPU): same night, smaller micro-batches, no loader workers, per-step timing
    ap.add_argument("--grad-accum", type=int, default=1, help="micro-batches per optimizer step (phone: --bs 1 --grad-accum 8)")
    ap.add_argument("--workers", type=int, default=2, help="data loader workers (phone: 0)")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = torch default)")
    ap.add_argument("--log-steps", type=int, default=10)
    ap.add_argument("--dump-train", default="", help="write the night's composed records as jsonl and exit")
    ap.add_argument("--train-file", default="", help="train on records written by --dump-train (same order, same night)")
    ap.add_argument("--subset", type=int, default=0, help="train only N optimizer batches spread evenly over the night")
    ap.add_argument("--step-log", default="", help="jsonl: wall time, loss, tokens and peak memory per optimizer step")
    ap.add_argument("--forward-bench", type=int, default=0, help="N > 0: instead of training, run the first optimizer "
                    "batch forward only (no gradients, the training path's fused ops) N times and print FWD_BENCH per "
                    "repetition: the cost of a zeroth-order step, which runs a batch forward twice")
    ap.add_argument("--stop-after", type=int, default=0, help="N > 0: stop after N optimizer steps, keeping the whole "
                    "run's learning-rate schedule")
    ap.add_argument("--profile-steps", type=int, default=0, help="N > 0: torch.profiler over the first N optimizer "
                    "steps, written to <out>/profile.txt")
    ap.add_argument("--detach-prompt", type=int, default=0, help="M > 0: backpropagate only through the last M prompt "
                    "tokens and the answer (needs --bs 1)")
    ap.add_argument("--detach-stale", action="store_true", help="with --detach-prompt: read the prompt with the night's "
                    "starting model (the deployed one: --init-lora, or the factory model), not the adapter in training")
    ap.add_argument("--fast-dropout", type=int, default=0, help="K > 0: draw LoRA dropout masks on K threads (CPU)")
    ap.add_argument("--answer-logits", action="store_true", help="vocabulary head on the answer positions only, as one "
                    "contiguous block (CPU: no copy of the head weight per forward pass)")
    ap.add_argument("--attn", default="sdpa", choices=["sdpa", "eager"], help="attention implementation (phone CPU: "
                    "eager; PyTorch's CPU flash-attention backward is slow on ARM)")
    ap.add_argument("--fast-conv", action="store_true", help="Gated DeltaNet's causal convolution as shifted "
                    "multiply-adds (CPU)")
    ap.add_argument("--fast-gdn", nargs="?", const="blocked", default=None, choices=["blocked", "solve"],
                    help="Gated DeltaNet's chunked delta rule without per-chunk slice gradients and with one inverse "
                    "per layer instead of two triangular solves, built from batched products (blocked, the default) "
                    "or by one solve against the identity (CPU; cpu_fast2.py)")
    ap.add_argument("--fast-lora-cast", action="store_true", help="skip PEFT's fp32 cast of LoRA inputs where bf16 "
                    "autocast casts them straight back (CPU; cpu_fast2.py)")
    ap.add_argument("--fast-head", type=int, default=0, help="K > 0: vocabulary head as K products over vocabulary "
                    "slices; its input gradient parallelizes over the slices (CPU; cpu_fast2.py)")
    ap.add_argument("--fused-gdn", type=int, nargs="?", const=0, default=None, choices=[0, 4, 8, 16],
                    help="C3: Gated DeltaNet's layer interior as one fused C++ op (research/nputrain/cpu_ops/gdn_op.py; "
                    "the library from $UNDERSTUDY_OPS or gdn_op.py's lib/); the value is the forward's form: 0 recurrent "
                    "(the default), 4, 8 or 16 the b-token block form")
    # default None, not False: run_args.json of runs from before the flag stay comparable for --resume auto
    ap.add_argument("--fused-lora", action="store_true", default=None,
                    help="N6a: PEFT's LoRA branch (dropout, A, B, scaling, add) as one fused C++ op per projection call "
                    "(research/nputrain/cpu_ops/lora_op.py; the library from $UNDERSTUDY_OPS or lora_op.py's lib/)")
    ap.add_argument("--ckpt-budget-mb", type=float, default=None, help="per micro-batch, run as many decoder layers "
                    "without gradient checkpointing as fit in this many MB of kept activations (Gated DeltaNet layers "
                    "first); same arithmetic, less recompute, more memory")
    ap.add_argument("--ckpt-kb-per-token", type=float, default=None, help="with --ckpt-budget-mb: activations a "
                    "layer keeps per token without checkpointing, KB (default 256: Qwen3.5-4B with the phone's flags measured 207-262 on the 5090 CPU)")
    ap.add_argument("--ckpt-reserve-mb", type=float, default=None, help="with --ckpt-budget-mb: a micro-batch's budget "
                    "is at most MemAvailable minus this, read before its forward pass (default 2500; < 0: no cap)")
    ap.add_argument("--fused-head", action="store_true", default=None,
                    help="N6c: the vocabulary head (tied, frozen) on up to 256 rows as fused C++ ops, forward and "
                    "input gradient, logits in fp32 (research/nputrain/cpu_ops/head_op.py; the library from "
                    "$UNDERSTUDY_OPS or head_op.py's lib/); supersedes --fast-head")
    ap.add_argument("--dump-prefixes", default="", help="with --detach-prompt M: write each sample's prompt prefix as "
                    "'<key> <n> <ids>' lines (input of research/nputrain/prefix_export) and exit")
    ap.add_argument("--prefix-states", default="", help="with --detach-prompt M: continue each sample from the prefix "
                    "state saved by prefix-export in this directory instead of computing the prefix")
    ap.add_argument("--npu", default="", help="A' (research/nputrain): 'stub' replaces the frozen projections' matmuls "
                    "with zeros (times the rest of the step); 'names' writes the projection list (--npu-names) for "
                    "npu-gemm-server and exits; a socket path sends the matmuls to the server started with that list")
    ap.add_argument("--npu-names", default="", help="the server's projection list (line i = projection i)")
    ap.add_argument("--npu-cpu", default=None, help="comma-separated module names whose frozen projections stay on the "
                    "CPU, left out of the --npu names list (e.g. in_proj_a,in_proj_b: Qwen3.5-0.8B / 2B's 16-output "
                    "gates, no backward on the server)")
    ap.add_argument("--npu-frozen", action="store_true", help="with a server list: every listed frozen projection that has "
                    "no LoRA (--targets, --top-layers) also runs on the NPU instead of in PyTorch on the CPU")
    ap.add_argument("--save-steps", type=int, default=0, help="N > 0: checkpoint every N optimizer steps into "
                    "<out>/checkpoint-<step> (adapter, optimizer, scheduler, RNG states, step), so a crash (e.g. of "
                    "npu-gemm-server) costs at most N steps; 0 = no checkpoints")
    ap.add_argument("--save-total", type=int, default=2, help="with --save-steps: keep only the newest K checkpoints")
    ap.add_argument("--resume", default="", help="continue from a checkpoint: a checkpoint-<step> directory, or 'auto' "
                    "for the newest one in --out (none there: start from the beginning)")
    a = ap.parse_args()
    if not (a.days or a.train_file):
        ap.error("--days or --train-file is required")
    t0 = time.time()
    if a.threads:
        torch.set_num_threads(a.threads)

    # checkpoints (--save-steps, --resume): decided before the model loads, so a resume that cannot work fails at once
    resume = a.resume or None
    if a.resume == "auto":  # the newest complete checkpoint (trainer_state.json is written last)
        done = [d for d in os.listdir(a.out) if d.startswith("checkpoint-") and d[11:].isdigit()
                and os.path.isfile(os.path.join(a.out, d, "trainer_state.json"))] if os.path.isdir(a.out) else []
        resume = os.path.join(a.out, max(done, key=lambda d: int(d[11:]))) if done else None
    if (a.save_steps or a.resume == "auto") and not (a.dump_train or a.dump_prefixes or a.npu == "names"):
        # what makes the run: an automatic resume must find the checkpoints of this very run in --out, not of an earlier
        # one with other arguments or data (where the process runs, the server socket, logging and saving do not count)
        run = {k: v for k, v in sorted(vars(a).items()) if k not in (
            "resume", "npu", "npu_names", "step_log", "save_steps", "save_total", "threads", "workers", "profile_steps",
            "stop_after", "log_steps", "out")}
        if a.train_file:
            import hashlib
            with open(a.train_file, "rb") as f:
                run["train_file_sha1"] = hashlib.sha1(f.read()).hexdigest()
        rp = os.path.join(a.out, "run_args.json")
        if resume and a.resume == "auto" and os.path.isfile(rp):
            with open(rp, encoding="utf-8") as f:
                old = json.load(f)
            diff = sorted(k for k in set(old) | set(run) if old.get(k) != run.get(k))
            if diff:
                sys.exit(f"--resume auto: the checkpoints in {a.out} come from a run with other arguments or data "
                         f"({', '.join(diff)}); use another --out, or --resume <checkpoint dir> to take one anyway")
        os.makedirs(a.out, exist_ok=True)
        with open(rp, "w", encoding="utf-8") as f:
            json.dump(run, f, indent=1)

    hist, replay = [], []
    if a.train_file:
        user = read(a.train_file)
        today = len(user)
    else:
        user = [m for p in a.days.split(",") for m in read_day(p, a.n_user, a.seed)]
        today = len(user)
    if a.hist and not a.train_file:
        # rehearsal of the user's own earlier days (method H): a fixed-size draw, so the nightly cost stays constant
        pool = [m for p in a.hist.split(",") for m in read(p)]
        hist = random.Random(f"{a.seed}:hist:{a.days}").sample(pool, min(len(pool), round(a.hist_ratio * today)))
        user += hist
    n_replay = 0 if a.train_file else round(a.replay * len(user))
    if n_replay:
        pool = read(a.replay_data)
        # a different replay draw every night (seeded by the day files), as a phone would sample its stored mixture
        replay = random.Random(f"{a.seed}:{a.days}").sample(pool, n_replay)
    if a.dump_train:
        with open(a.dump_train, "w", encoding="utf-8") as f:
            for m in user + replay:
                f.write(json.dumps({"messages": m}, ensure_ascii=False) + "\n")
        print(f"DUMPED {today} today + {len(hist)} rehearsed + {len(replay)} replay records to {a.dump_train}")
        return

    tok = AutoTokenizer.from_pretrained(a.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    if a.dump_prefixes:
        assert a.detach_prompt, "--dump-prefixes needs --detach-prompt M (it decides where the prefix ends)"
        from prefix_states import prefix_key
        eff = a.bs * a.grad_accum
        items = length_grouped(SFTData(user + replay, tok, a.max_len), eff * 64, a.seed).items
        if a.subset:
            nb = len(items) // eff
            pick = sorted({i * nb // a.subset for i in range(a.subset)})
            items = [it for b in pick for it in items[b * eff:(b + 1) * eff]]
        seen, n_tok = set(), 0
        with open(a.dump_prefixes, "w", encoding="utf-8") as f:
            for p, _ in items:
                pre = p[:max(1, len(p) - a.detach_prompt)]  # = (p + answer)[:cut] in DetachPromptTrainer
                key = prefix_key(pre)
                if key in seen:
                    continue
                seen.add(key)
                n_tok += len(pre)
                f.write(f"{key} {len(pre)} {' '.join(map(str, pre))}\n")
        print(f"DUMPED {len(seen)} prefixes, {n_tok} tokens, to {a.dump_prefixes}")
        return
    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16, attn_implementation=a.attn)
    if a.fast_conv:
        fast_causal_conv()
    if a.fast_gdn:
        import cpu_fast2
        cpu_fast2.install_fast_gdn(a.fast_gdn)
    if not a.top_layers:
        model.enable_input_require_grads()  # top-K only: backward stops at the lowest adapted layer
    if a.init_lora:
        model = PeftModel.from_pretrained(model, a.init_lora, is_trainable=True)
    else:
        present = {n.split(".")[-1] for n, _ in model.named_modules()}
        n_layers = getattr(getattr(model.config, "text_config", model.config), "num_hidden_layers")
        top = {"layers_to_transform": list(range(n_layers - a.top_layers, n_layers)), "layers_pattern": "layers"} \
            if a.top_layers else {}
        want = [t for t in a.targets.split(",") if t] if a.targets else TARGETS
        bad = [t for t in want if t not in TARGETS]
        if bad:
            raise SystemExit(f"--targets: {bad} not in {TARGETS}")
        model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05,
                                                 target_modules=[t for t in TARGETS if t in present and t in want],
                                                 task_type="CAUSAL_LM", **top))
    if a.detach_prompt and a.detach_stale and not a.prefix_states:
        if a.init_lora:  # the night's starting adapter, frozen, reads the prompt; "default" is the one trained
            model.load_adapter(a.init_lora, adapter_name="fixed", is_trainable=False)
            model.set_adapter("default")
            DetachPromptTrainer.stale = "fixed"
        else:  # night 1: the deployed model is the factory model
            DetachPromptTrainer.stale = "base"
    if a.fast_dropout:
        fast_dropout(model, a.fast_dropout)
    if a.fast_head and a.fused_head:
        print(f"note: --fused-head supersedes --fast-head {a.fast_head}")
    if a.fast_lora_cast or (a.fast_head and not a.fused_head):
        import cpu_fast2
        if a.fast_lora_cast:
            cpu_fast2.install_fast_lora_cast(model)
            if not a.fast_dropout:
                print("note: --fast-lora-cast without --fast-dropout keeps PEFT's cast in training (nn.Dropout's "
                      "bf16 mask is not dtype-exact)")
        if a.fast_head and not a.fused_head:
            cpu_fast2.install_fast_head(model, a.fast_head)
    if a.fused_gdn is not None:  # replaces Qwen3_5GatedDeltaNet.forward on the class; strict: no silent fallback
        for d in (HERE, os.path.join(os.path.dirname(HERE), "cpu_ops")):
            if os.path.isfile(os.path.join(d, "gdn_op.py")):
                sys.path.insert(0, d)
                break
        import gdn_op
        gdn_op.install_fused(C=16, strict=not a.detach_prompt, form=a.fused_gdn)
    if a.npu:
        import npu_linear as nl
        if a.npu == "stub":
            print(f"NPU_STUB {nl.install_stub(model)} frozen projections return zeros (timing only)")
        elif a.npu == "names":
            print(f"NPU_NAMES {len(nl.write_names(model, a.npu_names, a.npu_cpu or ''))} -> {a.npu_names}"
                  + (f" (on the CPU: {a.npu_cpu})" if a.npu_cpu else ""))
            return
        else:  # the server was started with the list in --npu-names: projection i = line i
            names = [l.strip() for l in open(a.npu_names, encoding="utf-8") if l.strip()]
            print(f"NPU {nl.install(model, nl.GemmClient(a.npu), names, cpu=a.npu_cpu or '')} frozen projections on "
                  f"npu-gemm-server {a.npu}" + (f"; {a.npu_cpu} stay on the CPU" if a.npu_cpu else ""))
            if a.npu_frozen:
                print(f"NPU_FROZEN {nl.install_frozen(model, nl.CLIENT, names, cpu=a.npu_cpu or '')} frozen projections "
                      "without a LoRA also on npu-gemm-server")
        import gc
        gc.collect()
    if a.fused_lora:  # after the LoRA wrappers, their dropout and the NPU base layers exist; patches each lora.Linear
        for d in (HERE, os.path.join(os.path.dirname(HERE), "cpu_ops")):
            if os.path.isfile(os.path.join(d, "lora_op.py")):
                sys.path.insert(0, d)
                break
        import lora_op
        lora_op.install(model)  # prints "fused lora: <n> PEFT LoRA layers -> lora_op (library ...)"
        StepLog.lora = lora_op
    if a.ckpt_budget_mb and not a.detach_prompt:  # --detach-prompt runs without checkpointing anyway
        reserve = 2500.0 if a.ckpt_reserve_mb is None else a.ckpt_reserve_mb
        StepLog.ckpt = CkptBudget(model, a.ckpt_budget_mb, a.ckpt_kb_per_token or 256.0,
                                  reserve if reserve >= 0 else None)
    if a.fused_head:  # the output head (get_output_embeddings(), the tied embedding) gets an instance forward
        for d in (HERE, os.path.join(os.path.dirname(HERE), "cpu_ops")):
            if os.path.isfile(os.path.join(d, "head_op.py")):
                sys.path.insert(0, d)
                break
        import head_op
        head_op.install(model)  # prints "fused head: <V> x <H> bfloat16, tied True, frozen, ... -> head_op kernel <k>"
        StepLog.head = head_op
    model.print_trainable_parameters()

    eff = a.bs * a.grad_accum  # examples per optimizer step
    train = length_grouped(SFTData(user + replay, tok, a.max_len), eff * 64, a.seed)
    if a.subset:
        # cost and fidelity runs: N whole optimizer batches spread evenly over the night, so all lengths are represented
        nb = len(train.items) // eff
        pick = sorted({i * nb // a.subset for i in range(a.subset)})
        train.items = [it for b in pick for it in train.items[b * eff:(b + 1) * eff]]
    tokens = sum(len(p) + len(q) for p, q in train.items)
    args = TrainingArguments(
        output_dir=a.out, num_train_epochs=a.epochs, max_steps=a.max_steps or -1, per_device_train_batch_size=a.bs,
        gradient_accumulation_steps=a.grad_accum, learning_rate=a.lr, lr_scheduler_type="cosine", warmup_steps=0.03,
        bf16=True, gradient_checkpointing=not a.detach_prompt, logging_steps=a.log_steps, eval_strategy="no",
        save_strategy="steps" if a.save_steps else "no", save_steps=a.save_steps or 500,
        save_total_limit=a.save_total if a.save_steps else None,
        report_to="none", dataloader_num_workers=a.workers, remove_unused_columns=False, seed=a.seed,
        use_cpu=not torch.cuda.is_available(),  # E4: bf16 training on the phone's CPU needs this said explicitly
        gradient_checkpointing_kwargs={"use_reentrant": False})
    if a.detach_prompt:
        assert a.bs == 1, "--detach-prompt needs --bs 1 (use --grad-accum for the batch)"
        DetachPromptTrainer.margin = a.detach_prompt
        if a.prefix_states:
            DetachPromptTrainer.states_dir = a.prefix_states
            DetachPromptTrainer.text_cfg = getattr(model.config, "text_config", model.config)
    trainer_cls = DetachPromptTrainer if a.detach_prompt else AnswerLogitsTrainer if a.answer_logits else TailLossTrainer
    tr = trainer_cls(model=model, args=args, train_dataset=train,
                         data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100),
                         callbacks=([StepLog(a.step_log, train.items, eff)] if a.step_log else [])
                         + ([ProfileSteps(os.path.join(a.out, "profile.txt"), a.profile_steps)] if a.profile_steps else [])
                         + ([StopAfter(a.stop_after)] if a.stop_after else []))
    if a.forward_bench:
        coll = DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100)
        items = [train[i] for i in range(min(eff, len(train)))]
        ntok = sum(len(x["input_ids"]) for x in items)
        model.train()  # the fused ops' training path (dropout masks drawn as in training)
        for rep in range(a.forward_bench):
            t0, tot = time.time(), 0.0
            with torch.no_grad():
                for i in range(0, len(items), a.bs):
                    tot += float(tr.compute_loss(model, dict(coll(items[i:i + a.bs]))))
            dt = time.time() - t0
            print("FWD_BENCH " + json.dumps({"rep": rep, "examples": len(items), "tokens": ntok, "sec": round(dt, 2),
                                             "tok_s": round(ntok / dt, 1), "loss_sum": tot}), flush=True)
        if a.npu not in ("", "stub", "names"):
            import npu_linear as nl
            print("NPU_STATS " + json.dumps({"calls": nl.CLIENT.calls,
                                             "ms": {k: round(v, 1) for k, v in nl.CLIENT.ms.items()}}), flush=True)
        return
    if a.resume:
        print(f"RESUME {resume or 'none: no checkpoint in ' + a.out + ', starting from the beginning'}", flush=True)
    if resume and a.step_log:
        # the steps after the checkpoint run again: readers keep, per step, the line after the last marker
        with open(os.path.join(resume, "trainer_state.json"), encoding="utf-8") as f:
            at = json.load(f)["global_step"]
        with open(a.step_log, "a", encoding="utf-8") as f:
            f.write(json.dumps({"resume": at, "from": resume, "time": round(time.time(), 1)}) + "\n")
    res = tr.train(resume_from_checkpoint=resume)
    if a.npu not in ("", "stub", "names"):
        import npu_linear as nl
        print("NPU_STATS " + json.dumps({"calls": nl.CLIENT.calls, "ms": {k: round(v, 1) for k, v in nl.CLIENT.ms.items()},
                                         "bwd_zero": nl.CLIENT.bwd_zero}))
    if a.fused_gdn is not None:
        print("GDN_STATS " + json.dumps(dict(gdn_op.STATS)))
    if a.fused_lora:
        print("LORA_STATS " + json.dumps(dict(lora_op.STATS)))
    if a.fused_head:
        print("HEAD_STATS " + json.dumps(dict(head_op.STATS)))
    model.save_pretrained(a.out, selected_adapters=["default"])
    epochs = a.epochs if not a.max_steps else a.max_steps * eff / max(1, len(train))
    if a.stop_after:
        epochs = min(epochs, a.stop_after * eff / max(1, len(train)))
    stats = {"user_records": today, "hist_records": len(hist), "replay_records": len(replay), "samples": len(train),
             "tokens_per_epoch": tokens, "train_tokens": round(tokens * epochs), "steps": res.global_step,
             "train_loss": round(res.training_loss, 4), "seconds": round(time.time() - t0, 1),
             "train_seconds": round(res.metrics.get("train_runtime", 0), 1), "args": vars(a)}
    with open(os.path.join(a.out, "stats.json"), "w") as f:
        json.dump(stats, f, indent=1)
    print("STATS", json.dumps(stats))


if __name__ == "__main__":
    main()
