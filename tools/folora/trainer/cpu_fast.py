"""CPU training overheads that are not part of the recipe (research/nputrain RESULTS.md, F2), removed without changing it.

1. FastTailTrainer: the answer-only loss computes logits only at the positions that predict answer tokens, through a
   2D F.linear on the selected hidden states. TailLossTrainer asks for the last 65 positions' logits and, on the CPU,
   PyTorch's matmul then copies the whole tied 248k x 2560 head (2.2 s per call on x86) before a batched matmul.
   Same loss (the same positions are scored), less work.
2. ParallelDropout: LoRA dropout masks drawn by several threads, each with its own generator, instead of one
   single-threaded bernoulli_ (6-31 ms per call, 38% of a stubbed step on x86). Same distribution (keep probability
   1 - p, scale 1 / (1 - p)); a different random stream, as the GPU's already is. The generators are seeded from
   (micro-batch number, module number), so gradient checkpointing's recompute draws exactly the masks of the first pass.
"""
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn.functional as F


class FastTailTrainer:
    """Mixin: put in front of TailLossTrainer (full-backward runs; bs 1 or left-padded batches)."""

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        h = base.model(**inputs).last_hidden_state  # [B, T, H] (the decoder; PEFT layers inside are active)
        tgt = labels[:, 1:]
        mask = tgt != -100
        sel = h[:, :-1][mask]  # hidden states of the positions that predict answer tokens: [N, H]
        logits = F.linear(sel, base.lm_head.weight).float()
        loss = F.cross_entropy(logits, tgt[mask], reduction="sum")
        n = num_items_in_batch if num_items_in_batch is not None else mask.sum()
        loss = loss / n
        return (loss, None) if return_outputs else loss


class ParallelDropout(torch.nn.Module):
    micro_batch = 0  # advanced once per micro-batch by a pre-hook on the decoder (not called again by recomputes)
    _pool = None

    def __init__(self, p, module_id, threads=8, seed=0):
        super().__init__()
        self.p, self.module_id, self.threads, self.seed = float(p), module_id, threads, seed
        if ParallelDropout._pool is None or ParallelDropout._pool._max_workers < threads:
            ParallelDropout._pool = ThreadPoolExecutor(threads)

    def forward(self, x):
        if not self.training or self.p == 0.0:
            return x
        keep = 1.0 - self.p
        mask = torch.empty(x.shape, dtype=x.dtype)
        flat = mask.view(-1)
        chunks = flat.chunk(self.threads)
        base = ((self.seed * 1_000_003 + ParallelDropout.micro_batch) * 100_003 + self.module_id) * 64

        def draw(i):
            g = torch.Generator().manual_seed(base + i)
            chunks[i].bernoulli_(keep, generator=g)

        list(ParallelDropout._pool.map(draw, range(len(chunks))))
        return x * mask / keep


def _count(module, args, kwargs):
    ParallelDropout.micro_batch += 1


def install_parallel_dropout(model, threads=8, seed=0):
    """Replace every LoRA dropout (PEFT lora_dropout ModuleDict entries) with ParallelDropout of the same p; count
    micro-batches with a pre-hook on the decoder (one call per micro-batch; checkpoint recomputes call its layers)."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    base.model.register_forward_pre_hook(_count, with_kwargs=True)
    k = 0
    for _, mod in model.named_modules():
        d = getattr(mod, "lora_dropout", None)
        if isinstance(d, torch.nn.ModuleDict):
            for name, drop in list(d.items()):
                if isinstance(drop, torch.nn.Dropout) and drop.p > 0:
                    d[name] = ParallelDropout(drop.p, k, threads, seed)
                    k += 1
    return k
