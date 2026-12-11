"""LoRA SFT of Qwen3.5-4B on AndroidControl (text-only, AIOS action format).

Data: research/androidcontrol/sft/{train,val}_{high,low}.jsonl  ({"messages": [system, user, assistant], ...})
Loss only on the assistant turn. Written for 1x 48 GB GPU (bf16, LoRA r=64). NOT yet run (no local GPU).

usage (2 GPUs: torchrun --nproc_per_node 2 train_lora.py ...):
  python train_lora.py --model Qwen/Qwen3.5-4B --data ../androidcontrol/sft --out runs/ac-lora \
      [--max-train 120000] [--epochs 1] [--lr 1e-4] [--bs 8] [--grad-accum 4] [--max-len 2048]
then:
  python merge_export.py --model Qwen/Qwen3.5-4B --lora runs/ac-lora --out merged/   # then convert to GGUF (see README)
"""
import argparse
import json
import os
import random

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, DataCollatorForSeq2Seq
from peft import LoraConfig, get_peft_model


def load_rows(data_dir, split, max_rows, seed):
    rows = []
    for level in ("high", "low"):
        p = os.path.join(data_dir, f"{split}_{level}.jsonl")
        with open(p, encoding="utf-8") as f:
            rows += [json.loads(l)["messages"] for l in f]
    random.Random(seed).shuffle(rows)
    return rows[:max_rows] if max_rows else rows


TAIL = 64  # answers (action JSON + eos) are < 64 tokens; with left padding they sit in the last TAIL positions


def encode(msgs, tok):
    # same template the llama.cpp server applies (thinking disabled)
    prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    a_ids = tok(msgs[-1]["content"] + tok.eos_token, add_special_tokens=False)["input_ids"]
    return p_ids, a_ids


class SFTData(Dataset):
    def __init__(self, rows, tok, max_len):
        self.items = []
        dropped = 0
        for msgs in rows:
            p_ids, a_ids = encode(msgs, tok)
            if len(p_ids) + len(a_ids) > max_len or len(a_ids) >= TAIL:
                dropped += 1
                continue
            self.items.append((p_ids, a_ids))
        print(f"dataset: {len(self.items)} samples, dropped {dropped} (too long)")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p_ids, a_ids = self.items[i]
        ids = p_ids + a_ids
        return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": [-100] * len(p_ids) + a_ids}


def length_grouped(ds, window, seed):
    """Shuffle, then sort by length inside windows so a batch has similar lengths (less padding)."""
    order = list(range(len(ds)))
    random.Random(seed).shuffle(order)
    out = []
    for i in range(0, len(order), window):
        out += sorted(order[i:i + window], key=lambda j: len(ds.items[j][0]) + len(ds.items[j][1]))
    ds.items = [ds.items[j] for j in out]
    return ds


class TailLossTrainer(Trainer):
    def _get_train_sampler(self, *args, **kwargs):
        return torch.utils.data.SequentialSampler(self.train_dataset)

    """Loss on the answer only; logits computed for the last TAIL positions (saves ~V x T x B of logits)."""

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        out = model(**inputs, logits_to_keep=TAIL + 1)
        logits = out.logits[:, :-1].float()
        tgt = labels[:, -TAIL:]
        mask = tgt != -100
        loss = F.cross_entropy(logits[mask], tgt[mask], reduction="sum")
        n = num_items_in_batch if num_items_in_batch is not None else mask.sum()
        loss = loss / n
        return (loss, out) if return_outputs else loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--data", default="../androidcontrol/sft")
    ap.add_argument("--out", default="runs/ac-lora")
    ap.add_argument("--max-train", type=int, default=120000)
    ap.add_argument("--max-val", type=int, default=1000)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa")
    model.enable_input_require_grads()

    # attention, gated-deltanet projections and MLP; the MTP head is left untouched
    targets = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj",
               "gate_proj", "up_proj", "down_proj"]
    present = {n.split(".")[-1] for n, _ in model.named_modules()}
    targets = [t for t in targets if t in present]
    print("LoRA targets:", targets)
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, target_modules=targets,
                                             task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    train = length_grouped(SFTData(load_rows(a.data, "train", a.max_train, a.seed), tok, a.max_len), a.bs * 64, a.seed)
    val = SFTData(load_rows(a.data, "val", a.max_val, a.seed), tok, a.max_len)
    print("train", len(train), "val", len(val))

    args = TrainingArguments(
        output_dir=a.out, num_train_epochs=a.epochs, per_device_train_batch_size=a.bs, per_device_eval_batch_size=a.bs,
        gradient_accumulation_steps=a.grad_accum, learning_rate=a.lr, lr_scheduler_type="cosine", warmup_steps=0.03,
        bf16=True, gradient_checkpointing=True, logging_steps=20, eval_strategy="steps", eval_steps=500, save_steps=500, save_total_limit=3,
        report_to="none", dataloader_num_workers=4, remove_unused_columns=False, seed=a.seed,
        ddp_find_unused_parameters=False, gradient_checkpointing_kwargs={"use_reentrant": False})
    TailLossTrainer(model=model, args=args, train_dataset=train, eval_dataset=val,
            data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100)).train()
    model.save_pretrained(a.out)
    tok.save_pretrained(a.out)


if __name__ == "__main__":
    main()
