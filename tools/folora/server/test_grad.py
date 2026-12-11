"""N5 gradient check (check_aprime.py for the v2 server): one micro-batch of N samples with the frozen projections'
matmuls in npu-gemm-server v2 versus pure PyTorch (bf16) and the fp32 truth: loss per sample, LoRA gradient cosine and
relative error, overall and per module kind, the server's backward kinds and the client's overflow statistics.

--layers L1,L2,...: only those decoder layers' projections go to the server (the rest stay in PyTorch); the ggml CPU
backend's OUT_PROD is a reference loop (every output row streams all of W), so a CPU run of the OUT_PROD backward keeps
to a few layers, while the transposed-copy backward (--server-args '--bwd transposed') can serve all 248.
--compare-json <file>: also report the gradient difference to another run's saved LoRA gradients (--save-grads).

usage: python test_grad.py --base <hf dir> --lora <adapter> --data <jsonl> --server <npu-gemm-server>
         [--server-args "--dev CPU --bwd transposed ..."] [--layers 0,1,2,3] [--n 4] [--threads 8] [--socket /tmp/x.sock]
         [--save-grads f.pt] [--compare-grads f.pt] [--no-fp32]
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
import threading
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "personalize"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "finetune"))


def lora_grads(model):
    return {n: p.grad.detach().float().clone() for n, p in model.named_parameters() if "lora_" in n and p.grad is not None}


def run(model, enc, n_ans):
    model.zero_grad(set_to_none=True)
    losses = []
    for p, ans in enc:
        ids = torch.tensor([p + ans])
        logits = model(input_ids=ids).logits[0, len(p) - 1:-1].float()
        loss = F.cross_entropy(logits, ids[0, len(p):], reduction="sum") / n_ans  # as num_items_in_batch
        loss.backward()
        losses.append(loss.item() * n_ans / len(ans))
    return losses, lora_grads(model)


def kind(name):
    for k in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj", "q_proj", "k_proj", "v_proj", "o_proj",
              "gate_proj", "up_proj", "down_proj"):
        if f".{k}." in name:
            return k
    return "other"


def compare(ref_g, g2):
    num = den = dot = nr = nn = 0.0
    worst = (1.0, "")
    by = {}
    for n, g in ref_g.items():
        h = g2[n]
        d2, a2, b2, d = float((g - h).pow(2).sum()), float(g.pow(2).sum()), float(h.pow(2).sum()), float((g * h).sum())
        num, den, dot, nr, nn = num + d2, den + a2, dot + d, nr + a2, nn + b2
        cos = d / max((a2 * b2) ** 0.5, 1e-30)
        if a2 > 0 and cos < worst[0]:
            worst = (cos, n)
        k = by.setdefault(kind(n), [0.0, 0.0])
        k[0] += d2
        k[1] += a2
    return {"grad_cosine": round(dot / max((nr * nn) ** 0.5, 1e-30), 6),
            "grad_rel_err": round((num / max(den, 1e-30)) ** 0.5, 6),
            "worst_module_cosine": [round(worst[0], 6), worst[1]],
            "rel_err_by_kind": {k: round((v[0] / max(v[1], 1e-30)) ** 0.5, 4) for k, v in sorted(by.items())}}


def ldiff(x, y):
    return round(max(abs(p - q) for p, q in zip(x, y)), 5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--lora", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--server", required=True)
    ap.add_argument("--server-args", default="--dev CPU")
    ap.add_argument("--layers", default="", help="only these decoder layers' projections on the server")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--socket", default="/tmp/npu-gemm-n5.sock", help="path or @name (abstract)")
    ap.add_argument("--tmp-dir", default="/tmp", help="for the names file")
    ap.add_argument("--save-grads", default="")
    ap.add_argument("--compare-grads", default="")
    ap.add_argument("--no-fp32", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from train_lora import encode
    import npu_linear as nl

    tok = AutoTokenizer.from_pretrained(a.base)
    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16, attn_implementation="sdpa")
    model.enable_input_require_grads()
    model = PeftModel.from_pretrained(model, a.lora, is_trainable=True)
    model.eval()  # no dropout, so every run computes the same function
    rows = [json.loads(l)["messages"] for l in open(a.data, encoding="utf-8") if l.strip()][:a.n]
    enc = [encode(m, tok) for m in rows]
    n_ans = sum(len(x[1]) for x in enc)

    t0 = time.time()
    ref_loss, ref_g = run(model, enc, n_ans)
    t_ref = time.time() - t0

    names_all = [nl.checkpoint_name(n) for n, _ in nl.lora_layers(model)]
    layers = {int(x) for x in a.layers.split(",")} if a.layers else None
    names = [n for n in names_all if layers is None or int(n.split(".")[3]) in layers]
    names_path = os.path.join(a.tmp_dir, os.path.basename(a.socket.lstrip("@")) + ".names")
    with open(names_path, "w", encoding="utf-8") as f:
        f.write("\n".join(names) + "\n")
    cmd = [a.server, "--model", a.base, "--names", names_path, "--socket", a.socket, "-t", str(a.threads)] + \
        shlex.split(a.server_args)
    print("server: " + " ".join(cmd), file=sys.stderr, flush=True)
    srv = subprocess.Popen(cmd, stderr=subprocess.PIPE, text=True)
    log = []
    while True:
        line = srv.stderr.readline()
        if not line:
            raise SystemExit("npu-gemm-server exited during start:\n" + "\n".join(log[-10:]))
        log.append(line.rstrip())
        print(line.rstrip(), file=sys.stderr, flush=True)
        if "listening" in line:
            break
    threading.Thread(target=lambda: [log.append(l.rstrip()) for l in srv.stderr], daemon=True).start()
    t_srv = time.time() - t0 - t_ref
    client = nl.GemmClient(a.socket)
    k = nl.install(model, client, names, partial=layers is not None)
    t0 = time.time()
    npu_loss, npu_g = run(model, enc, n_ans)
    t_npu = time.time() - t0
    calls, ms = client.calls, {kk: round(v, 1) for kk, v in client.ms.items()}
    bwd_kinds = sorted({p["type"] + ":" + "".join(sorted(set(p["bwd"]))) for p in client.projs})
    stats = dict(client.stats)
    client.quit()
    client.close()
    srv.wait(timeout=60)
    if a.save_grads:
        torch.save({"loss": npu_loss, "grads": npu_g}, a.save_grads)
    del model

    out = {"samples": len(enc), "answer_tokens": n_ans, "projections_on_server": k, "server_args": a.server_args,
           "bwd_kinds": bwd_kinds, "client_stats": stats, "loss_bf16": [round(x, 5) for x in ref_loss],
           "loss_bf16_npu": [round(x, 5) for x in npu_loss],
           "max_loss_diff": {"npu_vs_bf16": ldiff(npu_loss, ref_loss)},
           "grads": {"npu_vs_bf16": compare(ref_g, npu_g)},
           "seconds": {"bf16": round(t_ref, 1), "server_start": round(t_srv, 1), "bf16_npu": round(t_npu, 1)},
           "server_calls": calls, "server_ms": ms, "server_log_tail": log[-2:]}
    if a.compare_grads:
        other = torch.load(a.compare_grads)
        out["grads"]["npu_vs_other"] = compare(other["grads"], npu_g)
        out["max_loss_diff"]["npu_vs_other"] = ldiff(npu_loss, other["loss"])
    if not a.no_fp32:  # the truth: the same model in fp32 (pure PyTorch)
        model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.float32, attn_implementation="sdpa")
        model.enable_input_require_grads()
        model = PeftModel.from_pretrained(model, a.lora, is_trainable=True)
        model.eval()
        t0 = time.time()
        f32_loss, f32_g = run(model, enc, n_ans)
        out["seconds"]["fp32"] = round(time.time() - t0, 1)
        out["loss_fp32"] = [round(x, 5) for x in f32_loss]
        out["max_loss_diff"].update({"bf16_vs_fp32": ldiff(ref_loss, f32_loss), "npu_vs_fp32": ldiff(npu_loss, f32_loss)})
        out["grads"].update({"bf16_vs_fp32": compare(f32_g, ref_g), "npu_vs_fp32": compare(f32_g, npu_g)})
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
