"""NPU_OVERLAP (research/personalize/npu_linear.py) against the waiting client, without a server or the ops library: a
stand-in server inside the client (it computes a reply only when the client reads it, from the shared memory as it is
then, so a client that overwrote the input of the request in flight gets a wrong result), a torch stand-in for
lora_op's ops, and a small model of PEFT-style LoRA layers on NpuBase base layers (attention's q, k, v and o, the
MLP's gate, up and down; two blocks).

Checks, each with NPU_OVERLAP off and on: loss, LoRA gradients and the input's gradient bitwise equal; the server saw the
same requests in the same order; with overlap, every backward request was started by LoraFn and collected, and the
forward requests of the second and third projections on a shared input were sent ahead and collected (with lora_op's
split forward, LORA_SPLIT: every forward request was sent before its LoRA branch's first half and collected). Cases: plain,
under non-reentrant gradient checkpointing (each block recomputed in the backward), and with a row past fp16's range
(the server flags it; both clients fall back to the original path, which re-sends it), in the forward and,
with one projection's weights scaled up, in the backward.
usage: python test_overlap.py   (exit status 1 if a check failed)
"""
import json
import os
import struct
import sys
import types

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "personalize"))
sys.path.insert(0, os.path.join(HERE, "..", "cpu_ops"))
import lora_op  # noqa: E402
import npu_linear as nl  # noqa: E402

FAILED = []


def check(name, ok, **kw):
    if not ok:
        FAILED.append(name)
    print(json.dumps({"check": name, "pass": bool(ok), **kw}), flush=True)


# ------------------------------------------------------------------------------------- lora_op's ops, in torch
def _lora_fwd(x, A, B, base, s, p, seed):
    keep = lora_op.keep_mask_ref(x.shape[0], x.shape[1], p, seed)
    inv = torch.tensor(1.0 / (1.0 - p), dtype=torch.float32)
    h = ((keep * x.float()) @ A.T) * inv
    return (base.float() + s * (h @ B.T)).to(base.dtype), h


def _lora_bwd(dy, x, A, B, h, s, p, seed, need_dx):
    keep = lora_op.keep_mask_ref(x.shape[0], x.shape[1], p, seed)
    inv = torch.tensor(1.0 / (1.0 - p), dtype=torch.float32)
    dyf = dy.float()
    dhs = (s * (dyf @ B)) * inv
    dx = (keep * (dhs @ A)).to(x.dtype) if need_dx else torch.empty(0)
    return dx, dhs.T @ (keep * x.float()), s * (dyf.T @ h)


def _lora_h(x, A, p, seed):
    keep = lora_op.keep_mask_ref(x.shape[0], x.shape[1], p, seed)
    inv = torch.tensor(1.0 / (1.0 - p), dtype=torch.float32)
    h = ((keep * x.float()) @ A.T) * inv
    return h, h.clone()  # the stand-in's packed h is h itself


def _lora_y(hk, B, base, s):
    return (base.float() + s * (hk @ B.T)).to(base.dtype)


lora_op.ops = lambda path=None: types.SimpleNamespace(lora_fwd=_lora_fwd, lora_bwd=_lora_bwd, lora_h=_lora_h,
                                                      lora_y=_lora_y)


# ------------------------------------------------------------------------------------- the client and its server
class StandIn(nl.GemmClient):
    """GemmClient with the server inside: _send queues the request, _recv computes it from the shared memory."""

    def __init__(self, weights, overlap, max_m=64):
        self.dead, self.W, self.req, self.log = None, weights, None, []
        k_max = max(max(w.shape) for w in weights)
        self.in_off, self.out_off, self.flags_off = 0, 4 * max_m * k_max, 8 * max_m * k_max
        size = self.flags_off + max_m + 64
        self.shm = bytearray(size)
        self.u8 = np.frombuffer(self.shm, dtype=np.uint8)
        self.f32 = np.frombuffer(self.shm, dtype=np.float32, count=size // 4)
        self.t32 = torch.from_numpy(self.f32)
        self.max_m, self.buckets = max_m, [max_m]
        self.projs = [{"name": f"p{i}", "type": "f16", "k": w.shape[1], "n": w.shape[0], "bwd": "o"}
                      for i, w in enumerate(weights)]
        self.row_target = {"f16": nl.ROW_TARGET}
        self.calls, self.ms = 0, {"in": 0.0, "compute": 0.0, "out": 0.0, "client": 0.0}
        self.stats = {"fwd_flagged_rows": 0, "bwd_flagged_rows": 0, "resent_rows": 0, "unresolved_rows": 0,
                      "bwd_zero_calls": 0}
        self.bwd_zero = self.bwd_partial = False
        self.fast, self.overlap = True, overlap
        self.inflight, self.done = None, {}
        self.next_fwd, self.last_fwd = {}, None
        self.ovl = {"fwd_sent": 0, "fwd_used": 0, "bwd_sent": 0, "bwd_used": 0, "kept": 0, "dropped": 0}

    def _send(self, op, proj, m):
        assert self.req is None, "a request sent while another is in flight"
        self.req = (op, proj, m)

    def _recv(self, op, proj, m):
        assert self.req == (op, proj, m), (self.req, (op, proj, m))
        self.req = None
        w = self.W[proj].double()
        if op == nl.OP_BWD:
            w = w.T
        n_out, k_in = w.shape
        x = self.t32[:m * k_in].view(m, k_in).double()
        y = (x.half().double() @ w.T).float()  # fp16 inputs, wide accumulation
        bad = ~torch.isfinite(y).all(dim=1) | (y.abs() >= nl.FP16_LIMIT).any(dim=1)
        bad &= torch.isfinite(x).all(dim=1)
        o = self.out_off // 4
        self.t32[o:o + m * n_out] = y.reshape(-1)
        self.u8[self.flags_off:self.flags_off + m] = bad.numpy().astype(np.uint8)
        self.log.append((op, proj, m, struct.unpack("<q", struct.pack("<d", x.sum().item()))[0]))  # bits: NaN == NaN
        return 0, 0.0, 0.0, 0.0, int(bad.sum()), 0


# ------------------------------------------------------------------------------------- PEFT-style LoRA layers
class Lora(torch.nn.Module):
    """The attributes of peft's lora.Linear that lora_op.fused_forward reads."""

    def __init__(self, base, k, n, r=4, p=0.05):
        super().__init__()
        self.base_layer = base
        self.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(k, r, bias=False)})
        self.lora_B = torch.nn.ModuleDict({"default": torch.nn.Linear(r, n, bias=False)})
        torch.nn.init.normal_(self.lora_B["default"].weight, std=0.05)
        self.lora_dropout = torch.nn.ModuleDict({"default": torch.nn.Dropout(p)})
        self.scaling = {"default": 2.0}
        self.disable_adapters = self.merged = False
        self.active_adapters = ["default"]
        self.use_dora, self.lora_variant = {}, {}
        self.forward = types.MethodType(lora_op.fused_forward, self)


class Block(torch.nn.Module):
    def __init__(self, client, base_idx, H, F):
        super().__init__()
        shapes = {"q": (H, H), "k": (H, H), "v": (H, H), "o": (H, H), "gate": (H, F), "up": (H, F), "down": (F, H)}
        for i, (name, (k, n)) in enumerate(shapes.items()):
            setattr(self, name, Lora(nl.NpuBase(client, base_idx + i, k, n), k, n))

    def forward(self, x):
        q, k, v = self.q(x), self.k(x), self.v(x)
        a = torch.softmax((q @ k.transpose(-1, -2)).float() / 8.0, dim=-1).to(x.dtype) @ v
        h = x + self.o(a)
        g, u = self.gate(h), self.up(h)
        return h + self.down(torch.nn.functional.silu(g) * u)


def run(overlap, ckpt, big_row, H=32, F=64, T=24, n_blocks=2, steps=2, big_w=False, split=False):
    """`steps` forward and backward passes (gradients accumulated; the client learns the shared inputs in the first)."""
    lora_op.SPLIT = split
    torch.manual_seed(0)
    weights = []
    for _ in range(n_blocks):
        for k, n in ((H, H), (H, H), (H, H), (H, H), (H, F), (H, F), (F, H)):
            weights.append((torch.randn(n, k) / k ** 0.5).to(torch.bfloat16).float())
    if big_w:
        weights[2] = weights[2] * 64  # v: its backward rows pass fp16's range at the dy scale 2^12 (flagged, re-sent)
    client = StandIn(weights, overlap)
    blocks = torch.nn.ModuleList(Block(client, 7 * b, H, F) for b in range(n_blocks)).to(torch.bfloat16)
    for m in blocks.modules():
        if isinstance(m, Lora):
            for d in (m.lora_A, m.lora_B):
                d["default"].float()
    losses, xgrads = [], []
    for _ in range(steps):
        x = torch.randn(1, T, H).to(torch.bfloat16)
        if big_row:
            x[0, 3] *= 3e4  # past fp16's range: this row's requests come back flagged and are re-sent
        x.requires_grad_(True)
        h = x
        for blk in blocks:  # dropout seeds from the global generator (a checkpoint recompute restores it)
            h = torch.utils.checkpoint.checkpoint(blk, h, use_reentrant=False) if ckpt else blk(h)
        loss = (h.float() ** 2).mean()
        loss.backward()
        losses.append(loss.detach())
        xgrads.append(x.grad.clone())
    grads = [p.grad.clone() for p in blocks.parameters() if p.grad is not None]
    return {"loss": torch.stack(losses), "grads": grads, "xgrad": torch.cat(xgrads), "log": client.log,
            "ovl": dict(client.ovl), "stats": dict(client.stats), "inflight": client.inflight is not None,
            "n_lora": 7 * n_blocks, "steps": steps}


def same(a, b):
    """Bitwise equal (NaN payloads and signed zeros included)."""
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.reshape(-1).contiguous().view(torch.uint8),
                                                                     b.reshape(-1).contiguous().view(torch.uint8))


def main():
    for case, ckpt, big, big_w in (("plain", False, False, False), ("checkpoint", True, False, False),
                                   ("flagged", False, True, False), ("checkpoint+flagged", True, True, False),
                                   ("flagged backward", False, False, True),
                                   ("checkpoint+flagged backward", True, False, True)):
        nb = 1 if big else 2  # one block: the big row's values stay within what the re-sends resolve
        r0 = run(False, ckpt, big, n_blocks=nb, big_w=big_w)
        check(f"{case}: waiting client sent nothing ahead", not any(r0["ovl"].values()), **r0["ovl"])
        for split in (False, True):
            r1 = run(True, ckpt, big, n_blocks=nb, big_w=big_w, split=split)
            check_pair(f"{case}{' +split' if split else ''}", r0, r1, ckpt, big, big_w, split)
    print(json.dumps({"failed": FAILED}))
    sys.exit(1 if FAILED else 0)


def check_pair(case, r0, r1, ckpt, big, big_w, split):
    check(f"{case}: loss bitwise", same(r0["loss"], r1["loss"]), loss=r0["loss"].tolist())
    check(f"{case}: LoRA gradients bitwise", len(r0["grads"]) == len(r1["grads"]) == 2 * r0["n_lora"]
          and all(same(a, b) for a, b in zip(r0["grads"], r1["grads"])), n=len(r1["grads"]))
    check(f"{case}: input gradient bitwise", same(r0["xgrad"], r1["xgrad"]))
    check(f"{case}: same requests in the same order", r0["log"] == r1["log"], n=len(r0["log"]))
    o = r1["ovl"]
    # backward: one request per projection call, all started by LoraFn and collected by their own node;
    # forward: k after q, v after k and up after gate are sent ahead (3 per block and forward pass), except in the first
    # pass, where the client learns them; with the split every forward call's request goes out before its LoRA
    # branch's first half (fwd_start); a checkpointed block runs its forward twice per step
    passes = r1["steps"] * (2 if ckpt else 1)
    n_blocks = r1["n_lora"] // 7
    flagged = r1["stats"]["fwd_flagged_rows"] + r1["stats"]["bwd_flagged_rows"]
    n_bwd = r1["steps"] * r1["n_lora"]
    check(f"{case}: backward overlapped", o["bwd_sent"] == n_bwd and o["bwd_used"] == n_bwd, expect=n_bwd, **o)
    n_fwd = r1["n_lora"] * passes if split else 3 * n_blocks * (passes - 1)
    check(f"{case}: forward sent ahead", o["fwd_sent"] == o["fwd_used"] == n_fwd and o["kept"] == 0
          and o["dropped"] == 0, expect=n_fwd, flagged=flagged, **o)
    check(f"{case}: nothing left in flight", not r1["inflight"] and not r0["inflight"])
    if big_w:
        check(f"{case}: backward rows flagged and re-sent in both", r0["stats"] == r1["stats"]
              and r1["stats"]["bwd_flagged_rows"] > 0 and r1["stats"]["unresolved_rows"] == 0, **r1["stats"])
    if big:
        check(f"{case}: rows flagged and re-sent in both", r0["stats"] == r1["stats"] and flagged > 0
              and r1["stats"]["unresolved_rows"] == 0 and bool(torch.isfinite(r1["loss"]).all()), **r1["stats"])


if __name__ == "__main__":
    main()
