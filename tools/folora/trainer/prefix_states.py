"""Prompt-prefix states computed by llama.cpp (research/nputrain/prefix_export), for training the tail in PyTorch.

prefix-export saves, for each prompt prefix, the bytes of llama_state_seq_get_data_ext(seq 0, flags 0): the attention KV
of the 8 full-attention layers and the conv and recurrent states of the 24 Gated DeltaNet layers. This module parses
those bytes and builds the transformers 5.17 Qwen3.5 cache (DynamicCache) that DetachPromptTrainer continues from.

Layouts (llama.cpp tree rt25 = b11200 + Tandem; transformers 5.17.0):
- KV (llama_kv_cache::state_write): per cell pos, n_seq_id, M-RoPE cell ext (x, y, tok), seq ids; then per attention
  layer a K row of n_head_kv x head_dim (F16 by default) per cell; V the same, or transposed when flash attention is off.
  K is stored after q/k norm and RoPE, as in transformers. -> keys/values [1, n_head_kv, P, head_dim].
- Recurrent (llama_memory_recurrent::state_write): r = conv state, 3 x conv_dim F32 per cell, time fastest
  (offset c*3 + t); s = delta-net state, per head S_v x S_v F32 stored transposed (s[j*S_v + i] = S[i][j], i over the
  key dim; ggml-cpu ops.cpp gated_delta_net, same on HTP). transformers keeps conv_states [1, conv_dim, 4] (the last 4
  inputs; only the last 3 reach a new token) and recurrent_states [1, H_v, K, V] in fp32.
- The GGUF conversion stores the V heads of the linear-attention layers tiled ([K0, K1, ..., K0, K1, ...]) where
  transformers groups them by K head (conversion/qwen.py _reorder_v_heads): llama head n = r*n_k + k holds HF head
  g = k*(n_v/n_k) + r. The same permutation applies to the V channels of the conv state.
"""
import hashlib
import struct

import numpy as np
import torch

GGML_F32, GGML_F16, GGML_BF16 = 0, 1, 30
STATE_MAGIC = 0xAF143CD8  # io_magic in llama-context.cpp
_NP = {GGML_F32: np.float32, GGML_F16: np.float16}


def prefix_key(ids):
    """The file name of a prefix's state: a hash of its token ids (so the trainer finds it from the batch alone)."""
    return hashlib.sha1(np.asarray(list(ids), dtype=np.int32).tobytes()).hexdigest()[:24]


class _Reader:
    def __init__(self, buf):
        self.b, self.o = memoryview(buf), 0

    def take(self, n):
        if self.o + n > len(self.b):
            raise ValueError(f"state truncated: need {n} bytes at offset {self.o} of {len(self.b)}")
        v = self.b[self.o:self.o + n]
        self.o += n
        return v

    def u32(self):
        return struct.unpack("<I", self.take(4))[0]

    def i32(self):
        return struct.unpack("<i", self.take(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.take(8))[0]

    def array(self, ggml_type, nbytes):
        if ggml_type == GGML_BF16:
            raw = np.frombuffer(self.take(nbytes), dtype=np.uint16).astype(np.uint32) << 16
            return raw.view(np.float32)
        if ggml_type not in _NP:
            raise ValueError(f"unsupported ggml type {ggml_type} in the state (keep the KV cache F16/F32)")
        return np.frombuffer(self.take(nbytes), dtype=_NP[ggml_type])


def parse_state(buf, n_attn, n_linear, cell_ext=True):
    """Split llama_state_seq_get_data_ext bytes of a hybrid model into numpy arrays.

    Returns dict(pos=[P], k=[n_attn x (P, n_embd_k)], v=[n_attn x (P, n_embd_v)], r=[n_linear x (row,)],
    s=[n_linear x (row,)]) in layer order.
    """
    rd = _Reader(buf)
    out = {"pos": None, "k": [], "v": []}
    if rd.u32() != STATE_MAGIC:  # llama_context::state_seq_get_data: magic, seq id, then the memory's state
        raise ValueError("not a llama.cpp sequence state (bad magic)")
    rd.i32()
    # --- attention KV (llama_kv_cache::state_write) ---
    n_stream = rd.u32()
    for _ in range(n_stream):
        cells = rd.u32()
        if cells == 0:
            continue
        if out["pos"] is not None:
            raise ValueError("more than one non-empty KV stream")
        pos = np.empty(cells, dtype=np.int64)
        for i in range(cells):
            pos[i] = rd.i32()
            n_seq = rd.u32()
            if cell_ext:
                rd.take(12)  # llama_kv_cell_ext: x, y, tok
            rd.take(4 * n_seq)
        out["pos"] = pos
        v_trans = rd.u32()
        n_layer = rd.u32()
        if n_layer != n_attn:
            raise ValueError(f"state has {n_layer} attention layers, expected {n_attn}")
        for _ in range(n_layer):
            t, row = rd.i32(), rd.u64()
            out["k"].append(rd.array(t, cells * row).reshape(cells, -1))
        for _ in range(n_layer):
            if not v_trans:
                t, row = rd.i32(), rd.u64()
                out["v"].append(rd.array(t, cells * row).reshape(cells, -1))
            else:
                t, el, n_embd = rd.i32(), rd.u32(), rd.u32()
                out["v"].append(rd.array(t, cells * el * n_embd).reshape(n_embd, cells).T)
    if out["pos"] is None:
        raise ValueError("the state has no attention KV (exported with PARTIAL_ONLY?)")
    # --- recurrent state (llama_memory_recurrent::state_write) ---
    cells = rd.u32()
    if cells != 1:
        raise ValueError(f"expected one recurrent cell, got {cells}")
    rd.i32()  # pos of the last token
    n_seq = rd.u32()
    rd.take(4 * n_seq)
    if rd.u32() != 0:
        raise ValueError("transposed recurrent state is not supported")
    rd.u32()  # n_layer (all layers; the null ones are skipped in the stream)
    out["r"] = [rd.array(rd.i32(), rd.u64()) for _ in range(n_linear)]
    out["s"] = [rd.array(rd.i32(), rd.u64()) for _ in range(n_linear)]
    if rd.o != len(rd.b):
        raise ValueError(f"{len(rd.b) - rd.o} trailing bytes in the state")
    return out


def _v_head_order(n_k, n_v):
    """hf_from_llama[g] = n: the llama.cpp (tiled) V head that holds transformers' (grouped) V head g."""
    per = n_v // n_k
    return torch.tensor([(g % per) * n_k + g // per for g in range(n_v)], dtype=torch.long)


def build_cache(state, cfg, dtype=torch.bfloat16, device="cpu"):
    """A transformers DynamicCache for Qwen3.5 holding the parsed llama.cpp prefix state (cfg = the text config)."""
    from transformers import DynamicCache

    types = cfg.layer_types
    attn = [i for i, t in enumerate(types) if t == "full_attention"]
    lin = [i for i, t in enumerate(types) if t == "linear_attention"]
    n_kv, hd = cfg.num_key_value_heads, cfg.head_dim
    n_k, n_v = cfg.linear_num_key_heads, cfg.linear_num_value_heads
    dk, dv = cfg.linear_key_head_dim, cfg.linear_value_head_dim
    conv_dim = 2 * n_k * dk + n_v * dv
    ksz = cfg.linear_conv_kernel_dim
    order = _v_head_order(n_k, n_v)
    v_channels = torch.cat([torch.arange(2 * n_k * dk)] +
                           [2 * n_k * dk + int(n) * dv + torch.arange(dv) for n in order])

    pos = state["pos"]
    sort = np.argsort(pos, kind="stable")
    if not np.array_equal(pos[sort], np.arange(len(pos))):
        raise ValueError("prefix positions are not 0..P-1")

    cache = DynamicCache(config=cfg)
    for j, il in enumerate(attn):
        k = torch.from_numpy(np.ascontiguousarray(state["k"][j][sort], dtype=np.float32))
        v = torch.from_numpy(np.ascontiguousarray(state["v"][j][sort], dtype=np.float32))
        k = k.view(-1, n_kv, hd).permute(1, 0, 2).unsqueeze(0)
        v = v.view(-1, n_kv, hd).permute(1, 0, 2).unsqueeze(0)
        cache.layers[il].update(k.to(device=device, dtype=dtype), v.to(device=device, dtype=dtype))
    for j, il in enumerate(lin):
        r = torch.from_numpy(np.array(state["r"][j], dtype=np.float32)).view(conv_dim, ksz - 1)  # [c][t]
        r = r[v_channels]
        conv = torch.zeros(1, conv_dim, ksz, dtype=torch.float32)
        conv[0, :, 1:] = r  # column 0 is the input four tokens back: it never reaches a new token's output
        s = torch.from_numpy(np.array(state["s"][j], dtype=np.float32)).view(n_v, dv, dk)  # per head [v][k]
        s = s[order].transpose(1, 2).contiguous().unsqueeze(0)  # [1, H_v, K, V]
        layer = cache.layers[il]
        layer.update_conv_state(conv.to(device=device, dtype=dtype), 0, conv_kernel_size=ksz)
        layer.update_recurrent_state(s.to(device=device), 0)
    return cache


def load_cache(path, cfg, dtype=torch.bfloat16, device="cpu"):
    types = cfg.layer_types
    with open(path, "rb") as f:
        buf = f.read()
    st = parse_state(buf, types.count("full_attention"), types.count("linear_attention"))
    return build_cache(st, cfg, dtype=dtype, device=device)


def cache_tensors(cache, cfg):
    """The cache's tensors by name, for comparing two caches layer by layer."""
    out = {}
    for il, t in enumerate(cfg.layer_types):
        layer = cache.layers[il]
        if t == "full_attention":
            out[f"L{il}.k"], out[f"L{il}.v"] = layer.keys, layer.values
        else:
            out[f"L{il}.conv"] = layer.conv_states[0][..., 1:]
            out[f"L{il}.rec"] = layer.recurrent_states[0]
    return out
