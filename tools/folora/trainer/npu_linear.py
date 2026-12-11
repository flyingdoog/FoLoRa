"""A' (research/nputrain): the frozen projections' matmuls of LoRA training run in npu-gemm-server (on the phone: the
Hexagon NPU through ggml-hexagon); everything else (LoRA branch, Gated DeltaNet, attention, norms, autograd, optimizer)
stays in this PyTorch process.

install(model, client) replaces every PEFT LoRA layer's frozen `base_layer` with NpuBase, whose forward sends x to the
server (y = x W^T) and whose backward sends dy (dx = dy W). The server holds W (the Gated DeltaNet projections in F16,
the rest in Q8_0 by default) and computes dx with OUT_PROD where its backend has it, or with a transposed copy; it
loads them from the same Hugging Face safetensors as the model, so no weight leaves this process.

Protocol v2 (research/nputrain/npu_gemm/npu-gemm-server.cpp): the server pads M to its buckets itself; every reply
flags the output rows that left fp16's range (|v| >= 60000 or non-finite), and this client re-sends those rows scaled
down by 2^-8 (up to three times) and scales the result back, in the forward as in the backward. A row whose input is
already non-finite is not re-sent (the value propagates as it would in PyTorch).

Backward scaling: HMX reads fp16, and gradients of an answer-only loss are mostly below fp16's smallest normal
(research/nputrain/RESULTS.md, F1). Each token row of dy is multiplied by a power of two that brings its largest value
to 2^ROW_TARGET before the call and dx is divided by it after (exact in binary arithmetic). The exponent is capped at
2^126 (a row below 2^-114 would otherwise get an infinite scale and come back NaN). If the server's self-check found
that its backward hides a partial-sum overflow for a weight type (probe verdict SILENT: the row comes back wrong and
unflagged), that type's rows are scaled to 2^ROW_TARGET_SILENT instead, which leaves 16x more headroom.

Failures: a DSP error aborts the server inside ggml, so the client sees EOF; it raises NpuServerError (also on a reply
timeout, NPU_TIMEOUT seconds, off by default), which ends training: research/nputrain/npu_gemm/supervise.sh restarts the
server and the trainer, which resumes from its last checkpoint (train_personal.py --save-steps N --resume auto). A server
that does not fit this client or model (protocol version, projection list, shapes) raises NpuConfigError instead: a
restart cannot fix that, and the supervisor does not restart for it.
NPU_BWD: unset = the frozen path's backward on the server (NpuUnsupported if the server has none for a projection);
"zero" = no frozen-path backward at all (measurement); "partial" = zeros only where the server has no backward
(measurement, e.g. Q8_0 before the NPU has a Q8_0 OUT_PROD).

NPU_OVERLAP (default on; 0 = every call waits for its reply, as before): the NPU computes while this process computes
the LoRA branches. One request is in flight at a time (the shared memory holds one); a call that finds another in
flight finishes it first and keeps its result. Forward: projections called one after another on the same input
(attention's q, k, v; the MLP's gate and up; Gated DeltaNet's input projections) are learned from the calls, and the
next one's request is sent as soon as the current one's reply is in, so the NPU computes it during the current
projection's LoRA branch; with a library that has lora_h / lora_y, lora_op also sends each projection's own request
(fwd_start) before computing the first half of its LoRA branch (LORA_SPLIT=0 turns that part off). Backward: lora_op's LoraFn starts the frozen path's dx for its dy (bwd_start) before the LoRA
gradients, and the frozen path's own node, which runs next, collects it. A result is only used for the same operation,
projection and input tensor (storage, shape, strides, dtype and version). A reply depends only on its request, and this
process runs the same operations in the same order either way, so the results are bitwise the same with and without
NPU_OVERLAP.
"""
import array
import atexit
import bisect
import json
import mmap
import os
import socket
import struct
import sys
import time

import numpy as np
import torch

PROTO_VERSION = 2
OP_FWD, OP_BWD, OP_INFO, OP_QUIT = 1, 2, 3, 4
REQ_F_V2 = 1
REQ = struct.Struct("<IIIIQQ")
RSP = struct.Struct("<iIfffQ")
RSP_EXT = struct.Struct("<IIIIQQ")
STATUS = {0: "ok", 1: "bad request", 2: "offsets outside the shared memory", 3: "backend compute failed",
          4: "no backward for this projection"}
ROW_TARGET = 12  # dy rows are scaled to max |dy| ~ 2^12: headroom for dx = dy W (|W| column sums) under 65504
ROW_TARGET_SILENT = 8  # for a weight type whose server backward hides partial-sum overflows (self-check probe SILENT)
MAX_EXP = 126  # largest per-row scale exponent (2^127 is the last finite power of two in fp32)
FP16_LIMIT = 60000.0  # the server flags rows at or above this (its FLAG_LIMIT)
RESCALE = 2.0 ** -8  # a flagged row is re-sent with this much less scale
MAX_RESEND = 3
OVERLAP_KEEP = 4  # NPU_OVERLAP: results of finished requests kept until their own call collects them (oldest dropped)
CLIENT = None  # the client install() used (for the end-of-run statistics)


class NpuServerError(RuntimeError):
    """npu-gemm-server is gone (a DSP error aborts it inside ggml: EOF on the socket) or did not answer in time.
    Training cannot go on in this process: restart the server and resume from the last checkpoint."""


class NpuConfigError(RuntimeError):
    """The server does not fit this client or this model (protocol version, projection list, shapes): a restart of the
    server cannot fix it (its name deliberately does not contain the string the supervisor looks for)."""


class NpuUnsupported(RuntimeError):
    """The server has no backward for this projection (its backend has no OUT_PROD for the weight type and the server
    holds no transposed copy): NPU_BWD=partial for measurement runs, or a server with --transposed / a newer package."""


def row_targets(info):
    """Per weight type: the exponent dy rows are scaled to (ROW_TARGET_SILENT where the server's self-check probe saw its
    backward hide an fp16 partial-sum overflow, verdict SILENT)."""
    silent = {c.get("type") for c in info.get("selfcheck", [])
              if c.get("op") == "probe_bwd" and str(c.get("verdict", "")).startswith("SILENT")}
    if silent:
        print(f"npu_linear: the server's backward hides fp16 partial-sum overflows for {sorted(silent)}: dy rows of "
              f"those types scaled to 2^{ROW_TARGET_SILENT} instead of 2^{ROW_TARGET}", file=sys.stderr, flush=True)
    return {p["type"]: (ROW_TARGET_SILENT if p["type"] in silent else ROW_TARGET) for p in info["projections"]}


class GemmClient:
    def __init__(self, path, timeout=None):
        self.path, self.dead = path, None
        self.s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            self.s.connect("\0" + path[1:] if path.startswith("@") else path)  # "@name": abstract socket
        except OSError as e:
            # no server at that address: a wrong socket name, or a server that died (the supervisor sees that itself)
            raise NpuConfigError(f"cannot connect to npu-gemm-server at {path}: {e!r}") from e
        t = float(os.environ.get("NPU_TIMEOUT", "0")) if timeout is None else timeout
        if t > 0:
            self.s.settimeout(t)
        fds = array.array("i")
        try:
            msg, anc, _, _ = self.s.recvmsg(RSP.size, socket.CMSG_LEN(fds.itemsize))
        except OSError as e:
            raise NpuServerError(f"npu-gemm-server handshake failed: {e!r}") from e
        for level, kind, data in anc:
            if level == socket.SOL_SOCKET and kind == socket.SCM_RIGHTS:
                fds.frombytes(data[:fds.itemsize])
        if len(msg) != RSP.size or not fds:
            raise NpuServerError("npu-gemm-server handshake failed (short hello or no shared memory)")
        st, self.n_proj, version, _, _, self.shm_size = RSP.unpack(msg)
        self.version = int(version)
        self.shm = mmap.mmap(fds[0], self.shm_size)
        os.close(fds[0])
        self.u8 = np.frombuffer(self.shm, dtype=np.uint8)
        self.f32 = np.frombuffer(self.shm, dtype=np.float32, count=self.shm_size // 4)
        # torch view of the same memory: the fast path converts and scales straight into / out of it (one pass each,
        # on torch's threads) instead of numpy copies plus separate float(), scale, divide and to(dtype) passes
        self.t32 = torch.from_numpy(self.f32)
        if st != 0 or self.version < PROTO_VERSION:
            self.close()
            raise NpuConfigError(f"npu-gemm-server at {path} speaks protocol v{self.version}; this client needs "
                                 f"v{PROTO_VERSION} (rebuild research/nputrain/npu_gemm/npu-gemm-server.cpp)")
        self.in_off = self.out_off = 0  # until INFO reports the layout
        self.inflight, self.done = None, {}  # NPU_OVERLAP: the request in flight (_submit), finished ones (_settle)
        self.info = self._info()
        lay = self.info["layout"]
        self.in_off, self.out_off, self.flags_off = lay["in_off"], lay["out_off"], lay["flags_off"]
        assert self.in_off % 4 == 0 and self.out_off % 4 == 0
        self.max_m = int(self.info["max_tokens"])
        self.buckets = [int(b) for b in self.info["buckets"]]
        self.projs = self.info["projections"]  # name, type, k, n, bwd: per bucket 'o' OUT_PROD, 't' transposed, '-' none
        self.row_target = row_targets(self.info)
        self.calls, self.ms = 0, {"in": 0.0, "compute": 0.0, "out": 0.0, "client": 0.0}
        self.stats = {"fwd_flagged_rows": 0, "bwd_flagged_rows": 0, "resent_rows": 0, "unresolved_rows": 0,
                      "bwd_zero_calls": 0}
        mode = os.environ.get("NPU_BWD", "")
        self.bwd_zero = mode == "zero"  # timing/memory runs: no frozen-path backward at all
        self.bwd_partial = mode == "partial"  # zeros only where the server has no backward
        self.fast = os.environ.get("NPU_FAST", "1") != "0"  # NPU_FAST=0: the original path (A/B, bit-identical)
        # NPU_OVERLAP=0: every call waits for its reply (A/B, bit-identical); overlap needs the fast path
        self.overlap = self.fast and os.environ.get("NPU_OVERLAP", "1") != "0"
        self.next_fwd, self.last_fwd = {}, None  # forward: projection -> the next one on the same input (learned)
        self.ovl = {"fwd_sent": 0, "fwd_used": 0, "bwd_sent": 0, "bwd_used": 0, "kept": 0, "dropped": 0}
        atexit.register(self._report)

    # -- transport ---------------------------------------------------------------------------------------------------
    def _lost(self, what, e=None):
        self.dead = (f"npu-gemm-server connection lost during {what}: {e!r} -- the server crashed (a DSP error "
                     f"aborts it) or hung; restart it and resume from the last checkpoint")
        raise NpuServerError(self.dead) from e

    def _req(self, op, proj, m):
        self._settle()  # a request in flight finishes first
        self._send(op, proj, m)
        return self._recv(op, proj, m)

    def _send(self, op, proj, m):
        if self.dead:
            raise (NpuServerError if "connection lost" in self.dead else NpuConfigError)(self.dead)
        try:
            self.s.sendall(REQ.pack(op, proj, m, REQ_F_V2, self.in_off, self.out_off))
        except OSError as e:  # broken pipe, reset, timeout
            self._lost(f"op {op} proj {proj} m {m}", e)

    def _recv(self, op, proj, m):
        what = f"op {op} proj {proj} m {m}"
        try:
            n, r = RSP.size + RSP_EXT.size, b""
            while len(r) < n:
                c = self.s.recv(n - len(r))
                if not c:
                    self._lost(what, ConnectionError("EOF"))
                r += c
        except OSError as e:  # broken pipe, reset, timeout
            self._lost(what, e)
        st, _, ms_in, ms_c, ms_out, _ = RSP.unpack_from(r, 0)
        version, n_flagged, m_bucket, mode, flags_off, info_len = RSP_EXT.unpack_from(r, RSP.size)
        if version != PROTO_VERSION or flags_off != self.__dict__.get("flags_off", flags_off):
            self.dead = (f"npu-gemm-server reply to {what} does not fit protocol v{PROTO_VERSION} (version {version}, "
                         f"flags_off {flags_off})")
            raise NpuConfigError(self.dead)
        return st, ms_in, ms_c, ms_out, n_flagged, info_len

    def _info(self):
        st, _, _, _, _, n = self._req(OP_INFO, 0, 0)
        if st != 0 or n == 0:
            raise NpuServerError(f"npu-gemm-server INFO failed: status {st}")
        return json.loads(bytes(self.shm[0:n]).decode("utf-8"))

    def _call(self, op, proj, x2d, n_out):
        """x2d: float32 [M, k] (C-contiguous, M <= max_m) -> (float32 [M, n_out] tensor, flagged rows (bool array) or
        None)."""
        self._settle()  # before the input region is overwritten
        t0 = time.perf_counter()
        m, k = x2d.shape
        i = self.in_off // 4
        self.f32[i:i + m * k] = x2d.reshape(-1)
        st, ms_in, ms_c, ms_out, n_flagged, _ = self._req(op, proj, m)
        if st != 0:
            msg = f"npu-gemm-server status {st} ({STATUS.get(st, '?')}): op {op}, proj {proj} " \
                  f"({self.projs[proj]['name']}), m {m}"
            raise NpuUnsupported(msg) if st == 4 else RuntimeError(msg)
        o = self.out_off // 4
        y = torch.from_numpy(self.f32[o:o + m * n_out].reshape(m, n_out).copy())
        bad = self.u8[self.flags_off:self.flags_off + m].astype(bool) if n_flagged else None
        self.calls += 1
        self.ms["in"] += ms_in
        self.ms["compute"] += ms_c
        self.ms["out"] += ms_out
        self.ms["client"] += (time.perf_counter() - t0) * 1e3 - ms_in - ms_c - ms_out
        return y, bad

    def _xfer(self, op, proj, m, k, n_out, put, take):
        """The fast path's call (M <= max_m): put(view [m, k] float32 of the input region) fills the request in place,
        take(view [m, n_out] float32 of the output region) returns the result -> (result, flagged rows or None)."""
        self._settle()  # before the input region is overwritten
        t0 = time.perf_counter()
        i, o = self.in_off // 4, self.out_off // 4
        put(self.t32[i:i + m * k].view(m, k))
        t1 = time.perf_counter()
        st, ms_in, ms_c, ms_out, n_flagged, _ = self._req(op, proj, m)
        if st != 0:
            msg = f"npu-gemm-server status {st} ({STATUS.get(st, '?')}): op {op}, proj {proj} "                   f"({self.projs[proj]['name']}), m {m}"
            raise NpuUnsupported(msg) if st == 4 else RuntimeError(msg)
        t2 = time.perf_counter()
        bad = self.u8[self.flags_off:self.flags_off + m].astype(bool) if n_flagged else None
        y = take(self.t32[o:o + m * n_out].view(m, n_out)) if bad is None else None
        self.calls += 1
        self.ms["in"] += ms_in
        self.ms["compute"] += ms_c
        self.ms["out"] += ms_out
        self.ms["client"] += (t2 - t0) * 1e3 - ms_in - ms_c - ms_out
        self.ms["convert"] = self.ms.get("convert", 0.0) + ((t1 - t0) + (time.perf_counter() - t2)) * 1e3
        return y, bad

    def _run(self, op, proj, x2d, n_out):
        """_call in pieces of at most max_m rows (rows are independent)."""
        m = x2d.shape[0]
        if m <= self.max_m:
            return self._call(op, proj, x2d, n_out)
        ys, bads, any_bad = [], [], False
        for r0 in range(0, m, self.max_m):
            y, b = self._call(op, proj, np.ascontiguousarray(x2d[r0:r0 + self.max_m]), n_out)
            ys.append(y)
            bads.append(b if b is not None else np.zeros(y.shape[0], dtype=bool))
            any_bad |= b is not None
        return torch.cat(ys), (np.concatenate(bads) if any_bad else None)

    def _fix_rows(self, op, proj, src, out, bad, n_out, scale):
        """Re-send the flagged rows of `out` from `src` (unscaled input) with 2^-8 less `scale` (per row, [M, 1],
        updated in place), up to MAX_RESEND times; rows whose input is non-finite are left as they are."""
        rows = torch.from_numpy(np.nonzero(bad)[0])
        rows = rows[torch.isfinite(src[rows]).all(dim=1)]
        for _ in range(MAX_RESEND):
            if rows.numel() == 0:
                return
            self.stats["resent_rows"] += rows.numel()
            scale[rows] = scale[rows] * RESCALE
            o, b = self._run(op, proj, (src[rows] * scale[rows]).contiguous().numpy(), n_out)
            out[rows] = o
            if b is None:
                return
            rows = rows[torch.from_numpy(b)]
        if rows.numel():
            if not self.stats["unresolved_rows"]:
                print(f"npu_linear: WARNING {rows.numel()} row(s) of op {op}, projection {proj} still out of fp16's range "
                      f"after {MAX_RESEND} re-sends at 2^{-8 * MAX_RESEND} scale (counted in NPU_CLIENT unresolved_rows)",
                      file=sys.stderr, flush=True)
            self.stats["unresolved_rows"] += rows.numel()

    # -- NPU_OVERLAP: one request in flight while this process computes ----------------------------------------------
    @staticmethod
    def _key(op, proj, t):
        """A call's identity: operation, projection and input tensor (storage, shape, strides, dtype, and the version,
        which an in-place change of the tensor bumps)."""
        return op, proj, t.data_ptr(), tuple(t.shape), tuple(t.stride()), t.dtype, t._version

    def _submit(self, key, keep, op, proj, m, k, n_out, put, take):
        """Start a fast-path call (M <= max_m; put and take as in _xfer) and return at once; _collect(key) returns its
        result. `keep` (the input tensor) stays referenced until then, so no other tensor can take its memory and key."""
        self._settle()
        t0 = time.perf_counter()
        i = self.in_off // 4
        put(self.t32[i:i + m * k].view(m, k))
        self.ms["convert"] = self.ms.get("convert", 0.0) + (time.perf_counter() - t0) * 1e3
        self._send(op, proj, m)
        self.inflight = (key, keep, op, proj, m, n_out, take)

    def _finish(self):
        """Wait for the reply to the request in flight -> (key, keep, result); result None: the server flagged rows (the
        caller makes the call again through the original path, which re-sends them)."""
        key, keep, op, proj, m, n_out, take = self.inflight
        self.inflight = None
        t0 = time.perf_counter()
        st, ms_in, ms_c, ms_out, n_flagged, _ = self._recv(op, proj, m)
        t1 = time.perf_counter()
        if st != 0:
            msg = f"npu-gemm-server status {st} ({STATUS.get(st, '?')}): op {op}, proj {proj} " \
                  f"({self.projs[proj]['name']}), m {m}"
            raise NpuUnsupported(msg) if st == 4 else RuntimeError(msg)
        o = self.out_off // 4
        y = None if n_flagged else take(self.t32[o:o + m * n_out].view(m, n_out))
        self.calls += 1
        self.ms["in"] += ms_in
        self.ms["compute"] += ms_c
        self.ms["out"] += ms_out
        self.ms["wait"] = self.ms.get("wait", 0.0) + (t1 - t0) * 1e3  # blocked on the reply (server time not hidden)
        self.ms["convert"] = self.ms.get("convert", 0.0) + (time.perf_counter() - t1) * 1e3
        return key, keep, y

    def _settle(self):
        """Finish the request in flight, if any, and keep its result for _collect (the newest OVERLAP_KEEP)."""
        if self.inflight is not None:
            key, keep, y = self._finish()
            self.done[key] = (y, keep)
            self.ovl["kept"] += 1
            while len(self.done) > OVERLAP_KEEP:
                self.done.pop(next(iter(self.done)))
                self.ovl["dropped"] += 1

    def _collect(self, key):
        """(True, result) of an earlier _submit of this call (result None: flagged rows), else (False, None)."""
        if self.inflight is not None and self.inflight[0] == key:
            return True, self._finish()[2]
        if key in self.done:
            return True, self.done.pop(key)[0]
        return False, None

    def _prefetch(self, proj, x):
        """Forward: learn which projection follows `proj` on the same input, and send that one's request now."""
        xk = self._key(0, 0, x)[2:]
        last, self.last_fwd = self.last_fwd, (proj, xk)
        if last is not None and last[1] == xk and last[0] != proj:
            self.next_fwd.setdefault(last[0], proj)
        nxt = self.next_fwd.get(proj)
        if nxt is None or self.projs[nxt]["k"] != x.shape[1]:
            return
        self.ovl["fwd_sent"] += 1
        self._submit(self._key(OP_FWD, nxt, x), x, OP_FWD, nxt, x.shape[0], x.shape[1], self.projs[nxt]["n"],
                     lambda v: v.copy_(x), lambda v: v.to(x.dtype, copy=True))

    def fwd_start(self, proj, x):
        """Forward: send the request for x (2-D) now, unless it is in flight or done already (sent ahead by _prefetch);
        fwd(proj, x) with the same tensor collects it. lora_op calls this before the first half of the projection's
        LoRA branch (lora_h)."""
        if not self.overlap or not 0 < x.shape[0] <= self.max_m:
            return
        x = x.detach()
        key = self._key(OP_FWD, proj, x)
        if (self.inflight is not None and self.inflight[0] == key) or key in self.done:
            return
        self.ovl["fwd_sent"] += 1
        self._submit(key, x, OP_FWD, proj, x.shape[0], x.shape[1], self.projs[proj]["n"], lambda v: v.copy_(x),
                     lambda v: v.to(x.dtype, copy=True))

    def _bwd_scale(self, proj, dy):
        """The fast path's per-row power-of-two scale for dy (see the module docstring)."""
        amax = dy.abs().amax(dim=1, keepdim=True).float()
        tgt = self.row_target.get(self.projs[proj]["type"], ROW_TARGET)
        e = torch.where((amax > 0) & torch.isfinite(amax), tgt - torch.ceil(torch.log2(amax.clamp_min(1e-45))),
                        torch.zeros_like(amax)).clamp(max=MAX_EXP)
        return torch.exp2(e)

    def bwd_start(self, proj, dy, k_in):
        """Backward: start the frozen path's dx for dy (2-D) and return at once; bwd(proj, dy, k_in) with the same tensor
        collects it. lora_op's LoraFn calls this before computing the LoRA gradients."""
        if not self.overlap or not 0 < dy.shape[0] <= self.max_m or self.bwd_zero or not self.has_bwd(proj, dy.shape[0]):
            return
        dy = dy.detach()
        scale = self._bwd_scale(proj, dy)
        self.ovl["bwd_sent"] += 1
        self._submit(self._key(OP_BWD, proj, dy), dy, OP_BWD, proj, dy.shape[0], dy.shape[1], k_in,
                     lambda v: torch.mul(dy, scale, out=v), lambda v: v.div_(scale).to(dy.dtype, copy=True))

    # -- the two directions ------------------------------------------------------------------------------------------
    def fwd(self, proj, x, n_out):
        if x.shape[0] == 0:  # as nn.Linear: an empty batch gives an empty result (the server rejects M = 0)
            return torch.zeros(0, n_out)
        if self.fast and x.shape[0] <= self.max_m:
            # input converted to float32 straight into the request; output converted to x's dtype straight out of the
            # reply (the same values as the original path: exact bf16 -> fp32, then one rounding to bf16)
            x = x.detach()
            sent, y = self._collect(self._key(OP_FWD, proj, x)) if self.overlap else (False, None)
            if sent:
                self.ovl["fwd_used"] += 1
            else:
                y, _ = self._xfer(OP_FWD, proj, x.shape[0], x.shape[1], n_out, lambda v: v.copy_(x),
                                  lambda v: v.to(x.dtype, copy=True))  # copy=True: never a view of the shared memory
            if y is None:
                self.fast = False  # rare (an fp16 overflow): this call again through the original path with re-sends
                try:
                    y = self.fwd(proj, x, n_out).to(x.dtype)
                finally:
                    self.fast = True
            if self.overlap:
                self._prefetch(proj, x)
            return y
        x = x.detach().float().contiguous()
        y, bad = self._run(OP_FWD, proj, x.numpy(), n_out)
        if bad is None:
            return y
        self.stats["fwd_flagged_rows"] += int(bad.sum())
        scale = torch.ones(x.shape[0], 1)
        self._fix_rows(OP_FWD, proj, x, y, bad, n_out, scale)
        return y / scale

    def has_bwd(self, proj, m):
        """Does the server have a backward for this projection at M rows (every piece of at most max_m rows)?"""
        b = self.projs[proj]["bwd"]
        sizes = [self.max_m] * (m // self.max_m) + ([m % self.max_m] if m % self.max_m else [])
        return all(b[bisect.bisect_left(self.buckets, s)] != "-" for s in sizes)

    def bwd(self, proj, dy, k_in):
        if dy.shape[0] == 0:
            return torch.zeros(0, k_in)
        if self.bwd_zero or (self.bwd_partial and not self.has_bwd(proj, dy.shape[0])):
            self.stats["bwd_zero_calls"] += 1
            return dy.new_zeros(dy.shape[0], k_in, dtype=torch.float32)
        if not self.has_bwd(proj, dy.shape[0]):
            raise NpuUnsupported(f"npu-gemm-server has no backward for projection {proj} ({self.projs[proj]['name']}, "
                                 f"{self.projs[proj]['type']}, M {dy.shape[0]}; per bucket: {self.projs[proj]['bwd']}): "
                                 f"NPU_BWD=partial for a measurement run, or start the server with --transposed")
        if self.fast and dy.shape[0] <= self.max_m:
            dy = dy.detach()
            sent, dx = self._collect(self._key(OP_BWD, proj, dy)) if self.overlap else (False, None)
            if sent:  # started by bwd_start
                self.ovl["bwd_used"] += 1
            else:
                scale = self._bwd_scale(proj, dy)
                # dy * scale computed in float32 straight into the request; dx / scale in place in the reply, then one
                # rounding to dy's dtype (the same values as the original path)
                dx, _ = self._xfer(OP_BWD, proj, dy.shape[0], dy.shape[1], k_in, lambda v: torch.mul(dy, scale, out=v),
                                   lambda v: v.div_(scale).to(dy.dtype, copy=True))
            if dx is not None:
                return dx
            self.fast = False  # rare: the original path with per-row re-sends
            try:
                return self.bwd(proj, dy, k_in).to(dy.dtype)
            finally:
                self.fast = True
        dy = dy.detach().float()
        amax = dy.abs().amax(dim=1, keepdim=True)
        # tiny rows (below 2^-114, still normal in bf16) would need 2^128 or more: cap the exponent so that the scale
        # stays finite (such a row's dx is ~0 either way); zero rows and non-finite rows keep scale 1
        tgt = self.row_target.get(self.projs[proj]["type"], ROW_TARGET)
        e = torch.where((amax > 0) & torch.isfinite(amax), tgt - torch.ceil(torch.log2(amax.clamp_min(1e-45))),
                        torch.zeros_like(amax)).clamp(max=MAX_EXP)
        scale = torch.exp2(e)
        dx, bad = self._run(OP_BWD, proj, (dy * scale).contiguous().numpy(), k_in)
        if bad is not None:  # rare: rows whose W-weighted sum overflowed fp16; re-send them with less scale
            self.stats["bwd_flagged_rows"] += int(bad.sum())
            self._fix_rows(OP_BWD, proj, dy, dx, bad, k_in, scale)
        return dx / scale

    def quit(self):
        """Ask the server to exit (it answers, then stops listening)."""
        try:
            self._settle()  # a reply still due would be read as QUIT's
            self.s.sendall(REQ.pack(OP_QUIT, 0, 0, REQ_F_V2, 0, 0))
            self.s.recv(RSP.size + RSP_EXT.size)
        except (OSError, RuntimeError):  # RuntimeError: NpuServerError, NpuConfigError, a failed reply
            pass

    def _report(self):
        if any(self.stats.values()):
            print("NPU_CLIENT " + json.dumps(self.stats), file=sys.stderr, flush=True)
        if self.overlap and any(self.ovl.values()):
            print("NPU_OVERLAP " + json.dumps(self.ovl), file=sys.stderr, flush=True)

    def close(self):
        self.u8 = self.f32 = self.t32 = None  # views of the mapping (numpy's and torch's) must go before it can close
        try:
            self.s.close()
        finally:
            self.shm.close()


class _NpuLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, mod):
        ctx.mod = mod
        shape = x.shape
        y = mod.client.fwd(mod.proj, x.reshape(-1, shape[-1]), mod.out_features)
        return y.to(x.dtype).reshape(*shape[:-1], mod.out_features)

    @staticmethod
    def backward(ctx, gy):
        mod = ctx.mod
        shape = gy.shape
        dx = mod.client.bwd(mod.proj, gy.reshape(-1, shape[-1]), mod.in_features)
        return dx.to(gy.dtype).reshape(*shape[:-1], mod.in_features), None


class NpuBase(torch.nn.Module):
    """Stands in for a frozen nn.Linear (no bias) whose weight lives in npu-gemm-server."""

    def __init__(self, client, proj, in_features, out_features):
        super().__init__()
        self.client, self.proj = client, proj
        self.in_features, self.out_features = in_features, out_features

    def forward(self, x):
        return _NpuLinearFn.apply(x, self)


class _StubFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, out_features):
        ctx.in_features = x.shape[-1]
        return x.new_zeros(*x.shape[:-1], out_features)

    @staticmethod
    def backward(ctx, gy):
        return gy.new_zeros(*gy.shape[:-1], ctx.in_features), None


class StubBase(torch.nn.Module):
    """Measurement only: a frozen Linear whose matmuls cost nothing (zeros), to time everything else on the CPU."""

    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features

    def forward(self, x):
        return _StubFn.apply(x, self.out_features)


def install_stub(model):
    k = 0
    for _, mod in lora_layers(model):
        base = mod.base_layer
        mod.base_layer = StubBase(base.in_features, base.out_features)
        k += 1
    return k


_CKPT_PREFIX = {}


def checkpoint_prefix(model):
    """The decoder's tensor-name prefix in the model's safetensors: 'model.language_model.' (Qwen3.5 checkpoints) or
    'model.' (text-only checkpoints, e.g. Qwen3), read once from the index (or the single file's header) of the
    directory the model was loaded from; Qwen3.5's prefix when that cannot be read."""
    import json
    import os
    import struct
    base = getattr(getattr(model, "config", None), "_name_or_path", "") or ""
    if base not in _CKPT_PREFIX:
        keys = []
        try:
            idx = os.path.join(base, "model.safetensors.index.json")
            if os.path.exists(idx):
                with open(idx, encoding="utf-8") as f:
                    keys = list(json.load(f)["weight_map"])
            else:
                with open(os.path.join(base, "model.safetensors"), "rb") as f:
                    keys = list(json.loads(f.read(struct.unpack("<Q", f.read(8))[0])))
        except (OSError, ValueError, KeyError):
            keys = []
        text_only = keys and not any(k.startswith("model.language_model.") for k in keys) \
            and any(k.startswith("model.layers.") for k in keys)
        _CKPT_PREFIX[base] = "model." if text_only else "model.language_model."
    return _CKPT_PREFIX[base]


def checkpoint_name(module_name, prefix="model.language_model."):
    """PEFT module name -> the safetensors name of its frozen weight (prefix: checkpoint_prefix(model); Qwen3.5's by
    default)."""
    n = module_name
    for p in ("base_model.model.", "model."):
        if n.startswith(p):
            n = n[len(p):]
    return f"{prefix}{n}.weight"


def lora_layers(model):
    """(module name, PEFT LoRA layer) for every LoRA-wrapped frozen Linear, in a fixed order."""
    out = []
    for name, mod in model.named_modules():
        base = getattr(mod, "base_layer", None)
        if isinstance(base, torch.nn.Linear) and base.bias is None and hasattr(mod, "lora_A"):
            out.append((name, mod))
    return out


def cpu_kept(cn, cpu):
    """--npu-cpu: projection `cn` stays on the CPU (a PyTorch base layer) if one of the comma-separated module names
    in `cpu` is one of its path components (e.g. "in_proj_a,in_proj_b": Gated DeltaNet's two gate projections, 16
    outputs on Qwen3.5-0.8B / 2B, for which the server has no backward)."""
    return bool(cpu) and any(f".{t}." in cn for t in cpu.split(",") if t)


def write_names(model, path, cpu=""):
    pre = checkpoint_prefix(model)
    names = [cn for cn in (checkpoint_name(n, pre) for n, _ in lora_layers(model)) if not cpu_kept(cn, cpu)]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(names) + "\n")
    return names


def install_frozen(model, client, names, cpu=""):
    """--npu-frozen (after install): swap every plain frozen nn.Linear without bias that has no LoRA (a LoRA on fewer
    modules or layers: --targets, --top-layers) and whose weight is in the server's list for NpuBase, so that all listed
    frozen products run on the NPU whatever the LoRA covers; returns how many. Their gradients flow as for a LoRA's base
    layer (NpuBase's backward); below the lowest adapted layer autograd never asks for them."""
    srv = getattr(client, "projs", None)
    index = {n: i for i, n in enumerate(names)}
    pre = checkpoint_prefix(model)
    k = 0
    for name, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            if type(child) is not torch.nn.Linear or child.bias is not None or cname == "base_layer":
                continue
            full = f"{name}.{cname}" if name else cname
            cn = checkpoint_name(full, pre)
            if cn not in index or cpu_kept(cn, cpu):
                continue
            proj = index[cn]
            if srv is not None and (srv[proj]["k"], srv[proj]["n"]) != (child.in_features, child.out_features):
                raise NpuConfigError(f"projection {proj} ({cn}): server has [{srv[proj]['n']} x {srv[proj]['k']}], the "
                                     f"model [{child.out_features} x {child.in_features}]")
            setattr(mod, cname, NpuBase(client, proj, child.in_features, child.out_features))
            k += 1
    return k


def install(model, client, names, partial=False, cpu=""):
    """Swap the frozen base layers for NpuBase; frees their weights. `names` = the server's projection list (line i =
    projection i), checked against the server's own list and shapes. partial=True: layers whose weight is not in the
    list keep their PyTorch base layer (tests). cpu (--npu-cpu): those projections keep their PyTorch base layer (CPU
    forward and backward, exact), any other missing name is still an error."""
    global CLIENT
    CLIENT = client
    srv = getattr(client, "projs", None)
    if srv is not None and [p["name"] for p in srv] != list(names):
        raise NpuConfigError(f"the server's projection list ({len(srv)}) differs from {len(names)} names given")
    index = {n: i for i, n in enumerate(names)}
    k = 0
    pre = checkpoint_prefix(model)
    for name, mod in lora_layers(model):
        base = mod.base_layer
        cn = checkpoint_name(name, pre)
        if cn not in index:
            if partial or cpu_kept(cn, cpu):
                continue
            raise KeyError(f"{cn} is not in the server's projection list")
        proj = index[cn]
        if srv is not None and (srv[proj]["k"], srv[proj]["n"]) != (base.in_features, base.out_features):
            raise NpuConfigError(f"projection {proj} ({cn}): server has [{srv[proj]['n']} x {srv[proj]['k']}], the model "
                                 f"[{base.out_features} x {base.in_features}]")
        mod.base_layer = NpuBase(client, proj, base.in_features, base.out_features)
        k += 1
        if srv is not None and "-" in srv[proj]["bwd"] and not (client.bwd_zero or client.bwd_partial):
            raise NpuUnsupported(f"npu-gemm-server has no backward for {cn} ({srv[proj]['type']}) at some M buckets "
                                 f"({srv[proj]['bwd']}): NPU_BWD=partial for a measurement run, or a server with "
                                 f"--transposed / a package with OUT_PROD for {srv[proj]['type']}")
    return k
