"""N5 tests of npu-gemm-server v2 and its client (research/personalize/npu_linear.py), on any backend (5090: CPU).

Starts the server on a subset of the model's projections (one Gated DeltaNet layer, one attention layer and their MLPs:
every shape of Qwen3.5-4B) in several configurations and checks against a float64 reference on the weights as stored
(bf16 -> F16, or bf16 -> Q8_0 blocks emulated in PyTorch):
  start     self-check lines; a self-check that cannot pass (--check-nmse 1e-30) must refuse to start (exit 2)
  info      protocol version, layout, buckets, names, per-name types from the rule, backward kinds
  sweep     the self-check reached every bucket of every shape in both directions (where there is a backward)
  fwd/bwd   M in {1, 5, 31, 32, 33, 100, 257, max}: NMSE against the reference (client path, with dY scaling)
  buckets   rows of an M = 33 call equal the same rows of an M = 64 call (same bucket) bit for bit; M = max + 5 is split
  overflow  a forward row and a backward row pushed past fp16's range: flagged by the server (only those rows),
            re-sent by the client, result equal to the reference; a NaN input row: flagged, not re-sent, NaN out
  status    bad requests answer status 1 / 2, the server keeps serving; v1 requests (flags 0) get the v1 reply
  soak      10,000 calls over four buckets: the server's RSS grows by less than 512 kB (no per-call tensors)
  empty     M = 0 in either direction: an empty result without a server call (as nn.Linear)
  tiny      dY rows far below fp16 (1e-36, 1e-37, still bf16 normals), a zero row: finite dx, right values
  install   install() on a stand-in model: forward and backward through NpuBase; a projection list or a shape that
            does not fit raises NpuConfigError (not NpuServerError, which the supervisor restarts for)
  target    the row target per type from the self-check's probe verdicts (SILENT -> ROW_TARGET_SILENT)
  nobwd     a server without backward for Q8_0 (--outprod-types f16): status 4, NpuUnsupported, NPU_BWD=partial zeros
  transposed  --outprod-types f16 --transposed: Q8_0 backward through the transposed copies
  timeout   a stopped server (SIGSTOP) with NPU_TIMEOUT: NpuServerError
  eof       the server killed (SIGKILL) under a connected client: NpuServerError with a clear message, every later call too
  quit      OP_QUIT: the server exits 0
Prints one JSON line per check and a summary; exit status 1 if any check failed.

Every server it starts is stopped when it exits, also on an error or SIGTERM (no orphans holding an NPU session).
usage: python test_proto.py --server <npu-gemm-server> --base <hf dir> [--dev CPU] [-t 8] [--max-tokens 1024]
         [--nmse f16=1e-6,q8_0=1e-4] [--fwd-tol f16=1e-6,q8_0=1e-4] [--bwd-tol o=1e-6,t=3e-4] [--layers 0,3]
         [--only start,info,...] [--tmp-dir <dir, default: the current directory>] [--abstract] [--main-args '...']
"""
import argparse
import atexit
import json
import os
import signal
import subprocess
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "personalize"))
import npu_linear as nl  # noqa: E402

RESULTS = []
SERVERS = []  # every server started: stopped at exit, whatever the exit


def report(check, ok, **kw):
    RESULTS.append(ok)
    print(json.dumps({"check": check, "pass": bool(ok), **kw}), flush=True)


def subset_names(base, layers):
    with open(os.path.join(base, "model.safetensors.index.json"), encoding="utf-8") as f:
        wm = json.load(f)["weight_map"]
    out = []
    for n in sorted(wm):
        parts = n.split(".")
        if not n.startswith("model.language_model.layers.") or not n.endswith(".weight"):
            continue
        if int(parts[3]) not in layers:
            continue
        if any(p in n for p in ("linear_attn.in_proj_", "linear_attn.out_proj", "self_attn.q_proj", "self_attn.k_proj",
                                "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")):
            out.append(n)
    return out


def load_bf16(base, names):
    from safetensors import safe_open
    with open(os.path.join(base, "model.safetensors.index.json"), encoding="utf-8") as f:
        wm = json.load(f)["weight_map"]
    out = {}
    for n in names:
        with safe_open(os.path.join(base, wm[n]), framework="pt") as f:
            out[n] = f.get_tensor(n).float()
    return out


def q8_0(w):
    """ggml's quantize_row_q8_0_ref then dequantize, per row blocks of 32 (round half away from zero, fp16 scale)."""
    b = w.reshape(w.shape[0], -1, 32).double()
    d = (b.abs().amax(-1, keepdim=True) / 127).float()
    idv = torch.where(d > 0, 1.0 / d, torch.zeros_like(d))
    x = b.float() * idv
    q = torch.sign(x) * torch.floor(x.abs() + 0.5)
    return (q * d.half().float()).reshape(w.shape)


def stored(w, typ):
    return w.half().float() if typ == "f16" else q8_0(w) if typ == "q8_0" else w


def nmse(a, ref):
    a, ref = a.double(), ref.double()
    return float((a - ref).pow(2).sum() / ref.pow(2).sum().clamp_min(1e-300))


class Server:
    def __init__(self, a, tag, extra, names, expect_fail=False):
        base = f"n5-{tag}-{os.getpid()}"
        self.sock = "@" + base if a.abstract else os.path.join(a.tmp_dir, base + ".sock")
        self.names_path = os.path.join(a.tmp_dir, base + ".names")
        with open(self.names_path, "w", encoding="utf-8") as f:
            f.write("\n".join(names) + "\n")
        cmd = [a.server, "--model", a.base, "--names", self.names_path, "--socket", self.sock, "--dev", a.dev,
               "--max-tokens", str(a.max_tokens), "-t", str(a.threads), "--check-nmse", a.nmse] + extra
        self.log = []
        t0 = time.time()
        self.p = subprocess.Popen(cmd, stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True)
        SERVERS.append(self)
        while True:
            line = self.p.stderr.readline()
            if not line:
                break
            self.log.append(line.rstrip())
            if "listening" in line:
                break
        self.ready = any("listening" in l for l in self.log)
        self.start_s = time.time() - t0
        if not self.ready:
            self.p.wait(timeout=60)
            for l in self.log[-5:]:
                print("  server: " + l, file=sys.stderr)
        elif not expect_fail:
            for l in self.log:
                if l.startswith("selfcheck") or "projections" in l or "backward" in l or "transposed" in l:
                    print("  server: " + l, file=sys.stderr)
        # keep draining stderr so the server never blocks on a full pipe
        import threading
        threading.Thread(target=self._drain, daemon=True).start()

    def _drain(self):
        for line in self.p.stderr:
            self.log.append(line.rstrip())

    def stop(self):
        if self.p.poll() is None:
            self.p.terminate()
            try:
                self.p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.p.kill()
        self.p.wait()
        for f in [self.names_path] + ([] if self.sock.startswith("@") else [self.sock]):
            try:
                os.remove(f)
            except OSError:
                pass


def stop_all():
    for s in SERVERS:
        try:
            s.stop()
        except Exception as e:  # noqa: BLE001
            print(f"cannot stop server {s.p.pid}: {e!r}", file=sys.stderr)


def tiny_model(entries):
    """A stand-in for the PEFT model: one LoRA-wrapped frozen Linear per (checkpoint name, k, n), at the module path the
    checkpoint name implies (what npu_linear.lora_layers and checkpoint_name look for)."""
    class Lora(torch.nn.Module):
        def __init__(self, k, n):
            super().__init__()
            self.base_layer = torch.nn.Linear(k, n, bias=False)
            self.lora_A = torch.nn.ModuleDict()

        def forward(self, x):
            return self.base_layer(x)

    root = torch.nn.Module()
    for cn, k, n in entries:
        path = cn[len("model.language_model."):-len(".weight")].split(".")
        m = root
        for part in path[:-1]:
            if not hasattr(m, part):
                m.add_module(part, torch.nn.Module())
            m = getattr(m, part)
        m.add_module(path[-1], Lora(k, n))
    return root


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--dev", default="CPU")
    ap.add_argument("-t", "--threads", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--nmse", default="f16=1e-6,q8_0=1e-4", help="--check-nmse for the servers (CPU: Q8_0 quantizes x)")
    ap.add_argument("--fwd-tol", default="f16=1e-6,q8_0=1e-4", help="client-level forward NMSE limit per type")
    ap.add_argument("--bwd-tol", default="o=1e-6,t=3e-4", help="client-level backward NMSE limit per kind")
    ap.add_argument("--layers", default="0,3")
    ap.add_argument("--only", default="")
    ap.add_argument("--tmp-dir", default=os.getcwd(), help="names files (and socket files unless --abstract)")
    ap.add_argument("--abstract", action="store_true", help="abstract sockets (@name; Android: no socket files)")
    ap.add_argument("--main-args", default="", help="more arguments for the main server, e.g. '--outprod-types f16' to "
                    "test, on a CPU, the phone's op2b configuration (no Q8_0 backward)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    only = set(a.only.split(",")) if a.only else None
    want = lambda k: only is None or k in only  # noqa: E731
    fwd_tol = {k: float(v) for k, v in (x.split("=") for x in a.fwd_tol.split(","))}
    bwd_tol = {k: float(v) for k, v in (x.split("=") for x in a.bwd_tol.split(","))}
    names = subset_names(a.base, {int(x) for x in a.layers.split(",")})
    W = load_bf16(a.base, names)
    gen = torch.Generator().manual_seed(0)

    # -- refusal ------------------------------------------------------------------------------------------------------
    if want("start"):
        s = Server(a, "refuse", ["--check-buckets", "32", "--check-nmse", "1e-30"], names[:2], expect_fail=True)
        rc = s.p.wait(timeout=600)
        report("start_refuses_failed_selfcheck", not s.ready and rc == 2, exit=rc,
               last=[l for l in s.log if "refusing" in l or "FAIL" in l][:3])

    # -- main server: mixed types, OUT_PROD where the backend has it --------------------------------------------------
    srv = Server(a, "main", ["--check-buckets", "32"] + a.main_args.split(), names)
    report("start_main", srv.ready, seconds=round(srv.start_s, 1),
           selfcheck=[l for l in srv.log if l.startswith("selfcheck")][-1:] + [l for l in srv.log if "self-check" in l])
    if not srv.ready:
        sys.exit(1)
    c = nl.GemmClient(srv.sock)
    info = c.info
    types = {p["name"]: p["type"] for p in info["projections"]}
    if want("info"):
        rule_ok = all(types[n] == ("f16" if ".linear_attn." in n else "q8_0") for n in names)
        report("info", info["version"] == 2 and [p["name"] for p in info["projections"]] == names and rule_ok
               and info["buckets"][-1] == (a.max_tokens + 31) // 32 * 32 and all(b % 32 == 0 for b in info["buckets"]),
               version=info["version"], buckets=info["buckets"], types=sorted(set(types.values())),
               bwd=sorted({p["bwd"] for p in info["projections"]}), layout=info["layout"], weights_gb=info["weights_gb"])
    if want("sweep"):
        # every (type, k, n, bucket, direction) a client can reach was run in the self-check, and passed
        sc = info["selfcheck"]
        miss, failed = [], [c for c in sc if not c.get("pass", True)]
        shape_of = {i: (p["type"], p["k"], p["n"]) for i, p in enumerate(info["projections"])}
        for i, p in enumerate(info["projections"]):
            if any(shape_of[j] == shape_of[i] for j in range(i)):
                continue
            for bi, b in enumerate(info["buckets"]):
                for op in ("fwd", "bwd"):
                    if op == "bwd" and p["bwd"][bi] == "-":
                        continue
                    if not any(c.get("bucket") == b and str(c.get("op", "")).startswith(op) and c.get("type") == p["type"]
                               and shape_of[c["proj"]] == shape_of[i] for c in sc if "proj" in c and "bucket" in c):
                        miss.append((p["type"], p["k"], p["n"], b, op))
        report("selfcheck_covers_all_buckets", not miss and not failed, entries=len(sc),
               sweep_entries=sum(1 for c in sc if c.get("sweep")), missing=miss[:10], failed=failed[:5],
               sweep_lines=sum(1 for l in srv.log if "sweep:" in l))

    def ref_fwd(i, x):
        n = names[i]
        return x.double() @ stored(W[n], types[n]).double().T

    def ref_bwd(i, dy):
        n = names[i]
        return dy.double() @ stored(W[n], types[n]).double()

    mmax = c.max_m
    Ms = [1, 5, 31, 32, 33, 100, 257, mmax]
    if want("fwd") or want("bwd"):
        for i, n in enumerate(names):
            k, o = W[n].shape[1], W[n].shape[0]
            kind = info["projections"][i]["bwd"]
            for m in Ms:
                x = torch.randn(m, k, generator=gen)
                if want("fwd"):
                    e = nmse(c.fwd(i, x, o), ref_fwd(i, x))
                    report("fwd", e <= fwd_tol[types[n]], proj=i, name=n.split("layers.")[1], type=types[n], m=m, nmse=e)
                kk = kind[nl.bisect.bisect_left(c.buckets, m)]
                if want("bwd") and kk != "-":  # '-': no backward on this backend (checked in 'nobwd')
                    # gradient-like rows: magnitudes over 20 binades (the client scales each row to 2^12)
                    dy = torch.randn(m, o, generator=gen) * torch.exp2(-torch.randint(0, 20, (m, 1), generator=gen).float() - 10)
                    e = nmse(c.bwd(i, dy, k), ref_bwd(i, dy))
                    report("bwd", e <= bwd_tol[kk], proj=i, name=n.split("layers.")[1], type=types[n], m=m, kind=kk, nmse=e)

    if want("buckets"):
        i = next(j for j, n in enumerate(names) if types[n] == "q8_0")
        k, o = W[names[i]].shape[1], W[names[i]].shape[0]
        x = torch.randn(64, k, generator=gen)
        y64, _ = c._call(nl.OP_FWD, i, x.numpy(), o)
        y33, _ = c._call(nl.OP_FWD, i, x[:33].contiguous().numpy(), o)
        report("bucket_rows_identical", torch.equal(y64[:33], y33), proj=i)
        x = torch.randn(mmax + 5, k, generator=gen)
        e = nmse(c.fwd(i, x, o), ref_fwd(i, x))
        report("split_over_max", e <= fwd_tol["q8_0"], m=mmax + 5, nmse=e)

    if want("overflow"):
        for typ in ("f16", "q8_0"):
            # the widest output of the type: a backward row of 2^12-scaled dY then surely overflows
            i = max((j for j, n in enumerate(names) if types[n] == typ), key=lambda j: W[names[j]].shape[0])
            n = names[i]
            k, o = W[n].shape[1], W[n].shape[0]
            ws = stored(W[n], typ)
            x = torch.randn(40, k, generator=gen)
            s = float(ws[0].abs().sum())
            x[7] = torch.sign(ws[0]) * min(2e5 / s, 30000.0)  # y[7][0] ~ 2e5: beyond fp16, inputs within
            y, bad = c._call(nl.OP_FWD, i, x.numpy(), o)
            flagged = [] if bad is None else np.nonzero(bad)[0].tolist()
            st0 = dict(c.stats)
            yf = c.fwd(i, x, o)
            ref = ref_fwd(i, x)
            rel = float((yf[7].double() - ref[7]).abs().max() / ref[7].abs().max())
            e_rest = nmse(yf[torch.arange(40) != 7], ref[torch.arange(40) != 7])
            report("overflow_fwd", flagged == [7] and rel < 1e-2 and e_rest <= fwd_tol[typ]
                   and c.stats["resent_rows"] > st0["resent_rows"], type=typ, flagged=flagged, raw_y70=float(y[7, 0]),
                   ref_y70=float(ref[7, 0]), row_rel_err=rel)
            # NaN input row: flagged, not re-sent, NaN out; the other rows untouched
            x2 = torch.randn(40, k, generator=gen)
            x2[3, 5] = float("nan")
            st0 = dict(c.stats)
            y2 = c.fwd(i, x2, o)
            # (the CPU's Q8_0 matmul quantizes x, so its NaN row need not come out NaN; F16 on the CPU must. HMX does not
            # propagate a NaN input row (13T v79, 2026-10-03: row 3 came out finite); training tolerates that, since every
            # projection's input also feeds its LoRA branch on the CPU, so the NaN still reaches the loss)
            ok = bool(torch.isfinite(y2[torch.arange(40) != 3]).all()) and c.stats["resent_rows"] == st0["resent_rows"] \
                and (typ != "f16" or a.dev.upper().startswith("HTP") or bool(torch.isnan(y2[3]).any()))
            report("nan_row_fwd", ok, type=typ, row3_nan=bool(torch.isnan(y2[3]).any()))
            kind = info["projections"][i]["bwd"][0]
            if kind != "-":
                cs = int(ws.abs().sum(0).argmax())  # the column with the largest sum_j |W[j][c]|
                wcol = ws[:, cs]
                dy = torch.randn(40, o, generator=gen) * 1e-3
                dy[9] = torch.sign(wcol) * 2.0 ** -10  # the client scales the row by 2^22: dx[9][cs] = 4096 sum|W[:, cs]|
                st0 = dict(c.stats)
                dx = c.bwd(i, dy, k)
                ref = ref_bwd(i, dy)
                rel = float((dx[9].double() - ref[9]).abs().max() / ref[9].abs().max())
                scaled = float(ref[9, cs]) * 2.0 ** 22
                nflag = c.stats["bwd_flagged_rows"] - st0["bwd_flagged_rows"]
                report("overflow_bwd", rel < 1e-2 and (nflag == 1 if scaled >= nl.FP16_LIMIT else nflag == 0), type=typ, kind=kind,
                       column=cs, scaled_dx=scaled, row_rel_err=rel, flagged_rows=nflag)

    if want("status"):
        def raw(op, proj, m, flags, in_off, out_off):
            c.s.sendall(nl.REQ.pack(op, proj, m, flags, in_off, out_off))
            n = nl.RSP.size + (nl.RSP_EXT.size if flags & nl.REQ_F_V2 else 0)
            r = b""
            while len(r) < n:
                r += c.s.recv(n - len(r))
            return nl.RSP.unpack_from(r, 0)[0], len(r)
        codes = {"m0": raw(nl.OP_FWD, 0, 0, 1, c.in_off, c.out_off)[0],
                 "proj": raw(nl.OP_FWD, len(names), 4, 1, c.in_off, c.out_off)[0],
                 "m_over": raw(nl.OP_FWD, 0, mmax + 1, 1, c.in_off, c.out_off)[0],
                 "op": raw(9, 0, 4, 1, c.in_off, c.out_off)[0],
                 "out_over_flags": raw(nl.OP_FWD, 0, 4, 1, c.in_off, c.flags_off - 8)[0],
                 "in_range": raw(nl.OP_FWD, 0, 4, 1, c.shm_size - 8, c.out_off)[0]}
        report("status_codes", codes == {"m0": 1, "proj": 1, "m_over": 1, "op": 1, "out_over_flags": 2, "in_range": 2},
               codes=codes)
        # v1 request: 28-byte reply, output at shm_size // 2, no row flags
        i = 0
        k, o = W[names[i]].shape[1], W[names[i]].shape[0]
        x = torch.randn(10, k, generator=gen)
        c.f32[:10 * k] = x.numpy().reshape(-1)
        half = c.shm_size // 2
        st, nbytes = raw(nl.OP_FWD, i, 10, 0, 0, half)
        y = torch.from_numpy(c.f32[half // 4:half // 4 + 10 * o].reshape(10, o).copy())
        e = nmse(y, ref_fwd(i, x))
        report("v1_request", st == 0 and nbytes == nl.RSP.size and e <= fwd_tol[types[names[i]]], nmse=e)
        e = nmse(c.fwd(i, x, o), ref_fwd(i, x))
        report("serves_after_errors", e <= fwd_tol[types[names[i]]], nmse=e)

    if want("soak"):
        # no per-call tensors: the server's RSS must not grow over many calls (ggml-hexagon kept a tensor_extra per
        # tensor allocated per call in v1, freed only with the buffer)
        def rss_kb(pid):
            with open(f"/proc/{pid}/status") as f:
                return next(int(l.split()[1]) for l in f if l.startswith("VmRSS:"))
        i = min(range(len(names)), key=lambda j: W[names[j]].numel())
        k, o = W[names[i]].shape[1], W[names[i]].shape[0]
        has_b = c.projs[i]["bwd"][0] != "-"
        xs = {m: torch.randn(m, k, generator=gen) for m in (1, 33, 100, 300)}
        dys = {m: torch.randn(m, o, generator=gen) for m in xs}
        for r in range(200):
            m = (1, 33, 100, 300)[r % 4]
            c.fwd(i, xs[m], o)
            if has_b:
                c.bwd(i, dys[m], k)
        r0, t0, n = rss_kb(srv.p.pid), time.time(), 10000
        for r in range(n):
            m = (1, 33, 100, 300)[r % 4]
            if r % 2 == 0 or not has_b:
                c.fwd(i, xs[m], o)
            else:
                c.bwd(i, dys[m], k)
        r1 = rss_kb(srv.p.pid)
        report("soak_rss", r1 - r0 < 512, calls=n, rss_kb_before=r0, rss_kb_after=r1,
               us_per_call=round((time.time() - t0) / n * 1e6))

    if want("empty"):
        i = 0
        k, o = W[names[i]].shape[1], W[names[i]].shape[0]
        n0 = c.calls
        y = c.fwd(i, torch.zeros(0, k), o)
        dx = c.bwd(i, torch.zeros(0, o), k)
        report("empty_input", tuple(y.shape) == (0, o) and tuple(dx.shape) == (0, k) and c.calls == n0,
               y=list(y.shape), dx=list(dx.shape))

    if want("tiny"):
        # rows whose max |dy| lies below 2^-114 (bf16 normals): an unbounded per-row exponent made their scale infinite
        i = next(j for j, n in enumerate(names) if info["projections"][j]["bwd"][0] != "-")
        n = names[i]
        k, o = W[n].shape[1], W[n].shape[0]
        dy = torch.randn(6, o, generator=gen)
        dy[0] *= 1e-36
        dy[1] *= 1e-37
        dy[2] *= 1e-30
        dy[3] = 0
        dy[4] *= 1e-3
        dy[5] *= 2.0 ** -118
        dy = dy.bfloat16().float()  # as the trainer hands them over
        dx = c.bwd(i, dy, k)
        ref = ref_bwd(i, dy)
        rows = {r: nmse(dx[r], ref[r]) for r in (0, 1, 2, 4, 5)}
        tol = bwd_tol[info["projections"][i]["bwd"][0]]
        report("tiny_dy_rows", bool(torch.isfinite(dx).all()) and bool((dx[3] == 0).all())
               and all(e <= 10 * tol for e in rows.values()), proj=i, row_nmse=rows,
               scale_exp=[float(v) for v in torch.ceil(torch.log2(dy.abs().amax(1)))])

    if want("install"):
        ent = [(n, W[n].shape[1], W[n].shape[0]) for n in names]
        model = tiny_model(ent)
        x = {n: torch.randn(3, 5, k, generator=gen) for n, k, _ in ent}
        # projections without a server backward (Q8_0 before op3 on the phone): install() needs NPU_BWD=partial there
        nob = {p["name"] for p in info["projections"] if "-" in p["bwd"]}
        partial0 = c.bwd_partial
        c.bwd_partial = bool(nob)
        k_ok = nl.install(model, c, names)
        errs = []
        for n, k, o in ent:
            path = n[len("model.language_model."):-len(".weight")]
            mod = model.get_submodule(path)
            xx = x[n].clone().requires_grad_(True)
            y = mod(xx)
            y.backward(torch.ones_like(y) * 1e-4)
            e_b = nmse(xx.grad.reshape(-1, k), ref_bwd(names.index(n), torch.full((15, o), 1e-4))) if n not in nob                 else (0.0 if bool((xx.grad == 0).all()) else float("inf"))
            errs.append(max(nmse(y.reshape(-1, o).detach(), ref_fwd(names.index(n), x[n].reshape(-1, k))), e_b))
        def kind(f):
            try:
                f()
            except Exception as e:  # noqa: BLE001
                return type(e).__name__
            return None
        bad_list = kind(lambda: nl.install(tiny_model(ent), c, names[:-1]))
        wrong = list(ent)
        wrong[0] = (wrong[0][0], wrong[0][1], wrong[0][2] + 32)
        bad_shape = kind(lambda: nl.install(tiny_model(wrong), c, names))
        c.bwd_partial = partial0
        report("install", k_ok == len(ent) and max(errs) <= 1e-4 and bad_list == bad_shape == "NpuConfigError"
               and not issubclass(nl.NpuConfigError, nl.NpuServerError) and "NpuServerError" not in "NpuConfigError",
               installed=k_ok, max_nmse=max(errs), wrong_list=bad_list, wrong_shape=bad_shape, no_backward=len(nob))

    if want("target"):
        fake = {"projections": [{"type": "f16"}, {"type": "q8_0"}],
                "selfcheck": [{"op": "probe_bwd", "type": "q8_0", "verdict": "SILENT partial-sum overflow (row wrong and "
                               "not flagged)"}, {"op": "probe_bwd", "type": "f16", "verdict": "no partial overflow"}]}
        rt = nl.row_targets(fake)
        report("row_target_from_probe", rt == {"f16": nl.ROW_TARGET, "q8_0": nl.ROW_TARGET_SILENT}
               and set(c.row_target.values()) == {nl.ROW_TARGET}, fake=rt, server=c.row_target)

    if want("quit"):
        c.quit()
        rc = srv.p.wait(timeout=60)
        report("quit", rc == 0, exit=rc, last=srv.log[-1:])
    c.close()
    srv.stop()

    # -- no backward for Q8_0 (as on the phone before the Q8_0 OUT_PROD), then the transposed copies -------------------
    if want("nobwd"):
        s = Server(a, "nobwd", ["--check-buckets", "32", "--outprod-types", "f16", "--no-sweep"], names)
        c = nl.GemmClient(s.sock)
        iq = next(j for j, n in enumerate(names) if types[n] == "q8_0")
        jf = next(j for j, n in enumerate(names) if types[n] == "f16")
        k, o = W[names[iq]].shape[1], W[names[iq]].shape[0]
        dy = torch.randn(20, o, generator=gen)
        st, *_ = c._req(nl.OP_BWD, iq, 20)
        try:
            c.bwd(iq, dy, k)
            raised = False
        except nl.NpuUnsupported:
            raised = True
        c.bwd_partial = True
        z = c.bwd(iq, dy, k)
        kf, of = W[names[jf]].shape[1], W[names[jf]].shape[0]
        dyf = torch.randn(20, of, generator=gen)
        ef = nmse(c.bwd(jf, dyf, kf), ref_bwd(jf, dyf))
        report("nobwd_q8_0", st == 4 and raised and bool((z == 0).all()) and ef <= bwd_tol["o"]
               and all(p["bwd"].strip("-") == "" for p in c.projs if p["type"] == "q8_0"), status=st, f16_nmse=ef,
               start_s=round(s.start_s, 1))
        c.close()
        s.stop()
    if want("transposed"):
        s = Server(a, "transposed", ["--check-buckets", "32", "--outprod-types", "f16", "--transposed"], names)
        c = nl.GemmClient(s.sock)
        kinds = {p["type"]: set(p["bwd"]) for p in c.projs}
        errs = []
        for i, n in enumerate(names):
            k, o = W[n].shape[1], W[n].shape[0]
            dy = torch.randn(70, o, generator=gen)
            kk = c.projs[i]["bwd"][0]
            errs.append((nmse(c.bwd(i, dy, k), ref_bwd(i, dy)), kk))
        report("transposed_q8_0", kinds.get("q8_0") == {"t"} and kinds.get("f16") == {"o"}
               and all(e <= bwd_tol[kk] for e, kk in errs), kinds={t: sorted(v) for t, v in kinds.items()},
               max_nmse={kk: max(e for e, k2 in errs if k2 == kk) for _, kk in errs},
               weights_gb=c.info["weights_gb_by_type"])
        c.close()
        s.stop()

    # -- failures: a hung server (timeout) and a crashed one (EOF) -----------------------------------------------------
    if want("timeout") or want("eof"):
        s = Server(a, "crash", ["--no-selfcheck"], names[:3])
        k, o = W[names[0]].shape[1], W[names[0]].shape[0]
        if want("timeout"):
            c = nl.GemmClient(s.sock, timeout=3)
            c.fwd(0, torch.randn(4, k), o)
            os.kill(s.p.pid, signal.SIGSTOP)
            t0 = time.time()
            try:
                c.fwd(0, torch.randn(4, k), o)
                msg = None
            except nl.NpuServerError as e:
                msg = str(e)
            os.kill(s.p.pid, signal.SIGCONT)
            report("timeout", msg is not None and 2 < time.time() - t0 < 30, seconds=round(time.time() - t0, 1),
                   message=(msg or "")[:160])
            c.close()
        if want("eof"):
            c = nl.GemmClient(s.sock)
            c.fwd(0, torch.randn(4, k), o)
            s.p.kill()
            s.p.wait()
            msgs = []
            for _ in range(2):
                try:
                    c.fwd(0, torch.randn(4, k), o)
                except nl.NpuServerError as e:
                    msgs.append(str(e))
                except Exception as e:  # noqa: BLE001
                    msgs.append("WRONG " + repr(e))
            report("eof", len(msgs) == 2 and all("connection lost" in m for m in msgs), messages=[m[:160] for m in msgs])
            c.close()
        s.stop()

    n_fail = sum(1 for r in RESULTS if not r)
    print(json.dumps({"summary": {"checks": len(RESULTS), "failed": n_fail}}), flush=True)
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    atexit.register(stop_all)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # SIGTERM runs the cleanup too
    try:
        main()
    finally:
        stop_all()
