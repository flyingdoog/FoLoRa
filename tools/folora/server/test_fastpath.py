"""The client's fast path (npu_linear.py, NPU_FAST, default on) against the original path: bit-identical outputs in both
directions for bf16 and float32 inputs, results that never alias the shared memory, and the time per call of each path.
Uses test_proto.py's server helpers.
usage: python test_fastpath.py --server <npu-gemm-server> --base <model dir> [--dev CPU] [--layers 0,3] [--json out.json]
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "personalize"))
import npu_linear as nl  # noqa: E402
import test_proto as tp  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--dev", default="CPU")
    ap.add_argument("-t", "--threads", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--nmse", default="f16=1e-6,q8_0=1e-4")
    ap.add_argument("--layers", default="0,3")
    ap.add_argument("--tmp-dir", default=os.getcwd())
    ap.add_argument("--abstract", action="store_true")
    ap.add_argument("--main-args", default="")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    names = tp.subset_names(a.base, {int(x) for x in a.layers.split(",")})
    srv = tp.Server(a, "fast", ["--check-buckets", "32"] + a.main_args.split(), names)
    if not srv.ready:
        print("server did not start", file=sys.stderr)
        sys.exit(1)
    rows, fails = [], 0
    try:
        c = nl.GemmClient(srv.sock)
        lo = c.t32.data_ptr()
        hi = lo + c.t32.numel() * 4
        alias = lambda t: lo <= t.data_ptr() < hi  # noqa: E731
        gen = torch.Generator().manual_seed(0)
        for i, p in enumerate(c.projs):
            k, n = p["k"], p["n"]
            for m in (1, 33, 300):
                for dt in (torch.bfloat16, torch.float32):
                    x = (torch.randn(m, k, generator=gen) * 0.5).to(dt)
                    c.fast = False
                    y0 = c.fwd(i, x, n).to(dt)
                    c.fast = True
                    y1 = c.fwd(i, x, n)
                    ok_f = torch.equal(y0, y1) and y1.dtype == dt and not alias(y1)
                    ok_b, bwd = True, p["bwd"] != "-" * len(p["bwd"]) and c.has_bwd(i, m)
                    if bwd:
                        dy = (torch.randn(m, n, generator=gen) * 1e-3).to(dt)
                        c.fast = False
                        d0 = c.bwd(i, dy, k).to(dt)
                        c.fast = True
                        d1 = c.bwd(i, dy, k)
                        ok_b = torch.equal(d0, d1) and d1.dtype == dt and not alias(d1)
                    # time per call, both paths (bf16 only)
                    t = {}
                    if dt == torch.bfloat16:
                        for fast in (False, True):
                            c.fast = fast
                            t0 = time.perf_counter()
                            for _ in range(a.reps):
                                c.fwd(i, x, n)
                                if bwd:
                                    c.bwd(i, dy, k)
                            t["fast" if fast else "orig"] = round((time.perf_counter() - t0) / a.reps * 1e3, 3)
                        c.fast = True
                    r = {"proj": p["name"], "type": p["type"], "k": k, "n": n, "m": m, "dtype": str(dt).split(".")[-1],
                         "fwd_equal": ok_f, "bwd_equal": ok_b if bwd else None, "ms_per_call_pair": t}
                    rows.append(r)
                    fails += (not ok_f) + (bwd and not ok_b)
                    print(json.dumps(r), flush=True)
        print(json.dumps({"summary": {"cases": len(rows), "failed": fails, "ms": c.ms}}), flush=True)
        c.close()
    finally:
        tp.stop_all()
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({"rows": rows, "failed": fails}, f, indent=1)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
