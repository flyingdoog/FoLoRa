"""C2 check: load understudy_ops (x86 or the phone's aarch64 build) into torch and run its ops.
usage: python test_load.py <path to understudy_ops_*.so>"""
import sys
import time

import torch

torch.ops.load_library(sys.argv[1])
x = torch.randn(1 << 22)
y = torch.ops.understudy.axpb(x, 2.0, 1.0)
assert torch.equal(y, 2.0 * x + 1.0), "axpb mismatch"
t0 = time.perf_counter()
for _ in range(20):
    torch.ops.understudy.axpb(x, 2.0, 1.0)
dt = (time.perf_counter() - t0) / 20
n = torch.ops.understudy.nthreads(x)
print(f"understudy_ops OK: torch {torch.__version__}, pool threads {n} (torch.get_num_threads {torch.get_num_threads()}), "
      f"axpb 4M floats {dt * 1e3:.2f} ms ({8 * x.numel() / dt / 1e9:.1f} GB/s)")
