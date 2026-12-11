// understudy_ops: CPU kernels for the phone's LoRA training step (research/nputrain/PLAN_FULL.md, track 2), built
// against PyTorch's stable ABI (the C shim in libtorch_cpu), so the library does not depend on libtorch's C++ ABI or
// on the build toolchain's libstdc++ matching the wheel's. Ops run on torch's own thread pool (stable parallel_for).
// This first version only proves the toolchain (C2): an elementwise op and the pool's thread count.
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>

using torch::stable::Tensor;

// y = a * x + b over a float32 tensor, split across torch's threads.
Tensor axpb(Tensor x, double a, double b) {
  STD_TORCH_CHECK(x.scalar_type() == torch::headeronly::ScalarType::Float, "axpb: float32 only");
  Tensor xc = torch::stable::contiguous(x);
  Tensor y = torch::stable::empty_like(xc);
  const float* px = xc.const_data_ptr<float>();
  float* py = y.mutable_data_ptr<float>();
  const float fa = static_cast<float>(a), fb = static_cast<float>(b);
  torch::stable::parallel_for(0, xc.numel(), 1 << 14, [&](int64_t s, int64_t e) {
    for (int64_t i = s; i < e; ++i) py[i] = fa * px[i] + fb;
  });
  return y;
}

// Number of threads in torch's intra-op pool (the tensor argument only routes the call to the CPU kernel).
int64_t nthreads(Tensor x) {
  (void) x;
  return static_cast<int64_t>(torch::stable::get_num_threads());
}

STABLE_TORCH_LIBRARY(understudy, m) {
  m.def("axpb(Tensor x, float a, float b) -> Tensor");
  m.def("nthreads(Tensor x) -> int");
}

STABLE_TORCH_LIBRARY_IMPL(understudy, CPU, m) {
  m.impl("axpb", TORCH_BOX(&axpb));
  m.impl("nthreads", TORCH_BOX(&nthreads));
}
