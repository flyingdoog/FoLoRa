#!/bin/bash
# Build the fused CPU ops (understudy_ops_{x86,arm}.so) that the trainer loads with --fused-gdn, --fused-lora and
# --fused-head.
#  x86: against an installed torch 2.12.1, for the tests (test_*_op.py);
#  arm: for the phone (aarch64 glibc, torch 2.12.1+cpu wheel) with the cross g++-12. The stable-ABI headers are the same
#       on both platforms, so the x86 torch's include tree is used. The library is linked against a stub
#       libtorch_cpu.so that only carries the soname and the C-shim symbol names the library calls; on the phone the
#       real libtorch_cpu.so, already loaded by `import torch`, provides them.
# TORCH_DIR: the torch package directory (default: the one `python3 -c "import torch"` finds).
# Sources: understudy_ops.cpp (C2: axpb, nthreads; namespace understudy), gdn_op.cpp (C3: the fused Gated DeltaNet
# op, namespace nputrain; kernels in gdn_kernels.h), lora_op.cpp (N6a: the fused LoRA branch, a fragment of
# namespace nputrain; LORA_FUSED.md), mlp_op.cpp (N6d: SwiGLU, RMSNorm and the residual add + norm, a fragment of
# namespace nputrain; MLP_FUSED.md) and head_op.cpp (N6c, below). gdn_op.cpp is compiled with -ffp-contract=off (every
# fused multiply-add is explicit; the x86 and arm builds then compute the same numbers), the arm
# object also with -fno-schedule-insns (GCC 12's pre-RA scheduler spills the kernels' accumulators).
# lora_op.cpp and mlp_op.cpp are also compiled with -ffp-contract=off for the same reason (their multiply-adds are
# explicit as well: no speed lost). The compile lines of the first three are those of the N6a build (their objects are
# byte-identical). head_op.cpp (N6c: the vocabulary head's forward and input gradient, a fragment of namespace
# nputrain; HEAD_FUSED.md) is compiled with -ffp-contract=off as well (explicit fma; its BFMMLA emulation needs exact
# double arithmetic), its arm object alone with +bf16 for BFMMLA (vbfmmlaq_f32; the kernel that uses it runs only where
# the CPU reports HWCAP2_BF16) and -fno-schedule-insns (as gdn_op: without it GCC adds register moves to the BFMMLA
# loops). The compile lines of the other four files are unchanged (their objects are byte-identical to N6d's).
# usage: bash build.sh [x86|arm|both]
set -e
cd "$(dirname "$0")"
X86=${TORCH_DIR:-$(python3 -c "import os, torch; print(os.path.dirname(torch.__file__))")}
FLAGS="-O3 -std=c++17 -fPIC -fvisibility=hidden -Wall"
GDN="-ffp-contract=off"
LORA="-ffp-contract=off"
MLP="-ffp-contract=off"
HEAD="-ffp-contract=off"
what=${1:-both}
mkdir -p obj
if [ $what != arm ]; then
  g++ $FLAGS -I$X86/include -c understudy_ops.cpp -o obj/understudy_ops_x86.o
  g++ $FLAGS $GDN -march=native -I$X86/include -c gdn_op.cpp -o obj/gdn_op_x86.o
  g++ $FLAGS $LORA -march=native -I$X86/include -c lora_op.cpp -o obj/lora_op_x86.o
  g++ $FLAGS $MLP -march=native -I$X86/include -c mlp_op.cpp -o obj/mlp_op_x86.o
  g++ $FLAGS $HEAD -march=native -I$X86/include -c head_op.cpp -o obj/head_op_x86.o
  g++ -shared -o understudy_ops_x86.so obj/understudy_ops_x86.o obj/gdn_op_x86.o obj/lora_op_x86.o obj/mlp_op_x86.o \
    obj/head_op_x86.o -L$X86/lib -ltorch_cpu -lc10 -Wl,-rpath,$X86/lib
  echo built understudy_ops_x86.so
fi
if [ $what != x86 ]; then
  CXX=aarch64-linux-gnu-g++-12
  ARCH="-march=armv8.2-a+fp16+dotprod"
  $CXX $FLAGS $ARCH -I$X86/include -c understudy_ops.cpp -o obj/understudy_ops_arm.o
  $CXX $FLAGS $GDN -fno-schedule-insns $ARCH -I$X86/include -c gdn_op.cpp -o obj/gdn_op_arm.o
  $CXX $FLAGS $LORA $ARCH -I$X86/include -c lora_op.cpp -o obj/lora_op_arm.o
  $CXX $FLAGS $MLP $ARCH -I$X86/include -c mlp_op.cpp -o obj/mlp_op_arm.o
  $CXX $FLAGS $HEAD -fno-schedule-insns $ARCH+bf16 -I$X86/include -c head_op.cpp -o obj/head_op_arm.o
  mkdir -p stub
  aarch64-linux-gnu-nm -u obj/understudy_ops_arm.o obj/gdn_op_arm.o obj/lora_op_arm.o obj/mlp_op_arm.o \
    obj/head_op_arm.o | awk '{print $NF}' | grep -E "^(aoti_torch_|torch_)" | sort -u > stub/symbols.txt
  awk '{print "void " $1 "(void) {}"}' stub/symbols.txt > stub/stub.c
  aarch64-linux-gnu-gcc-12 -shared -fPIC -Wl,-soname,libtorch_cpu.so -o stub/libtorch_cpu.so stub/stub.c
  $CXX -shared -o understudy_ops_arm.so obj/understudy_ops_arm.o obj/gdn_op_arm.o obj/lora_op_arm.o \
    obj/mlp_op_arm.o obj/head_op_arm.o -Lstub -Wl,--no-as-needed -ltorch_cpu -Wl,--as-needed
  echo "stub symbols: $(wc -l < stub/symbols.txt)"
  aarch64-linux-gnu-readelf -d understudy_ops_arm.so | grep -E "NEEDED|SONAME"
  aarch64-linux-gnu-objdump -T understudy_ops_arm.so | grep -oE "GLIBC(XX)?_[0-9.]+|CXXABI_[0-9.]+" | sort -uV | tail -6
  echo built understudy_ops_arm.so
fi
md5sum understudy_ops_*.so 2>/dev/null || true
