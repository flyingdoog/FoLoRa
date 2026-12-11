#!/bin/bash
# Put FoLoRa on a phone over adb (no root needed). Everything goes under $F (default /data/local/tmp/folora):
#   $F/env      the training environment: Ubuntu base (glibc, libstdc++), standalone CPython 3.12, pinned wheels
#   $F/lib      ggml libraries and the Hexagon skels; $F/bin npu-gemm-server; $F/supervise.sh, $F/train.sh
#   $F/code     train_lora.py, trainer/, cpu_ops/ (with lib/understudy_ops_arm.so)
#
# usage: bash tools/folora/scripts/phone_setup.sh <step> ...    steps: env npu code all
#   env   needs DL=<dir> holding
#           ubuntu-base-24.04.5-base-arm64.tar.gz            (cdimage.ubuntu.com/ubuntu-base/releases/24.04)
#           cpython-3.12.*-aarch64-unknown-linux-gnu-install_only_stripped.tar.gz   (astral-sh/python-build-standalone)
#           wheels/   aarch64 cp312 wheels of trainer/wheels.json, e.g.
#                     pip download --platform manylinux_2_28_aarch64 --python-version 3.12 --only-binary=:all: \
#                       --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple \
#                       -d wheels torch==2.12.1+cpu transformers==5.17.0 peft==0.21.0 accelerate==1.15.0
#   npu   needs NPU=<out dir of build_npu.sh>
#   code  needs the arm build of the fused ops (cpu_ops/lib/build.sh arm -> cpu_ops/lib/understudy_ops_arm.so)
# ANDROID_SERIAL selects the phone when several are connected.
set -e -o pipefail
export MSYS_NO_PATHCONV=1
H=$(cd "$(dirname "$0")/.." && pwd)
F=${F:-/data/local/tmp/folora}
a() { adb "$@" < /dev/null; }
for step in "$@"; do
  [ "$step" = all ] && set -- env npu code
done
for step in "$@"; do
  case $step in
  env)
    : "${DL:?set DL to the download directory}"
    a shell "mkdir -p $F/env/dl/wheels $F/env/home $F/env/tmp"
    a push "$DL"/ubuntu-base-*-base-arm64.tar.gz "$DL"/cpython-3.12.*-aarch64-unknown-linux-gnu-install_only_stripped.tar.gz $F/env/dl/
    a push "$DL/wheels/." $F/env/dl/wheels/
    a shell "cd $F/env && mkdir -p rootfs && (tar -xzf dl/ubuntu-base-*.tar.gz -C rootfs 2>&1 | tail -3 || true) && tar -xzf dl/cpython-3.12.*.tar.gz"
    a push "$H/trainer/py.sh" $F/env/py.sh
    a shell "chmod 755 $F/env/py.sh && FOLORA_ENV=$F/env $F/env/py.sh -m pip install --no-index --find-links $F/env/dl/wheels \
      --no-warn-script-location --disable-pip-version-check torch==2.12.1+cpu transformers==5.17.0 peft==0.21.0 accelerate==1.15.0"
    a shell "FOLORA_ENV=$F/env $F/env/py.sh -c 'import torch, transformers, peft; print(\"env ok: torch\", torch.__version__, \"transformers\", transformers.__version__, \"peft\", peft.__version__)'"
    a shell "rm -rf $F/env/dl"
    ;;
  npu)
    : "${NPU:?set NPU to the output directory of build_npu.sh}"
    a shell "mkdir -p $F/lib $F/bin"
    a push "$NPU/lib/." $F/lib/
    a push "$NPU/bin/npu-gemm-server" "$NPU/bin/test-backend-ops" $F/bin/
    a push "$H/server/supervise.sh" "$H/scripts/train.sh" $F/
    a shell "chmod 755 $F/bin/*"
    ;;
  code)
    so=$H/cpu_ops/lib/understudy_ops_arm.so
    [ -f "$so" ] || { echo "no $so: run cpu_ops/lib/build.sh arm first"; exit 1; }
    a shell "rm -rf $F/code && mkdir -p $F/code/trainer $F/code/cpu_ops/lib"
    a push "$H/train_lora.py" $F/code/
    a push "$H"/trainer/*.py $F/code/trainer/
    a push "$H"/cpu_ops/*_op.py $F/code/cpu_ops/
    a push "$so" $F/code/cpu_ops/lib/
    ;;
  *) echo "unknown step $step (env npu code all)"; exit 1 ;;
  esac
done
a shell "du -sh $F; df -h /data | tail -1"
