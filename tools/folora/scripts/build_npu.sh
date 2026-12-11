#!/bin/bash
# Build FoLoRa's NPU side on an x86_64 Linux host: the ggml libraries with the Hexagon backend (including the OUT_PROD
# kernels for the input gradient) and the v79 / v81 skels from this tree, then npu-gemm-server against them.
#
# Needs: Android NDK r28b and Hexagon SDK 6.6.0.0 (from Qualcomm's developer site), cmake, ninja, python3.
#   export ANDROID_NDK_ROOT=/path/to/android-ndk-r28b HEXAGON_SDK_ROOT=/path/to/hexagon/6.6.0.0
#   bash tools/folora/scripts/build_npu.sh [out dir, default build-folora]
# Output: <out>/lib (libggml*.so, libggml-htp-v79.so, libggml-htp-v81.so), <out>/bin (npu-gemm-server,
# test-backend-ops), <out>/BUILD.txt (md5 of every file).
set -e
: "${ANDROID_NDK_ROOT:?set ANDROID_NDK_ROOT}" "${HEXAGON_SDK_ROOT:?set HEXAGON_SDK_ROOT}"
export HEXAGON_TOOLS_ROOT=${HEXAGON_TOOLS_ROOT:-$(ls -d "$HEXAGON_SDK_ROOT"/tools/HEXAGON_Tools/* | head -1)}
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
O=$(mkdir -p "${1:-$ROOT/build-folora}" && cd "${1:-$ROOT/build-folora}" && pwd)
B=$O/cmake
cd "$ROOT"
cp -n docs/backend/snapdragon/CMakeUserPresets.json . 2>/dev/null || true
[ -f "$B/CMakeCache.txt" ] || cmake --preset arm64-android-snapdragon-release -B "$B" -G Ninja -DGGML_OPENCL=OFF \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=ON
cmake --build "$B" -j"$(nproc)" --target ggml-hexagon htp-v79 htp-v81 test-backend-ops
mkdir -p "$O/lib" "$O/bin"
cp "$B"/bin/*.so "$O/lib/"
cp "$B"/ggml/src/ggml-hexagon/libggml-htp-v79.so "$B"/ggml/src/ggml-hexagon/libggml-htp-v81.so "$O/lib/"
cp "$B/bin/test-backend-ops" "$O/bin/"

# npu-gemm-server: NDK clang, API 34, static C++ runtime; resolves libggml* by SONAME through LD_LIBRARY_PATH
CXX=$ANDROID_NDK_ROOT/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android34-clang++
$CXX -O3 -std=c++17 -static-libstdc++ -Wall -Wextra -Wno-unused-parameter \
  -I"$ROOT/ggml/include" -I"$ROOT/vendor" tools/folora/server/npu-gemm-server.cpp -o "$O/bin/npu-gemm-server" \
  -L"$O/lib" -lggml -lggml-base -lggml-cpu

(cd "$O" && md5sum lib/* bin/* > BUILD.txt && echo "source $(git -C "$ROOT" rev-parse --short HEAD) built $(date -u +%FT%TZ)" >> BUILD.txt)
cat "$O/BUILD.txt"
