#!/bin/bash
# Build outprod-bench in the build VM from the tree exported to ~/nputrain/tandem-src (the clone's committed HEAD, see
# research/nputrain/vm/sync_tandem.sh), against that tree's libraries: the bench source, the OUT_PROD header and the
# libraries it links all come from one commit (tandem-src/.commit), which is compiled in (bench_rev in its first JSON
# line). Called by research/nputrain/vm/build_tandem.sh for every package; the source is shipped in <out>/src.
# The bench links libggml, libggml-base and libggml-cpu by SONAME (resolved on the phone from <out>/lib) and uses the
# static C++ runtime like the ggml libraries (no libc++_shared.so dependency).
# usage (in the VM): bash ~/nputrain/tandem-src/tools/nputrain/outprod/build_bench.sh <out-dir> [build-dir]
set -e
[ "$(hostname)" = aios-build ] || { echo "not the build VM"; exit 1; }
O=${1:?out dir}
S=~/nputrain/tandem-src
B=$S/${2:-build}/bin
REV=$(cat $S/.commit 2>/dev/null || echo unknown)
NDK=~/opt/android-ndk-r28b/toolchains/llvm/prebuilt/linux-x86_64/bin
mkdir -p $O/bin $O/src
$NDK/aarch64-linux-android34-clang++ -O2 -std=c++17 -static-libstdc++ -Wall -Wno-unused-function \
    -DOUTPROD_BENCH_REV="\"$REV\"" -I$S/ggml/include -I$S/ggml/src/ggml-hexagon/htp \
    $S/tools/nputrain/outprod/outprod-bench.cpp -o $O/bin/outprod-bench -L$B -lggml -lggml-base -lggml-cpu
cp $S/tools/nputrain/outprod/outprod-bench.cpp $O/src/
$NDK/llvm-readelf -d $O/bin/outprod-bench | grep NEEDED | sed 's/^/  /'
