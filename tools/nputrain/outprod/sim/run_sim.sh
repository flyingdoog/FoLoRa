#!/bin/bash
# hexagon-sim test of the OUT_PROD DSP code (nputrain N2/N3). Run in the build VM on the tree exported to
# ~/nputrain/tandem-src (research/nputrain/vm/sync_tandem.sh): this script, the harness and the DSP sources all come
# from that commit (tandem-src/.commit). Builds and runs in a work directory outside the tree.
# Compiles the real htp/outprod-ops.c and htp/dma-queue.c with the DSP library flags (minus -flto/-fpic), links a
# standalone simulator program, runs it on an 8 MB VTCM + HMX variant (v81nb_1: 8 threads, like the OnePlus 15;
# v79q_1: 6 threads, like the OnePlus 13T), then checks the dumped outputs against an fp64 reference (check.c).
# The simulator runs the worker-pool tasks and the HMX jobs one after the other (stubs in main.c): it checks values,
# thread splits and chunkings, not concurrency (that is the device test's GGML_HEXAGON_NHVX hash comparison).
# usage: [ARCHS="81 79"] [MODE=quick|full] [WORK=dir] bash ~/nputrain/tandem-src/tools/nputrain/outprod/sim/run_sim.sh
#        expected last lines per arch: "outprod-sim: 0 failures -> PASS" and "checked N cases, 0 failures -> PASS"
set -e
[ "$(hostname)" = aios-build ] || { echo "not the build VM"; exit 1; }
HERE=$(cd "$(dirname "$0")" && pwd)
T=$(ls -d ~/opt/hexagon/6.6.0.0/tools/HEXAGON_Tools/*)/Tools/bin
SRC=${SRC:-$HOME/nputrain/tandem-src}   # tree with the OUT_PROD sources
H=$SRC/ggml/src/ggml-hexagon
S=~/opt/hexagon/6.6.0.0
MODE=${MODE:-quick}
REV=$(cat $SRC/.commit 2>/dev/null || echo unknown)
WORK=${WORK:-$HOME/nputrain/outprod-sim-$REV}
mkdir -p $WORK && cp $HERE/main.c $HERE/tout.c $HERE/gen.h $HERE/check.c $WORK/ && cd $WORK
md5sum main.c tout.c gen.h check.c $H/htp/outprod-ops.c $H/htp/outprod-ops.h $H/htp/dma-queue.c | sed 's/^/  md5 /'
gcc -O2 -o check check.c -lm
for V in ${ARCHS:-81 79}; do
  if [ $V = 81 ]; then CORE=-mv81nb_1; NT=8; else CORE=-mv79q_1; NT=6; fi
  INC="-I$S/rtos/qurt/computev$V/include -I$S/rtos/qurt/computev$V/include/qurt -I$S/rtos/qurt/computev$V/include/posix \
       -I$H/../../include -I$H/../.. -I$H/.. -I$H -I$H/htp -I$WORK -isystem $S/incs -isystem $S/incs/stddef"
  FL="-DNDEBUG=1 -mcpu=v$V -mv$V -mhvx=v$V -mhmx -fvectorize -Wall -Werror -fno-zero-initialized-in-bss -G0 \
      -mllvm -enable-xqf-gen=true -O2"
  D=$WORK/v$V-$MODE; rm -rf $D; mkdir -p $D
  $T/hexagon-clang $FL $INC -Wno-unused-function -c tout.c -o $D/tout.o
  # harness: no auto-vectorization (with -fvectorize the hash fill loops give values that differ from the scalar
  # generator: data mismatch with check.c, see research/nputrain/outprod/sim/vec_repro.c); uint32_t is unsigned long
  $T/hexagon-clang $FL -fno-vectorize $INC -Wno-unused-function -Wno-format -c main.c -o $D/main.o
  $T/hexagon-clang $FL $INC -Wno-unused-function -c $H/htp/dma-queue.c -o $D/dmaq.o
  # 512 MB simulated heap (W of in_proj_qkv is 40 MB; the standalone default is smaller)
  $T/hexagon-clang -mv$V -G0 $D/main.o $D/tout.o $D/dmaq.o -o $D/outprod-sim -lhexagon -Wl,--unresolved-symbols=ignore-all \
      -Wl,--defsym=HEAP_SIZE=0x20000000
  echo "== v$V ($CORE, $NT threads, $MODE) source $REV"
  (cd $D && /usr/bin/time -f "sim wall %e s" $T/hexagon-sim $CORE --quiet outprod-sim -- $MODE $NT) || echo "sim exit $?"
  (cd $D && $WORK/check cases.txt) || echo "check exit $?"
done
