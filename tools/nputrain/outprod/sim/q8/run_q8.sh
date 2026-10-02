#!/bin/bash
# hexagon-sim runs of the Q8_0 OUT_PROD prototypes (nputrain N4). Run in the build VM on the tree exported to
# ~/nputrain/tandem-src (research/nputrain/vm/sync_tandem.sh): this directory, ../gen.h and the DSP sources all come from
# that commit (tandem-src/.commit). Builds and runs in a work directory outside the tree.
#   MODE=quick|full : functional simulator (HMX on): network, dequant and one-hot bit tests, whole-op prototypes (a1, a2,
#                     b) on real shapes, then the native fp64 checker (check.c) on the dumped outputs
#   MODE=timing     : hexagon-sim --timing (HVX/DMA timing model; HMX is not modelled there): cycles per 32x32 tile
# usage: [ARCHS="81 79"] [MODE=quick|full|timing] [WORK=dir] bash ~/nputrain/tandem-src/tools/nputrain/outprod/sim/q8/run_q8.sh
#        expected last lines per arch: "q8sim: 0 failures -> PASS" and "checked N cases, 0 failures -> PASS"
set -e
[ "$(hostname)" = aios-build ] || { echo "not the build VM"; exit 1; }
HERE=$(cd "$(dirname "$0")" && pwd)
T=$(ls -d ~/opt/hexagon/6.6.0.0/tools/HEXAGON_Tools/*)/Tools/bin
SRC=${SRC:-$HOME/nputrain/tandem-src}
H=$SRC/ggml/src/ggml-hexagon
S=~/opt/hexagon/6.6.0.0
MODE=${MODE:-quick}
REV=$(cat $SRC/.commit 2>/dev/null || echo unknown)
WORK=${WORK:-$HOME/nputrain/q8sim-$REV}
mkdir -p $WORK/q8 && cp $HERE/*.c $HERE/*.h $HERE/*.py $WORK/q8/ && cp $HERE/../gen.h $WORK/gen.h && cd $WORK/q8
# the generated networks must match the generator, and the forward dequant copy must match the forward source
python3 gen_networks.py q8-networks.gen.h >/dev/null && cmp -s q8-networks.h q8-networks.gen.h \
    && echo "  q8-networks.h matches gen_networks.py" || { echo "q8-networks.h is stale"; exit 1; }
python3 check_fwd_copy.py $H/htp/hmx-mm-kernels-tiled.h q8-kernels.h
md5sum main.c q8proto.c q8-kernels.h q8-networks.h q8-plan.h gen-q8.h check.c ../gen.h $H/htp/outprod-ops.c \
    $H/htp/outprod-ops.h $H/htp/hmx-mm-kernels-tiled.h $H/htp/dma-queue.c | sed 's/^/  md5 /'
gcc -O2 -o check check.c -lm
for V in ${ARCHS:-81 79}; do
  if [ $V = 81 ]; then CORE=-mv81nb_1; NT=8; else CORE=-mv79q_1; NT=6; fi
  INC="-I$S/rtos/qurt/computev$V/include -I$S/rtos/qurt/computev$V/include/qurt -I$S/rtos/qurt/computev$V/include/posix \
       -I$H/../../include -I$H/../.. -I$H/.. -I$H -I$H/htp -I$WORK/q8 -isystem $S/incs -isystem $S/incs/stddef"
  FL="-DNDEBUG=1 -mcpu=v$V -mv$V -mhvx=v$V -mhmx -fvectorize -Wall -Werror -fno-zero-initialized-in-bss -G0 \
      -mllvm -enable-xqf-gen=true -O2"
  D=$WORK/q8/v$V-$MODE; rm -rf $D; mkdir -p $D
  $T/hexagon-clang $FL $INC -Wno-unused-function -c q8proto.c -o $D/q8proto.o
  # harness without auto-vectorization (the hash fill loops, as ../run_sim.sh)
  $T/hexagon-clang $FL -fno-vectorize $INC -Wno-unused-function -Wno-format -c main.c -o $D/main.o
  $T/hexagon-clang $FL $INC -Wno-unused-function -c $H/htp/dma-queue.c -o $D/dmaq.o
  $T/hexagon-clang -mv$V -G0 $D/main.o $D/q8proto.o $D/dmaq.o -o $D/q8sim -lhexagon -Wl,--unresolved-symbols=ignore-all \
      -Wl,--defsym=HEAP_SIZE=0x20000000
  echo "== v$V ($CORE, $NT threads, $MODE) source $REV"
  if [ $MODE = timing ]; then
    (cd $D && timeout 1800 $T/hexagon-sim $CORE --timing --quiet q8sim -- timing $NT) || echo "sim exit $?"
  else
    (cd $D && /usr/bin/time -f "sim wall %e s" $T/hexagon-sim $CORE --quiet q8sim -- $MODE $NT) || echo "sim exit $?"
    (cd $D && $WORK/q8/check cases.txt) || echo "check exit $?"
  fi
done
