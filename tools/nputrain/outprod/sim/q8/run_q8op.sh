#!/bin/bash
# hexagon-sim test of the real Q8_0 OUT_PROD op (nputrain N4: op_out_prod with HTP_OUTPROD_KERNEL_HMX_Q8_0). Run in the
# build VM on the tree exported to ~/nputrain/tandem-src (research/nputrain/vm/sync_tandem.sh): this directory, ../gen.h
# and the DSP sources all come from that commit (tandem-src/.commit). Builds and runs in a work directory outside the tree.
# Compiles op_t.c (q8proto.c, which includes the real htp/outprod-ops.c, plus test wrappers) and htp/dma-queue.c with the
# DSP library flags (minus -flto/-fpic), links op_main.c, runs it on an 8 MB VTCM + HMX variant (v81nb_1: 8 threads, like
# the OnePlus 15; v79q_1: 6 threads, like the OnePlus 13T), then checks the dumped outputs with the native fp64 checker
# (check.c, exact q * d weights). Before that: q8-networks.h must match gen_networks.py, and the op's two copied kernels
# (per-tile dequant, tile transpose) must match the forward source and the generated network token for token.
# usage: [ARCHS="81 79"] [MODE=quick|full] [WORK=dir] bash ~/nputrain/tandem-src/tools/nputrain/outprod/sim/q8/run_q8op.sh
#        expected last lines per arch: "q8op: 0 failures -> PASS" and "checked N cases, 0 failures -> PASS"
set -e
[ "$(hostname)" = aios-build ] || { echo "not the build VM"; exit 1; }
HERE=$(cd "$(dirname "$0")" && pwd)
T=$(ls -d ~/opt/hexagon/6.6.0.0/tools/HEXAGON_Tools/*)/Tools/bin
SRC=${SRC:-$HOME/nputrain/tandem-src}
H=$SRC/ggml/src/ggml-hexagon
S=~/opt/hexagon/6.6.0.0
MODE=${MODE:-quick}
REV=$(cat $SRC/.commit 2>/dev/null || echo unknown)
WORK=${WORK:-$HOME/nputrain/q8op-$REV}
mkdir -p $WORK/q8 && cp $HERE/*.c $HERE/*.h $HERE/*.py $WORK/q8/ && cp $HERE/../gen.h $WORK/gen.h && cd $WORK/q8
python3 gen_networks.py q8-networks.gen.h >/dev/null && cmp -s q8-networks.h q8-networks.gen.h \
    && echo "  q8-networks.h matches gen_networks.py" || { echo "q8-networks.h is stale"; exit 1; }
python3 check_fwd_copy.py $H/htp/hmx-mm-kernels-tiled.h q8-kernels.h
python3 check_op_copies.py $H/htp/hmx-mm-kernels-tiled.h $H/htp/outprod-ops.c q8-networks.h
md5sum op_main.c op_t.c q8proto.c q8-kernels.h q8-networks.h q8-plan.h gen-q8.h check.c ../gen.h $H/htp/outprod-ops.c \
    $H/htp/outprod-ops.h $H/htp/hmx-mm-kernels-tiled.h $H/htp/dma-queue.c | sed 's/^/  md5 /'
gcc -O2 -o check check.c -lm
for V in ${ARCHS:-81 79}; do
  if [ $V = 81 ]; then CORE=-mv81nb_1; NT=8; else CORE=-mv79q_1; NT=6; fi
  INC="-I$S/rtos/qurt/computev$V/include -I$S/rtos/qurt/computev$V/include/qurt -I$S/rtos/qurt/computev$V/include/posix \
       -I$H/../../include -I$H/../.. -I$H/.. -I$H -I$H/htp -I$WORK/q8 -isystem $S/incs -isystem $S/incs/stddef"
  FL="-DNDEBUG=1 -mcpu=v$V -mv$V -mhvx=v$V -mhmx -fvectorize -Wall -Werror -fno-zero-initialized-in-bss -G0 \
      -mllvm -enable-xqf-gen=true -O2"
  D=$WORK/q8/op-v$V-$MODE; rm -rf $D; mkdir -p $D
  $T/hexagon-clang $FL $INC -Wno-unused-function -c op_t.c -o $D/op_t.o
  # harness without auto-vectorization (the hash fill loops, as ../run_sim.sh)
  $T/hexagon-clang $FL -fno-vectorize $INC -Wno-unused-function -Wno-format -c op_main.c -o $D/op_main.o
  $T/hexagon-clang $FL $INC -Wno-unused-function -c $H/htp/dma-queue.c -o $D/dmaq.o
  $T/hexagon-clang -mv$V -G0 $D/op_main.o $D/op_t.o $D/dmaq.o -o $D/q8op -lhexagon -Wl,--unresolved-symbols=ignore-all \
      -Wl,--defsym=HEAP_SIZE=0x20000000
  echo "== v$V ($CORE, $NT threads, $MODE) source $REV"
  (cd $D && /usr/bin/time -f "sim wall %e s" $T/hexagon-sim $CORE --quiet q8op -- $MODE $NT) || echo "sim exit $?"
  (cd $D && $WORK/q8/check cases.txt) || echo "check exit $?"
done
