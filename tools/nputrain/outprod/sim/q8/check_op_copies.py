#!/usr/bin/env python3
# Checks the two copied kernels of the Q8_0 OUT_PROD op (htp/outprod-ops.c, nputrain N4) token for token:
#   outprod_q8_dequant_tile    == the loop body of the forward's dequantize_tiled_weight_to_fp16_task_q8_0
#                                 (hmx-mm-kernels-tiled.h) minus the per-tile pointer setup: the backward's fp16 W is the
#                                 forward's
#   outprod_tile_transpose_f16 == q8n_tile_transpose_f16 of q8-networks.h (generated and simulated at element level by
#                                 gen_networks.py; run_q8.sh / run_q8op.sh check that the header is current)
# usage: check_op_copies.py <hmx-mm-kernels-tiled.h> <outprod-ops.c> <q8-networks.h>
import re
import sys


def tokens(code):
    code = re.sub(r'//[^\n]*', '', code)
    return re.findall(r'[A-Za-z_][A-Za-z0-9_]*|\d+|\S', code)


def body_after(text, start_pat, open_from):
    if text.count(start_pat) != 1:
        raise SystemExit('expected exactly one "%s"' % start_pat)
    i = text.index(start_pat)
    j = text.index('{', i if open_from is None else text.index(open_from, i))
    depth = 0
    for k in range(j, len(text)):
        if text[k] == '{':
            depth += 1
        elif text[k] == '}':
            depth -= 1
            if depth == 0:
                return text[j + 1:k]
    raise SystemExit('unbalanced braces after ' + start_pat)


def same(name, a, b):
    ta, tb = tokens(a), tokens(b)
    if ta != tb:
        for n, (x, y) in enumerate(zip(ta, tb)):
            if x != y:
                print('%s differs at token %d: %r vs %r' % (name, n, x, y))
                break
        print('%s: lengths %d / %d' % (name, len(ta), len(tb)))
        return False
    print('  %s: %d tokens identical' % (name, len(ta)))
    return True


fwd, op, net = (open(p).read() for p in sys.argv[1:4])
loop = body_after(fwd, 'static void dequantize_tiled_weight_to_fp16_task_q8_0(', 'for (uint32_t t = start_tile')
loop = re.sub(r'\s*const uint8_t \* tile_src = [^;]*;', '', loop, count=1)
loop = re.sub(r'\s*__fp16 \* dst_ptr = [^;]*;', '', loop, count=1)
ok = same('outprod_q8_dequant_tile vs the forward Q8_0 tile dequant', loop,
          body_after(op, 'static inline void outprod_q8_dequant_tile(', None))
ok = same('outprod_tile_transpose_f16 vs q8n_tile_transpose_f16',
          body_after(net, 'static inline void q8n_tile_transpose_f16(', None),
          body_after(op, 'static inline void outprod_tile_transpose_f16(', None)) and ok
sys.exit(0 if ok else 1)
