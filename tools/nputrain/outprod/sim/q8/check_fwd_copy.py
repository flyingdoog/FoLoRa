#!/usr/bin/env python3
# Checks that q8k_dequant_fwd (q8-kernels.h) is the forward Q8_0 tile dequant: the loop body of
# dequantize_tiled_weight_to_fp16_task_q8_0 (hmx-mm-kernels-tiled.h) token for token, minus the per-tile pointer setup.
# usage: check_fwd_copy.py <hmx-mm-kernels-tiled.h> <q8-kernels.h>
import re
import sys


def tokens(code):
    code = re.sub(r'//[^\n]*', '', code)
    return re.findall(r'[A-Za-z_][A-Za-z0-9_]*|\d+|\S', code)


def body_after(text, start_pat, open_from):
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


fwd = open(sys.argv[1]).read()
mine = open(sys.argv[2]).read()
# forward: the for-loop body, without the two pointer lines (tile_src, dst_ptr)
loop = body_after(fwd, 'static void dequantize_tiled_weight_to_fp16_task_q8_0(', 'for (uint32_t t = start_tile')
loop = re.sub(r'\s*const uint8_t \* tile_src = [^;]*;', '', loop, count=1)
loop = re.sub(r'\s*__fp16 \* dst_ptr = [^;]*;', '', loop, count=1)
copy = body_after(mine, 'static inline void q8k_dequant_fwd(', None)
a, b = tokens(loop), tokens(copy)
if a != b:
    for n, (x, y) in enumerate(zip(a, b)):
        if x != y:
            print('forward dequant copy differs at token %d: %r vs %r' % (n, x, y))
            break
    print('lengths %d / %d' % (len(a), len(b)))
    sys.exit(1)
print('  q8k_dequant_fwd is the forward Q8_0 tile dequant (%d tokens identical)' % len(a))
