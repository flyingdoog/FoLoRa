#!/usr/bin/env python3
# Search for cheap HVX shuffle networks that transpose a 32x32 tile (nputrain N4 prototypes; the networks found here are
# written out and verified by gen_networks.py, then checked bit for bit on hexagon-sim). Runs in seconds.
#
# Model: a set of HVX vectors whose index bits and in-vector address bits carry the element coordinates. Labels I4..I0
# (in index r) and O4..O0 (out index c). A pair stage over all vector pairs that differ in one vector bit vx:
#   SH(s, vx) vshuff with 2^s-byte elements: rotates (vx, a_top .. a_s) one way   cost 1 permute per pair
#   DL(s, vx) vdeal: the inverse rotation                                         cost 1 permute per pair
#   EO(vx)    vshuffe + vshuffo (.h): swaps vx with halfword address bit h0        cost 2 ALU ops per pair
# int8 domain (8 vectors, byte address a6..a0) as in Tandem's repacked Q8_0 tile, then a widening to int16:
#   VUNPACK (new vector bit = a6, 1 permute per vector), VSXT (new vector bit = a0, 2 ALU per vector);
#   the scale multiply (lane-wise) may sit at any fp16 point and costs one permute per distinct scale vector
#   (2^(number of O bits among the vector bits)).
# cost = permutes + ALU_W * ALU ops (permutes issue on one slot per packet; ALU shuffles on several).
# Searches:
#   fp16: forward-dequant tile [r-pair][c][2] -> [c-pair][r][2] (formulation (b): dY and output tiles)
#   q8:   repacked int8 tile -> transposed dequantized fp16 tile (formulation (a))
import heapq

ALU_W = 0.25


def rot(seg, vx, up):
    return (seg[0], seg[1:] + [vx]) if up else (seg[-1], [vx] + seg[:-1])


def ops16(vec, h, mul, n_halfword_bits=6):
    for vx in vec:
        rest = vec - {vx}
        for s in range(1, 7):
            k = n_halfword_bits - (s - 1)
            for name, up in (('SH', True), ('DL', False)):
                nv, nseg = rot(list(h[:k]), vx, up)
                yield (name, 2 ** s, vx), 8, 0, ('f16', frozenset(rest | {nv}), tuple(nseg) + h[k:], mul)
        nh = list(h)
        nv, nh[5] = nh[5], vx
        yield ('EO', vx), 0, 16, ('f16', frozenset(rest | {nv}), tuple(nh), mul)
    if mul == 0:
        npat = 2 ** sum(1 for b in vec if b.startswith('O'))
        yield ('MUL', npat), npat, 0, ('f16', vec, h, 1)


def ops8(vec, a):
    for vx in vec:
        rest = vec - {vx}
        for s in range(0, 7):
            k = 7 - s
            for name, up in (('SH8', True), ('DL8', False)):
                nv, nseg = rot(list(a[:k]), vx, up)
                yield (name, 2 ** s, vx), 4, 0, ('i8', frozenset(rest | {nv}), tuple(nseg) + a[k:], 0)
        for name, pos in (('EOb', 6), ('EOh8', 5)):
            na = list(a)
            nv, na[pos] = na[pos], vx
            yield (name, vx), 0, 8, ('i8', frozenset(rest | {nv}), tuple(na), 0)
    yield ('VUNPACK',), 8, 0, ('f16', frozenset(vec | {a[0]}), tuple(a[1:]), 0)
    yield ('VSXT',), 0, 16, ('f16', frozenset(vec | {a[6]}), tuple(a[:6]), 0)


def nexts(st):
    dom, vec, a, mul = st
    return ops8(vec, a) if dom == 'i8' else ops16(vec, a, mul)


def dijkstra(start, goal):
    dist, prev = {start: 0.0}, {}
    pq = [(0.0, 0, 0, 0, start)]
    tie = 0
    while pq:
        c, p, al, _, st = heapq.heappop(pq)
        if c > dist.get(st, float('inf')):
            continue  # stale entry
        if st == goal:
            path, s = [], st
            while s in prev:
                s, op = prev[s]
                path.append(op)
            return c, p, al, path[::-1], len(dist)
        for op, dp, da, ns in nexts(st):
            nc = c + dp + ALU_W * da
            if nc < dist.get(ns, float('inf')):
                dist[ns] = nc
                prev[ns] = (st, op)
                tie += 1
                heapq.heappush(pq, (nc, p + dp, al + da, tie, ns))
    return None


def show(name, res):
    c, p, al, path, n = res
    print('%s: cost %.1f = %d permutes + %d ALU ops (%d states)' % (name, c, p, al, n))
    print('   ' + ' '.join('%s%s' % (o[0], o[1:]) for o in path))


if __name__ == '__main__':
    # fp16 tile: vector index = r >> 1 (I4..I1), halfword address = (c4..c0, r0) = (O4 O3 O2 O1 O0 I0)
    src16 = ('f16', frozenset(['I4', 'I3', 'I2', 'I1']), ('O4', 'O3', 'O2', 'O1', 'O0', 'I0'), 1)
    tgt16 = ('f16', frozenset(['O4', 'O3', 'O2', 'O1']), ('I4', 'I3', 'I2', 'I1', 'I0', 'O0'), 1)
    show('fp16 tile transpose (b)', dijkstra(src16, tgt16))
    # int8 repacked tile: vector index = byte >> 7 = (cp >> 1) = (I4 I3 I2), byte address = (cp0, row4..row0, j)
    src8 = ('i8', frozenset(['I4', 'I3', 'I2']), ('I1', 'O4', 'O3', 'O2', 'O1', 'O0', 'I0'), 0)
    tgt8 = ('f16', frozenset(['O4', 'O3', 'O2', 'O1']), ('I4', 'I3', 'I2', 'I1', 'I0', 'O0'), 1)
    fwd8 = ('f16', frozenset(['I4', 'I3', 'I2', 'I1']), ('O4', 'O3', 'O2', 'O1', 'O0', 'I0'), 1)
    show('Q8_0 transposing dequant (a)', dijkstra(src8, tgt8))
    show('Q8_0 forward dequant (sanity: vunpack + 1 scale vector)', dijkstra(src8, fwd8))
