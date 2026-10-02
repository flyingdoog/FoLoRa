#!/usr/bin/env python3
# Generator for the in-register 32x32 tile transposes of the Q8_0 OUT_PROD prototypes (nputrain N4).
# usage: python3 gen_networks.py q8-networks.h
#
# Each network is a list of pair stages over a set of HVX vectors. The script
#   1. simulates every stage at element level with the HVX semantics (vshuff/vdeal with Rt = -bytes, vshuffe/vshuffo .h,
#      vsxt .b, vunpack .b),
#   2. checks that the result is the wanted layout (every output vector found exactly once),
#   3. writes straight-line C (q8-networks.h).
# The hexagon-sim harness then checks the C against a C model bit for bit, so a wrong assumption here about an
# instruction's semantics shows up there.
#
# Labels: element W(r, c) with r = in index ("I" bits), c = out index ("O" bits) inside a 32 x 32 tile.
#   int8 source (Tandem repacked Q8_0 tile): byte cp*64 + 2*row + j holds W[out = row][in = 2cp + j]
#   fp16 source (forward dequant output):    halfword (r >> 1)*64 + 2c + (r & 1)   (r = in, c = out)
#   target (transposed tile):                halfword (c >> 1)*64 + 2r + (c & 1)
# The same fp16 transpose T also maps an HMX activation/output tile [row-pair][col][2] to [col-pair][row][2].
import sys


def vshuff(hi, lo, e):  # Vdd = vshuff(Vu = hi, Vv = lo, Rt = -e): interleave e-byte elements of lo and hi, lo first
    n = len(lo) // e
    out = []
    for k in range(n):
        out += lo[k * e:(k + 1) * e] + hi[k * e:(k + 1) * e]
    return out[:len(lo)], out[len(lo):]


def vdeal(hi, lo, e):  # Vdd = vdeal(Vu = hi, Vv = lo, Rt = -e): even e-byte elements of (lo:hi) to lo, odd ones to hi
    s = lo + hi
    n = len(s) // e
    ev = [x for k in range(0, n, 2) for x in s[k * e:(k + 1) * e]]
    od = [x for k in range(1, n, 2) for x in s[k * e:(k + 1) * e]]
    return ev, od


def vshuffe_h(u, v):  # Vd.h = vshuffe(Vu.h, Vv.h): word i = [Vv.h[2i], Vu.h[2i]]
    out = []
    for i in range(0, len(v), 4):
        out += v[i:i + 2] + u[i:i + 2]
    return out


def vshuffo_h(u, v):  # Vd.h = vshuffo(Vu.h, Vv.h): word i = [Vv.h[2i+1], Vu.h[2i+1]]
    out = []
    for i in range(0, len(v), 4):
        out += v[i + 2:i + 4] + u[i + 2:i + 4]
    return out


def vsxt_b(v):  # Vdd.h = vsxt(Vu.b): lo.h[i] = b[2i], hi.h[i] = b[2i+1] (sign-extended)
    lo, hi = [], []
    for i in range(0, len(v), 2):
        lo += [v[i], ('sx', v[i])]
        hi += [v[i + 1], ('sx', v[i + 1])]
    return lo, hi


def vunpack_b(v):  # Vdd.h = vunpack(Vu.b): lo.h[i] = b[i], hi.h[i] = b[64 + i]
    lo, hi = [], []
    for i in range(64):
        lo += [v[i], ('sx', v[i])]
    for i in range(64, 128):
        hi += [v[i], ('sx', v[i])]
    return lo, hi


class Net:
    """vectors: dict index -> byte-label list; index bit labels tracked by the caller"""

    def __init__(self, name, vecs, nbits):
        self.name = name
        self.v = vecs
        self.nbits = nbits
        self.code = []
        self.nperm = 0
        self.nalu = 0
        self.names = {j: 'v%d' % j for j in vecs}
        self.tmp = 0
        self.widened = []

    def var(self):
        self.tmp += 1
        return 't%d' % self.tmp

    def stage(self, op, bit, e=None):
        b = 1 << bit
        nv, nn = {}, {}
        for j in sorted(self.v):
            if j & b:
                continue
            lo, hi = self.v[j], self.v[j | b]
            a, c = self.names[j], self.names[j | b]
            x, y = self.var(), self.var()
            if op == 'SH':
                nv[j], nv[j | b] = vshuff(hi, lo, e)
                self.code.append('HVX_VectorPair p_%s = Q6_W_vshuff_VVR(%s, %s, -%d);' % (x, c, a, e))
                self.code.append('HVX_Vector %s = Q6_V_lo_W(p_%s), %s = Q6_V_hi_W(p_%s);' % (x, x, y, x))
                self.nperm += 1
            elif op == 'DL':
                nv[j], nv[j | b] = vdeal(hi, lo, e)
                self.code.append('HVX_VectorPair p_%s = Q6_W_vdeal_VVR(%s, %s, -%d);' % (x, c, a, e))
                self.code.append('HVX_Vector %s = Q6_V_lo_W(p_%s), %s = Q6_V_hi_W(p_%s);' % (x, x, y, x))
                self.nperm += 1
            elif op == 'EO':
                nv[j], nv[j | b] = vshuffe_h(hi, lo), vshuffo_h(hi, lo)
                self.code.append('HVX_Vector %s = Q6_Vh_vshuffe_VhVh(%s, %s), %s = Q6_Vh_vshuffo_VhVh(%s, %s);' %
                                 (x, c, a, y, c, a))
                self.nalu += 2
            else:
                raise SystemExit('bad op ' + op)
            nn[j], nn[j | b] = x, y
        self.v = nv
        self.names = nn

    def widen(self, op):  # int8 -> int16; the new top index bit is the lo/hi half
        b = 1 << self.nbits
        nv, nn = {}, {}
        for j in sorted(self.v):
            x, y = self.var(), self.var()
            if op == 'VSXT':
                nv[j], nv[j | b] = vsxt_b(self.v[j])
                self.code.append('HVX_VectorPair p_%s = Q6_Wh_vsxt_Vb(%s);' % (x, self.names[j]))
                self.nalu += 2
            else:
                nv[j], nv[j | b] = vunpack_b(self.v[j])
                self.code.append('HVX_VectorPair p_%s = Q6_Wh_vunpack_Vb(%s);' % (x, self.names[j]))
                self.nperm += 1
            self.code.append('HVX_Vector %s = Q6_V_lo_W(p_%s), %s = Q6_V_hi_W(p_%s);' % (x, x, y, x))
            nn[j], nn[j | b] = x, y
            self.widened += [x, y]
        self.v = nv
        self.names = nn
        self.nbits += 1


def run(net, labels, steps):
    for op, lab, e, newlab in steps:
        bit = [b for b, l in labels.items() if l == lab][0]
        net.stage(op, bit, e)
        labels[bit] = newlab
    return labels


def halfwords(vec):
    return [vec[2 * i] for i in range(len(vec) // 2)]


def fwd_pos(pos):  # source fp16 layout: pos = (r >> 1)*64 + 2c + (r & 1)
    v, k = divmod(pos, 64)
    c, rl = divmod(k, 2)
    return ('W', 2 * v + rl, c)


def tgt_pos(pos):  # target layout: pos = (c >> 1)*64 + 2r + (c & 1)
    v, k = divmod(pos, 64)
    r, cl = divmod(k, 2)
    return ('W', r, 2 * v + cl)


def fp16_source():
    vecs = {}
    for v in range(16):
        b = []
        for k in range(64):
            b += [fwd_pos(v * 64 + k), ('sx', fwd_pos(v * 64 + k))]
        vecs[v] = b
    return vecs


def int8_source():  # byte cp*64 + 2*row + j = W[out = row][in = 2cp + j]
    vecs = {}
    for v in range(8):
        b = []
        for a in range(128):
            cp, rem = divmod(v * 128 + a, 64)
            row, j = divmod(rem, 2)
            b.append(('W', 2 * cp + j, row))
        vecs[v] = b
    return vecs


def check(net, want):
    """every final vector must equal exactly one target vector (low bytes; the high bytes are the same elements)"""
    store = {}
    for j, vec in net.v.items():
        hw = halfwords(vec)
        hi = [vec[2 * i + 1] for i in range(len(vec) // 2)]
        found = [p for p in range(16) if all(hw[k] == want(p * 64 + k) for k in range(64))]
        if len(found) != 1:
            raise SystemExit('%s: vector %d matches %s; first elements %s' % (net.name, j, found, hw[:6]))
        if any(h != lo and h != ('sx', lo) for h, lo in zip(hi, hw)):
            raise SystemExit('%s: vector %d splits a halfword' % (net.name, j))
        store[j] = found[0]
    if sorted(store.values()) != list(range(16)):
        raise SystemExit('%s: outputs are not a permutation' % net.name)
    return store


def emit_transpose(net, store, f):
    f.write('// %s: %d permute-class ops (vshuff/vdeal), %d ALU ops (vshuffe/vshuffo)\n' % (net.name, net.nperm, net.nalu))
    f.write('static inline void q8n_tile_transpose_f16(HVX_Vector * d, const HVX_Vector * s) {\n')
    for j in range(16):
        f.write('    HVX_Vector v%d = s[%d];\n' % (j, j))
    for l in net.code:
        f.write('    ' + l + '\n')
    for j in sorted(store):
        f.write('    d[%d] = %s;\n' % (store[j], net.names[j]))
    f.write('}\n\n')


def emit_dequant(net, store, fn, scale_lines, f):
    widen_lines = 2 * 8  # the widening is the first 8 x 2 code lines
    f.write('// %s: %d permute-class ops incl. the scale vector (vshuff/vdeal/vunpack), %d ALU shuffle ops (vshuffe/o, vsxt)\n' %
            (net.name, net.nperm + 1, net.nalu))
    f.write('// Arithmetic per element as the forward helper: Vh -> Vhf, Vqf16 = vmpy(Vhf, scale), Vqf16 -> Vhf.\n')
    f.write('static inline void %s(__fp16 * restrict dst, const uint8_t * restrict src) {\n' % fn)
    for l in scale_lines:
        f.write('    ' + l + '\n')
    for j in range(8):
        f.write('    HVX_Vector v%d = hvx_vmem(src + %d * 128);\n' % (j, j))
    for i, l in enumerate(net.code):
        f.write('    ' + l + '\n')
        if i + 1 == widen_lines:
            for x in net.widened:
                f.write('    %s = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(%s), v_scale));\n' % (x, x))
    f.write('    HVX_Vector * d = (HVX_Vector *) dst;\n')
    for j in sorted(store):
        f.write('    d[%d] = %s;\n' % (store[j], net.names[j]))
    f.write('}\n\n')


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else 'q8-networks.h'
    f = open(path, 'w', newline='\n')
    f.write('// Generated by gen_networks.py (nputrain N4 prototypes): in-register 32x32 tile transposes. Do not edit.\n')
    f.write('// Element (r, c) at halfword (r>>1)*64 + 2c + (r&1) moves to halfword (c>>1)*64 + 2r + (c&1).\n')
    f.write('// Needs hvx-base.h (hvx_vmem) and the HVX intrinsics.\n\n')

    # T: fp16 tile transpose (formulation (b): dY tiles and HMX output tiles). Source vector index v = r >> 1:
    # index bit 0 = I1 .. bit 3 = I4; halfword address h5..h0 = (O4 O3 O2 O1 O0 I0).
    # Network from the bit-permutation search: SH(32B) EO SH(16B) DL(8B) DL(2B) DL(8B): 40 permutes + 16 ALU.
    T = Net('T fp16 tile transpose', fp16_source(), 4)
    run(T, {0: 'I1', 1: 'I2', 2: 'I3', 3: 'I4'},
        [('SH', 'I1', 32, 'O4'), ('EO', 'O4', None, 'I0'), ('SH', 'I0', 16, 'O3'), ('DL', 'I2', 8, 'O1'),
         ('DL', 'I3', 2, 'O4'), ('DL', 'I4', 8, 'O2')])
    emit_transpose(T, check(T, tgt_pos), f)

    # A1: the code-reading design: forward dequant (vunpack), then 4 x vshuff(-8) on the 16 x 16 dword matrix and the
    # mid-halfword swap vdeal(-4) + vshuff(-2). After vunpack: index bits 0..2 = I2 I3 I4 (int8 vector), bit 3 = I1.
    A1 = Net('A1 forward dequant + 4 x vshuff(-8) + vdeal(-4) + vshuff(-2)', int8_source(), 3)
    A1.widen('VUNPACK')
    run(A1, {0: 'I2', 1: 'I3', 2: 'I4', 3: 'I1'},
        [('SH', 'I4', 8, 'O4'), ('SH', 'I3', 8, 'O3'), ('SH', 'I2', 8, 'O2'), ('SH', 'I1', 8, 'O1'),
         ('DL', 'O1', 4, 'O0'), ('SH', 'O0', 2, 'O1')])
    emit_dequant(A1, check(A1, tgt_pos), 'q8n_dequant_tr_a1',
                 ['const HVX_Vector v_sc    = hvx_vmem(src + 1024);',
                  'const HVX_Vector v_scale = Q6_V_lo_W(Q6_W_vshuff_VVR(v_sc, v_sc, -2));  // [s0 s0 s1 s1 ...] as the forward'],
                 f)

    # A2: vsxt widening (even/odd bytes): index bits 0..2 = I2 I3 I4, bit 3 = I0; halfword h5 = I1, h4..h0 = out row,
    # so one scale vector [s0..s31 s0..s31] covers all 16 vectors; then 5 vshuff stages.
    A2 = Net('A2 vsxt + 5 vshuff stages', int8_source(), 3)
    A2.widen('VSXT')
    run(A2, {0: 'I2', 1: 'I3', 2: 'I4', 3: 'I0'},
        [('SH', 'I2', 4, 'I1'), ('SH', 'I3', 8, 'O4'), ('SH', 'I4', 16, 'O3'), ('SH', 'I0', 4, 'O2'),
         ('SH', 'I1', 8, 'O1')])
    emit_dequant(A2, check(A2, tgt_pos), 'q8n_dequant_tr_a2',
                 ['const HVX_Vector v_sc    = hvx_vmem(src + 1024);',
                  'const HVX_Vector v_scale = Q6_V_lo_W(Q6_W_vshuff_VVR(v_sc, v_sc, -64));  // [s0..s31 s0..s31]'],
                 f)
    f.close()
    print('T: %d permutes, %d ALU; A1: %d permutes + 1 scale, %d ALU; A2: %d permutes + 1 scale, %d ALU' %
          (T.nperm, T.nalu, A1.nperm, A1.nalu, A2.nperm, A2.nalu))


if __name__ == '__main__':
    main()
