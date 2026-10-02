// outprod-bench (nputrain milestones N2-N4): device test of the Hexagon OUT_PROD op, the frozen-weight input gradient of
// LoRA training, dX = ggml_out_prod(W, ggml_transpose(dY)), exactly as the training server will build it:
//   W  [in, out] F16 (GDN shapes) or Q8_0 (MLP and attention shapes; repacked into tiles by the upload) in a
//      WEIGHTS-usage buffer (usage set before the upload, as npu-gemm-server does)
//   dY [out, M]  F32 in an activation buffer; dYt = ggml_transpose(dY) bound with ggml_backend_view_init
//   dX [in, M]   F32 in the same activation buffer
// Built with the libraries of the same tree (tools/nputrain/outprod/build_bench.sh; the VM's build_tandem.sh builds it
// into out-<tag>/bin and ships this source in out-<tag>/src). For each shape and token count it reports (JSON lines):
//   the plan the backend runs (queried from the host library: ggml_backend_hexagon_out_prod_plan), or why it rejects
//   time per call (host->device copy, compute, device->host copy; best and median of -r runs) and TFLOPS
//   accuracy vs an fp64 reference of the fp32 inputs on token rows covering every 32-row tile (all rows with
//   --full-ref; Q8_0: on the exact dequantized weights q * d), optionally also vs the ggml CPU backend running the same
//   graph (--cpu): NMSE, worst per-row NMSE, max error / row max
//   dx_hash (FNV-1a 64 of dX) and hkey: runs with other thread counts (GGML_HEXAGON_NHVX) and the same K split
//   (--ks) must print the same hash for the same hkey (the simulator shows the bits do not depend on threads or chunks)
//   repeatability: every timed call (dX poisoned with NaN before each) bit-identical to the first; again after an
//   interleaved forward MUL_MAT on the same W; and the error after rewriting dY in place (stale-cache class)
// Every graph_compute status is checked. An unsupported GDN shape is a failure (--allow-unsupported: report only).
// --negative: per shape, graphs the backend must reject without crashing or poisoning the session (transposed view
//   without view_init, dX overlapping dY, dX in a WEIGHTS-usage buffer; Q8_0: W not in the repacked tile layout: uploaded
//   to a plain buffer, uploaded to the device's HOST buffer type with WEIGHTS usage (llama.cpp's CPU-side weights; that
//   buffer's upload does not repack), a view of W, or a W computed in the graph (plan and supports_op only); these four
//   must be rejected at supports_op already), each followed by the normal call, which must still give the same bits.
// --onehot (instead of the timed runs): dY rows one-hot at out indices o_t (tile edges and random), so dX row t is the
//   backend's fp16 view of W row o_t; it must equal, bit for bit (value; +0 == -0), what the forward MUL_MAT returns
//   for the same W buffer with one-hot activations (y[j][o] = W[o][i0 + j], all in columns in blocks of 256). For Q8_0
//   this shows that the backward dequantizes exactly as the forward; also counts the weights whose fp16 view is not
//   the IEEE fp16 rounding of q * d (information). Q8_0 W rows o % 8 == 5 are scaled by 2^-12 before quantization, so
//   their block scales and all their q * d are fp16 subnormals; and a second pass uses the one-hot value 2^-15 (an fp16
//   subnormal) instead of 1 in dY and in the forward's activations: formulation (b) moves W from the HMX weight operand
//   (forward) to the activation operand (backward) and dY the other way, so subnormals must be treated alike on both.
// Probe mode (--probe): GGML_HEXAGON_OUTPROD_PROBE=<mode>,<nc>,<ksplit> (+ GGML_HEXAGON_OUTPROD_PROBE_ALLOW=1) per run:
//   1 weight DMA only, 2 + tile conversion, 3 everything but the output store, 4 the activation path only, 0 full; for
//   every K split of --probe-ks and N chunk of --probe-nc (0 = the solver's choice); reports time per call, the weight
//   bytes the DMA moved per second next to the time model's rate for the plan, and the dY bytes per second.
//
// usage: outprod-bench [-d HTP0] [-m 32,64,429,744,840,1104,2048] [-s qkv,z,out,ab,gate,down,q,kv,o] [-r 5] [--ks S]
//                      [--cpu] [--full-ref] [--negative] [--allow-unsupported] [--probe] [--probe-nc 0,64,128,256]
//                      [--probe-ks 0] [--onehot] [--seed 1]
// exit status: 0 if every case passed (NMSE <= 1e-6, row NMSE <= 1e-5, finite, bit-identical repeats, statuses)

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include "outprod-ops.h"  // ggml/src/ggml-hexagon/htp: struct htp_outprod_kernel_params, reject strings, time model

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#ifndef OUTPROD_BENCH_REV
#define OUTPROD_BENCH_REV "unknown"
#endif

struct shape {
    const char * name;
    int          in, out;  // W ne[0] = in (dX columns), ne[1] = out (contraction)
    ggml_type    type;     // frozen weight type (mixed precision: GDN F16, the rest Q8_0)
};

static const shape SHAPES[] = {
    {"qkv",  2560, 8192, GGML_TYPE_F16},   // linear_attn.in_proj_qkv
    {"z",    2560, 4096, GGML_TYPE_F16},   // linear_attn.in_proj_z
    {"out",  4096, 2560, GGML_TYPE_F16},   // linear_attn.out_proj
    {"ab",   2560,   32, GGML_TYPE_F16},   // linear_attn.in_proj_a / in_proj_b
    {"gate", 2560, 9216, GGML_TYPE_Q8_0},  // mlp.gate_proj / up_proj
    {"down", 9216, 2560, GGML_TYPE_Q8_0},  // mlp.down_proj
    {"q",    2560, 8192, GGML_TYPE_Q8_0},  // self_attn.q_proj (with the output gate)
    {"kv",   2560, 1024, GGML_TYPE_Q8_0},  // self_attn.k_proj / v_proj
    {"o",    4096, 2560, GGML_TYPE_Q8_0},  // self_attn.o_proj
};

static int htp_wtype(ggml_type t) {
    return t == GGML_TYPE_Q8_0 ? HTP_TYPE_Q8_0 : HTP_TYPE_F16;
}

// bytes of W read per call: every M block reads all of W (all K segments)
static double w_bytes_per_block(const shape & sh) {
    return (double) sh.in * sh.out * (sh.type == GGML_TYPE_Q8_0 ? 34.0 / 32.0 : 2.0);
}

typedef int (*out_prod_plan_fn_t)(ggml_backend_t backend, const ggml_tensor * op, int check_data, void * kp_out,
                                  size_t kp_size);

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static std::vector<int> parse_ints(const std::string & s) {
    std::vector<int> v;
    size_t p = 0;
    while (p < s.size()) {
        size_t q = s.find(',', p);
        if (q == std::string::npos) q = s.size();
        v.push_back(atoi(s.substr(p, q - p).c_str()));
        p = q + 1;
    }
    return v;
}

static uint64_t fnv1a64(const void * data, size_t n) {
    const uint8_t * p = (const uint8_t *) data;
    uint64_t        h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < n; i++) {
        h ^= p[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

// W: random sign, log-uniform magnitude in [2^-10, 2^-4) (rms about 0.02), rounded to F16
static void make_w(std::vector<ggml_fp16_t> & h, std::vector<float> & f, int in, int out, uint32_t seed) {
    std::mt19937 rng(seed * 7919u + (uint32_t) in * 31u + (uint32_t) out);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    f.resize((size_t) in * out);
    h.resize(f.size());
    for (auto & v : f) {
        const float mag = std::exp2(-10.0f + 6.0f * u(rng));
        v = u(rng) < 0.5f ? -mag : mag;
    }
    ggml_fp32_to_fp16_row(f.data(), h.data(), (int64_t) f.size());
    for (size_t i = 0; i < f.size(); i++) f[i] = ggml_fp16_to_fp32(h[i]);  // the reference uses the stored weight
}

// W of a shape as uploaded (bytes: F16 or plain ggml Q8_0 blocks; the Hexagon upload repacks Q8_0 into tiles) and the
// reference weights f (F16: the stored value; Q8_0: the exact dequantization q * d). The F16 data is make_w's (the
// F16 dx_hash values stay comparable with earlier packages); Q8_0: the same distribution from its own stream, quantized
// with ggml's Q8_0 quantizer (rows of `in`, blocks of 32 along `in`). tiny_rows (Q8_0, --onehot): rows o % 8 == 5 scaled
// by 2^-12 first (|w| in [2^-22, 2^-16): block scales d and every q * d are fp16 subnormals).
static bool w_row_tiny(int o) {
    return o % 8 == 5;
}

static void make_w_typed(const shape & sh, std::vector<uint8_t> & bytes, std::vector<float> & f, uint32_t seed,
                         bool tiny_rows = false) {
    if (sh.type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> h;
        make_w(h, f, sh.in, sh.out, seed);
        bytes.resize(h.size() * sizeof(ggml_fp16_t));
        memcpy(bytes.data(), h.data(), bytes.size());
        return;
    }
    std::mt19937 rng(seed * 7919u + (uint32_t) sh.in * 31u + (uint32_t) sh.out + 0x51u);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    std::vector<float> w((size_t) sh.in * sh.out);
    for (auto & v : w) {
        const float mag = std::exp2(-10.0f + 6.0f * u(rng));
        v = u(rng) < 0.5f ? -mag : mag;
    }
    if (tiny_rows) {
        for (int o = 0; o < sh.out; o++) {
            if (w_row_tiny(o)) {
                for (int i = 0; i < sh.in; i++) w[(size_t) o * sh.in + i] *= 0x1p-12f;
            }
        }
    }
    bytes.resize(ggml_row_size(sh.type, sh.in) * sh.out);
    ggml_quantize_chunk(sh.type, w.data(), bytes.data(), 0, sh.out, sh.in, nullptr);
    f.resize(w.size());
    ggml_get_type_traits(sh.type)->to_float(bytes.data(), f.data(), (int64_t) f.size());
}

// dY as the client sends it: per element sign and log-uniform magnitude over 22 binades, rows scaled to max ~2^12,
// rows t % 13 == 12 all zero
static void make_dy(std::vector<float> & d, int out, int m, uint32_t seed) {
    std::mt19937 rng(seed * 104729u + (uint32_t) out * 17u + (uint32_t) m);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    d.resize((size_t) out * m);
    for (int t = 0; t < m; t++) {
        for (int o = 0; o < out; o++) {
            const float mag = std::exp2(12.0f - 22.0f * u(rng));
            const float v   = u(rng) < 0.5f ? -mag : mag;
            d[(size_t) t * out + o] = (t % 13 == 12) ? 0.0f : v;
        }
    }
}

// fp64 reference of the given token rows: ref[r][i] = sum_o dY[row r][o] * W[o][i]
static void reference_rows(const std::vector<float> & w, const std::vector<float> & dy, int in, int out,
                           const std::vector<int> & rows, std::vector<double> & ref) {
    ref.assign(rows.size() * (size_t) in, 0.0);
    const int nt = std::max(1, std::min((int) std::thread::hardware_concurrency(), 8));
    std::vector<std::thread> th;
    for (int k = 0; k < nt; k++) {
        th.emplace_back([&, k]() {
            std::vector<double> acc(in);
            for (size_t r = k; r < rows.size(); r += nt) {
                std::fill(acc.begin(), acc.end(), 0.0);
                const float * d = dy.data() + (size_t) rows[r] * out;
                for (int o = 0; o < out; o++) {
                    const double a = d[o];
                    if (a == 0.0) continue;
                    const float * wr = w.data() + (size_t) o * in;
                    for (int i = 0; i < in; i++) acc[i] += a * wr[i];
                }
                std::copy(acc.begin(), acc.end(), ref.begin() + r * (size_t) in);
            }
        });
    }
    for (auto & t : th) t.join();
}

// reference rows: all rows up to max_all, else the first 8, the last 8 and in every 32-row tile at least one row (at a
// position that varies from tile to tile; more rows per tile when there are few tiles, about max_all in total), so
// that every M block, thread row range and tile is checked
static std::vector<int> pick_rows(int M, int max_all) {
    std::vector<int> rows;
    if (M <= max_all) {
        for (int t = 0; t < M; t++) rows.push_back(t);
        return rows;
    }
    for (int t = 0; t < 8; t++) rows.push_back(t);
    for (int t = M - 8; t < M; t++) rows.push_back(t);
    const int n_tiles = (M + 31) / 32;
    const int per     = std::max(1, std::min(32, (max_all - 16) / n_tiles));
    for (int j = 0; j < n_tiles; j++) {
        for (int q = 0; q < per; q++) {
            rows.push_back(std::min(M - 1, 32 * j + (7 * j + 3 + q * 32 / per) % 32));
        }
    }
    std::sort(rows.begin(), rows.end());
    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
    return rows;
}

struct errs {
    double nmse = 0, row_nmse = 0, max_rel = 0;
    size_t nonfinite = 0;
};

static errs compare_rows(const float * got, const std::vector<double> & ref, const std::vector<int> & rows, int in) {
    errs e;
    double num = 0, den = 0;
    for (size_t r = 0; r < rows.size(); r++) {
        const float * g = got + (size_t) rows[r] * in;
        const double * f = ref.data() + r * in;
        double rn = 0, rd = 0, rmax = 0, emax = 0;
        for (int i = 0; i < in; i++) {
            if (!std::isfinite(g[i])) { e.nonfinite++; continue; }
            const double d = g[i] - f[i];
            rn += d * d;
            rd += f[i] * f[i];
            rmax = std::max(rmax, std::fabs(f[i]));
            emax = std::max(emax, std::fabs(d));
        }
        num += rn;
        den += rd;
        if (rd > 0) {
            e.row_nmse = std::max(e.row_nmse, rn / rd);
            e.max_rel  = std::max(e.max_rel, emax / rmax);
        } else if (rn > 0) {
            e.row_nmse = 1;  // reference row zero, output not
        }
    }
    e.nmse = den > 0 ? num / den : (num > 0 ? 1 : 0);
    return e;
}

static errs compare_full(const float * got, const float * ref, int in, int m) {
    errs e;
    double num = 0, den = 0;
    for (int t = 0; t < m; t++) {
        double rn = 0, rd = 0, rmax = 0, emax = 0;
        for (int i = 0; i < in; i++) {
            const float g = got[(size_t) t * in + i], f = ref[(size_t) t * in + i];
            if (!std::isfinite(g)) { e.nonfinite++; continue; }
            const double d = (double) g - f;
            rn += d * d;
            rd += (double) f * f;
            rmax = std::max(rmax, (double) std::fabs(f));
            emax = std::max(emax, std::fabs(d));
        }
        num += rn;
        den += rd;
        if (rd > 0) {
            e.row_nmse = std::max(e.row_nmse, rn / rd);
            e.max_rel  = std::max(e.max_rel, emax / rmax);
        } else if (rn > 0) {
            e.row_nmse = 1;
        }
    }
    e.nmse = den > 0 ? num / den : (num > 0 ? 1 : 0);
    return e;
}

// the plan the backend would run (host query), or the solver's plan for an assumed VTCM size / thread count
struct plan_info {
    int    reject = HTP_OUTPROD_REJ_PLAN;
    bool   from_host = false;
    htp_outprod_kernel_params kp{};
};

static plan_info query_plan(out_prod_plan_fn_t fn, ggml_backend_t be, const ggml_tensor * op, bool check_data, int in,
                            int out, int M) {
    plan_info p;
    if (fn) {
        p.reject    = fn(be, op, check_data ? 1 : 0, &p.kp, sizeof(p.kp));
        p.from_host = true;
        if (p.reject == HTP_OUTPROD_OK && p.kp.magic != HTP_OUTPROD_MAGIC) {
            p.reject = HTP_OUTPROD_REJ_PLAN;  // header skew between this program and the library
        }
    } else {
        const int wt = htp_wtype(op->src[0]->type);
        p.reject = htp_outprod_make_params(&p.kp, wt, out, in, M, htp_outprod_w_row_bytes(wt, in), out, in, 8,
                                           (size_t) 8 << 20, 0, 0, 0);
    }
    return p;
}

static void poison(ggml_tensor * t) {
    std::vector<uint8_t> p(ggml_nbytes(t), 0xff);  // all-ones floats are NaN
    ggml_backend_tensor_set(t, p.data(), 0, p.size());
}

static const char * status_str(ggml_status s) {
    return s == GGML_STATUS_SUCCESS ? "success" : s == GGML_STATUS_FAILED ? "failed" : s == GGML_STATUS_ABORTED ? "aborted"
                                                                                                             : "other";
}

// --negative: graphs the backend must reject before anything reaches the DSP (no crash, no sticky error), each followed
// by the normal graph, whose bits must not change. Returns the number of failures.
static int run_negative(ggml_backend_t be, out_prod_plan_fn_t plan_fn, const shape & sh, ggml_tensor * W, int M,
                        uint32_t seed) {
    const int in = sh.in, out = sh.out;
    int       n_fail = 0;
    std::vector<float> hdy;
    make_dy(hdy, out, M, seed);

    ggml_init_params ap = {32 * ggml_tensor_overhead() + 8 * ggml_graph_overhead(), nullptr, true};
    ggml_context * ctx  = ggml_init(ap);
    ggml_tensor * dy    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, out, M);
    ggml_tensor * dyt   = ggml_transpose(ctx, dy);           // bound with view_init: the normal graph
    ggml_tensor * dx    = ggml_out_prod(ctx, W, dyt);
    ggml_tensor * dyt_u = ggml_transpose(ctx, dy);           // never bound (created before allocation: data NULL)
    ggml_tensor * dx_u  = ggml_out_prod(ctx, W, dyt_u);
    ggml_tensor * dx_o  = ggml_out_prod(ctx, W, dyt);        // placed over dY
    ggml_tensor * dx_w  = ggml_out_prod(ctx, W, dyt);        // in a WEIGHTS-usage buffer
    // Q8_0, W not in the repacked tiles the op reads: a copy of W uploaded to a plain buffer (no WEIGHTS usage, never
    // seen by supports_op before its allocation); a copy in the device's HOST buffer type with WEIGHTS usage (where
    // llama.cpp puts CPU-side weights; that buffer's upload is a memcpy: plain ggml blocks); a view of W (its own extra);
    // a W computed in the graph (ggml_dup of the plain copy: written by its op in block layout; plan and supports_op
    // only, the DUP is not run)
    const bool    q8    = W->type == GGML_TYPE_Q8_0;
    ggml_backend_buffer_type_t hbt = q8 ? ggml_backend_dev_host_buffer_type(ggml_backend_get_device(be)) : nullptr;
    ggml_tensor * Wp    = q8 ? ggml_new_tensor_2d(ctx, W->type, in, out) : nullptr;
    ggml_tensor * dx_p  = q8 ? ggml_out_prod(ctx, Wp, dyt) : nullptr;
    ggml_tensor * Wh    = hbt ? ggml_new_tensor_2d(ctx, W->type, in, out) : nullptr;
    ggml_tensor * dx_h  = hbt ? ggml_out_prod(ctx, Wh, dyt) : nullptr;
    ggml_tensor * Wv    = q8 ? ggml_view_2d(ctx, W, in, out, W->nb[1], 0) : nullptr;
    ggml_tensor * dx_v  = q8 ? ggml_out_prod(ctx, Wv, dyt) : nullptr;
    ggml_tensor * Wd    = q8 ? ggml_dup(ctx, Wp) : nullptr;
    ggml_tensor * dx_d  = q8 ? ggml_out_prod(ctx, Wd, dyt) : nullptr;
    const size_t align = 256;
    const size_t dy_bytes = ggml_nbytes(dy), dx_bytes = ggml_nbytes(dx);
    const size_t dx_al  = (dx_bytes + align - 1) / align * align;
    const size_t w_al   = (ggml_nbytes(W) + align - 1) / align * align;
    const size_t off_dx = (dy_bytes + align - 1) / align * align;
    const size_t off_du = off_dx + dx_al;
    const size_t off_dp = off_du + dx_al;  // Q8_0: dx_p, dx_h, dx_v, dx_d, then Wp and Wd
    const size_t off_dh = off_dp + dx_al;
    const size_t off_dv = off_dh + dx_al;
    const size_t off_dd = off_dv + dx_al;
    const size_t off_wp = off_dd + dx_al;
    const size_t off_wd = off_wp + w_al;
    const size_t total  = q8 ? off_wd + w_al + align : off_du + dx_bytes + align;
    ggml_backend_buffer_t abuf = ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(be), total);
    ggml_backend_buffer_t wbuf = ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(be), dx_bytes + align);
    ggml_backend_buffer_t hbuf = hbt ? ggml_backend_buft_alloc_buffer(hbt, ggml_nbytes(W) + align) : nullptr;
    if (!abuf || !wbuf || (hbt && !hbuf)) {
        printf("{\"negative\": true, \"shape\": \"%s\", \"m\": %d, \"error\": \"allocation failed\"}\n", sh.name, M);
        if (abuf) ggml_backend_buffer_free(abuf);
        if (wbuf) ggml_backend_buffer_free(wbuf);
        if (hbuf) ggml_backend_buffer_free(hbuf);
        ggml_free(ctx);
        return 1;
    }
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);  // before any use: decides the mapping
    char * abase = (char *) ggml_backend_buffer_get_base(abuf);
    ggml_backend_tensor_alloc(abuf, dy, abase);
    ggml_backend_view_init(dyt);
    ggml_backend_tensor_alloc(abuf, dx, abase + off_dx);
    ggml_backend_tensor_alloc(abuf, dx_u, abase + off_du);
    ggml_backend_tensor_alloc(abuf, dx_o, abase);  // overlaps dY
    ggml_backend_tensor_alloc(wbuf, dx_w, (char *) ggml_backend_buffer_get_base(wbuf));
    if (q8) {
        std::vector<uint8_t> wb;
        std::vector<float>   wfl;
        make_w_typed(sh, wb, wfl, seed);
        ggml_backend_tensor_alloc(abuf, dx_p, abase + off_dp);
        ggml_backend_tensor_alloc(abuf, Wp, abase + off_wp);
        ggml_backend_tensor_set(Wp, wb.data(), 0, wb.size());
        if (hbuf) {
            ggml_backend_buffer_set_usage(hbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);  // before the upload, as llama.cpp
            ggml_backend_tensor_alloc(hbuf, Wh, (char *) ggml_backend_buffer_get_base(hbuf));
            ggml_backend_tensor_set(Wh, wb.data(), 0, wb.size());
            ggml_backend_tensor_alloc(abuf, dx_h, abase + off_dh);
        }
        ggml_backend_view_init(Wv);
        ggml_backend_tensor_alloc(abuf, dx_v, abase + off_dv);
        ggml_backend_tensor_alloc(abuf, Wd, abase + off_wd);
        ggml_backend_tensor_alloc(abuf, dx_d, abase + off_dd);
    }
    ggml_backend_tensor_set(dy, hdy.data(), 0, dy_bytes);

    auto graph_of = [&](ggml_tensor * t) {
        ggml_cgraph * g = ggml_new_graph(ctx);
        ggml_build_forward_expand(g, t);
        return g;
    };
    ggml_cgraph * g = graph_of(dx);

    std::vector<float> ref((size_t) in * M), got((size_t) in * M);
    poison(dx);
    const ggml_status s0 = ggml_backend_graph_compute(be, g);
    ggml_backend_tensor_get(dx, ref.data(), 0, dx_bytes);
    const uint64_t h0 = fnv1a64(ref.data(), dx_bytes);
    if (s0 != GGML_STATUS_SUCCESS) {
        printf("{\"negative\": true, \"shape\": \"%s\", \"m\": %d, \"error\": \"normal call %s\"}\n", sh.name, M,
               status_str(s0));
        n_fail++;
    }

    // after each rejected graph: the normal call must still succeed with the same bits
    auto normal_again = [&]() {
        poison(dx);
        const ggml_status s = ggml_backend_graph_compute(be, g);
        ggml_backend_tensor_get(dx, got.data(), 0, dx_bytes);
        return s == GGML_STATUS_SUCCESS && fnv1a64(got.data(), dx_bytes) == h0;
    };

    struct neg_case {
        const char *  name;
        ggml_tensor * t;
        int           want;     // expected reject code from the host's plan query
        bool          sup_off;  // supports_op must say no as well (otherwise reported only: it cannot see an unbound view)
        bool          run;      // also run the graph (it must fail)
    };
    const neg_case cases[] = {
        {"unbound_view", dx_u, HTP_OUTPROD_REJ_UNBOUND, false, true},
        {"dx_overlaps_dy", dx_o, HTP_OUTPROD_REJ_OVERLAP, false, true},
        {"dx_weights_buffer", dx_w, HTP_OUTPROD_REJ_WEIGHT_BUF, false, true},
        {"q8_w_not_repacked", dx_p, HTP_OUTPROD_REJ_W_REPACK, true, true},
        {"q8_w_host_buffer", dx_h, HTP_OUTPROD_REJ_W_REPACK, true, true},
        {"q8_w_view", dx_v, HTP_OUTPROD_REJ_W_REPACK, true, true},
        {"q8_w_computed", dx_d, HTP_OUTPROD_REJ_W_REPACK, true, false},
    };
    for (const neg_case & c : cases) {
        if (!c.t) {
            continue;  // Q8_0 only
        }
        const plan_info   p   = query_plan(plan_fn, be, c.t, true, in, out, M);
        const bool        sup = ggml_backend_supports_op(be, c.t);
        const ggml_status s   = c.run ? ggml_backend_graph_compute(be, graph_of(c.t)) : GGML_STATUS_FAILED;
        bool ok = p.reject == c.want && s != GGML_STATUS_SUCCESS && !(c.sup_off && sup);
        const bool again = normal_again();
        ok = ok && again;
        n_fail += !ok;
        printf("{\"negative\": true, \"shape\": \"%s\", \"m\": %d, \"case\": \"%s\", \"plan\": \"%s\", "
               "\"supports_op\": %s, \"compute\": \"%s\", \"normal_after\": %s, \"pass\": %s}\n",
               sh.name, M, c.name, htp_outprod_reject_str(p.reject), sup ? "true" : "false",
               c.run ? status_str(s) : "not run", again ? "true" : "false", ok ? "true" : "false");
        fflush(stdout);
    }

    ggml_backend_buffer_free(wbuf);
    ggml_backend_buffer_free(abuf);
    if (hbuf) ggml_backend_buffer_free(hbuf);
    ggml_free(ctx);
    return n_fail;
}

// --onehot: dX rows of one-hot dY rows vs the forward MUL_MAT's view of the same W buffer (see the top of this file).
// Returns the number of failures.
static int run_onehot(ggml_backend_t be, const shape & sh, ggml_tensor * W, const std::vector<float> & wf, int M,
                      uint32_t seed) {
    const int in = sh.in, out = sh.out;
    const int B  = in % 256 == 0 ? 256 : 32;  // forward block: one-hot activations for in columns [i0, i0 + B)
    if (in % B != 0 || M <= 0) {
        printf("{\"onehot\": true, \"shape\": \"%s\", \"m\": %d, \"error\": \"in %% 32 != 0 or M <= 0\", "
               "\"pass\": false}\n", sh.name, M);
        return 1;
    }
    // out index per dY row: tile edges first, two rows of the 2^-12-scaled set (Q8_0 data, see make_w_typed), then random
    std::vector<int> ot(M);
    std::mt19937     rng(seed * 31337u + (uint32_t) out);
    const int        fixed[] = {0, 1, 2, 31, 32, 33, 63, 64, out - 1, out - 32, out - 33, out / 2, 5, 13};
    for (int t = 0; t < M; t++) {
        ot[t] = t < (int) (sizeof(fixed) / sizeof(fixed[0])) ? std::min(std::max(fixed[t], 0), out - 1) : (int) (rng() % out);
    }

    ggml_init_params ap = {16 * ggml_tensor_overhead() + 2 * ggml_graph_overhead(), nullptr, true};
    ggml_context * ctx = ggml_init(ap);
    ggml_tensor * dy  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, out, M);
    ggml_tensor * dyt = ggml_transpose(ctx, dy);
    ggml_tensor * dx  = ggml_out_prod(ctx, W, dyt);
    ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, in, B);
    ggml_tensor * y   = ggml_mul_mat(ctx, W, x);
    const size_t align = 256;
    const size_t dy_bytes = ggml_nbytes(dy), dx_bytes = ggml_nbytes(dx), x_bytes = ggml_nbytes(x), y_bytes = ggml_nbytes(y);
    const size_t off_dx = (dy_bytes + align - 1) / align * align;
    const size_t off_x  = off_dx + (dx_bytes + align - 1) / align * align;
    const size_t off_y  = off_x + (x_bytes + align - 1) / align * align;
    ggml_backend_buffer_t abuf = ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(be), off_y + y_bytes + align);
    if (!abuf) {
        ggml_free(ctx);
        printf("{\"onehot\": true, \"shape\": \"%s\", \"m\": %d, \"error\": \"allocation failed\", \"pass\": false}\n",
               sh.name, M);
        return 1;
    }
    char * abase = (char *) ggml_backend_buffer_get_base(abuf);
    ggml_backend_tensor_alloc(abuf, dy, abase);
    ggml_backend_view_init(dyt);
    ggml_backend_tensor_alloc(abuf, dx, abase + off_dx);
    ggml_backend_tensor_alloc(abuf, x, abase + off_x);
    ggml_backend_tensor_alloc(abuf, y, abase + off_y);
    ggml_cgraph * g = ggml_new_graph(ctx);
    ggml_build_forward_expand(g, dx);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);

    const bool sup_b = ggml_backend_supports_op(be, dx), sup_f = ggml_backend_supports_op(be, y);
    std::vector<float> hdy((size_t) out * M), hdx((size_t) in * M), hx((size_t) in * B), hy((size_t) out * B);
    int n_fail = 0;
    // one-hot value 1, then 2^-15 (an fp16 subnormal: dY on the HMX weight operand in the backward, x on the activation
    // operand in the forward); the forward runs with the same value, so both compute W[o][i] * v
    for (const float v : {1.0f, 0x1p-15f}) {
        std::fill(hdy.begin(), hdy.end(), 0.0f);
        for (int t = 0; t < M; t++) hdy[(size_t) t * out + ot[t]] = v;
        ggml_backend_tensor_set(dy, hdy.data(), 0, dy_bytes);
        poison(dx);
        const bool ok_b = sup_b && ggml_backend_graph_compute(be, g) == GGML_STATUS_SUCCESS;
        ggml_backend_tensor_get(dx, hdx.data(), 0, dx_bytes);

        size_t differ_fwd = 0, differ_ieee = 0, nonfinite = 0, compared = 0, nonzero = 0, tiny = 0, tiny_nonzero = 0;
        bool   ok_f = sup_f;
        for (int i0 = 0; i0 < in && ok_f; i0 += B) {
            std::fill(hx.begin(), hx.end(), 0.0f);
            for (int j = 0; j < B; j++) hx[(size_t) j * in + i0 + j] = v;  // row j of x: one-hot at in column i0 + j
            ggml_backend_tensor_set(x, hx.data(), 0, x_bytes);
            ok_f = ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS;
            ggml_backend_tensor_get(y, hy.data(), 0, y_bytes);  // y[j][o] = W[o][i0 + j] * v as the forward sees it
            for (int t = 0; t < M && ok_f; t++) {
                const bool row_tiny = sh.type == GGML_TYPE_Q8_0 && w_row_tiny(ot[t]);
                for (int j = 0; j < B; j++) {
                    const float b = hdx[(size_t) t * in + i0 + j], f = hy[(size_t) j * out + ot[t]];
                    if (!std::isfinite(b)) nonfinite++;
                    differ_fwd += !(b == f);
                    const float ieee = ggml_fp16_to_fp32(ggml_fp32_to_fp16(wf[(size_t) ot[t] * in + i0 + j] * v));
                    differ_ieee += !(b == ieee);
                    nonzero += b != 0.0f;
                    tiny += row_tiny;
                    tiny_nonzero += row_tiny && b != 0.0f;
                    compared++;
                }
            }
        }
        const bool ok = ok_b && ok_f && differ_fwd == 0 && nonfinite == 0 && compared == (size_t) M * in;
        n_fail += !ok;
        printf("{\"onehot\": true, \"shape\": \"%s\", \"type\": \"%s\", \"in\": %d, \"out\": %d, \"m\": %d, "
               "\"value\": %g, \"supported\": %s, \"forward_supported\": %s, \"compute_ok\": %s, \"forward_ok\": %s, "
               "\"compared\": %zu, \"differ_from_forward\": %zu, \"not_ieee_fp16_of_qd\": %zu, \"nonzero\": %zu, "
               "\"subnormal_w_rows_compared\": %zu, \"subnormal_w_rows_nonzero\": %zu, \"nonfinite\": %zu, \"pass\": %s}\n",
               sh.name, ggml_type_name(sh.type), in, out, M, (double) v, sup_b ? "true" : "false",
               sup_f ? "true" : "false", ok_b ? "true" : "false", ok_f ? "true" : "false", compared, differ_fwd,
               differ_ieee, nonzero, tiny, tiny_nonzero, nonfinite, ok ? "true" : "false");
        fflush(stdout);
    }
    ggml_backend_buffer_free(abuf);
    ggml_free(ctx);
    return n_fail;
}

int main(int argc, char ** argv) {
    std::string dev_name = "HTP0", m_list = "32,64,429,744,840,1104,2048", s_list = "qkv,z,out", nc_list = "0,64,128,256",
                ks_list = "0";
    int reps = 5, ref_rows_max = 64, ks_force = 0;
    uint32_t seed = 1;
    bool use_cpu = false, full_ref = false, probe = false, negative = false, allow_unsupported = false, onehot = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(1); } return argv[++i]; };
        if (a == "-d") dev_name = next();
        else if (a == "-m") m_list = next();
        else if (a == "-s") s_list = next();
        else if (a == "-r") reps = std::max(1, atoi(next().c_str()));
        else if (a == "--ks") ks_force = atoi(next().c_str());
        else if (a == "--cpu") use_cpu = true;
        else if (a == "--full-ref") full_ref = true;
        else if (a == "--negative") negative = true;
        else if (a == "--allow-unsupported") allow_unsupported = true;
        else if (a == "--probe") probe = true;
        else if (a == "--probe-nc") nc_list = next();
        else if (a == "--probe-ks") ks_list = next();
        else if (a == "--onehot") onehot = true;
        else if (a == "--ref-rows") ref_rows_max = atoi(next().c_str());
        else if (a == "--seed") seed = (uint32_t) atoi(next().c_str());
        else {
            fprintf(stderr, "usage: %s [-d HTP0] [-m 32,64,...] [-s qkv,z,out,ab,gate,down,q,kv,o] [-r 5] [--ks S] [--cpu] "
                            "[--full-ref] [--negative] [--allow-unsupported] [--probe] [--probe-nc 0,64,128,256] "
                            "[--probe-ks 0,1,2,4] [--onehot] [--ref-rows 64] [--seed 1]\n", argv[0]);
            fprintf(stderr, "probe modes per plan: 1 weight DMA, 2 + conversion, 3 no store, 4 activation path, 0 full\n");
            return 1;
        }
    }
    const std::vector<int> ms = parse_ints(m_list), ncs = parse_ints(nc_list), kss = parse_ints(ks_list);
    if (getenv("GGML_HEXAGON_OUTPROD_PROBE") || getenv("GGML_HEXAGON_OUTPROD_PROBE_ALLOW")) {
        fprintf(stderr, "unset GGML_HEXAGON_OUTPROD_PROBE(_ALLOW): the bench sets them itself (--ks, --probe)\n");
        return 1;
    }
    // forced K split for every call (full op): runs with different GGML_HEXAGON_NHVX compare bits at the same split
    char ks_env[32] = "";
    if (ks_force > 0) {
        snprintf(ks_env, sizeof(ks_env), "0,0,%d", ks_force);
        setenv("GGML_HEXAGON_OUTPROD_PROBE", ks_env, 1);
    }

    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_name(dev_name.c_str());
    if (!dev) { fprintf(stderr, "no device %s\n", dev_name.c_str()); return 1; }
    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
    if (!be) { fprintf(stderr, "cannot init %s\n", dev_name.c_str()); return 1; }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    auto plan_fn = reg ? (out_prod_plan_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_hexagon_out_prod_plan")
                       : nullptr;
    ggml_backend_t cpu = nullptr;
    if (use_cpu) {
        cpu = ggml_backend_cpu_init();
        ggml_backend_cpu_set_n_threads(cpu, std::max(1, std::min((int) std::thread::hardware_concurrency(), 8)));
    }
    const char * nhvx = getenv("GGML_HEXAGON_NHVX");
    printf("{\"device\": \"%s\", \"bench_rev\": \"%s\", \"magic\": \"0x%08x\", \"plan_source\": \"%s\", \"reps\": %d, "
           "\"ks_forced\": %d, \"nhvx_env\": \"%s\", \"probe\": %s, \"cpu_ref\": %s, \"onehot\": %s}\n",
           dev_name.c_str(), OUTPROD_BENCH_REV, (unsigned) HTP_OUTPROD_MAGIC, plan_fn ? "host" : "assumed (8 MB, 8 threads)",
           reps, ks_force, nhvx ? nhvx : "", probe ? "true" : "false", use_cpu ? "true" : "false", onehot ? "true" : "false");
    fflush(stdout);

    int n_fail = 0;
    for (const shape & sh : SHAPES) {
        if (("," + s_list + ",").find("," + std::string(sh.name) + ",") == std::string::npos) continue;
        const int in = sh.in, out = sh.out;

        // weights: allocate, mark WEIGHTS, then upload (the server's order; on v81 this selects the DMA64 mapping; for
        // Q8_0 the upload repacks into the tile layout)
        std::vector<uint8_t> wb;
        std::vector<float>   wf;
        make_w_typed(sh, wb, wf, seed, onehot);  // --onehot: Q8_0 rows with subnormal scales (see make_w_typed)
        ggml_init_params wp = {4 * ggml_tensor_overhead(), nullptr, true};
        ggml_context * wctx = ggml_init(wp);
        ggml_tensor * W  = ggml_new_tensor_2d(wctx, sh.type, in, out);
        ggml_tensor * Wc = nullptr;
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, be);
        if (!wbuf) { fprintf(stderr, "weight allocation failed\n"); return 1; }
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(W, wb.data(), 0, wb.size());
        ggml_context *        wcctx = nullptr;
        ggml_backend_buffer_t wcbuf = nullptr;
        if (cpu && !onehot) {
            wcctx = ggml_init(wp);
            Wc    = ggml_new_tensor_2d(wcctx, sh.type, in, out);
            wcbuf = ggml_backend_alloc_ctx_tensors(wcctx, cpu);
            ggml_backend_tensor_set(Wc, wb.data(), 0, wb.size());
        }

        bool negative_done = false;
        for (int M : ms) {
            if (M <= 0) continue;
            if (onehot) {
                n_fail += run_onehot(be, sh, W, wf, M, seed);
                continue;
            }
            // activation buffer with dY then dX, placed by hand as the server does (tensor_alloc + view_init)
            ggml_init_params ap = {16 * ggml_tensor_overhead() + 2 * ggml_graph_overhead(), nullptr, true};
            ggml_context * ctx = ggml_init(ap);
            ggml_tensor * dy  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, out, M);
            ggml_tensor * dyt = ggml_transpose(ctx, dy);
            ggml_tensor * dx  = ggml_out_prod(ctx, W, dyt);
            ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, in, M);  // forward input for the interleave check
            ggml_tensor * y   = ggml_mul_mat(ctx, W, x);
            const size_t align = 256;
            const size_t dy_bytes = ggml_nbytes(dy), dx_bytes = ggml_nbytes(dx);
            const size_t x_bytes = ggml_nbytes(x), y_bytes = ggml_nbytes(y);
            const size_t off_dx = (dy_bytes + align - 1) / align * align;
            const size_t off_x  = off_dx + (dx_bytes + align - 1) / align * align;
            const size_t off_y  = off_x + (x_bytes + align - 1) / align * align;
            const size_t total  = off_y + y_bytes + align;
            ggml_backend_buffer_t abuf = ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(be), total);
            if (!abuf) { fprintf(stderr, "activation allocation failed\n"); return 1; }
            char * abase = (char *) ggml_backend_buffer_get_base(abuf);
            ggml_backend_tensor_alloc(abuf, dy, abase);
            ggml_backend_view_init(dyt);
            ggml_backend_tensor_alloc(abuf, dx, abase + off_dx);
            ggml_backend_tensor_alloc(abuf, x, abase + off_x);
            ggml_backend_tensor_alloc(abuf, y, abase + off_y);
            ggml_cgraph * g = ggml_new_graph(ctx);
            ggml_build_forward_expand(g, dx);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, y);

            const plan_info pl = query_plan(plan_fn, be, dx, true, in, out, M);
            if (!ggml_backend_supports_op(be, dx) || pl.reject != HTP_OUTPROD_OK) {
                const bool fail = !allow_unsupported;
                printf("{\"shape\": \"%s\", \"type\": \"%s\", \"in\": %d, \"out\": %d, \"m\": %d, \"supported\": false, "
                       "\"reason\": \"%s\", \"pass\": %s}\n", sh.name, ggml_type_name(sh.type), in, out, M,
                       htp_outprod_reject_str(pl.reject), fail ? "false" : "true");
                fflush(stdout);
                n_fail += fail;
                ggml_backend_buffer_free(abuf);
                ggml_free(ctx);
                continue;
            }
            const htp_outprod_kernel_params & kp = pl.kp;
            const double est_ms  = htp_outprod_est_ns(kp.wtype, out, in, M, kp.k_split, kp.m_chunk, kp.n_chunk) / 1e6;
            const int    mblocks = (M + kp.m_chunk - 1) / kp.m_chunk;
            const double w_bytes = mblocks * w_bytes_per_block(sh);

            std::vector<float> hdy, hdx((size_t) in * M), hdx2((size_t) in * M), hx((size_t) in * M, 0.25f);
            make_dy(hdy, out, M, seed);

            // timed runs (the first one warms up); dX poisoned before each (not timed); every output compared with
            // the first
            std::vector<double> t_in, t_cmp, t_out;
            ggml_status st_bad = GGML_STATUS_SUCCESS;
            int n_calls = 0, n_differ = 0;
            uint64_t hash = 0;
            for (int r = 0; r < reps + 1; r++) {
                poison(dx);
                const double t0 = now_ms();
                ggml_backend_tensor_set(dy, hdy.data(), 0, dy_bytes);
                const double t1 = now_ms();
                const ggml_status st = ggml_backend_graph_compute(be, g);
                const double t2 = now_ms();
                if (st != GGML_STATUS_SUCCESS) { st_bad = st; break; }
                ggml_backend_tensor_get(dx, r == 0 ? hdx.data() : hdx2.data(), 0, dx_bytes);
                const double t3 = now_ms();
                n_calls++;
                if (r == 0) {
                    hash = fnv1a64(hdx.data(), dx_bytes);
                } else {
                    n_differ += memcmp(hdx.data(), hdx2.data(), dx_bytes) != 0;
                    t_in.push_back(t1 - t0); t_cmp.push_back(t2 - t1); t_out.push_back(t3 - t2);
                }
            }
            if (st_bad != GGML_STATUS_SUCCESS) {
                printf("{\"shape\": \"%s\", \"in\": %d, \"out\": %d, \"m\": %d, \"error\": \"graph_compute %s\", "
                       "\"pass\": false}\n", sh.name, in, out, M, status_str(st_bad));
                fflush(stdout);
                n_fail++;
                ggml_backend_buffer_free(abuf);
                ggml_free(ctx);
                continue;
            }
            auto best = [](std::vector<double> v) { return *std::min_element(v.begin(), v.end()); };
            auto med  = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };

            // interleaved: forward MUL_MAT on the same W (if this backend runs it), then OUT_PROD again
            const bool fwd_sup = ggml_backend_supports_op(be, y);
            bool fwd_ok = false, int_same = false;
            if (fwd_sup) {
                ggml_backend_tensor_set(x, hx.data(), 0, x_bytes);
                fwd_ok = ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS;
                poison(dx);
                const bool ok2 = ggml_backend_graph_compute(be, g) == GGML_STATUS_SUCCESS;
                ggml_backend_tensor_get(dx, hdx2.data(), 0, dx_bytes);
                int_same = fwd_ok && ok2 && memcmp(hdx.data(), hdx2.data(), dx_bytes) == 0;
            }

            // accuracy vs fp64 reference rows
            const std::vector<int> rows = pick_rows(M, full_ref ? M : ref_rows_max);
            std::vector<double> ref;
            reference_rows(wf, hdy, in, out, rows, ref);
            const errs e = compare_rows(hdx.data(), ref, rows, in);

            // optional: ggml CPU backend on the same graph, full output
            errs ec;
            bool have_cpu = false;
            if (cpu) {
                ggml_context * cctx = ggml_init(ap);
                ggml_tensor * cdy  = ggml_new_tensor_2d(cctx, GGML_TYPE_F32, out, M);
                ggml_tensor * cdx  = ggml_out_prod(cctx, Wc, ggml_transpose(cctx, cdy));
                ggml_backend_buffer_t cbuf = ggml_backend_alloc_ctx_tensors(cctx, cpu);
                ggml_cgraph * cg = ggml_new_graph(cctx);
                ggml_build_forward_expand(cg, cdx);
                ggml_backend_tensor_set(cdy, hdy.data(), 0, dy_bytes);
                if (ggml_backend_graph_compute(cpu, cg) == GGML_STATUS_SUCCESS) {
                    std::vector<float> cref((size_t) in * M);
                    ggml_backend_tensor_get(cdx, cref.data(), 0, dx_bytes);
                    ec = compare_full(hdx.data(), cref.data(), in, M);
                    have_cpu = true;
                }
                ggml_backend_buffer_free(cbuf);
                ggml_free(cctx);
            }

            // mutated input: rewrite dY in place, the result must follow (stale-cache class)
            std::vector<float> hdy2;
            make_dy(hdy2, out, M, seed + 1000);
            ggml_backend_tensor_set(dy, hdy2.data(), 0, dy_bytes);
            poison(dx);
            const bool mut_ok = ggml_backend_graph_compute(be, g) == GGML_STATUS_SUCCESS;
            ggml_backend_tensor_get(dx, hdx2.data(), 0, dx_bytes);
            std::vector<double> ref2;
            reference_rows(wf, hdy2, in, out, rows, ref2);
            const errs e2 = compare_rows(hdx2.data(), ref2, rows, in);

            const double flop = 2.0 * in * out * M;
            const bool rep_same = n_differ == 0;
            const bool ok = e.nmse <= 1e-6 && e.row_nmse <= 1e-5 && e.nonfinite == 0 && rep_same &&
                            (!fwd_sup || int_same) && mut_ok && e2.nmse <= 1e-6 && e2.nonfinite == 0 &&
                            (!have_cpu || (ec.nmse <= 1e-6 && ec.nonfinite == 0));
            n_fail += !ok;
            char cpu_s[128] = "";
            if (have_cpu) {
                snprintf(cpu_s, sizeof(cpu_s), ", \"cpu_nmse\": %.3e, \"cpu_row_nmse_max\": %.3e", ec.nmse, ec.row_nmse);
            }
            printf("{\"shape\": \"%s\", \"type\": \"%s\", \"in\": %d, \"out\": %d, \"m\": %d, \"ms_in\": %.3f, "
                   "\"ms_compute\": %.3f, "
                   "\"ms_compute_med\": %.3f, \"ms_out\": %.3f, \"tflops\": %.2f, \"plan\": {\"source\": \"%s\", "
                   "\"ksplit\": %d, \"mc\": %d, \"nc\": %d, \"mblocks\": %d, \"threads\": %d, \"act_threads\": %d, "
                   "\"vtcm\": %d, \"vtcm_budget\": %d, \"est_ms\": %.2f}, \"w_gbps\": %.1f, \"ref_rows\": %zu, "
                   "\"nmse\": %.3e, \"row_nmse_max\": %.3e, \"max_err_rel_rowmax\": %.3e, \"nonfinite\": %zu, "
                   "\"calls\": %d, \"repeat_identical\": %s, \"interleaved_identical\": %s, \"mutated_nmse\": %.3e%s, "
                   "\"hkey\": \"%s/m%d/ks%d\", \"dx_hash\": \"%016llx\", \"pass\": %s}\n",
                   sh.name, ggml_type_name(sh.type), in, out, M, best(t_in), best(t_cmp), med(t_cmp), best(t_out),
                   flop / best(t_cmp) / 1e9,
                   pl.from_host ? "host" : "assumed", (int) kp.k_split, (int) kp.m_chunk, (int) kp.n_chunk, mblocks,
                   (int) kp.n_threads, (int) kp.n_act_threads, (int) kp.vtcm_size, (int) kp.vtcm_budget, est_ms,
                   w_bytes / best(t_cmp) / 1e6, rows.size(), e.nmse, e.row_nmse, e.max_rel, e.nonfinite, n_calls,
                   rep_same ? "true" : "false", fwd_sup ? (int_same ? "true" : "false") : "null", e2.nmse, cpu_s,
                   sh.name, M, (int) kp.k_split, (unsigned long long) hash, ok ? "true" : "false");
            fflush(stdout);

            // probe sweep: weight DMA / conversion / no-store timings
            if (probe) {
                setenv("GGML_HEXAGON_OUTPROD_PROBE_ALLOW", "1", 1);
                for (int ks : kss)
                for (int nc : ncs) {
                    const int step = (int) htp_outprod_nc_step(htp_wtype(sh.type));
                    if (nc > 0 && (nc % step != 0 || nc > in)) continue;
                    for (int mode : {1, 2, 3, 4, 0}) {
                        char env[64];
                        snprintf(env, sizeof(env), "%d,%d,%d", mode, nc, ks);
                        setenv("GGML_HEXAGON_OUTPROD_PROBE", env, 1);
                        const plan_info pp = query_plan(plan_fn, be, dx, true, in, out, M);
                        if (pp.reject != HTP_OUTPROD_OK) {
                            printf("{\"probe\": true, \"shape\": \"%s\", \"m\": %d, \"mode\": %d, \"ks\": %d, \"nc\": %d, "
                                   "\"plan\": \"none\", \"reason\": \"%s\"}\n", sh.name, M, mode, ks, nc,
                                   htp_outprod_reject_str(pp.reject));
                            fflush(stdout);
                            break;  // the same plan for every mode
                        }
                        const htp_outprod_kernel_params & pk = pp.kp;
                        const int    pmb  = (M + pk.m_chunk - 1) / pk.m_chunk;
                        const double pest = htp_outprod_est_ns(pk.wtype, out, in, M, pk.k_split, pk.m_chunk, pk.n_chunk) / 1e6;
                        const bool   pq8  = pk.wtype == HTP_TYPE_Q8_0;
                        double tb = 1e30;
                        bool pok = true;
                        for (int r = 0; r < reps + 1; r++) {
                            const double t1 = now_ms();
                            if (ggml_backend_graph_compute(be, g) != GGML_STATUS_SUCCESS) { pok = false; break; }
                            const double t2 = now_ms();
                            if (r > 0) tb = std::min(tb, t2 - t1);
                        }
                        // DMA rows: F16 one window row of nc fp16 (source stride one W row); Q8_0 one 1088-byte tile
                        // (source stride one tile row of in/32 tiles). w_gbps (W bytes per call / time) is the rate to
                        // read in mode 1, next to the model's rate for the plan (window span rule); act_gbps (dY f32
                        // bytes per call / time) in mode 4
                        const double wb       = pmb * w_bytes_per_block(sh);
                        const int    row_b    = pq8 ? HTP_OUTPROD_Q8_TILE_BYTES : (int) pk.n_chunk * 2;
                        const int    stride_b = pq8 ? in / 32 * HTP_OUTPROD_Q8_TILE_BYTES : in * 2;
                        const double model_gbps =
                            htp_outprod_est_wdma_mbps(pk.wtype, out, in, pk.k_split, pk.n_chunk) / 1000.0;
                        printf("{\"probe\": true, \"shape\": \"%s\", \"type\": \"%s\", \"in\": %d, \"out\": %d, \"m\": %d, "
                               "\"mode\": %d, \"ksplit\": %d, \"nc\": %d, \"mc\": %d, \"mblocks\": %d, \"row_bytes\": %d, "
                               "\"src_stride\": %d, \"window_mb\": %.1f, \"ms\": %.3f, \"est_ms\": %.2f, \"w_gbps\": %.1f, "
                               "\"w_gbps_model\": %.1f, \"act_gbps\": %.1f, \"ok\": %s}\n",
                               sh.name, ggml_type_name(sh.type), in, out, M, mode, (int) pk.k_split, (int) pk.n_chunk,
                               (int) pk.m_chunk, pmb, row_b, stride_b, (double) pk.k_seg * pk.w_row_bytes / 1048576.0, tb,
                               pest, wb / tb / 1e6, model_gbps, (double) M * out * 4 / tb / 1e6, pok ? "true" : "false");
                        fflush(stdout);
                        n_fail += !pok;
                    }
                }
                // back to the normal op (or the --ks forced split)
                if (ks_force > 0) {
                    setenv("GGML_HEXAGON_OUTPROD_PROBE", ks_env, 1);
                } else {
                    unsetenv("GGML_HEXAGON_OUTPROD_PROBE");
                }
                unsetenv("GGML_HEXAGON_OUTPROD_PROBE_ALLOW");
            }

            ggml_backend_buffer_free(abuf);
            ggml_free(ctx);

            if (negative && !negative_done) {
                if (plan_fn) {
                    n_fail += run_negative(be, plan_fn, sh, W, M, seed);
                } else {  // another backend would run (and crash on) the unbound view
                    printf("{\"negative\": true, \"skipped\": \"not a Hexagon device\"}\n");
                }
                negative_done = true;
            }
        }

        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
        if (wcbuf) ggml_backend_buffer_free(wcbuf);
        if (wcctx) ggml_free(wcctx);
    }

    printf("{\"done\": true, \"failures\": %d}\n", n_fail);
    if (cpu) ggml_backend_free(cpu);
    ggml_backend_free(be);
    return n_fail ? 1 : 0;
}
