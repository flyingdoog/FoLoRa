// npu-gemm-server (A', protocol v2): the frozen-weight matmuls of LoRA training, served to a PyTorch process on another
// runtime (on the phone PyTorch runs under glibc, ggml-hexagon is bionic, so they cannot share a process).
//
// Loads the listed frozen projection weights straight from the Hugging Face safetensors (bf16, so there is none of the
// GGUF conversion's head reordering), converts each one to the type its name selects (--type-rule; default
// 'linear_attn=f16,default=q8_0': the Gated DeltaNet projections in F16, attention and MLP in Q8_0, ~4.74 GB for
// Qwen3.5-4B) and keeps them on the backend (HTP0 on the phone; CPU for development).
//   FWD  y[M, n]  = x[M, k] W^T        ggml_mul_mat(W, X)                           (PyTorch Linear without bias)
//   BWD  dx[M, k] = dy[M, n] W         ggml_out_prod(W, ggml_transpose(dY)) where the backend supports that node
//                                      (ggml_backend_supports_op); else ggml_mul_mat(Wt, dY) with a transposed copy
//                                      (--transposed); else the call fails with ST_NO_BWD (the server keeps running)
// Activations are row-major float32 in the shared region (PyTorch [M, k] = ggml [k, M], no transposition).
//
// Persistent graphs: every (projection, M bucket, direction) has one ggml graph, built at startup, whose input and
// output tensors sit at fixed places in one activation buffer. M is padded with zero rows to the next bucket (multiples
// of 32, --buckets), so the shapes are a known finite set, all checked with ggml_backend_supports_op before the server
// listens, and no tensor is created per call (ggml-hexagon allocates a tensor_extra for every tensor_alloc / view_init
// and frees it only with the buffer: the per-call contexts of v1 leaked one per tensor). The smallest bucket is 32, so
// a Q8_0 matmul never runs with M <= 4 (the HVX path, which quantizes the activations).
//
// Startup self-check (before "listening"; a failure exits with status 2): for every weight type, every distinct (k, n)
// shape at the --check-buckets ('all': every bucket) and the smallest shape also at M = 1 and at the largest bucket, FWD
// and BWD through the same code path as a client call, against the ggml CPU backend in f32 on the weights as stored
// (NMSE <= --check-nmse, per row <= 10x that), each call twice and bit-identical; a sweep over every other bucket of every
// shape, once per direction, with the output finite and unflagged and 24 sampled rows within the same limits against
// the CPU (so every graph training can reach has run before the server listens; --no-sweep skips it); plus
// fp16-overflow probes per type, on its shape with the
// longest backward K: a forward row built to overflow must be flagged (and only that row), and a backward row whose K
// halves overflow in opposite directions (total in range) shows whether a K-split accumulation flags a partial-sum
// overflow or hides it (logged as a WARNING; --probe-strict refuses to start then).
//
// Protocol (unix stream socket; "@name" = Linux abstract socket):
//   hello     the server sends rsp_t with the shared-memory memfd (SCM_RIGHTS); hello.ms_in = protocol version
//             (2; v1 servers send 0)
//   request   req_t (32 B) -> rsp_t (28 B), followed by rsp_ext_t (32 B) when req.flags & REQ_F_V2 (v1 clients send 0
//             and get the v1 reply)
//   v2 FWD/BWD  also write one byte per output row at ext.flags_off in the shared memory: 1 if the row holds a value with
//             |v| >= 60000 or a non-finite value (out of fp16's range: the client re-sends that row scaled down);
//             ext.n_flagged = number of such rows, ext.m_bucket = the padded M, ext.mode = backward kind (1 OUT_PROD,
//             2 transposed copy)
//   v2 INFO   writes a JSON description at shared-memory offset 0 (ext.info_len bytes): version, layout (in_off,
//             out_off, flags_off), buckets, max_tokens, and per projection name, type, k, n and the backward per bucket
//             ('o' OUT_PROD, 't' transposed copy, '-' none)
//   layout    input at in_off = 0, output at out_off, row flags at flags_off (both reported by INFO, so a later
//             zero-copy server can place them elsewhere); a v1 client's output at shm_size / 2 also fits
//   status    0 ok, 1 bad request (op, projection, M = 0 or > the largest bucket), 2 offsets outside the shared region,
//             3 backend compute failed, 4 no backward for this projection and bucket
// DSP errors abort the process inside ggml (they cannot be caught): a client sees EOF on the socket and must treat it as
// a crash (research/nputrain/npu_gemm/supervise.sh restarts the server and resumes the trainer from its checkpoint).
//
// usage: npu-gemm-server --model <hf dir> --names <file: one safetensors name per line, line i = projection i>
//          --socket <path|@name> [--dev HTP0] [--type-rule 'linear_attn=f16,default=q8_0' | --type f16]
//          [--bwd auto|out_prod|transposed|none] [--transposed] [--outprod-types f16,q8_0] [--max-tokens 2048]
//          [--buckets 32,64,...] [--check-buckets 32,512|all] [--check-nmse 1e-6 | f16=1e-6,q8_0=1e-4] [--no-selfcheck]
//          [--no-sweep] [--probe-strict] [--io auto|api] [-t threads]

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <nlohmann/json.hpp>

#include <errno.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <thread>
#include <vector>

using json = nlohmann::json;

static const uint32_t PROTO_VERSION = 2;
enum : uint32_t { OP_FWD = 1, OP_BWD = 2, OP_INFO = 3, OP_QUIT = 4 };
static const uint32_t REQ_F_V2 = 1;  // request flag: v2 reply (rsp_t + rsp_ext_t) and row flags
enum : int32_t { ST_OK = 0, ST_BAD_REQ = 1, ST_RANGE = 2, ST_COMPUTE = 3, ST_NO_BWD = 4 };
enum : uint8_t { BWD_NONE = 0, BWD_OUTPROD = 1, BWD_TRANSPOSED = 2 };
static const char  BWD_CHAR[3] = {'-', 'o', 't'};
static const float FLAG_LIMIT  = 60000.0f;  // |v| at or above this (or non-finite) flags the row: fp16 tops out at 65504

#pragma pack(push, 1)
struct req_t {
    uint32_t op, proj, m, flags;
    uint64_t in_off, out_off;
};
struct rsp_t {
    int32_t  status;
    uint32_t n_proj;
    float    ms_in, ms_compute, ms_out;  // hello: ms_in = protocol version
    uint64_t shm_size;
};
struct rsp_ext_t {  // v2 only, after rsp_t
    uint32_t version, n_flagged, m_bucket, mode;
    uint64_t flags_off, info_len;
};
#pragma pack(pop)
static_assert(sizeof(req_t) == 32, "req_t");
static_assert(sizeof(rsp_t) == 28, "rsp_t");
static_assert(sizeof(rsp_ext_t) == 32, "rsp_ext_t");

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ---------------------------------------------------------------------------------------------------------------------
// weights from the safetensors checkpoint

struct st_tensor {
    std::string file;
    uint64_t    begin = 0, end = 0;
    int64_t     rows = 0, cols = 0;
};

// safetensors index: name -> (shard, byte range, shape); bf16 2D tensors only
static std::map<std::string, st_tensor> read_index(const std::string & dir) {
    std::map<std::string, st_tensor> out;
    std::vector<std::string> shards;
    std::ifstream idx(dir + "/model.safetensors.index.json");
    if (idx) {
        json j = json::parse(idx);
        for (auto & kv : j["weight_map"].items()) {
            const std::string s = kv.value();
            if (std::find(shards.begin(), shards.end(), s) == shards.end()) shards.push_back(s);
        }
    } else {
        shards.push_back("model.safetensors");
    }
    for (const auto & s : shards) {
        const std::string path = dir + "/" + s;
        FILE * f = fopen(path.c_str(), "rb");
        if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(1); }
        uint64_t hlen = 0;
        if (fread(&hlen, 8, 1, f) != 1) { fprintf(stderr, "bad header in %s\n", path.c_str()); exit(1); }
        std::string h(hlen, '\0');
        if (fread(h.data(), 1, hlen, f) != hlen) { fprintf(stderr, "bad header in %s\n", path.c_str()); exit(1); }
        fclose(f);
        json j = json::parse(h);
        for (auto & kv : j.items()) {
            if (kv.key() == "__metadata__") continue;
            auto & v = kv.value();
            if (v["dtype"] != "BF16" || v["shape"].size() != 2) continue;
            st_tensor t;
            t.file  = path;
            t.begin = 8 + hlen + v["data_offsets"][0].get<uint64_t>();
            t.end   = 8 + hlen + v["data_offsets"][1].get<uint64_t>();
            t.rows  = v["shape"][0].get<int64_t>();
            t.cols  = v["shape"][1].get<int64_t>();
            out[kv.key()] = t;
        }
    }
    return out;
}

// f(r0, r1) on nth threads over [0, rows)
template <class F> static void parallel_rows(int64_t rows, int nth, F f) {
    nth = (int) std::max<int64_t>(1, std::min<int64_t>(nth, rows));
    if (nth == 1) { f((int64_t) 0, rows); return; }
    std::vector<std::thread> th;
    for (int t = 0; t < nth; t++) th.emplace_back(f, rows * t / nth, rows * (t + 1) / nth);
    for (auto & x : th) x.join();
}

static void read_bf16_as_f32(const st_tensor & t, std::vector<float> & dst, int nth) {
    const size_t n = (size_t) t.rows * t.cols;
    std::vector<uint16_t> raw(n);
    FILE * f = fopen(t.file.c_str(), "rb");
    if (!f || fseeko(f, (off_t) t.begin, SEEK_SET) != 0 || fread(raw.data(), 2, n, f) != n) {
        fprintf(stderr, "cannot read %s\n", t.file.c_str());
        exit(1);
    }
    fclose(f);
    dst.resize(n);
    parallel_rows(t.rows, nth, [&](int64_t r0, int64_t r1) {
        for (size_t i = (size_t) r0 * t.cols; i < (size_t) r1 * t.cols; i++) {
            const uint32_t u = (uint32_t) raw[i] << 16;
            memcpy(&dst[i], &u, 4);
        }
    });
}

static std::vector<float> transpose(const std::vector<float> & src, int64_t rows, int64_t cols, int nth) {
    std::vector<float> dst(src.size());
    const int64_t B = 64;
    parallel_rows((cols + B - 1) / B, nth, [&](int64_t b0, int64_t b1) {
        for (int64_t cb = b0 * B; cb < std::min(cols, b1 * B); cb += B)
            for (int64_t rb = 0; rb < rows; rb += B)
                for (int64_t r = rb; r < std::min(rows, rb + B); r++)
                    for (int64_t c = cb; c < std::min(cols, cb + B); c++) dst[(size_t) c * rows + r] = src[(size_t) r * cols + c];
    });
    return dst;
}

// f32 [rows][cols] -> the type's bytes (rows of cols elements), as uploaded
static void encode(ggml_type type, const std::vector<float> & f32, int64_t rows, int64_t cols, std::vector<uint8_t> & out,
                   int nth) {
    const size_t rs = ggml_row_size(type, cols);
    out.resize(rs * rows);
    parallel_rows(rows, nth, [&](int64_t r0, int64_t r1) {
        if (r1 <= r0) return;
        if (type == GGML_TYPE_F32) {
            memcpy(out.data() + rs * r0, f32.data() + (size_t) r0 * cols, rs * (r1 - r0));
        } else if (type == GGML_TYPE_F16) {
            ggml_fp32_to_fp16_row(f32.data() + (size_t) r0 * cols, (ggml_fp16_t *) (out.data() + rs * r0), (r1 - r0) * cols);
        } else {
            ggml_quantize_chunk(type, f32.data(), out.data(), r0 * cols, r1 - r0, cols, nullptr);
        }
    });
}

// the type's bytes -> f32 [rows][cols], with ggml's own conversion
static std::vector<float> decode(ggml_type type, const std::vector<uint8_t> & enc, int64_t rows, int64_t cols, int nth) {
    std::vector<float> out((size_t) rows * cols);
    const size_t rs = ggml_row_size(type, cols);
    const auto * tr = ggml_get_type_traits(type);
    parallel_rows(rows, nth, [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; r++) {
            if (type == GGML_TYPE_F32) memcpy(out.data() + (size_t) r * cols, enc.data() + rs * r, rs);
            else tr->to_float(enc.data() + rs * r, out.data() + (size_t) r * cols, cols);
        }
    });
    return out;
}

// the f32 values a projection's graphs compute with: W as stored ([n][k]) or its transposed copy as stored ([k][n])
static std::vector<float> stored_weights(const st_tensor & t, ggml_type type, bool transposed, int nth) {
    std::vector<float> f;
    read_bf16_as_f32(t, f, nth);
    int64_t rows = t.rows, cols = t.cols;
    if (transposed) {
        f = transpose(f, rows, cols, nth);
        std::swap(rows, cols);
    }
    std::vector<uint8_t> enc;
    encode(type, f, rows, cols, enc, nth);
    return decode(type, enc, rows, cols, nth);
}

static void upload(ggml_tensor * t, const std::vector<float> & f32, int nth) {
    std::vector<uint8_t> buf;
    encode(t->type, f32, t->ne[1], t->ne[0], buf, nth);
    if (buf.size() != ggml_nbytes(t)) { fprintf(stderr, "upload: size mismatch for %s\n", t->name); exit(1); }
    ggml_backend_tensor_set(t, buf.data(), 0, buf.size());
}

// ---------------------------------------------------------------------------------------------------------------------
// socket helpers

static bool send_fd(int sock, int fd, const void * data, size_t len) {
    struct msghdr msg = {};
    struct iovec iov = {(void *) data, len};
    char ctrl[CMSG_SPACE(sizeof(int))] = {};
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = ctrl;
    msg.msg_controllen = sizeof(ctrl);
    struct cmsghdr * c = CMSG_FIRSTHDR(&msg);
    c->cmsg_level = SOL_SOCKET;
    c->cmsg_type = SCM_RIGHTS;
    c->cmsg_len = CMSG_LEN(sizeof(int));
    memcpy(CMSG_DATA(c), &fd, sizeof(int));
    return sendmsg(sock, &msg, MSG_NOSIGNAL) == (ssize_t) len;
}

static bool read_full(int s, void * p, size_t n) {
    char * c = (char *) p;
    while (n) {
        ssize_t r = read(s, c, n);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        c += r;
        n -= (size_t) r;
    }
    return true;
}

static bool write_full(int s, const void * p, size_t n) {
    const char * c = (const char *) p;
    while (n) {
        ssize_t r = send(s, c, n, MSG_NOSIGNAL);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        c += r;
        n -= (size_t) r;
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// server state

static ggml_type parse_type(const std::string & s) {
    if (s == "f16") return GGML_TYPE_F16;
    if (s == "q8_0") return GGML_TYPE_Q8_0;
    if (s == "q4_0") return GGML_TYPE_Q4_0;
    if (s == "f32") return GGML_TYPE_F32;
    return GGML_TYPE_COUNT;
}

static std::vector<std::string> split(const std::string & s, char sep) {
    std::vector<std::string> out;
    size_t p = 0;
    while (p <= s.size()) {
        size_t q = s.find(sep, p);
        if (q == std::string::npos) q = s.size();
        if (q > p) out.push_back(s.substr(p, q - p));
        p = q + 1;
    }
    return out;
}

struct call_graph {
    ggml_context * ctx = nullptr;
    ggml_cgraph *  g   = nullptr;
    ggml_tensor *  in  = nullptr;  // x [k, mb] (FWD) or dY [n, mb] (BWD), at the activation buffer's start
    ggml_tensor *  out = nullptr;  // y [n, mb] or dX [k, mb], at out_at
};

struct proj_t {
    std::string   name;
    ggml_type     type = GGML_TYPE_COUNT;
    int64_t       k = 0, n = 0;  // PyTorch weight [n, k]: y = x W^T
    ggml_tensor * W = nullptr, * Wt = nullptr;
    std::vector<call_graph> fwd, bwd;       // per bucket
    std::vector<uint8_t>    bwd_mode;       // per bucket
};

struct server {
    ggml_backend_t        be = nullptr;
    std::string           dev_name;
    bool                  direct = false;  // activation buffer is host memory read/written with memcpy
    std::vector<proj_t>   P;
    std::vector<int>      buckets;
    ggml_backend_buffer_t abuf = nullptr;
    char *                abase = nullptr;
    size_t                in_region = 0, out_at = 0, out_region = 0;
    size_t                in_dirty = 0;  // the input region may be non-zero below this offset (zero above it)
    std::vector<uint8_t>  zeros;
    char *                shm = nullptr;
    size_t                shm_size = 0, out_off = 0, flags_off = 0;
    double                weights_gb = 0;
    std::map<std::string, double> gb_by_type;
    json                  selfcheck = json::array();
    // statistics since start
    uint64_t n_fwd = 0, n_bwd = 0, n_err = 0, n_flag_rows = 0;
    double   ms_in = 0, ms_compute = 0, ms_out = 0;
};

static int bucket_index(const std::vector<int> & b, uint32_t m) {
    return (int) (std::lower_bound(b.begin(), b.end(), (int) m) - b.begin());
}

static void zero_range(server & s, ggml_tensor * t, size_t off, size_t len) {
    if (s.direct) { memset((char *) t->data + off, 0, len); return; }
    while (len) {
        const size_t c = std::min(len, s.zeros.size());
        ggml_backend_tensor_set(t, s.zeros.data(), off, c);
        off += c;
        len -= c;
    }
}

// copy rows x cols floats and flag rows with a value outside fp16's safe range (or non-finite); returns the count
static uint32_t copy_scan(const float * src, float * dst, int64_t rows, int64_t cols, uint8_t * flags) {
    uint32_t n = 0;
    for (int64_t r = 0; r < rows; r++) {
        const float * a = src + r * cols;
        float *       d = dst + r * cols;
        uint32_t      bad = 0;
        for (int64_t j = 0; j < cols; j++) {
            const float v = a[j];
            d[j] = v;
            bad |= (uint32_t) !(std::fabs(v) < FLAG_LIMIT);  // NaN compares false: flagged
        }
        flags[r] = (uint8_t) (bad != 0);
        n += bad != 0;
    }
    return n;
}

static uint32_t scan(const float * src, int64_t rows, int64_t cols, uint8_t * flags) {
    uint32_t n = 0;
    for (int64_t r = 0; r < rows; r++) {
        const float * a = src + r * cols;
        uint32_t      bad = 0;
        for (int64_t j = 0; j < cols; j++) bad |= (uint32_t) !(std::fabs(a[j]) < FLAG_LIMIT);
        flags[r] = (uint8_t) (bad != 0);
        n += bad != 0;
    }
    return n;
}

// one FWD or BWD call: shm[in_off] (M rows) -> graph of the request's bucket -> shm[out_off] (M rows), row flags (v2)
static void serve_call(server & s, const req_t & q, bool v2, rsp_t & r, rsp_ext_t & e) {
    r = {ST_OK, (uint32_t) s.P.size(), 0, 0, 0, s.shm_size};
    e = {PROTO_VERSION, 0, 0, 0, s.flags_off, 0};
    const bool bwd = q.op == OP_BWD;
    if ((q.op != OP_FWD && !bwd) || q.proj >= (uint32_t) s.P.size() || q.m == 0 || q.m > (uint32_t) s.buckets.back()) {
        r.status = ST_BAD_REQ;
        return;
    }
    proj_t &  p  = s.P[q.proj];
    const int bi = bucket_index(s.buckets, q.m);
    const int mb = s.buckets[bi];
    e.m_bucket = (uint32_t) mb;
    if (bwd) {
        e.mode = p.bwd_mode[bi];
        if (p.bwd_mode[bi] == BWD_NONE) {
            r.status = ST_NO_BWD;
            return;
        }
    }
    call_graph &  cg   = bwd ? p.bwd[bi] : p.fwd[bi];
    const int64_t kin  = bwd ? p.n : p.k, nout = bwd ? p.k : p.n;
    const size_t  in_n = (size_t) kin * q.m * sizeof(float), out_n = (size_t) nout * q.m * sizeof(float);
    const size_t  pad_n = (size_t) kin * mb * sizeof(float);
    if (q.in_off > s.shm_size || in_n > s.shm_size - q.in_off || q.out_off > s.shm_size || out_n > s.shm_size - q.out_off ||
        (v2 && q.out_off < s.flags_off + q.m && s.flags_off < q.out_off + out_n)) {  // v2: the output must not cover the flags
        r.status = ST_RANGE;
        return;
    }

    const double t0 = now_ms();
    if (s.direct) memcpy(cg.in->data, s.shm + q.in_off, in_n);
    else ggml_backend_tensor_set(cg.in, s.shm + q.in_off, 0, in_n);
    // padded rows are zero: clear what an earlier, larger call may have left there
    const size_t zend = std::min(pad_n, s.in_dirty);
    if (zend > in_n) zero_range(s, cg.in, in_n, zend - in_n);
    s.in_dirty = s.in_dirty > pad_n ? s.in_dirty : in_n;
    const double t1 = now_ms();
    const ggml_status st = ggml_backend_graph_compute(s.be, cg.g);
    const double t2 = now_ms();
    if (st != GGML_STATUS_SUCCESS) {
        r.status = ST_COMPUTE;
        s.n_err++;
        fprintf(stderr, "npu-gemm-server: graph_compute failed (%d): op %u proj %u (%s) m %u bucket %d\n", (int) st, q.op,
                q.proj, p.name.c_str(), q.m, mb);
        return;
    }
    uint8_t * fl = v2 ? (uint8_t *) s.shm + s.flags_off : nullptr;
    uint32_t  nf = 0;
    if (s.direct) {
        if (fl) nf = copy_scan((const float *) cg.out->data, (float *) (s.shm + q.out_off), q.m, nout, fl);
        else memcpy(s.shm + q.out_off, cg.out->data, out_n);
    } else {
        ggml_backend_tensor_get(cg.out, s.shm + q.out_off, 0, out_n);
        if (fl) nf = scan((const float *) (s.shm + q.out_off), q.m, nout, fl);
    }
    const double t3 = now_ms();
    e.n_flagged = nf;
    r.ms_in = (float) (t1 - t0);
    r.ms_compute = (float) (t2 - t1);
    r.ms_out = (float) (t3 - t2);
    (bwd ? s.n_bwd : s.n_fwd)++;
    s.n_flag_rows += nf;
    s.ms_in += t1 - t0;
    s.ms_compute += t2 - t1;
    s.ms_out += t3 - t2;
}

static json info_json(const server & s) {
    json j;
    j["version"]    = PROTO_VERSION;
    j["n_proj"]     = s.P.size();
    j["dev"]        = s.dev_name;
    j["buckets"]    = s.buckets;
    j["max_tokens"] = s.buckets.back();
    j["layout"]     = {{"in_off", 0}, {"out_off", s.out_off}, {"flags_off", s.flags_off}, {"region_bytes", s.in_region},
                       {"shm_size", s.shm_size}, {"flag_limit", FLAG_LIMIT}};
    j["weights_gb"] = s.weights_gb;
    j["weights_gb_by_type"] = s.gb_by_type;
    json pr = json::array();
    for (const auto & p : s.P) {
        std::string b;
        for (uint8_t m : p.bwd_mode) b += BWD_CHAR[m];
        pr.push_back({{"name", p.name}, {"type", ggml_type_name(p.type)}, {"k", p.k}, {"n", p.n}, {"bwd", b}});
    }
    j["projections"] = pr;
    j["selfcheck"]   = s.selfcheck;
    return j;
}

// ---------------------------------------------------------------------------------------------------------------------
// graphs

static bool place(server & s, ggml_tensor * in, ggml_tensor * view, ggml_tensor * out) {
    if (ggml_backend_tensor_alloc(s.abuf, in, s.abase) != GGML_STATUS_SUCCESS) return false;
    if (view && ggml_backend_view_init(view) != GGML_STATUS_SUCCESS) return false;
    return ggml_backend_tensor_alloc(s.abuf, out, s.abase + s.out_at) == GGML_STATUS_SUCCESS;
}

static ggml_context * small_ctx() {
    ggml_init_params ip = {6 * ggml_tensor_overhead() + ggml_graph_overhead_custom(8, false), nullptr, true};
    return ggml_init(ip);
}

// kind: 0 FWD mul_mat(W, x), 1 BWD out_prod(W, transpose(dY)), 2 BWD mul_mat(Wt, dY)
static call_graph build_graph(server & s, proj_t & p, int mb, int kind) {
    call_graph cg;
    cg.ctx = small_ctx();
    ggml_tensor * view = nullptr;
    if (kind == 0) {
        cg.in  = ggml_new_tensor_2d(cg.ctx, GGML_TYPE_F32, p.k, mb);
        cg.out = ggml_mul_mat(cg.ctx, p.W, cg.in);
    } else if (kind == 1) {
        cg.in  = ggml_new_tensor_2d(cg.ctx, GGML_TYPE_F32, p.n, mb);
        view   = ggml_transpose(cg.ctx, cg.in);  // [mb, n], nb0 = 4 n, nb1 = 4: bound with view_init in place()
        cg.out = ggml_out_prod(cg.ctx, p.W, view);  // [k, mb]
    } else {
        cg.in  = ggml_new_tensor_2d(cg.ctx, GGML_TYPE_F32, p.n, mb);
        cg.out = ggml_mul_mat(cg.ctx, p.Wt, cg.in);
    }
    char nm[GGML_MAX_NAME];
    snprintf(nm, sizeof(nm), "%s.%d.%d", kind == 0 ? "fwd" : kind == 1 ? "op" : "bt", (int) (&p - s.P.data()), mb);
    ggml_set_name(cg.out, nm);
    if (!place(s, cg.in, view, cg.out)) {
        fprintf(stderr, "npu-gemm-server: cannot place the tensors of %s\n", nm);
        exit(1);
    }
    cg.g = ggml_new_graph_custom(cg.ctx, 8, false);
    ggml_build_forward_expand(cg.g, cg.out);
    return cg;
}

static void free_graph(call_graph & cg) {
    if (cg.ctx) ggml_free(cg.ctx);
    cg = call_graph();
}

// ---------------------------------------------------------------------------------------------------------------------
// self-check

static void fill_uniform(std::vector<float> & v, uint64_t seed, float scale) {
    uint64_t x = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    for (auto & f : v) {
        x = x * 6364136223846793005ULL + 1442695040888963407ULL;
        f = scale * (((float) (x >> 40) / (float) (1ULL << 24)) * 2.0f - 1.0f);
    }
}

// y[m][out] = x[m][in] w^T, w [out][in] row-major, on the ggml CPU backend in f32
static std::vector<float> ref_mul(ggml_backend_t cpu, const std::vector<float> & w, int64_t in, int64_t out,
                                  const std::vector<float> & x, int64_t m) {
    ggml_context * ctx = small_ctx();
    ggml_tensor *  W = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, in, out);
    ggml_tensor *  X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, in, m);
    ggml_tensor *  Y = ggml_mul_mat(ctx, W, X);
    ggml_cgraph *  g = ggml_new_graph_custom(ctx, 8, false);
    ggml_build_forward_expand(g, Y);
    ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    ggml_backend_tensor_set(W, w.data(), 0, ggml_nbytes(W));
    ggml_backend_tensor_set(X, x.data(), 0, ggml_nbytes(X));
    std::vector<float> y((size_t) m * out);
    if (ggml_backend_graph_compute(cpu, g) != GGML_STATUS_SUCCESS) { fprintf(stderr, "CPU reference failed\n"); exit(1); }
    ggml_backend_tensor_get(Y, y.data(), 0, y.size() * sizeof(float));
    ggml_backend_buffer_free(b);
    ggml_free(ctx);
    return y;
}

struct nmse_t {
    double all = 0, row_max = 0;
};

static nmse_t nmse(const float * a, const std::vector<float> & ref, int64_t m, int64_t n) {
    nmse_t r;
    double num = 0, den = 0;
    for (int64_t i = 0; i < m; i++) {
        double rn = 0, rd = 0;
        for (int64_t j = 0; j < n; j++) {
            const double d = (double) a[i * n + j] - ref[i * n + j];
            rn += d * d;
            rd += (double) ref[i * n + j] * ref[i * n + j];
        }
        num += rn;
        den += rd;
        const double rv = rd > 0 ? rn / rd : (rn > 0 ? INFINITY : 0);
        r.row_max = std::max(r.row_max, std::isnan(rv) ? INFINITY : rv);
    }
    r.all = den > 0 ? num / den : (num > 0 ? INFINITY : 0);
    if (std::isnan(r.all)) r.all = INFINITY;
    return r;
}

// a call through the serving path; returns the status, output (M rows) and row flags in out / flags
static int32_t check_call(server & s, uint32_t op, uint32_t proj, uint32_t m, const std::vector<float> & in,
                          std::vector<float> & out, std::vector<uint8_t> & flags, uint32_t & n_flagged) {
    const proj_t & p   = s.P[proj];
    const int64_t  nout = op == OP_FWD ? p.n : p.k;
    memcpy(s.shm, in.data(), in.size() * sizeof(float));
    req_t     q = {op, proj, m, REQ_F_V2, 0, s.out_off};
    rsp_t     r;
    rsp_ext_t e;
    serve_call(s, q, true, r, e);
    out.assign((float *) (s.shm + s.out_off), (float *) (s.shm + s.out_off) + (size_t) nout * m);
    flags.assign((uint8_t *) s.shm + s.flags_off, (uint8_t *) s.shm + s.flags_off + m);
    n_flagged = e.n_flagged;
    return r.status;
}

static const char * value_class(float v) {
    if (std::isnan(v)) return "nan";
    if (std::isinf(v)) return "inf";
    if (std::fabs(v) == 65504.0f) return "saturated(65504)";
    return "finite";
}

struct check_opts {
    std::map<ggml_type, double> nmse_thr;
    double                      nmse_default = 1e-6;
    std::vector<int>            buckets;
    bool                        probe_strict = false;
    bool                        sweep = true;
};

// sweep: one call per (shape, other bucket, direction) at M = bucket - 7; these rows are compared with the CPU reference
static std::vector<int64_t> sample_rows(int64_t m) {
    std::vector<int64_t> r;
    for (int64_t i = 0; i < std::min<int64_t>(8, m); i++) r.push_back(i);                   // the first M tile
    for (int64_t i = 1; i <= 8; i++) r.push_back(m * i / 9);                                 // spread over M
    for (int64_t i = std::max<int64_t>(0, m - 8); i < m; i++) r.push_back(i);               // the last (partial) tile
    std::sort(r.begin(), r.end());
    r.erase(std::unique(r.begin(), r.end()), r.end());
    return r;
}

static bool run_selfcheck(server & s, const std::map<std::string, st_tensor> & index, const check_opts & o, int nth) {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, nth);
    bool ok = true;
    // per type: the first projection of every distinct (k, n) shape
    std::map<ggml_type, std::vector<int>> shapes;
    for (int i = 0; i < (int) s.P.size(); i++) {
        auto & v   = shapes[s.P[i].type];
        bool   seen = false;
        for (int j : v) seen |= s.P[j].k == s.P[i].k && s.P[j].n == s.P[i].n;
        if (!seen) v.push_back(i);
    }
    const int bmax = s.buckets.back();
    for (auto & kv : shapes) {
        const ggml_type t   = kv.first;
        const double    thr = o.nmse_thr.count(t) ? o.nmse_thr.at(t) : o.nmse_default;
        int             smallest = kv.second[0], widest = kv.second[0];  // widest: the longest backward K (= n)
        for (int i : kv.second) {
            if (s.P[i].k * s.P[i].n < s.P[smallest].k * s.P[smallest].n) smallest = i;
            if (s.P[i].n > s.P[widest].n) widest = i;
        }
        for (int pi : kv.second) {
            proj_t & p = s.P[pi];
            std::vector<int> ms;
            for (int b : o.buckets) ms.push_back(std::max(1, b - 7));  // not a multiple of 32: exercises the padding
            if (pi == smallest) {
                ms.push_back(1);
                ms.push_back(std::max(1, bmax - 7));
            }
            std::sort(ms.begin(), ms.end());
            ms.erase(std::unique(ms.begin(), ms.end()), ms.end());
            const st_tensor &  st = index.at(p.name);
            std::vector<float> w  = stored_weights(st, p.type, false, nth);  // [n][k]
            std::vector<float> wT;  // [k][n] for the backward: transposed W (OUT_PROD) or the stored transposed copy
            std::vector<float> wTt;
            for (int m : ms) {
                const int bi = bucket_index(s.buckets, m);
                for (uint32_t op : {OP_FWD, OP_BWD}) {
                    const bool bwd = op == OP_BWD;
                    const uint8_t mode = bwd ? p.bwd_mode[bi] : 0;
                    if (bwd && mode == BWD_NONE) continue;
                    const int64_t kin = bwd ? p.n : p.k, nout = bwd ? p.k : p.n;
                    std::vector<float> x((size_t) m * kin);
                    fill_uniform(x, (uint64_t) pi * 1000003 + m * 7 + op, bwd ? 64.0f : 1.0f);
                    std::vector<float> y1, y2;
                    std::vector<uint8_t> f1, f2;
                    uint32_t nf1 = 0, nf2 = 0;
                    const int32_t st1 = check_call(s, op, pi, m, x, y1, f1, nf1);
                    const int32_t st2 = check_call(s, op, pi, m, x, y2, f2, nf2);
                    const std::vector<float> * wr = &w;
                    if (bwd) {
                        if (mode == BWD_OUTPROD) {
                            if (wT.empty()) wT = transpose(w, p.n, p.k, nth);
                            wr = &wT;
                        } else {
                            if (wTt.empty()) wTt = stored_weights(st, p.type, true, nth);
                            wr = &wTt;
                        }
                    }
                    const std::vector<float> ref = ref_mul(cpu, *wr, kin, nout, x, m);
                    const nmse_t e = nmse(y1.data(), ref, m, nout);
                    const bool same = st1 == ST_OK && st2 == ST_OK && memcmp(y1.data(), y2.data(), y1.size() * 4) == 0;
                    const bool pass = st1 == ST_OK && same && e.all <= thr && e.row_max <= 10 * thr && nf1 == 0;
                    ok &= pass;
                    const char * what = bwd ? (mode == BWD_OUTPROD ? "bwd(out_prod)" : "bwd(transposed)") : "fwd";
                    fprintf(stderr, "selfcheck: %-4s %-15s proj %3d (k %5lld n %5lld) M %4d bucket %4d: nmse %.2e (row max %.2e, "
                            "limit %.0e), repeat %s, flagged rows %u: %s\n", ggml_type_name(p.type), what, pi, (long long) p.k,
                            (long long) p.n, m, s.buckets[bi], e.all, e.row_max, thr, same ? "bit-identical" : "DIFFERS", nf1,
                            pass ? "ok" : "FAIL");
                    s.selfcheck.push_back({{"type", ggml_type_name(p.type)}, {"op", what}, {"proj", pi}, {"m", m},
                                           {"bucket", s.buckets[bi]}, {"nmse", e.all}, {"nmse_row_max", e.row_max},
                                           {"identical", same}, {"status", st1}, {"pass", pass}});
                }
            }
            // sweep: every bucket the calls above did not reach, once per direction, so that each graph a training run
            // can use has run before "listening" (a backend that falls back to another kernel for some M, e.g. HVX with
            // int8 activations when the HMX plan does not fit VTCM, or that aborts there, shows up now and not
            // mid-training). Output all finite, no row flagged, and the sampled rows against the CPU reference. The line
            // is started before the call, so a DSP abort leaves the call it died in as the log's last line.
            std::vector<char> reached(s.buckets.size(), 0);
            for (int m : ms) reached[bucket_index(s.buckets, m)] = 1;
            for (int bi = 0; o.sweep && bi < (int) s.buckets.size(); bi++) {
                if (reached[bi]) continue;
                const int m = std::max(1, s.buckets[bi] - 7);
                for (uint32_t op : {OP_FWD, OP_BWD}) {
                    const bool    bwd  = op == OP_BWD;
                    const uint8_t mode = bwd ? p.bwd_mode[bi] : 0;
                    if (bwd && mode == BWD_NONE) continue;
                    const int64_t kin = bwd ? p.n : p.k, nout = bwd ? p.k : p.n;
                    const char *  what = bwd ? (mode == BWD_OUTPROD ? "bwd(out_prod)" : "bwd(transposed)") : "fwd";
                    std::vector<float> x((size_t) m * kin);
                    fill_uniform(x, (uint64_t) pi * 1000003 + m * 7 + op + 5, bwd ? 64.0f : 1.0f);
                    fprintf(stderr, "selfcheck: %-4s %-15s proj %3d (k %5lld n %5lld) M %4d bucket %4d sweep: ", ggml_type_name(p.type),
                            what, pi, (long long) p.k, (long long) p.n, m, s.buckets[bi]);
                    fflush(stderr);
                    std::vector<float> y;
                    std::vector<uint8_t> f;
                    uint32_t nf = 0;
                    const int32_t st1 = check_call(s, op, pi, m, x, y, f, nf);
                    bool finite = true;
                    for (float v : y) finite &= std::isfinite(v);
                    const std::vector<int64_t> rows = sample_rows(m);
                    std::vector<float> xs(rows.size() * kin), ys(rows.size() * nout);
                    for (size_t r = 0; r < rows.size(); r++) {
                        memcpy(&xs[r * kin], &x[rows[r] * kin], kin * sizeof(float));
                        memcpy(&ys[r * nout], &y[rows[r] * nout], nout * sizeof(float));
                    }
                    const std::vector<float> * wr = &w;
                    if (bwd) {
                        if (mode == BWD_OUTPROD) {
                            if (wT.empty()) wT = transpose(w, p.n, p.k, nth);
                            wr = &wT;
                        } else {
                            if (wTt.empty()) wTt = stored_weights(st, p.type, true, nth);
                            wr = &wTt;
                        }
                    }
                    const std::vector<float> ref = ref_mul(cpu, *wr, kin, nout, xs, (int64_t) rows.size());
                    const nmse_t e = nmse(ys.data(), ref, (int64_t) rows.size(), nout);
                    const bool pass = st1 == ST_OK && finite && nf == 0 && e.all <= thr && e.row_max <= 10 * thr;
                    ok &= pass;
                    fprintf(stderr, "%zu rows: nmse %.2e (row max %.2e, limit %.0e), %s, flagged rows %u: %s\n", rows.size(), e.all,
                            e.row_max, thr, finite ? "all finite" : "NON-FINITE output", nf, pass ? "ok" : "FAIL");
                    fflush(stderr);
                    s.selfcheck.push_back({{"type", ggml_type_name(p.type)}, {"op", what}, {"proj", pi}, {"m", m},
                                           {"bucket", s.buckets[bi]}, {"sweep", true}, {"rows", rows.size()},
                                           {"nmse", e.all}, {"nmse_row_max", e.row_max}, {"finite", finite},
                                           {"status", st1}, {"pass", pass}});
                }
            }
            if (pi != widest) continue;
            // overflow probes on the type's shape with the longest backward K (a K split is likeliest there), M = 25
            const uint32_t m = 25;
            const int      bi = bucket_index(s.buckets, m);
            {  // forward: row 1 = c sign(W[0, :]) so that y[1][0] = c sum|W[0, :]| ~ 2e5 (inputs stay in fp16's range)
                double S = 0;
                for (int64_t c = 0; c < p.k; c++) S += std::fabs(w[c]);
                const double cv = ggml_fp16_to_fp32(ggml_fp32_to_fp16((float) std::min(2.0e5 / std::max(S, 1e-30), 30000.0)));
                if (cv * S < 1.0e5) {
                    fprintf(stderr, "selfcheck: %s overflow probe (fwd) skipped: weights too small\n", ggml_type_name(p.type));
                } else {
                    std::vector<float> x((size_t) m * p.k);
                    fill_uniform(x, 99 + pi, 1.0f);
                    for (int64_t c = 0; c < p.k; c++) x[p.k + c] = (float) (w[c] >= 0 ? cv : -cv);
                    std::vector<float> y;
                    std::vector<uint8_t> f;
                    uint32_t nf = 0;
                    const int32_t st1 = check_call(s, OP_FWD, pi, m, x, y, f, nf);
                    bool others = false;
                    for (uint32_t i = 0; i < m; i++) others |= i != 1 && f[i];
                    const bool pass = st1 == ST_OK && f[1] && !others && nf == 1;
                    ok &= pass;
                    fprintf(stderr, "selfcheck: %-4s overflow probe fwd: y[1][0] expected %.3g, got %g (%s), row 1 %s, other rows "
                            "%s: %s\n", ggml_type_name(p.type), cv * S, y[p.n * 1], value_class(y[p.n * 1]),
                            f[1] ? "flagged" : "NOT flagged", others ? "FLAGGED" : "clean", pass ? "ok" : "FAIL");
                    s.selfcheck.push_back({{"type", ggml_type_name(p.type)}, {"op", "probe_fwd"}, {"proj", pi},
                                           {"value", std::isfinite(y[p.n]) ? json(y[p.n]) : json(value_class(y[p.n]))},
                                           {"class", value_class(y[p.n])}, {"pass", pass}});
                }
            }
            if (p.bwd_mode[bi] != BWD_NONE) {
                // backward: dx[1][c0] = sum_j dy[1][j] W[j][c0]; dy[1] = +c1 sign(W[j][c0]) over the first half of j and
                // -c2 sign over the second, so the halves' partial sums are about +2e5 and -1.5e5 (beyond fp16) and the
                // total 5e4 (within). c0: among the 8 columns with the largest sum_j |W[j][c]|, the first for which no
                // other column of that row reaches the flag limit (input channels with large weights are correlated)
                const int64_t h = p.n / 2;
                std::vector<std::pair<double, int64_t>> cand((size_t) p.k);
                for (int64_t c = 0; c < p.k; c++) cand[c] = {0.0, c};
                for (int64_t j = 0; j < p.n; j++)
                    for (int64_t c = 0; c < p.k; c++) cand[c].first += std::fabs(w[(size_t) j * p.k + c]);
                const size_t nc = std::min<size_t>(8, cand.size());
                std::partial_sort(cand.begin(), cand.begin() + nc, cand.end(), [](const auto & x, const auto & y) { return x.first > y.first; });
                int64_t c0 = -1;
                double  c1 = 0, c2 = 0;
                std::vector<double> drow((size_t) p.n), xrow((size_t) p.k);
                for (size_t ci = 0; ci < nc && h >= 32 && c0 < 0; ci++) {
                    const int64_t c = cand[ci].second;
                    double S1 = 0, S2 = 0;
                    for (int64_t j = 0; j < p.n; j++) (j < h ? S1 : S2) += std::fabs(w[(size_t) j * p.k + c]);
                    c1 = 2.0e5 / std::max(S1, 1e-30);
                    c2 = 1.5e5 / std::max(S2, 1e-30);
                    if (c1 > 30000 || c2 > 30000) continue;
                    // fp16-exact, so that the backend's fp16 input conversion adds no systematic error to the sums
                    c1 = ggml_fp16_to_fp32(ggml_fp32_to_fp16((float) c1));
                    c2 = ggml_fp16_to_fp32(ggml_fp32_to_fp16((float) c2));
                    for (int64_t j = 0; j < p.n; j++) drow[j] = (j < h ? c1 : -c2) * (w[(size_t) j * p.k + c] >= 0 ? 1 : -1);
                    std::fill(xrow.begin(), xrow.end(), 0.0);
                    for (int64_t j = 0; j < p.n; j++)
                        for (int64_t cc = 0; cc < p.k; cc++) xrow[cc] += drow[j] * w[(size_t) j * p.k + cc];
                    double mx = 0;
                    for (int64_t cc = 0; cc < p.k; cc++) mx = std::max(mx, std::fabs(xrow[cc]));
                    if (mx < 0.9 * FLAG_LIMIT) c0 = c;
                }
                if (c0 < 0) {
                    fprintf(stderr, "selfcheck: %s overflow probe (bwd) skipped: n %lld, or no column whose row stays in range\n",
                            ggml_type_name(p.type), (long long) p.n);
                } else {
                    std::vector<float> dy((size_t) m * p.n);
                    fill_uniform(dy, 77 + pi, 64.0f);
                    for (int64_t j = 0; j < p.n; j++) dy[p.n + j] = (float) drow[j];
                    const uint8_t mode = p.bwd_mode[bi];
                    if (mode == BWD_OUTPROD && wT.empty()) wT = transpose(w, p.n, p.k, nth);
                    if (mode == BWD_TRANSPOSED && wTt.empty()) wTt = stored_weights(st, p.type, true, nth);
                    const std::vector<float> ref = ref_mul(cpu, mode == BWD_OUTPROD ? wT : wTt, p.n, p.k, dy, m);
                    bool ref_ok = true;  // the true row 1 must stay within the flag limit for the probe to mean anything
                    for (int64_t c = 0; c < p.k; c++) ref_ok &= std::fabs(ref[p.k + c]) < 0.9 * FLAG_LIMIT;
                    std::vector<float> dx;
                    std::vector<uint8_t> f;
                    uint32_t nf = 0;
                    const int32_t st1 = check_call(s, OP_BWD, pi, m, dy, dx, f, nf);
                    bool others = false;
                    for (uint32_t i = 0; i < m; i++) others |= i != 1 && f[i];
                    double rel = 0;
                    const size_t at = (size_t) p.k + c0;  // dx[1][c0]
                    for (int64_t c = 0; c < p.k; c++) {
                        rel = std::max(rel, std::fabs((double) dx[p.k + c] - ref[p.k + c]) / std::max(1.0, std::fabs((double) ref[at])));
                    }
                    const char * verdict = !ref_ok ? "skipped (reference row out of range)"
                                         : f[1] ? "partial overflow flagged (the client re-sends the row)"
                                         : rel < 1e-2 ? "no partial overflow (single accumulation)"
                                         : "SILENT partial-sum overflow (row wrong and not flagged)";
                    const bool silent = ref_ok && !f[1] && rel >= 1e-2;
                    const bool pass = st1 == ST_OK && !others && !(silent && o.probe_strict);
                    ok &= pass;
                    fprintf(stderr, "selfcheck: %-4s overflow probe bwd(%s): dx[1][%lld] expected %.4g, got %g (%s), max rel err "
                            "row 1 %.2e, other rows %s: %s%s\n", ggml_type_name(p.type), mode == BWD_OUTPROD ? "out_prod" : "transposed",
                            (long long) c0, ref[at], dx[at], value_class(dx[at]), rel, others ? "FLAGGED" : "clean", verdict,
                            silent ? (o.probe_strict ? " (--probe-strict: refusing)" : " WARNING") : "");
                    s.selfcheck.push_back({{"type", ggml_type_name(p.type)}, {"op", "probe_bwd"}, {"proj", pi},
                                           {"mode", mode == BWD_OUTPROD ? "out_prod" : "transposed"}, {"verdict", verdict},
                                           {"column", c0}, {"class", value_class(dx[at])}, {"rel_err", rel},
                                           {"pass", pass}});
                }
            }
        }
    }
    ggml_backend_free(cpu);
    return ok;
}

// ---------------------------------------------------------------------------------------------------------------------

int main(int argc, char ** argv) {
    std::string model_dir, names_path, sock_path, dev_name = "HTP0", rule_str = "linear_attn=f16,default=q8_0";
    std::string bwd_str = "auto", outprod_types, bucket_str = "32,64,128,256,384,512,640,768,896,1024,1280,1536,1792,2048";
    std::string check_buckets_str = "32,512", check_nmse_str = "1e-6", io = "auto";
    bool transposed = false, selfcheck = true, probe_strict = false, sweep = true;
    int max_tokens = 2048, threads = 0;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(1); } return argv[++i]; };
        if (a == "--model") model_dir = next();
        else if (a == "--names") names_path = next();
        else if (a == "--socket") sock_path = next();
        else if (a == "--dev") dev_name = next();
        else if (a == "--type") rule_str = "default=" + next();
        else if (a == "--type-rule") rule_str = next();
        else if (a == "--bwd") bwd_str = next();
        else if (a == "--transposed") transposed = true;
        else if (a == "--outprod-types") outprod_types = next();
        else if (a == "--max-tokens") max_tokens = atoi(next().c_str());
        else if (a == "--buckets") bucket_str = next();
        else if (a == "--check-buckets") check_buckets_str = next();
        else if (a == "--check-nmse") check_nmse_str = next();
        else if (a == "--no-selfcheck") selfcheck = false;
        else if (a == "--no-sweep") sweep = false;
        else if (a == "--probe-strict") probe_strict = true;
        else if (a == "--io") io = next();
        else if (a == "-t") threads = atoi(next().c_str());
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 1; }
    }
    if (model_dir.empty() || names_path.empty() || sock_path.empty()) {
        fprintf(stderr, "usage: %s --model <hf dir> --names <file> --socket <path|@name> [--dev HTP0] "
                        "[--type-rule 'linear_attn=f16,default=q8_0' | --type f16|q8_0|q4_0|f32] [--bwd auto|out_prod|transposed|none] "
                        "[--transposed] [--outprod-types f16,q8_0] [--max-tokens 2048] [--buckets 32,64,...] "
                        "[--check-buckets 32,512|all] [--check-nmse 1e-6|f16=1e-6,q8_0=1e-4] [--no-selfcheck] [--no-sweep] "
                        "[--probe-strict] "
                        "[--io auto|api] [-t threads]\n", argv[0]);
        return 1;
    }
    signal(SIGPIPE, SIG_IGN);  // a client that disconnects mid-reply must not kill the server
    const int nth = threads > 0 ? threads : (int) std::max(1u, std::min(8u, std::thread::hardware_concurrency()));

    // type rule: "<substring>=<type>,...,default=<type>"; first match wins
    std::vector<std::pair<std::string, ggml_type>> rules;
    ggml_type def_type = GGML_TYPE_Q8_0;
    for (const auto & r : split(rule_str, ',')) {
        const size_t eq = r.find('=');
        const ggml_type t = eq == std::string::npos ? GGML_TYPE_COUNT : parse_type(r.substr(eq + 1));
        if (t == GGML_TYPE_COUNT) { fprintf(stderr, "bad type rule '%s' (pattern=f16|q8_0|q4_0|f32)\n", r.c_str()); return 1; }
        if (r.substr(0, eq) == "default") def_type = t;
        else rules.push_back({r.substr(0, eq), t});
    }
    const int bwd_policy = bwd_str == "auto" ? 0 : bwd_str == "out_prod" ? 1 : bwd_str == "transposed" ? 2 : bwd_str == "none" ? 3 : -1;
    if (bwd_policy < 0) { fprintf(stderr, "--bwd auto|out_prod|transposed|none\n"); return 1; }
    if (bwd_policy == 2) transposed = true;
    std::vector<ggml_type> op_types;
    for (const auto & t : split(outprod_types, ',')) {
        if (parse_type(t) == GGML_TYPE_COUNT) { fprintf(stderr, "bad --outprod-types entry %s\n", t.c_str()); return 1; }
        op_types.push_back(parse_type(t));
    }
    check_opts co;
    co.probe_strict = probe_strict;
    co.sweep        = sweep;
    for (const auto & e : split(check_nmse_str, ',')) {
        const size_t eq = e.find('=');
        if (eq == std::string::npos) co.nmse_default = atof(e.c_str());
        else {
            const ggml_type t = parse_type(e.substr(0, eq));
            if (t == GGML_TYPE_COUNT) { fprintf(stderr, "bad --check-nmse entry %s\n", e.c_str()); return 1; }
            co.nmse_thr[t] = atof(e.substr(eq + 1).c_str());
        }
    }

    server s;
    s.dev_name = dev_name;
    // buckets: multiples of 32 up to max_tokens rounded up to 32 (always included)
    if (max_tokens <= 0) { fprintf(stderr, "bad --max-tokens\n"); return 1; }
    const int bmax = (max_tokens + 31) / 32 * 32;
    for (const auto & b : split(bucket_str, ',')) {
        const int v = atoi(b.c_str());
        if (v <= 0 || v % 32) { fprintf(stderr, "bucket %s is not a positive multiple of 32\n", b.c_str()); return 1; }
        if (v < bmax) s.buckets.push_back(v);
    }
    s.buckets.push_back(bmax);
    std::sort(s.buckets.begin(), s.buckets.end());
    s.buckets.erase(std::unique(s.buckets.begin(), s.buckets.end()), s.buckets.end());
    for (const auto & b : split(check_buckets_str, ',')) {  // "all": every bucket, full rows (slow; the sweep samples rows)
        if (b == "all") { co.buckets.insert(co.buckets.end(), s.buckets.begin(), s.buckets.end()); continue; }
        const int v = b == "max" ? bmax : atoi(b.c_str());
        if (v > 0) co.buckets.push_back(s.buckets[bucket_index(s.buckets, (uint32_t) std::min(v, bmax))]);
    }
    const int NB = (int) s.buckets.size();

    std::vector<std::string> names;
    {
        std::ifstream f(names_path);
        std::string l;
        while (std::getline(f, l)) {
            while (!l.empty() && (l.back() == '\r' || l.back() == ' ')) l.pop_back();
            if (!l.empty()) names.push_back(l);
        }
    }
    auto index = read_index(model_dir);
    for (const auto & n : names) {
        if (!index.count(n)) { fprintf(stderr, "no bf16 2D tensor %s in %s\n", n.c_str(), model_dir.c_str()); return 1; }
    }

    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_name(dev_name.c_str());
    if (!dev) { fprintf(stderr, "no device %s\n", dev_name.c_str()); return 1; }
    s.be = ggml_backend_dev_init(dev, nullptr);
    if (!s.be) { fprintf(stderr, "cannot init %s\n", dev_name.c_str()); return 1; }
    if (threads > 0 && ggml_backend_is_cpu(s.be)) ggml_backend_cpu_set_n_threads(s.be, threads);

    // weights: W [k = in, n = out] as PyTorch stores them (rows = outputs), each in its rule's type
    const int NP = (int) names.size();
    s.P.resize(NP);
    int64_t kmax = 0, nmax = 0;
    ggml_init_params wp = {(size_t) (NP + 4) * ggml_tensor_overhead(), nullptr, true};
    ggml_context * wctx = ggml_init(wp);
    for (int p = 0; p < NP; p++) {
        proj_t & P = s.P[p];
        const auto & t = index[names[p]];
        P.name = names[p];
        P.type = def_type;
        for (const auto & r : rules) {
            if (P.name.find(r.first) != std::string::npos) { P.type = r.second; break; }
        }
        P.k = t.cols;
        P.n = t.rows;
        if (P.k % ggml_blck_size(P.type) || (transposed && P.n % ggml_blck_size(P.type))) {
            fprintf(stderr, "%s [%lld x %lld] does not fit %s blocks\n", P.name.c_str(), (long long) P.n, (long long) P.k,
                    ggml_type_name(P.type));
            return 1;
        }
        P.W = ggml_new_tensor_2d(wctx, P.type, P.k, P.n);
        ggml_set_name(P.W, ("w" + std::to_string(p)).c_str());
        kmax = std::max(kmax, P.k);
        nmax = std::max(nmax, P.n);
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(s.be);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, buft);
    if (!wbuf) { fprintf(stderr, "weight allocation failed\n"); return 1; }
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);  // before the upload: repack, DMA64 mapping
    const double t_load = now_ms();
    size_t wbytes = 0;
    for (int p = 0; p < NP; p++) {
        std::vector<float> f32;
        read_bf16_as_f32(index[names[p]], f32, nth);
        upload(s.P[p].W, f32, nth);
        wbytes += ggml_nbytes(s.P[p].W);
        s.gb_by_type[ggml_type_name(s.P[p].type)] += ggml_nbytes(s.P[p].W) / 1e9;
    }
    fprintf(stderr, "npu-gemm-server: %d projections on %s, %.2f GB of weights (", NP, dev_name.c_str(), wbytes / 1e9);
    for (const auto & kv : s.gb_by_type) fprintf(stderr, " %s %.2f GB", kv.first.c_str(), kv.second);
    fprintf(stderr, " ), loaded in %.1f s; rule '%s'\n", (now_ms() - t_load) / 1000, rule_str.c_str());

    // activation buffer: input region at the start, output region at out_at; every graph's tensors sit there
    {
        ggml_context * tctx = small_ctx();
        ggml_tensor * a = ggml_new_tensor_2d(tctx, GGML_TYPE_F32, std::max(kmax, nmax), s.buckets.back());
        const size_t region = ggml_backend_buft_get_alloc_size(buft, a);
        ggml_free(tctx);
        s.in_region  = (region + 4095) / 4096 * 4096;
        s.out_at     = s.in_region;
        s.out_region = s.in_region;
    }
    s.abuf = ggml_backend_buft_alloc_buffer(buft, s.out_at + s.out_region + 4096);
    if (!s.abuf) { fprintf(stderr, "activation allocation failed\n"); return 1; }
    s.abase    = (char *) ggml_backend_buffer_get_base(s.abuf);
    ggml_backend_buffer_clear(s.abuf, 0);
    s.in_dirty = 0;
    s.direct   = io == "auto" && (ggml_backend_buffer_is_host(s.abuf) || dev_name.rfind("HTP", 0) == 0);
    s.zeros.assign(1 << 20, 0);

    // graphs: forward for every bucket (must all be supported), backward as the policy allows
    int n_fwd_unsup = 0;
    for (int p = 0; p < NP; p++) {
        proj_t & P = s.P[p];
        P.bwd_mode.assign(NB, BWD_NONE);
        P.fwd.resize(NB);
        P.bwd.resize(NB);
        for (int b = 0; b < NB; b++) {
            P.fwd[b] = build_graph(s, P, s.buckets[b], 0);
            if (!ggml_backend_supports_op(s.be, P.fwd[b].out)) {
                if (n_fwd_unsup++ < 8) fprintf(stderr, "forward not supported: %s (%s) M bucket %d\n", P.name.c_str(),
                                                 ggml_type_name(P.type), s.buckets[b]);
            }
        }
        const bool try_op = (bwd_policy == 0 || bwd_policy == 1) &&
                            (op_types.empty() || std::find(op_types.begin(), op_types.end(), P.type) != op_types.end());
        if (!try_op) continue;
        for (int b = 0; b < NB; b++) {
            call_graph cg = build_graph(s, P, s.buckets[b], 1);
            if (ggml_backend_supports_op(s.be, cg.out)) {
                P.bwd[b] = cg;
                P.bwd_mode[b] = BWD_OUTPROD;
            } else {
                free_graph(cg);  // its tensor extras stay with the buffer: once per (projection, bucket), bounded
            }
        }
    }
    if (n_fwd_unsup) { fprintf(stderr, "npu-gemm-server: %d forward graphs not supported: refusing to start\n", n_fwd_unsup); return 2; }

    // transposed copies where the backward still has no OUT_PROD (all projections with --bwd transposed)
    ggml_context *        tctx = nullptr;
    ggml_backend_buffer_t tbuf = nullptr;
    std::vector<int> need_t;
    if (transposed && bwd_policy != 1 && bwd_policy != 3) {
        for (int p = 0; p < NP; p++) {
            const auto & m = s.P[p].bwd_mode;
            if (std::count(m.begin(), m.end(), BWD_NONE) > 0) need_t.push_back(p);
        }
    }
    if (!need_t.empty()) {
        ggml_init_params tp = {(size_t) (need_t.size() + 4) * ggml_tensor_overhead(), nullptr, true};
        tctx = ggml_init(tp);
        for (int p : need_t) {
            proj_t & P = s.P[p];
            P.Wt = ggml_new_tensor_2d(tctx, P.type, P.n, P.k);
            ggml_set_name(P.Wt, ("wt" + std::to_string(p)).c_str());
        }
        tbuf = ggml_backend_alloc_ctx_tensors_from_buft(tctx, buft);
        if (!tbuf) { fprintf(stderr, "transposed-copy allocation failed\n"); return 1; }
        ggml_backend_buffer_set_usage(tbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        size_t tbytes = 0;
        const double t0 = now_ms();
        for (int p : need_t) {
            proj_t & P = s.P[p];
            std::vector<float> f32;
            read_bf16_as_f32(index[P.name], f32, nth);
            upload(P.Wt, transpose(f32, P.n, P.k, nth), nth);
            tbytes += ggml_nbytes(P.Wt);
            for (int b = 0; b < NB; b++) {
                if (P.bwd_mode[b] != BWD_NONE) continue;
                call_graph cg = build_graph(s, P, s.buckets[b], 2);
                if (ggml_backend_supports_op(s.be, cg.out)) {
                    P.bwd[b] = cg;
                    P.bwd_mode[b] = BWD_TRANSPOSED;
                } else {
                    free_graph(cg);
                }
            }
        }
        wbytes += tbytes;
        s.gb_by_type["transposed copies"] = tbytes / 1e9;
        fprintf(stderr, "npu-gemm-server: transposed copies for %zu projections, %.2f GB, in %.1f s\n", need_t.size(),
                tbytes / 1e9, (now_ms() - t0) / 1000);
    }
    s.weights_gb = wbytes / 1e9;
    {
        std::map<std::string, std::map<char, int>> cnt;  // type -> mode char -> (projection, bucket) pairs
        int full_none = 0;
        for (const auto & P : s.P) {
            for (uint8_t m : P.bwd_mode) cnt[ggml_type_name(P.type)][BWD_CHAR[m]]++;
            full_none += std::count(P.bwd_mode.begin(), P.bwd_mode.end(), BWD_NONE) == NB;
        }
        fprintf(stderr, "npu-gemm-server: backward (projection x bucket, %d buckets):", NB);
        for (const auto & kv : cnt) {
            fprintf(stderr, " %s [", kv.first.c_str());
            for (const auto & m : kv.second) fprintf(stderr, " %s %d", m.first == 'o' ? "out_prod" : m.first == 't' ? "transposed" : "none", m.second);
            fprintf(stderr, " ]");
        }
        fprintf(stderr, "; %d projections without any backward (BWD answers status %d)\n", full_none, ST_NO_BWD);
    }

    // shared memory for the client: input region, output region, one flag byte per row
    s.out_off   = s.in_region;
    s.flags_off = s.in_region + s.out_region;
    s.shm_size  = s.flags_off + ((size_t) s.buckets.back() + 4095) / 4096 * 4096;
    const int memfd = (int) syscall(SYS_memfd_create, "npu-gemm", 0);
    if (memfd < 0 || ftruncate(memfd, (off_t) s.shm_size) != 0) { perror("memfd"); return 1; }
    s.shm = (char *) mmap(nullptr, s.shm_size, PROT_READ | PROT_WRITE, MAP_SHARED, memfd, 0);
    if (s.shm == MAP_FAILED) { perror("mmap"); return 1; }

    if (selfcheck) {
        const double t0 = now_ms();
        const bool ok = run_selfcheck(s, index, co, nth);
        fprintf(stderr, "npu-gemm-server: self-check %s in %.1f s\n", ok ? "passed" : "FAILED", (now_ms() - t0) / 1000);
        if (!ok) {
            fprintf(stderr, "npu-gemm-server: refusing to start\n");
            return 2;
        }
        s.n_fwd = s.n_bwd = s.n_flag_rows = 0;
        s.ms_in = s.ms_compute = s.ms_out = 0;
    } else {
        fprintf(stderr, "npu-gemm-server: WARNING self-check skipped (--no-selfcheck)\n");
    }

    // "@name" = Linux abstract socket (no file: Android's SELinux policy does not let the shell create socket files
    // under /data/local/tmp); anything else is a filesystem path
    int ls = socket(AF_UNIX, SOCK_STREAM, 0);
    struct sockaddr_un addr = {};
    addr.sun_family = AF_UNIX;
    socklen_t alen = sizeof(addr);
    const bool abstract_sock = sock_path[0] == '@';
    if (abstract_sock) {
        const std::string name = sock_path.substr(1);
        memcpy(addr.sun_path + 1, name.data(), std::min(name.size(), sizeof(addr.sun_path) - 2));
        alen = (socklen_t) (offsetof(struct sockaddr_un, sun_path) + 1 + name.size());
    } else {
        snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", sock_path.c_str());
        unlink(sock_path.c_str());
    }
    if (bind(ls, (struct sockaddr *) &addr, alen) != 0 || listen(ls, 1) != 0) { perror("socket"); return 1; }
    fprintf(stderr, "npu-gemm-server: protocol v%u, %d M buckets (%d..%d), %s I/O; listening on %s (shared memory %.0f MB)\n",
            PROTO_VERSION, NB, s.buckets.front(), s.buckets.back(), s.direct ? "direct" : "api", sock_path.c_str(), s.shm_size / 1e6);
    fflush(stderr);

    bool quit = false;
    while (!quit) {
        int cs = accept(ls, nullptr, nullptr);
        if (cs < 0) continue;
        rsp_t hello = {0, (uint32_t) NP, (float) PROTO_VERSION, 0, 0, s.shm_size};
        if (!send_fd(cs, memfd, &hello, sizeof(hello))) { close(cs); continue; }
        const uint64_t f0 = s.n_fwd, b0 = s.n_bwd, fl0 = s.n_flag_rows, e0 = s.n_err;
        req_t q;
        while (read_full(cs, &q, sizeof(q))) {
            const bool v2 = (q.flags & REQ_F_V2) != 0;
            rsp_t     r = {ST_OK, (uint32_t) NP, 0, 0, 0, s.shm_size};
            rsp_ext_t e = {PROTO_VERSION, 0, 0, 0, s.flags_off, 0};
            if (q.op == OP_QUIT) {
                quit = true;
            } else if (q.op == OP_INFO) {
                if (v2) {
                    const std::string j = info_json(s).dump();
                    if (j.size() > s.out_off) r.status = ST_RANGE;
                    else { memcpy(s.shm, j.data(), j.size()); e.info_len = j.size(); }
                }
            } else {
                serve_call(s, q, v2, r, e);
            }
            unsigned char out[sizeof(rsp_t) + sizeof(rsp_ext_t)];
            memcpy(out, &r, sizeof(r));
            memcpy(out + sizeof(r), &e, sizeof(e));
            if (!write_full(cs, out, sizeof(r) + (v2 ? sizeof(e) : 0)) || quit) break;
        }
        close(cs);
        fprintf(stderr, "npu-gemm-server: client gone after %llu fwd, %llu bwd calls, %llu flagged rows, %llu errors (total ms: in "
                "%.0f, compute %.0f, out %.0f)\n", (unsigned long long) (s.n_fwd - f0), (unsigned long long) (s.n_bwd - b0),
                (unsigned long long) (s.n_flag_rows - fl0), (unsigned long long) (s.n_err - e0), s.ms_in, s.ms_compute, s.ms_out);
        fflush(stderr);
    }
    close(ls);
    if (!abstract_sock) unlink(sock_path.c_str());
    munmap(s.shm, s.shm_size);
    close(memfd);
    for (auto & P : s.P) {
        for (auto & g : P.fwd) free_graph(g);
        for (auto & g : P.bwd) free_graph(g);
    }
    ggml_backend_buffer_free(s.abuf);
    if (tbuf) ggml_backend_buffer_free(tbuf);
    if (tctx) ggml_free(tctx);
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    ggml_backend_free(s.be);
    return 0;
}
