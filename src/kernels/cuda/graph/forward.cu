// A model's own steps of the forward pass, on an NVIDIA GPU: the KV cache, attention, the mixtures' routing, the
// recurrent and convolution states, the vision towers, inkling2_loop.
//
//   linear.cu: the matrix products      ops.cu: the operations between them      this file: a model's own steps
//
//   embedding (CPU) -upload-> rms_norm -> products (-> finish) -> rope -> kv_store -> attention -> ...
//                                                                                   ... -> logits -download->
//
// Like the other two, this is CUDA C that `tools/build_cuda_kernels.sh` compiles to `forward.ptx`, kept in the
// repository, and it must give the bits of the CPU code, which it follows step for step: each kernel names the
// Rust function it copies, and a test per kernel compares the two on random inputs. ops.cu says what makes that
// possible; the definitions the three share are in defined.cuh.
//
// A kernel that takes a `float*` it writes and also reads it ("in place") says so; the others never write what they
// read.

#include "defined.cuh"

// ---- a quantised KV cache (llama.cpp's q8_0 and q4_0 cache types) -----------------------------------------------
//
// A cache row is one token's K (or V) for all its heads, `width` values (a multiple of 32), in blocks of 32 along it
// (a block never crosses a head). `type` 1: Q8_0 (an f16 scale d and 32 int8 a block); 2: Q4_0 (an f16 d and 16
// bytes of nibbles, value j in the low nibble of byte j and value j + 16 in its high nibble). The values and scales
// are llama.cpp's blocks'; their place in GPU memory is tenslib's own: a row holds its blocks' scales first,
// padded to a multiple of 16 bytes, then its blocks' codes in order, so that 8 values' codes are one aligned 8-byte
// load (`cache8_load`). kv_row_bytes and `CacheType::row_bytes` give the same size.
// UPSTREAM llama.cpp f6d944f6d5d3 ggml/src/ggml-common.h block_q8_0, block_q4_0
static __device__ __forceinline__ u64 kv_scales_bytes(u32 width) { return ((u64)(width / 32) * 2 + 15) / 16 * 16; }
static __device__ __forceinline__ u64 kv_row_bytes(u32 width, u32 type) {
    return kv_scales_bytes(width) + (u64)(width / 32) * (type == 1 ? 32 : 16);
}

// One block of 32 floats `x` stored as `type`, as block `blk` of the cache row at `base` (rows of `width`): Q8_0 as
// quantize_row_q8_0 (algorithms.quantize_activations, its AVX form: q = rint(x * (127 / amax)), d = amax / 127), Q4_0 as
// quantize_row_q4_0_ref (algorithms.kv_cache q4_0_block: d = the value of largest magnitude (the first on ties) / -8,
// q = min(15, (int)(x / d + 8.5))).
static __device__ __forceinline__ void kv_quant_block(const float* x, unsigned char* base, u32 blk, u32 width, u32 type) {
    u16* scale = (u16*)base + blk;
    if (type == 1) {
        signed char* q = (signed char*)(base + kv_scales_bytes(width)) + 32 * blk;
        float amax = 0.0f;
        for (u32 j = 0; j < 32; j++) amax = fmaxf(amax, fabsf(x[j]));
        float d = amax / 127.0f;
        float id = amax != 0.0f ? 127.0f / amax : 0.0f;
        *scale = to_half(d);
        for (u32 j = 0; j < 32; j++) q[j] = (signed char)rintf(x[j] * id);
    } else {
        unsigned char* q = base + kv_scales_bytes(width) + 16 * blk;
        float amax = 0.0f, mx = 0.0f;
        for (u32 j = 0; j < 32; j++) {
            if (amax < fabsf(x[j])) amax = fabsf(x[j]), mx = x[j];
        }
        float d = mx / -8.0f;
        float id = d != 0.0f ? 1.0f / d : 0.0f;
        *scale = to_half(d);
        for (u32 j = 0; j < 16; j++) {
            u32 a = min(15u, (u32)(int)(x[j] * id + 8.5f));
            u32 c = min(15u, (u32)(int)(x[j + 16] * id + 8.5f));
            q[j] = (unsigned char)(a | (c << 4));
        }
    }
}

// `rows` rows of `width` floats of src stored as `type` (kv_quant_block), a thread per block of 32.
extern "C" __global__ void kv_store_quant(const float* src, unsigned char* dst, u64 rows, u32 width, u32 type) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u32 nb = width / 32;
    if (i >= rows * nb) return;
    u64 row = i / nb;
    u32 blk = (u32)(i % nb);
    kv_quant_block(src + row * width + 32 * blk, dst + row * kv_row_bytes(width, type), blk, width, type);
}

// A quantised cache's rotation and store in one launch, where K and V are both quantised and both rotated: each chunk of
// rot_k values of Q (rows of qw) rotated in place, and each chunk of K (rot_k values) and V (rot_v) rotated and stored
// into kd and vd (rows of kvw, as kv_store_quant). A block per chunk, of rot_k threads (rot_k >= rot_v); the rotation is
// fwht_chunks' (the same operations in the same order: the same bits), the store kv_quant_block's.
// With rope (chunks of rot_k = the head's whole d), RoPE of Q and K first, as rope_qk computes it (cs from the row's
// token, n_rot of the head's values in pairs, neox or not), then Q times q_scale where has_q_scale (Gemma 3 and
// Phi-3's query scale, as `scale`): the same operations as rope_qk, scale, then the rotation, so the same bits, with
// Q and K read and written once instead of twice. K's RoPE is kept in registers only: the cache is what is read.
extern "C" __global__ void kv_rotate_store(float* q, const float* k, const float* v, unsigned char* kd, unsigned char* vd,
                                           u64 rows, u32 qw, u32 kvw, u32 rot_k, u32 rot_v, u32 type_k, u32 type_v,
                                           const float* cs, u32 n_rot, u32 neox, u32 rope, float q_scale,
                                           u32 has_q_scale) {
    grid_start();
    // The same operations on the same values as fwht_chunks then kv_quant_block (the same bits), laid out for speed:
    // the butterflies of span below 32 between the lanes of a warp (each lane its value: the lower one of a pair takes
    // u + v, the upper u - v, as the shared-memory steps did), the larger ones through shared memory; and each warp's 32
    // values, which are one block of the cache's, quantised by the warp together (the largest magnitude by a
    // reduction; for Q4_0 the first of equal ones, as kv_quant_block's scan keeps). Before, every span cost the block a
    // barrier and four threads quantised the chunk's blocks one value at a time: 89 us a launch for Phi-4-mini's
    // 497-token prompt, about 7 times what its bytes take.
    __shared__ float s[1024];
    u32 qc = qw / rot_k, kc = kvw / rot_k, vc = kvw / rot_v;
    u32 per_row = qc + kc + vc;
    u64 row = (u64)blockIdx.x / per_row;
    u32 j = (u32)((u64)blockIdx.x % per_row);
    if (row >= rows) return;
    u32 t = threadIdx.x, lane = t % 32;
    u32 n, col, which;
    const float* src;
    if (j < qc) {
        which = 0, n = rot_k, col = j * rot_k, src = q + row * qw + col;
    } else if (j < qc + kc) {
        which = 1, n = rot_k, col = (j - qc) * rot_k, src = k + row * kvw + col;
    } else {
        which = 2, n = rot_v, col = (j - qc - kc) * rot_v, src = v + row * kvw + col;
    }
    float scale = 1.0f / sqrtf((float)n);
    // Lanes past n (V's chunks may be shorter than the block) carry a 0 through the shuffles and are not stored.
    float x = t < n ? src[t] : 0.0f;
    if (rope && which != 2) {
        // Value t's partner in its pair: t ^ 1, or t +- n_rot / 2 (neox, through shared memory); values from n_rot
        // on are not rotated.
        u32 pairs = n_rot / 2;
        float partner;
        if (neox) {
            s[t] = x;
            __syncthreads();
            partner = t < n_rot ? s[t < pairs ? t + pairs : t - pairs] : 0.0f;
            __syncthreads();
        } else {
            partner = __shfl_xor_sync(0xffffffffu, x, 1);
        }
        if (t < n_rot) {
            u32 p = neox ? (t < pairs ? t : t - pairs) : t / 2;
            bool first = neox ? t < pairs : (t % 2) == 0;
            float c = cs[((u64)row * pairs + p) * 2], sn = cs[((u64)row * pairs + p) * 2 + 1];
            x = first ? x * c - partner * sn : partner * sn + x * c;
        }
    }
    if (which == 0 && has_q_scale) x = x * q_scale;
    x = x * scale;
    for (u32 span = 1; span < 32 && span < n; span *= 2) {
        float other = __shfl_xor_sync(0xffffffffu, x, span);
        x = (t & span) == 0 ? x + other : other - x;
    }
    for (u32 span = 32; span < n; span *= 2) {
        __syncthreads();
        if (t < n) s[t] = x;
        __syncthreads();
        if (t < n) {
            float other = s[t ^ span];
            x = (t & span) == 0 ? x + other : other - x;
        }
    }
    if (which == 0) {
        if (t < n) q[row * qw + col + t] = x;
        return;
    }
    if (t >= n) return;  // whole warps (n is a multiple of 32)
    u32 type = which == 1 ? type_k : type_v;
    unsigned char* base = (which == 1 ? kd : vd) + row * kv_row_bytes(kvw, type);
    u32 blk = col / 32 + t / 32;
    u16* sc = (u16*)base + blk;
    if (type == 1) {
        float amax = fabsf(x);
        for (u32 o = 16; o > 0; o /= 2) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        float d = amax / 127.0f;
        float id = amax != 0.0f ? 127.0f / amax : 0.0f;
        if (lane == 0) *sc = to_half(d);
        ((signed char*)(base + kv_scales_bytes(kvw)) + 32 * blk)[lane] = (signed char)rintf(x * id);
    } else {
        // The first value of the largest magnitude: (magnitude, lane) by the larger magnitude, then the lower lane.
        float amax = fabsf(x);
        u32 at = lane;
        for (u32 o = 16; o > 0; o /= 2) {
            float a2 = __shfl_xor_sync(0xffffffffu, amax, o);
            u32 at2 = __shfl_xor_sync(0xffffffffu, at, o);
            if (a2 > amax || (a2 == amax && at2 < at)) amax = a2, at = at2;
        }
        float mx = __shfl_sync(0xffffffffu, x, at);
        // kv_quant_block's scan starts from amax 0 and takes a value only if larger: an all-zero block keeps mx 0.
        if (amax == 0.0f) mx = 0.0f;
        float d = mx / -8.0f;
        float id = d != 0.0f ? 1.0f / d : 0.0f;
        if (lane == 0) *sc = to_half(d);
        u32 c = min(15u, (u32)(int)(x * id + 8.5f));
        u32 hi = __shfl_down_sync(0xffffffffu, c, 16);
        if (lane < 16) (base + kv_scales_bytes(kvw) + 16 * blk)[lane] = (unsigned char)(c | (hi << 4));
    }
}

// Value `col` of row `row` of a quantised cache, as float32: d * q.
static __device__ __forceinline__ float kv_value(const unsigned char* src, u64 row, u32 col, u32 width, u32 type) {
    const unsigned char* base = src + row * kv_row_bytes(width, type);
    float d = from_half(((const u16*)base)[col / 32]);
    const unsigned char* codes = base + kv_scales_bytes(width);
    if (type == 1) return d * (float)((const signed char*)codes)[col];
    u32 b = col / 32, j = col % 32;
    u32 q = j < 16 ? (codes[16 * b + j] & 15u) : (codes[16 * b + j - 16] >> 4);
    return ((float)q - 8.0f) * d;
}

// Rows first .. rows of a quantised cache as half precision, at their own places of dst: what the tensor-core attention
// of llama.cpp's CUDA backend reads (it converts quantised K and V to F16 first), and the prompt's attention kernels
// here. Converting from row 0 each time made a sliding window's layer convert the whole cache for every token:
// gemma-4-E2B at 14,700 tokens spent 1.5 ms of a generated token's 10 here.
// UPSTREAM llama.cpp f6d944f6d5d3 ggml/src/ggml-cuda/fattn-common.cuh launch_fattn: need_f16_K, need_f16_V
// A thread per 8 values (width is whole blocks of 32): one scale, the 8 codes, kv_value's d * q for each, one 16-byte
// store. A thread per value (a 64-bit division and a 2-byte store each) took 2 to 4% of a long prompt.
extern "C" __global__ void kv_dequant_half(const unsigned char* src, u16* dst, u64 first, u64 rows, u32 width,
                                           u32 type) {
    grid_start();
    u64 i = first * width + 8 * ((u64)blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= rows * width) return;
    u64 row = i / width;
    u32 col = (u32)(i % width), b = col / 32, j = col % 32;
    const unsigned char* base = src + row * kv_row_bytes(width, type);
    float d = from_half(((const u16*)base)[b]);
    const unsigned char* codes = base + kv_scales_bytes(width);
    u16 h[8];
    if (type == 1) {
        const signed char* c = (const signed char*)codes + col;
#pragma unroll
        for (u32 e = 0; e < 8; e++) h[e] = to_half(d * (float)c[e]);
    } else {
        // Values 0..15 of a block are its 16 bytes' low nibbles, 16..31 their high ones; 8 values lie in one half.
        const unsigned char* c = codes + 16 * b + j % 16;
        u32 shift = j < 16 ? 0u : 4u;
#pragma unroll
        for (u32 e = 0; e < 8; e++) h[e] = to_half(((float)((c[e] >> shift) & 15u) - 8.0f) * d);
    }
    *(uint4*)(dst + i) = make_uint4(h[0] | ((u32)h[1] << 16), h[2] | ((u32)h[3] << 16), h[4] | ((u32)h[5] << 16),
                                    h[6] | ((u32)h[7] << 16));
}

// Model::attention in three steps: the scores, their softmax, and the weighted sum of the values. For prompts
// the scores are products of exact.cu (`attention_scores_stream`, `attention_scores_exact`), from inputs that
// `attention_lanes_queries` and `attention_lanes_keys` below put in lane order.
//
//   q:      [n, n_head, d], after RoPE and scale
//   kc, vc: the cache of one layer, half precision, kvw = n_head_kv * d values per cached token
//   range:  for each token t, the cached tokens it sees: lo[t] = range[2t], hi[t] = range[2t + 1]
//           (the CPU's `visible` list, which is always a contiguous run)
//   scores: room for hi[t] - lo[t] floats per (t, h), `stride` apart
//   d:      at most MAX_HEAD
//   out:    [n, n_head, d]
//
// As on the CPU: score[m] = kq_scale * dot(q_h, k_j) for j = lo + m; softmax (max, exp, the defined
// sum, divide); out[i] = sum over m in order of score[m] * v_j[i], starting from 0. Each kernel below lays
// the work out its own way, and each gives these sums in these orders.
#define ATTENTION_THREADS 128
// The largest head size these kernels take (`MAX_HEAD` in src/kernels/cuda.rs): Gemma 4's full blocks
// have 512, deepseek2's absorbed attention 576 (kv_lora_rank 512 + d_rope 64).
#define MAX_HEAD 576
// The scores: score[m] = kq_scale * dot(q_h, k_j) for j = lo + m, each (token, head)'s row of `scores`
// `stride` floats long. Block (t, y, z) takes cached tokens z * SCORE_TOKENS .. (z + 1) * SCORE_TOKENS of
// token t's run, a thread per cached token, and `heads` of the query heads that share a kv head (kv head
// y / parts, heads (y % parts) * heads .. of its group of n_head / n_head_kv, parts = group / heads), whose
// queries it first copies to shared memory; so a thread reads its key once from memory for all of them.
// Each dot product is dot.rs's, carried out by one thread: 32 running sums, sum k taking values k, k + 32,
// ... with a fused multiply-add each, then steps 2 to 5 in their order, then the tail. Launch with
// SCORE_TOKENS threads, grid (n, n_head_kv * parts, ceil(longest run / SCORE_TOKENS)); d a multiple of 8,
// heads dividing the group, heads * d at most SCORE_QUERIES.
#define SCORE_TOKENS 128
#define SCORE_QUERIES 4096
extern "C" __global__ void __launch_bounds__(SCORE_TOKENS)
    attention_scores(const float* q, const u16* kc, const u32* range, float* scores, u32 n_head, u32 n_head_kv,
                     u32 d, u32 heads, float kq_scale, u64 stride) {
    __shared__ __align__(16) float qs[SCORE_QUERIES];
    u32 group = n_head / n_head_kv, parts = group / heads, kvw = n_head_kv * d;
    u32 t = blockIdx.x, kv = blockIdx.y / parts, first = kv * group + (blockIdx.y % parts) * heads;
    u32 lo = range[2 * t], hi = range[2 * t + 1], count = hi - lo;
    const float* qg = q + ((u64)t * n_head + first) * d;
    for (u32 i = threadIdx.x; i < heads * d; i += SCORE_TOKENS) qs[i] = qg[i];
    __syncthreads();
    u32 m = blockIdx.z * SCORE_TOKENS + threadIdx.x;
    if (m >= count) return;
    const u16* kj = kc + (u64)(lo + m) * kvw + (u64)kv * d;
    u32 whole = d - d % 32;
    for (u32 g = 0; g < heads; g++) {
        const float* qh = qs + g * d;
        float acc[32];
#pragma unroll
        for (u32 k = 0; k < 32; k++) acc[k] = 0.0f;
        // Step 1, 32 values at a time.
        for (u32 c = 0; c < whole; c += 32) {
#pragma unroll
            for (u32 part = 0; part < 4; part++) {
                uint4 h = *(const uint4*)(kj + c + 8 * part);
                u32 w[4] = {h.x, h.y, h.z, h.w};
#pragma unroll
                for (u32 e = 0; e < 4; e++) {
                    u32 k = 8 * part + 2 * e;
                    acc[k] = fmaf(qh[c + k], from_half((u16)(w[e] & 0xFFFFu)), acc[k]);
                    acc[k + 1] = fmaf(qh[c + k + 1], from_half((u16)(w[e] >> 16)), acc[k + 1]);
                }
            }
        }
        // Steps 2 to 5.
        float s8[8], s4[4];
#pragma unroll
        for (u32 k = 0; k < 8; k++) s8[k] = (acc[k] + acc[8 + k]) + (acc[16 + k] + acc[24 + k]);
#pragma unroll
        for (u32 k = 0; k < 4; k++) s4[k] = s8[k] + s8[k + 4];
        float sum = (s4[0] + s4[2]) + (s4[1] + s4[3]);
        // Step 6, the tail.
        for (u32 i = whole; i < d; i++) sum = fmaf(qh[i], from_half(kj[i]), sum);
        scores[((u64)t * n_head + first + g) * stride + m] = kq_scale * sum;
    }
}

// One step of the weighted sums' steps 2 to 5 across a warp, for C sums a lane: lanes `mask` apart add their pairs,
// the lane without `mask` keeping the first C / 2 sums and the other the rest, so each adds half of them (each
// addition the definition's: the same two operands, addition commutes). After the steps for masks 8, 16, 4, 2 and 1
// (as many as halve), a lane holds the finished sums whose index bits, highest first, are its own bits 8, 16, 4,
// 2, 1.
template <u32 C>
static __device__ __forceinline__ void halve_lanes(float* a, u32 mask, u32 lane) {
    bool upper = (lane & mask) != 0;
#pragma unroll
    for (u32 i = 0; i < C / 2; i++) {
        float send = upper ? a[i] : a[C / 2 + i], keep = upper ? a[C / 2 + i] : a[i];
        a[i] = keep + __shfl_xor_sync(0xFFFFFFFFu, send, mask);
    }
}

// The weighted sum of the values in the exact mode (`kernels::dot::weighted_sum`): for each (token, query head)
// and value i, 32 running sums from +0, sum k taking the visible keys j with j % 32 == k in key order, each with one
// fused multiply-add fma(p_j, v_j[i], sum); then the dot product's steps 2 to 5. Lane k of a warp is sum k: it walks
// keys k, k + 32, ... of the visible runs, and the five steps are shuffles between lanes 8, 16, 4, 2 and 1 apart,
// each lane adding its pair (every addition the definition's: addition commutes, and the shuffles pair the
// definition's operands). A unit is a (token, query head) of one KV head's group; a group's units read the same rows
// of values. Two kernels cut the work differently, with the same additions in the same order, so the same bits:
// `attention_values_lanes` for a few tokens and `attention_values_block_*` for prompts.
//
// `attention_values_lanes`: a warp per U units by V values (here one by eight), so that one token's attention has
// many warps, and LANE_AHEAD keys at a time: a lane reads the values and probabilities of its next LANE_AHEAD keys
// before it adds the first, in order, so that the reads of a long run wait together and not one after another.
// Launch with blocks of 32 * LANE_WARPS threads, grid (ceil(n * group / U), ceil(d / (V * LANE_WARPS)), n_head_kv);
// d a multiple of 8.
#define LANE_WARPS 4
#define LANE_AHEAD 8
template <u32 U, u32 V>
static __device__ __forceinline__ void values_lanes(const u16* vc, const u32* range, const float* scores, float* out,
                                                    u32 n, u32 n_head, u32 n_head_kv, u32 d, u64 stride) {
    static_assert(V == 4 || V == 8, "four or eight values a warp: 8 or 16 bytes of each row");
    u32 lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    u32 group = n_head / n_head_kv, kv = blockIdx.z, kvw = n_head_kv * d;
    u32 c0 = (blockIdx.y * LANE_WARPS + warp) * V;
    if (c0 >= d) return;
    u32 u0 = blockIdx.x * U, units = n * group;
    const float* prow[U];
    u32 lo[U], hi[U], head[U];
    u32 klo = 0xFFFFFFFFu, khi = 0;
#pragma unroll
    for (u32 u = 0; u < U; u++) {
        u32 unit = u0 + u, t = unit / group;
        head[u] = t * n_head + kv * group + unit % group;
        lo[u] = unit < units ? range[2 * t] : 0;
        hi[u] = unit < units ? range[2 * t + 1] : 0;
        prow[u] = scores + (u64)head[u] * stride;
        if (lo[u] < hi[u]) {
            klo = min(klo, lo[u]);
            khi = max(khi, hi[u]);
        }
    }
    float acc[U][V];
#pragma unroll
    for (u32 u = 0; u < U; u++) {
#pragma unroll
        for (u32 e = 0; e < V; e++) acc[u][e] = 0.0f;
    }
    const u16* col = vc + (u64)kv * d + c0;
    if (klo < khi) {
        for (u32 j0 = klo - klo % 32 + lane; j0 < khi; j0 += 32 * LANE_AHEAD) {
            // The next AHEAD keys' values and probabilities, all asked for before any is used.
            uint4 raw[LANE_AHEAD];
            float pr[LANE_AHEAD][U];
#pragma unroll
            for (u32 r = 0; r < LANE_AHEAD; r++) {
                u32 j = j0 + 32 * r;
                raw[r] = make_uint4(0, 0, 0, 0);
                if (j < khi) {
                    if (V == 8) {
                        raw[r] = *(const uint4*)(col + (u64)j * kvw);
                    } else {
                        uint2 h = *(const uint2*)(col + (u64)j * kvw);
                        raw[r].x = h.x, raw[r].y = h.y;
                    }
                }
#pragma unroll
                for (u32 u = 0; u < U; u++) pr[r][u] = (j >= lo[u] && j < hi[u]) ? prow[u][j - lo[u]] : 0.0f;
            }
            // Then each key in order: fma(p, v, sum) for the units that see it; the others skip it.
#pragma unroll
            for (u32 r = 0; r < LANE_AHEAD; r++) {
                u32 j = j0 + 32 * r;
                u32 w[4] = {raw[r].x, raw[r].y, raw[r].z, raw[r].w};
                float v[V];
#pragma unroll
                for (u32 e = 0; e < V / 2; e++) {
                    v[2 * e] = from_half((u16)(w[e] & 0xFFFFu));
                    v[2 * e + 1] = from_half((u16)(w[e] >> 16));
                }
#pragma unroll
                for (u32 u = 0; u < U; u++) {
                    if (j >= lo[u] && j < hi[u]) {
#pragma unroll
                        for (u32 e = 0; e < V; e++) acc[u][e] = fmaf(pr[r][u], v[e], acc[u][e]);
                    }
                }
            }
        }
    }
    static_assert(V == 8 && (U == 1 || U == 4), "the reductions below are for one or four units by eight values");
    float* a = acc[0];
    if (U == 1) {
        // Steps 2 to 5: eight sums a lane, halved at lanes 8, 16 and 4 apart, then lanes 2 and 1 apart in full.
        halve_lanes<8>(a, 8, lane);
        halve_lanes<4>(a, 16, lane);
        halve_lanes<2>(a, 4, lane);
        float x = a[0];
        x = x + __shfl_xor_sync(0xFFFFFFFFu, x, 2);
        x = x + __shfl_xor_sync(0xFFFFFFFFu, x, 1);
        u32 e = ((lane >> 3) & 1u) << 2 | ((lane >> 4) & 1u) << 1 | ((lane >> 2) & 1u);
        if (u0 < units && (lane & 3u) == 0) out[(u64)head[0] * d + c0 + e] = x;
    } else {
        // Steps 2 to 5: 32 sums a lane (sum u * 8 + e) halved at each of the five steps, so that a lane ends with
        // one: unit (its bits 8, 16), value (its bits 4, 2, 1).
        halve_lanes<32>(a, 8, lane);
        halve_lanes<16>(a, 16, lane);
        halve_lanes<8>(a, 4, lane);
        halve_lanes<4>(a, 2, lane);
        halve_lanes<2>(a, 1, lane);
        u32 u = ((lane >> 3) & 1u) << 1 | ((lane >> 4) & 1u);
        u32 e = ((lane >> 2) & 1u) << 2 | ((lane >> 1) & 1u) << 1 | (lane & 1u);
        if (u0 + u < units) out[(u64)head[u] * d + c0 + e] = a[0];
    }
}
// `attention_values_block_*`, for prompts: a block of WU * WV warps takes 8 WU units by 8 WV values, warp w units
// 8 (w / WV) .. + 8 by values 8 (w % WV) .. + 8, and stages KEYS keys at a time for all of them in shared memory, two
// stages deep, the next read into registers while one is summed: each unit's probabilities (key-major, so that a lane
// reads its eight units' in two 16-byte reads) and the rows of values, as halves. The probabilities are each a
// unit's own and read once for all the values a block covers, so a block covers as many as fit (the whole head, up
// to 128). Lane k of every warp takes keys k, k + 32, ... of a stage, which starts at a multiple of 32, so a lane is
// the definition's sum k throughout; a key a unit does not see is skipped, and a stage that all of a warp's units
// see in full is summed without checking. Launch with 32 WU WV threads, grid (ceil(n * group / (8 WU)),
// ceil(d / (8 WV)), n_head_kv); d a multiple of 8.
template <u32 WU, u32 WV, u32 KEYS>
static __device__ __forceinline__ void values_block(const u16* vc, const u32* range, const float* scores, float* out,
                                                    u32 n, u32 n_head, u32 n_head_kv, u32 d, u64 stride) {
    // Rows padded so that the 16-byte reads of a quarter-warp's eight keys fall in different banks.
    constexpr u32 T = 32 * WU * WV, UNITS = 8 * WU, VALUES = 8 * WV, PROW = UNITS + 4, VROW = VALUES + 8;
    constexpr u32 PROBS = UNITS * KEYS, PP = (PROBS + T - 1) / T, PIECES = KEYS * VALUES / 8, PV = (PIECES + T - 1) / T;
    static_assert(KEYS % 32 == 0, "stages of whole runs of 32 keys");
    __shared__ __align__(16) float ps[2][KEYS][PROW];
    __shared__ __align__(16) u16 vs[2][KEYS][VROW];
    __shared__ u32 los[UNITS], his[UNITS];
    __shared__ u64 rows[UNITS];
    u32 tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    u32 group = n_head / n_head_kv, kv = blockIdx.z, kvw = n_head_kv * d, units = n * group;
    u32 ub = blockIdx.x * UNITS, cb = blockIdx.y * VALUES;
    if (tid < UNITS) {
        u32 unit = ub + tid, t = min(unit, units - 1) / group;
        los[tid] = unit < units ? range[2 * t] : 0;
        his[tid] = unit < units ? range[2 * t + 1] : 0;
        rows[tid] = ((u64)t * n_head + kv * group + min(unit, units - 1) % group) * stride;
    }
    __syncthreads();
    u32 klo = 0xFFFFFFFFu, khi = 0;
    for (u32 i = 0; i < UNITS; i++) {
        if (los[i] < his[i]) klo = min(klo, los[i]), khi = max(khi, his[i]);
    }
    u32 us = 8 * (warp / WV), vsub = 8 * (warp % WV);
    u32 lo[8], hi[8];
    // The keys every unit of this warp sees: a stage inside them is summed without checking each key.
    u32 full_lo = 0, full_hi = 0xFFFFFFFFu;
#pragma unroll
    for (u32 u = 0; u < 8; u++) {
        lo[u] = los[us + u], hi[u] = his[us + u];
        full_lo = max(full_lo, lo[u]), full_hi = min(full_hi, hi[u]);
    }
    const u16* vbase = vc + (u64)kv * d + cb;
    float pr[PP];
    uint4 vr[PV];
    // Staging: float f = tid + T i of the stage's probabilities is unit f / KEYS, key f % KEYS; piece q = tid + T i
    // of its values is key q / WV, values 8 (q % WV) .. + 8.
    auto fetch = [&](u32 first) {
#pragma unroll
        for (u32 i = 0; i < PP; i++) {
            u32 f = min(tid + T * i, PROBS - 1), pu = f / KEYS, key = first + f % KEYS;
            pr[i] = key >= los[pu] && key < his[pu] ? scores[rows[pu] + key - los[pu]] : 0.0f;
        }
#pragma unroll
        for (u32 i = 0; i < PV; i++) {
            u32 q = tid + T * i, key = first + q / WV, at = 8 * (q % WV);
            vr[i] = make_uint4(0, 0, 0, 0);
            if (q < PIECES && key < khi && cb + at < d) vr[i] = *(const uint4*)(vbase + (u64)key * kvw + at);
        }
    };
    auto store = [&](u32 b) {
#pragma unroll
        for (u32 i = 0; i < PP; i++) {
            u32 f = tid + T * i;
            if (f < PROBS) ps[b][f % KEYS][f / KEYS] = pr[i];
        }
#pragma unroll
        for (u32 i = 0; i < PV; i++) {
            u32 q = tid + T * i, k = q / WV, at = 8 * (q % WV);
            if (q < PIECES) *(uint4*)&vs[b][k][at] = vr[i];
        }
    };
    float acc[8][8];
#pragma unroll
    for (u32 u = 0; u < 8; u++) {
#pragma unroll
        for (u32 e = 0; e < 8; e++) acc[u][e] = 0.0f;
    }
    if (klo < khi) {
        u32 first = klo - klo % 32, b = 0;
        fetch(first);
        store(0);
        __syncthreads();
        for (; first < khi; first += KEYS) {
            bool more = first + KEYS < khi;
            if (more) fetch(first + KEYS);
            // The stage's keys lane, lane + 32, ...: each this lane's sum's next, in order.
            if (first >= full_lo && first + KEYS <= full_hi) {
#pragma unroll
                for (u32 r = 0; r < KEYS / 32; r++) {
                    u32 k = lane + 32 * r;
                    uint4 h = *(const uint4*)&vs[b][k][vsub];
                    float4 pa = *(const float4*)&ps[b][k][us], pc = *(const float4*)&ps[b][k][us + 4];
                    float v[8] = {from_half((u16)(h.x & 0xFFFFu)), from_half((u16)(h.x >> 16)),
                                  from_half((u16)(h.y & 0xFFFFu)), from_half((u16)(h.y >> 16)),
                                  from_half((u16)(h.z & 0xFFFFu)), from_half((u16)(h.z >> 16)),
                                  from_half((u16)(h.w & 0xFFFFu)), from_half((u16)(h.w >> 16))};
                    float p8[8] = {pa.x, pa.y, pa.z, pa.w, pc.x, pc.y, pc.z, pc.w};
#pragma unroll
                    for (u32 u = 0; u < 8; u++) {
#pragma unroll
                        for (u32 e = 0; e < 8; e++) acc[u][e] = fmaf(p8[u], v[e], acc[u][e]);
                    }
                }
            } else {
#pragma unroll
                for (u32 r = 0; r < KEYS / 32; r++) {
                    u32 k = lane + 32 * r, j = first + k;
                    uint4 h = *(const uint4*)&vs[b][k][vsub];
                    float4 pa = *(const float4*)&ps[b][k][us], pc = *(const float4*)&ps[b][k][us + 4];
                    float v[8] = {from_half((u16)(h.x & 0xFFFFu)), from_half((u16)(h.x >> 16)),
                                  from_half((u16)(h.y & 0xFFFFu)), from_half((u16)(h.y >> 16)),
                                  from_half((u16)(h.z & 0xFFFFu)), from_half((u16)(h.z >> 16)),
                                  from_half((u16)(h.w & 0xFFFFu)), from_half((u16)(h.w >> 16))};
                    float p8[8] = {pa.x, pa.y, pa.z, pa.w, pc.x, pc.y, pc.z, pc.w};
#pragma unroll
                    for (u32 u = 0; u < 8; u++) {
                        if (j >= lo[u] && j < hi[u]) {
#pragma unroll
                            for (u32 e = 0; e < 8; e++) acc[u][e] = fmaf(p8[u], v[e], acc[u][e]);
                        }
                    }
                }
            }
            if (more) store(b ^ 1u);
            __syncthreads();
            b ^= 1u;
        }
    }
    // Steps 2 to 5, 64 sums a lane (sum u * 8 + e: unit u, value e) halved at each of the five steps, so that a lane
    // ends with two: unit (its bits 8, 16, 4), values 2 (its bits 2, 1) and the next.
    float* a64 = acc[0];
    halve_lanes<64>(a64, 8, lane);
    halve_lanes<32>(a64, 16, lane);
    halve_lanes<16>(a64, 4, lane);
    halve_lanes<8>(a64, 2, lane);
    halve_lanes<4>(a64, 1, lane);
    u32 u = ((lane >> 3) & 1u) << 2 | ((lane >> 4) & 1u) << 1 | ((lane >> 2) & 1u);
    u32 e = ((lane >> 1) & 1u) << 2 | (lane & 1u) << 1;
    u32 unit = ub + us + u, t = unit / group;
    if (unit < units && cb + vsub + e < d) {
        u64 at = (u64)(t * n_head + kv * group + unit % group) * d + cb + vsub + e;
        *(float2*)&out[at] = make_float2(a64[0], a64[1]);
    }
}
#define VALUES_BLOCK(WU, WV, KEYS)                                                                                    \
    extern "C" __global__ void __launch_bounds__(32 * WU * WV)                                                       \
        attention_values_block_##WU##_##WV##_##KEYS(const u16* vc, const u32* range, const float* scores, float* out, \
                                                    u32 n, u32 n_head, u32 n_head_kv, u32 d, u64 stride) {           \
        values_block<WU, WV, KEYS>(vc, range, scores, out, n, n_head, n_head_kv, d, stride);                         \
    }
// Heads of up to 64 values: 16 units by 64 values. Larger heads: 8 units by 128 values.
VALUES_BLOCK(2, 8, 64)
VALUES_BLOCK(1, 16, 64)

extern "C" __global__ void __launch_bounds__(32 * LANE_WARPS)
    attention_values_lanes(const u16* vc, const u32* range, const float* scores, float* out, u32 n, u32 n_head,
                           u32 n_head_kv, u32 d, u64 stride) {
    values_lanes<1, 8>(vc, range, scores, out, n, n_head, n_head_kv, d, stride);
}
// Four units a warp, where four or more query heads share a key head: each row of values read once for four.
extern "C" __global__ void __launch_bounds__(32 * LANE_WARPS)
    attention_values_lanes_4(const u16* vc, const u32* range, const float* scores, float* out, u32 n, u32 n_head,
                             u32 n_head_kv, u32 d, u64 stride) {
    values_lanes<4, 8>(vc, range, scores, out, n, n_head, n_head_kv, d, stride);
}

// `attention_scores` for a few tokens, a warp per cached key: lane k carries the definition's sum k (values k, k + 32,
// ...) of HG query heads that share a key head, the key read once for them, and steps 2 to 5 are shuffles between
// lanes 8, 16, 4, 2 and 1 apart, the sums first halved over the lanes as `halve_lanes` does (each addition the
// definition's). A thread per key, each dot product one thread's, kept most of the GPU waiting at one token
// (GLM-4.7-Flash, 20 heads of 576 sharing a key head: 16 us a block). Block (u, y): unit u = (token, key head,
// HG heads of its group), keys 8 y .. + 8, KEYS_PER_WARP a warp; d a multiple of 32 (no tail). Launch with
// 32 * KEY_WARPS threads, grid (n * n_head_kv * group / HG, ceil(stride / (KEY_WARPS * KEYS_PER_WARP))).
#define KEY_WARPS 4
#define KEYS_PER_WARP 2
template <u32 HG>
static __device__ __forceinline__ void scores_keys(const float* q, const u16* kc, const u32* range, float* scores,
                                                   u32 n_head, u32 n_head_kv, u32 d, float kq_scale, u64 stride) {
    __shared__ __align__(16) float qs[HG * MAX_HEAD];
    u32 group = n_head / n_head_kv, parts = group / HG, kvw = n_head_kv * d;
    u32 unit = blockIdx.x, part = unit % parts, kv = (unit / parts) % n_head_kv, t = unit / (parts * n_head_kv);
    u32 first = kv * group + part * HG;
    u32 lo = range[2 * t], hi = range[2 * t + 1], count = hi > lo ? hi - lo : 0;
    const float* qg = q + ((u64)t * n_head + first) * d;
    for (u32 i = threadIdx.x; i < HG * d; i += blockDim.x) qs[i] = qg[i];
    __syncthreads();
    u32 lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    u32 m0 = (blockIdx.y * KEY_WARPS + warp) * KEYS_PER_WARP;
    for (u32 m = m0; m < min(m0 + KEYS_PER_WARP, count); m++) {
        const u16* kj = kc + (u64)(lo + m) * kvw + (u64)kv * d;
        float acc[HG];
#pragma unroll
        for (u32 h = 0; h < HG; h++) acc[h] = 0.0f;
        // Step 1: lane k's values k, k + 32, ..., in order, a fused multiply-add each; eight of them fetched before
        // any is used (one at a time, each waited its whole way to memory).
        for (u32 c0 = 0; c0 < d; c0 += 32 * 8) {
            float k[8];
#pragma unroll
            for (u32 u = 0; u < 8; u++) k[u] = c0 + 32 * u < d ? from_half(kj[c0 + 32 * u + lane]) : 0.0f;
#pragma unroll
            for (u32 u = 0; u < 8; u++) {
                if (c0 + 32 * u >= d) break;
#pragma unroll
                for (u32 h = 0; h < HG; h++) acc[h] = fmaf(qs[h * d + c0 + 32 * u + lane], k[u], acc[h]);
            }
        }
        // Steps 2 to 5.
        u32 h = 0;
        if (HG == 4) {
            halve_lanes<4>(acc, 8, lane);
            halve_lanes<2>(acc, 16, lane);
            h = ((lane >> 3) & 1u) << 1 | ((lane >> 4) & 1u);
        } else if (HG == 2) {
            halve_lanes<2>(acc, 8, lane);
            acc[0] = acc[0] + __shfl_xor_sync(0xFFFFFFFFu, acc[0], 16);
            h = (lane >> 3) & 1u;
        } else {
            acc[0] = acc[0] + __shfl_xor_sync(0xFFFFFFFFu, acc[0], 8);
            acc[0] = acc[0] + __shfl_xor_sync(0xFFFFFFFFu, acc[0], 16);
        }
        float x = acc[0];
        x = x + __shfl_xor_sync(0xFFFFFFFFu, x, 4);
        x = x + __shfl_xor_sync(0xFFFFFFFFu, x, 2);
        x = x + __shfl_xor_sync(0xFFFFFFFFu, x, 1);
        bool writer = HG == 4 ? (lane & 7u) == 0 : HG == 2 ? (lane & 0x17u) == 0 : lane == 0;
        if (writer) scores[((u64)t * n_head + first + h) * stride + m] = kq_scale * x;
    }
}
#define SCORES_KEYS(HG)                                                                                             \
    extern "C" __global__ void __launch_bounds__(32 * KEY_WARPS) attention_scores_keys_##HG(                       \
        const float* q, const u16* kc, const u32* range, float* scores, u32 n_head, u32 n_head_kv, u32 d,           \
        float kq_scale, u64 stride) {                                                                               \
        scores_keys<HG>(q, kc, range, scores, n_head, n_head_kv, d, kq_scale, stride);                             \
    }
SCORES_KEYS(1)
SCORES_KEYS(2)
SCORES_KEYS(4)

// `attention_scores` for many tokens, as in a prompt: block (x, h, z) takes tokens x * SCORE_TILE_Q .. +
// SCORE_TILE_Q of head h and cached tokens z * SCORE_TILE_K .. + SCORE_TILE_K, staged in shared memory as
// f32, SCORE_TILE_D values of each at a time (rows padded by 4 floats, so that the 16-byte reads of a warp's
// eight rows fall in different banks), and thread k computes four dot products: tokens k / 16 and k / 16 + 8
// by cached tokens k % 16 and k % 16 + 16. Each is dot.rs's: running sum l takes values l, l + 32, ... in
// order. The sums are formed four lanes at a time (l = 4 i + 8 j for j < 4 and i < 4, then the next four,
// over the whole head both times, so a head of more than SCORE_TILE_D values is staged twice), and each group
// of four that step 2 adds together, (sum l + sum l + 8) + (sum l + 16 + sum l + 24), as soon as it is
// complete; then steps 3 to 5, then the tail. A pair the token does not see is not written. Launch with
// SCORE_TILE_THREADS threads, grid (ceil(n / SCORE_TILE_Q), n_head, ceil(largest hi / SCORE_TILE_K)); d a
// multiple of 8.
#define SCORE_TILE_Q 16
#define SCORE_TILE_K 32
#define SCORE_TILE_D 128
#define SCORE_TILE_THREADS 128
#define SCORE_TILE_ROW (SCORE_TILE_D + 4)
extern "C" __global__ void __launch_bounds__(SCORE_TILE_THREADS)
    attention_scores_tiled(const float* q, const u16* kc, const u32* range, float* scores, u32 n, u32 n_head,
                           u32 n_head_kv, u32 d, float kq_scale, u64 stride) {
    __shared__ __align__(16) float qt[SCORE_TILE_Q][SCORE_TILE_ROW];
    __shared__ __align__(16) float kt[SCORE_TILE_K][SCORE_TILE_ROW];
    __shared__ u32 los[SCORE_TILE_Q], his[SCORE_TILE_Q];
    u32 t0 = blockIdx.x * SCORE_TILE_Q, h = blockIdx.y, k0 = blockIdx.z * SCORE_TILE_K;
    u32 kv = h / (n_head / n_head_kv), kvw = n_head_kv * d, tid = threadIdx.x;
    if (tid < SCORE_TILE_Q) {
        u32 t = t0 + tid;
        los[tid] = t < n ? range[2 * t] : 0;
        his[tid] = t < n ? range[2 * t + 1] : 0;
    }
    __syncthreads();
    // Nothing to do if no token of the tile sees any of these cached tokens.
    bool any = false;
    for (u32 i = 0; i < SCORE_TILE_Q; i++) any |= los[i] < his[i] && los[i] < k0 + SCORE_TILE_K && k0 < his[i];
    if (!any) return;
    u32 hi_all = 0;
    for (u32 i = 0; i < SCORE_TILE_Q; i++) hi_all = max(hi_all, his[i]);
    // Values c0 .. c0 + len of the queries (zeros past n) and keys (zeros past the largest hi).
    auto stage = [&](u32 c0, u32 len) {
        __syncthreads();
        for (u32 i = tid; i < SCORE_TILE_Q * len; i += SCORE_TILE_THREADS) {
            u32 row = i / len, col = i % len, t = t0 + row;
            qt[row][col] = t < n ? q[((u64)t * n_head + h) * d + c0 + col] : 0.0f;
        }
        for (u32 i = tid; i < SCORE_TILE_K * (len / 8); i += SCORE_TILE_THREADS) {
            u32 row = i / (len / 8), col = 8 * (i % (len / 8)), key = k0 + row;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (key < hi_all) v = *(const uint4*)(kc + (u64)key * kvw + (u64)kv * d + c0 + col);
            u32 w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (u32 e = 0; e < 4; e++) {
                kt[row][col + 2 * e] = from_half((u16)(w[e] & 0xFFFFu));
                kt[row][col + 2 * e + 1] = from_half((u16)(w[e] >> 16));
            }
        }
        __syncthreads();
    };
    u32 qa = tid / 16, ka = tid % 16;
    const float* qr[2] = {qt[qa], qt[qa + 8]};
    const float* kr[2] = {kt[ka], kt[ka + 16]};
    u32 whole = d - d % 32;
    // A head that fits is staged once for both passes.
    bool once = d <= SCORE_TILE_D;
    if (once) stage(0, d);
    // s8[x][y][i]: step 2's sum i of the dot product of query x and key y.
    float s8[2][2][8];
#pragma unroll
    for (u32 half = 0; half < 2; half++) {
        // Running sums 4 half + 8 j + i, for j < 4 and i < 4.
        float acc[2][2][4][4];
#pragma unroll
        for (u32 x = 0; x < 2; x++)
#pragma unroll
            for (u32 y = 0; y < 2; y++)
#pragma unroll
                for (u32 j = 0; j < 4; j++)
#pragma unroll
                    for (u32 i = 0; i < 4; i++) acc[x][y][j][i] = 0.0f;
        for (u32 c0 = 0; c0 < whole; c0 += SCORE_TILE_D) {
            u32 len = min((u32)SCORE_TILE_D, d - c0);
            if (!once) stage(c0, len);
            u32 chunk_whole = min(len, whole - c0);
            for (u32 c = 0; c < chunk_whole; c += 32) {
#pragma unroll
                for (u32 j = 0; j < 4; j++) {
                    u32 at = c + 8 * j + 4 * half;
                    float4 a0 = *(const float4*)&qr[0][at], a1 = *(const float4*)&qr[1][at];
                    float4 b0 = *(const float4*)&kr[0][at], b1 = *(const float4*)&kr[1][at];
                    float a[2][4] = {{a0.x, a0.y, a0.z, a0.w}, {a1.x, a1.y, a1.z, a1.w}};
                    float b[2][4] = {{b0.x, b0.y, b0.z, b0.w}, {b1.x, b1.y, b1.z, b1.w}};
#pragma unroll
                    for (u32 x = 0; x < 2; x++)
#pragma unroll
                        for (u32 y = 0; y < 2; y++)
#pragma unroll
                            for (u32 i = 0; i < 4; i++) acc[x][y][j][i] = fmaf(a[x][i], b[y][i], acc[x][y][j][i]);
                }
            }
        }
#pragma unroll
        for (u32 x = 0; x < 2; x++)
#pragma unroll
            for (u32 y = 0; y < 2; y++)
#pragma unroll
                for (u32 i = 0; i < 4; i++)
                    s8[x][y][4 * half + i] = (acc[x][y][0][i] + acc[x][y][1][i]) + (acc[x][y][2][i] + acc[x][y][3][i]);
    }
    // The tail, values whole .. d: in the last piece staged, which the second pass left in place unless
    // the head has no whole group of 32 beyond it (then it is staged here).
    u32 last = whole == d ? 0 : (once ? 0 : (whole / SCORE_TILE_D) * SCORE_TILE_D);
    if (!once && whole < d && whole % SCORE_TILE_D == 0) stage(last, d - last);
#pragma unroll
    for (u32 x = 0; x < 2; x++) {
        u32 qi = qa + 8 * x, t = t0 + qi;
        if (t >= n) continue;
        u32 lo = los[qi], hi = his[qi];
#pragma unroll
        for (u32 y = 0; y < 2; y++) {
            u32 key = k0 + ka + 16 * y;
            if (key < lo || key >= hi) continue;
            float s4[4];
#pragma unroll
            for (u32 i = 0; i < 4; i++) s4[i] = s8[x][y][i] + s8[x][y][i + 4];
            float sum = (s4[0] + s4[2]) + (s4[1] + s4[3]);
            for (u32 i = whole; i < d; i++) sum = fmaf(qr[x][i - last], kr[y][i - last], sum);
            scores[((u64)t * n_head + h) * stride + (key - lo)] = kq_scale * sum;
        }
    }
}

// The inputs of `attention_scores_exact` and `attention_scores_stream` (exact.cu): each head's values in lane
// order `order` (`lane_column`), padded to dp values, and grouped by KV head. Queries: out[kv][t * g + hh][dp] from query head kv * g + hh of token t, padded with -0. Keys:
// out[kv][key][dp] from the half-precision cache, padded with +0. A thread per value written.
// Lane order `order`: 4 is linear_exact_f32's (in each group of 128, position 4 k + j holds value 32 j + k);
// 8 is attention_scores_stream's (in each group of 32, position 4 l + j holds value 8 j + l).
static __device__ __forceinline__ u32 lane_column(u32 p, u32 order) {
    if (order == 8) return 32 * (p / 32) + 8 * (p % 4) + (p % 32) / 4;
    return 128 * (p / 128) + 32 * (p % 4) + (p % 128) / 4;
}
extern "C" __global__ void attention_lanes_queries(const float* q, float* out, u32 n, u32 n_head, u32 n_head_kv,
                                                   u32 d, u32 dp, u32 order) {
    u64 e = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= (u64)n * n_head * dp) return;
    u32 g = n_head / n_head_kv, p = (u32)(e % dp);
    u64 row = e / dp;
    u32 units = n * g, kv = (u32)(row / units), u = (u32)(row % units), t = u / g, hh = u % g;
    u32 c = lane_column(p, order);
    out[e] = c < d ? q[((u64)t * n_head + kv * g + hh) * d + c] : -0.0f;
}
extern "C" __global__ void attention_lanes_keys(const u16* kc, float* out, u32 keys, u32 n_head_kv, u32 d, u32 dp,
                                                u32 order) {
    u64 e = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= (u64)keys * n_head_kv * dp) return;
    u32 p = (u32)(e % dp);
    u64 row = e / dp;
    u32 kv = (u32)(row / keys), key = (u32)(row % keys);
    u32 c = lane_column(p, order);
    out[e] = c < d ? from_half(kc[(u64)key * n_head_kv * d + (u64)kv * d + c]) : 0.0f;
}

// The softmax of Model::attention, once `attention_scores` has written the scores: in place, one block of
// ATTENTION_THREADS per (token, head), the scores of block x being those `attention_scores` wrote for it.
//
// kernels::softmax: the max, then exp, then the defined sum, then the division. The max is exact in any
// order and each exp stands alone, so every thread takes a share of those; the sum, whose order matters, is
// the first warp's: lane k adds the values k, k + 32, ... in order, the fixed reduction, then the tail.
// With `has_sinks` (gpt-oss), kernels::softmax_with_sink: the head's sink counts in the max, and its exp is
// added after the tail.
extern "C" __global__ void attention_softmax(const u32* range, float* scores, u32 n_head, u64 stride,
                                             const float* sinks, u32 has_sinks) {
    u32 t = blockIdx.x / n_head;
    u32 lo = range[2 * t], hi = range[2 * t + 1], count = hi - lo;
    float* s = scores + (u64)blockIdx.x * stride;
    u32 lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    __shared__ float part[ATTENTION_THREADS / 32];
    __shared__ float total, peak;
    float sink = has_sinks ? sinks[blockIdx.x % n_head] : 0.0f;
    float mx = has_sinks ? sink : __int_as_float(0xFF800000);  // the fold's start
    for (u32 m = threadIdx.x; m < count; m += ATTENTION_THREADS) mx = fmaxf(mx, s[m]);
    for (u32 o = 16; o > 0; o /= 2) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) part[warp] = mx;
    __syncthreads();
    if (threadIdx.x == 0) {
        float p = part[0];
        for (u32 w = 1; w < ATTENTION_THREADS / 32; w++) p = fmaxf(p, part[w]);
        peak = p;
    }
    __syncthreads();
    mx = peak;
    for (u32 m = threadIdx.x; m < count; m += ATTENTION_THREADS) s[m] = def_exp(s[m] - mx);
    __syncthreads();
    if (warp == 0) {
        u32 whole = count - count % 32;
        float acc = 0.0f;
        for (u32 m = lane; m < whole; m += 32) acc = acc + s[m];
        acc = reduce_lanes(acc);
        if (lane == 0) {
            for (u32 m = whole; m < count; m++) acc = acc + s[m];
            total = has_sinks ? acc + def_exp(sink - mx) : acc;
        }
    }
    __syncthreads();
    for (u32 m = threadIdx.x; m < count; m += ATTENTION_THREADS) s[m] = s[m] / total;
}

// `attention_softmax` for prompts: a warp per (token, head), four to a block, the row kept in shared memory
// (`stride` floats a warp, at most SOFTMAX_ROW). In `attention_softmax` the first warp adds the
// exponentials back from global memory, each addition waiting for its load. The same operations in the same
// order: the max (exact in any order), exp(s - max) for each score, the sum of the first warp there (lane k
// adds the values k, k + 32, ... in order, then reduce_lanes, then the tail in order), each divided by it.
// Grid ceil(n * n_head / 4), 128 threads, dynamic shared memory 16 * stride bytes.
#define SOFTMAX_ROW 2048
extern "C" __global__ void __launch_bounds__(128)
    attention_softmax_rows(const u32* range, float* scores, u32 rows, u32 n_head, u64 stride, const float* sinks,
                           u32 has_sinks) {
    extern __shared__ float softmax_rows[];
    u32 lane = threadIdx.x % 32, warp = threadIdx.x / 32, x = blockIdx.x * 4 + warp;
    if (x >= rows) return;
    u32 t = x / n_head, count = range[2 * t + 1] - range[2 * t];
    float* s = scores + (u64)x * stride;
    float* row = softmax_rows + (u64)warp * stride;
    float sink = has_sinks ? sinks[x % n_head] : 0.0f;
    float mx = has_sinks ? sink : __int_as_float(0xFF800000);  // the fold's start
#pragma unroll 4
    for (u32 m = lane; m < count; m += 32) {
        float v = s[m];
        row[m] = v;
        mx = fmaxf(mx, v);
    }
    for (u32 o = 16; o > 0; o /= 2) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    __syncwarp();
    for (u32 m = lane; m < count; m += 32) row[m] = def_exp(row[m] - mx);
    __syncwarp();
    u32 whole = count - count % 32;
    float acc = 0.0f;
    for (u32 m = lane; m < whole; m += 32) acc = acc + row[m];
    acc = reduce_lanes(acc);
    if (lane == 0) {
        for (u32 m = whole; m < count; m++) acc = acc + row[m];
        if (has_sinks) acc = acc + def_exp(sink - mx);
    }
    float total = __shfl_sync(0xffffffffu, acc, 0);
    for (u32 m = lane; m < count; m += 32) s[m] = row[m] / total;
}

// ---- qwen35: the gated query and the linear-attention block -------------------------------------------

// ---- mixtures of experts: the experts' inputs and outputs -------------------------------------------

// Model::moe on the GPU, the rows each expert reads: dst row r is src row idx[r], rows of `width`;
// `count` = rows * width values of dst.
extern "C" __global__ void gather_rows(const float* src, float* dst, const u32* idx, u32 width, u64 count) {
    grid_start();
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = src[(u64)idx[i / width] * width + i % width];
}

// Model::moe's last step: each token's sum over its k experts in the order they were chosen,
//   out[t][j] = 0 + (g[rows[t k]][j] s[t k]) w[t k] + ... (the expert's down scale, then the weight)
// one rounding for each product and each sum, left to right; `count` = n * width values of out. With
// `has_bias` (gpt-oss) each output row r is first its expert's product without the affine step plus the
// expert's bias, bias[ids[r] * width + j] (the CPU's `v * 1 + b`).
extern "C" __global__ void moe_combine(float* out, const float* g, const u32* rows, const float* w, const float* s,
                                       u32 k, u32 width, u64 count, const u32* ids, const float* bias,
                                       u32 has_bias) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    u64 t = i / width, j = i % width;
    float o = 0.0f;
    for (u32 slot = 0; slot < k; slot++) {
        u64 i_slot = t * k + slot, row = rows[i_slot];
        float v = g[row * width + j];
        if (has_bias) v = v + bias[(u64)ids[row] * width + j];
        o = o + v * s[i_slot] * w[i_slot];
    }
    out[i] = o;
}

// Model::route on the GPU, a block per token (a thread per expert, whole warps): from the router's logits (`p`, n_expert per token, made the
// probabilities in place) the k experts each token uses, in the order chosen, and their weights; written
// where the rest of the experts' work reads them, so that the CPU never sees them:
//   ids[t k + s]            the expert of slot s (as Model::route's `chosen`)
//   table[rows_at + t k + s] the slot's row among the experts' outputs, t k + s (u32 bits)
//   table[weights_at + ...]  its weight, p[e] / max(sum of the token's chosen p, floor), or with `renormalise`
//                            2 p[e] / (sum + floor) (inkling2_loop), or p[e] without `renormalise`; then times
//                            `weights_scale` unless that is 1 (deepseek2)
//   table[weights_at + n k + ...] the expert's down scale, down_scales[e] (1 without `has_scales`)
// As on the CPU: kernels::softmax (max, exp, the defined sum, the division) or, with `sigmoid_gating`,
// sigmoid of each; the chosen are the k largest of p + bias (p without `has_bias`) in total order, the lower
// expert first among equal ones (a stable sort: the DECISION at Model::route); the sum adds their p in the
// order chosen. With n_groups > 1 (deepseek2), only the experts of the n_group_used groups whose two largest
// p + bias sum highest are chosen from (the lower group first among equal sums).
#define MAX_EXPERTS 1024
#define MAX_GROUPS 64
// A float's key in total order: the sign bit flipped for positive values, all bits for negative ones.
static __device__ __forceinline__ u32 total_key(float v) {
    u32 b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
extern "C" __global__ void moe_route(float* p, u32 n, u32 n_expert, u32 k, u32 sigmoid_gating, const float* bias,
                                     u32 has_bias, const float* down_scales, u32 has_scales, u32* ids, float* table,
                                     u64 rows_at, u64 weights_at, float floor, u32 renormalise, float weights_scale,
                                     u32 n_groups, u32 n_group_used) {
    __shared__ float sel[MAX_EXPERTS], ps[MAX_EXPERTS];
    __shared__ u32 chosen[MAX_EXPERTS], keys[MAX_EXPERTS];
    __shared__ float group_score[MAX_GROUPS];
    u32 t = blockIdx.x, tid = threadIdx.x, lane = tid % 32;
    if (t >= n) return;
    float* pt = p + (u64)t * n_expert;
    // The probabilities and the groups on the first warp; the choice on every thread (below).
    if (tid < 32) {
        // sigmoid_gating: 0 softmax, 1 sigmoid, 2 gpt-oss's SOFTMAX_WEIGHT (chosen by the raw logits; below).
        if (sigmoid_gating == 2) {
        } else if (sigmoid_gating) {
            for (u32 e = lane; e < n_expert; e += 32) pt[e] = def_sigmoid(pt[e]);
        } else {
            float mx = __int_as_float(0xFF800000);
            for (u32 e = lane; e < n_expert; e += 32) mx = fmaxf(mx, pt[e]);
            for (u32 o = 16; o > 0; o /= 2) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            for (u32 e = lane; e < n_expert; e += 32) pt[e] = def_exp(pt[e] - mx);
            __syncwarp();
            u32 whole = n_expert - n_expert % 32;
            float acc = 0.0f;
            for (u32 e = lane; e < whole; e += 32) acc = acc + pt[e];
            acc = reduce_lanes(acc);
            if (lane == 0) {
                for (u32 e = whole; e < n_expert; e++) acc = acc + pt[e];
            }
            float total = __shfl_sync(0xffffffffu, acc, 0);
            for (u32 e = lane; e < n_expert; e += 32) pt[e] = pt[e] / total;
        }
        for (u32 e = lane; e < n_expert; e += 32) {
            // The probabilities kept here too: the sums and weights below read them by the experts chosen, and from
            // global memory each such read waited its whole way (10 us a call with eight experts, Ling-3.0).
            ps[e] = pt[e];
            sel[e] = has_bias ? pt[e] + bias[e] : pt[e];
        }
        __syncwarp();
        if (n_groups > 1) {
            // Model::route: a group's score is -0 + its largest + its second largest (Rust's sum starts from -0);
            // the groups that are not among the n_group_used best (in total order, the lower first among equal ones)
            // are masked. A lane a group.
            u32 per = n_expert / n_groups;
            for (u32 g = lane; g < n_groups; g += 32) {
                float a = __int_as_float(0xFF800000), b = a;
                u32 ka = total_key(a), kb = ka;
                for (u32 e = g * per; e < (g + 1) * per; e++) {
                    u32 key = total_key(sel[e]);
                    if (key > ka) {
                        b = a;
                        kb = ka;
                        a = sel[e];
                        ka = key;
                    } else if (key > kb) {
                        b = sel[e];
                        kb = key;
                    }
                }
                group_score[g] = per >= 2 ? -0.0f + a + b : -0.0f + a;
            }
            __syncwarp();
            for (u32 g = lane; g < n_groups; g += 32) {
                u32 kg = total_key(group_score[g]), better = 0;
                for (u32 o = 0; o < n_groups; o++) {
                    u32 ko = total_key(group_score[o]);
                    better += ko > kg || (ko == kg && o < g);
                }
                if (better >= n_group_used) {
                    for (u32 e = g * per; e < (g + 1) * per; e++) sel[e] = __int_as_float(0xFF800000);
                }
            }
        }
        __syncwarp();
    }
    __syncthreads();
    // The choice: the k largest keys of sel in total order, the lowest expert first among equal keys. An expert's
    // slot is the number of experts before it in that order, a thread an expert counting them: the slot the k
    // picks of the largest remaining one would give it (they took 9.5 us a call on one warp, each pick waiting on
    // the last: Ling-3.0, 256 experts, 8 chosen).
    for (u32 e = tid; e < n_expert; e += blockDim.x) keys[e] = total_key(sel[e]);
    __syncthreads();
    for (u32 e = tid; e < n_expert; e += blockDim.x) {
        u32 key = keys[e], rank = 0;
        for (u32 o = 0; o < n_expert; o++) rank += keys[o] > key || (keys[o] == key && o < e);
        if (rank < k) chosen[rank] = e;
    }
    __syncthreads();
    for (u32 s2 = tid; s2 < k; s2 += blockDim.x) ids[(u64)t * k + s2] = chosen[s2];
    if (tid != 0) return;
    if (sigmoid_gating == 2) {
        // Model::route: kernels::softmax over the chosen logits in the order chosen: the maximum, exp(v - max),
        // dot::sum of those (32 running sums, the fixed order of their additions, then the tail), the divisions.
        float mx = __int_as_float(0xFF800000);
        for (u32 s = 0; s < k; s++) mx = fmaxf(mx, ps[chosen[s]]);
        float acc[32];
        for (u32 l = 0; l < 32; l++) acc[l] = 0.0f;
        u32 whole = k - k % 32;
        for (u32 s = 0; s < whole; s++) acc[s % 32] = acc[s % 32] + def_exp(ps[chosen[s]] - mx);
        float s8[8], s4[4];
        for (u32 l = 0; l < 8; l++) s8[l] = (acc[l] + acc[8 + l]) + (acc[16 + l] + acc[24 + l]);
        for (u32 l = 0; l < 4; l++) s4[l] = s8[l] + s8[l + 4];
        float total = (s4[0] + s4[2]) + (s4[1] + s4[3]);
        for (u32 s = whole; s < k; s++) total = total + def_exp(ps[chosen[s]] - mx);
        for (u32 s = 0; s < k; s++) {
            u64 i = (u64)t * k + s;
            u32 e = chosen[s];
            ((u32*)table)[rows_at + i] = (u32)i;
            table[weights_at + i] = def_exp(ps[e] - mx) / total;
            table[weights_at + (u64)n * k + i] = has_scales ? down_scales[e] : 1.0f;
        }
    } else {
        float sum = -0.0f;
        for (u32 s = 0; s < k; s++) sum = sum + ps[chosen[s]];
        for (u32 s = 0; s < k; s++) {
            u64 i = (u64)t * k + s;
            u32 e = chosen[s];
            ((u32*)table)[rows_at + i] = (u32)i;
            float w = renormalise == 2 ? ps[e] / (sum + floor) : renormalise ? ps[e] / fmaxf(sum, floor) : ps[e];
            table[weights_at + i] = weights_scale != 1.0f ? w * weights_scale : w;
            table[weights_at + (u64)n * k + i] = has_scales ? down_scales[e] : 1.0f;
        }
    }
}

// spark2_5's head gate (Model::forward): a = a * sigmoid(g[i / d]), one gate value per head of d values,
// in place on a; the sigmoid is computed as kernels::math::sigmoid does, then multiplied.
extern "C" __global__ void head_gate(float* a, const float* g, u64 count, u32 d) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) a[i] = a[i] * def_sigmoid(g[i / d]);
}

// ---- qwen4exp's hyper-connections (model/hyper.rs) -------------------------------------------------------------

// The steps of Model::hc_mix between its two products, in one launch: of each token's lr + hc values y, times inv, the first lr
// through silu into lo and the rest into inject. `count` = tokens * (lr + hc).
extern "C" __global__ void hc_split(const float* y, float* lo, float* inject, u32 lr, u32 hc, float inv, u64 count) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    u64 t = i / (lr + hc);
    u32 j = (u32)(i % (lr + hc));
    float v = y[i] * inv;
    if (j < lr) {
        lo[t * lr + j] = v / (1.0f + def_exp(-v));
    } else {
        inject[t * hc + j - lr] = v;
    }
}

// Model::hc_mix's last steps: the streams g times sigmoid(gate), then out[t][j] = (g[t][0][j] + g[t][1][j] + ... in stream order) * inv,
// for `count` = tokens * d outputs, g and gate holding `hc` streams of d values per token.
extern "C" __global__ void hc_gate_mean(const float* g, const float* gate, float* out, u32 hc, u32 d, float inv, u64 count) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    u64 first = i / d * hc * d + i % d;
    float acc = g[first] * def_sigmoid(gate[first]);
    for (u32 s = 1; s < hc; s++) {
        u64 at = first + (u64)s * d;
        acc = acc + g[at] * def_sigmoid(gate[at]);
    }
    out[i] = acc * inv;
}

// Model::hc_combine: every stream s of token t adds o[t] times 2 * sigmoid(inject[t][s]), in place on r (`count` =
// tokens * hc * d values).
extern "C" __global__ void hc_combine(float* r, const float* o, const float* inject, u32 hc, u32 d, u64 count) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        u64 t = i / ((u64)hc * d), s = (i / d) % hc, j = i % d;
        float scale = 2.0f * def_sigmoid(inject[t * hc + s]);
        r[i] = r[i] + o[t * d + j] * scale;
    }
}

// FAST MODE ONLY (the dot product is summed in lanes, not in kernels::dot's groups): the gate of Model::ple_block. For stream s of
// token t, blockIdx.x = t hc + s, a block of 128 threads: dot = key . query * scale over its d values, gate = sigmoid(sign(dot)
// sqrt(max(|dot|, 1e-6))), and gated[t][s][i] = value[t][i] * gate.
extern "C" __global__ void ple_gate(const float* key, const float* query, const float* value, float* gated, u32 hc, u32 d,
                                    float scale) {
    const u64 at = (u64)blockIdx.x * d;
    const u32 t = blockIdx.x / hc, tid = threadIdx.x, lane = tid % 32;
    __shared__ float part[4];
    float dot = 0.0f;
    for (u32 i = tid; i < d; i += 128) dot += key[at + i] * query[at + i];
    for (u32 o = 16; o > 0; o /= 2) dot += __shfl_xor_sync(0xffffffffu, dot, o);
    if (lane == 0) part[tid / 32] = dot;
    __syncthreads();
    dot = ((part[0] + part[1]) + (part[2] + part[3])) * scale;
    const float sign = dot > 0.0f ? 1.0f : (dot < 0.0f ? -1.0f : 0.0f), size = fabsf(dot);
    const float gate = def_sigmoid(sign * sqrtf(size > 1e-6f ? size : 1e-6f));
    for (u32 i = tid; i < d; i += 128) gated[at + i] = value[(u64)t * d + i] * gate;
}

// Model::ple_block's convolution and sum: full holds `hist` rows of `width` values from before the call and then the call's; tap k
// of a channel's `taps` reads the row (taps - 1 - k) * apart back; r += gated + silu(sum), `count` values.
extern "C" __global__ void ple_conv(const float* full, const float* gated, const float* conv, float* r, u32 width, u32 taps,
                                    u32 apart, u32 hist, u64 count) {
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const u64 t = i / width, c = i % width;
    float sum = 0.0f;
    for (u32 k = 0; k < taps; k++) {
        const float v = full[(hist + t - (u64)(taps - 1 - k) * apart) * width + c] * conv[c * taps + k];
        sum = k == 0 ? v : sum + v;
    }
    r[i] = r[i] + (gated[i] + sum / (1.0f + def_exp(-sum)));
}

// kernels::silu, in place: x = x / (1 + exp(-x)).
extern "C" __global__ void silu_inplace(float* x, u64 count) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) x[i] = x[i] / (1.0f + def_exp(-x[i]));
}

// ---- nemotron_h_moe (model/nemotron_h.rs) -----------------------------------------------------------------------

// Model::nemotron_mamba's convolution output: y = silu(y + b[c]), c the column of rows of `width`, in place on y;
// silu(v) = v / (1 + exp(-v)).
extern "C" __global__ void bias_silu(float* y, const float* b, u32 width, u64 count) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        float v = y[i] + b[i % width];
        y[i] = v / (1.0f + def_exp(-v));
    }
}

// nemotron_h::relu2: x = max(x, 0)^2, in place.
extern "C" __global__ void relu_sqr(float* x, u64 count) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        float r = fmaxf(x[i], 0.0f);
        x[i] = r * r;
    }
}

// nemotron_h::ssm_scan and the skip after it (Model::nemotron_mamba), for tokens t0 .. t0 + n. One thread per row r = h * p + i
// of a head (heads of p rows), through the tokens in order. Token t's x is xbc[t * ch + r], its B and C (group
// g = h / (heads / groups), `ns` values each) follow the `heads * p` x values of the row, and its dt is
// zx[t * zw + dt_at + h] + dt_bias[h]. With s = softplus(dt): each of the row's ns state values becomes
// state * exp(s a[h]) + B[j] (x s), the output is their dot product with C summed in order from 0, plus x d[h].
// The state is kept here as [head][j][row of the head], so that a warp's threads read neighbouring values; the
// CPU keeps it as [head][row][j]: the same values in another place.
extern "C" __global__ void mamba2_scan(const float* xbc, const float* zx, const float* dt_bias, const float* a,
                                       const float* d, float* state, float* y, u32 n, u32 heads, u32 p, u32 groups,
                                       u32 ns, u32 ch, u32 zw, u32 dt_at, u32 t0) {
    u32 r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= heads * p) return;
    u32 h = r / p, i = r % p, g = h / (heads / groups), di = heads * p;
    float* st = state + (u64)h * ns * p + i;
    for (u32 t = t0; t < t0 + n; t++) {
        float s = def_softplus(zx[(u64)t * zw + dt_at + h] + dt_bias[h]);
        float decay = def_exp(s * a[h]);
        float xv = xbc[(u64)t * ch + r];
        float xs = xv * s;
        const float* B = xbc + (u64)t * ch + di + (u64)g * ns;
        const float* C = B + (u64)groups * ns;
        float sum = 0.0f;
        for (u32 j = 0; j < ns; j++) {
            float v = st[(u64)j * p] * decay + B[j] * xs;
            st[(u64)j * p] = v;
            sum = sum + v * C[j];
        }
        y[(u64)t * di + r] = sum + xv * d[h];
    }
}

// mamba2_scan for many tokens, heads of 64 rows and 128 state values: the same arithmetic in the same order, so the same bits, with a
// head's state in registers from the first token to the last. Above, every token reads and writes the whole state in the GPU's
// memory (Nemotron 3.5 Lightning: 4 MB a token and layer; 1.17 of the 2.15 s of kernels of a prompt of 3,580 tokens). A block of 64
// threads a head, thread r its row r; the tokens' inputs come through shared memory, HELD at a time.
#define HELD 16
extern "C" __global__ void __launch_bounds__(64)
    mamba2_scan_held(const float* xbc, const float* zx, const float* dt_bias, const float* a, const float* d, float* state,
                     float* y, u32 n, u32 heads, u32 groups, u32 ch, u32 zw, u32 dt_at, u32 t0) {
    __shared__ __align__(16) float bs[HELD][128], cs[HELD][128];
    __shared__ float xs_in[HELD][64], step[HELD], keep[HELD];
    const u32 r = threadIdx.x, h = blockIdx.x, di = heads * 64, g = h / (heads / groups);
    float* home = state + (u64)h * 128 * 64 + r;
    float st[128];
#pragma unroll
    for (u32 j = 0; j < 128; j++) st[j] = home[j * 64];
    const float rate = a[h], skip = d[h];
    const u64 b_at = di + (u64)g * 128, c_at = b_at + (u64)groups * 128;
    for (u32 done = 0; done < n; done += HELD) {
        const u32 now = min((u32)HELD, n - done);
        const u64 row = (u64)(t0 + done) * ch;
        __syncthreads();
        // B and C of the next tokens, four values a load, and their x and steps.
#pragma unroll
        for (u32 i = 0; i < HELD * 128 / 4 / 64; i++) {
            const u32 e = r + 64 * i, k = e / 32, j = 4 * (e % 32);
            if (k < now) {
                *(float4*)&bs[k][j] = *(const float4*)(xbc + row + (u64)k * ch + b_at + j);
                *(float4*)&cs[k][j] = *(const float4*)(xbc + row + (u64)k * ch + c_at + j);
            }
        }
#pragma unroll
        for (u32 k = 0; k < HELD; k++)
            if (k < now) xs_in[k][r] = xbc[row + (u64)k * ch + h * 64 + r];
        if (r < now) {
            const float s = def_softplus(zx[(u64)(t0 + done + r) * zw + dt_at + h] + dt_bias[h]);
            step[r] = s;
            keep[r] = def_exp(s * rate);
        }
        __syncthreads();
        for (u32 k = 0; k < now; k++) {
            const float decay = keep[k], xv = xs_in[k][r], xs = xv * step[k];
            float sum = 0.0f;
#pragma unroll
            for (u32 j = 0; j < 128; j += 4) {
                const float4 b = *(const float4*)&bs[k][j], c = *(const float4*)&cs[k][j];
                st[j] = st[j] * decay + b.x * xs;
                sum = sum + st[j] * c.x;
                st[j + 1] = st[j + 1] * decay + b.y * xs;
                sum = sum + st[j + 1] * c.y;
                st[j + 2] = st[j + 2] * decay + b.z * xs;
                sum = sum + st[j + 2] * c.z;
                st[j + 3] = st[j + 3] * decay + b.w * xs;
                sum = sum + st[j + 3] * c.w;
            }
            y[(u64)(t0 + done + k) * di + h * 64 + r] = sum + xv * skip;
        }
    }
#pragma unroll
    for (u32 j = 0; j < 128; j++) home[j * 64] = st[j];
}

// Model::linear_attention: beta = sigmoid(beta) and alpha becomes the log decay
// g = softplus(alpha + dt[h]) * a[h], both in place, for `count` values of `heads` heads per token.
extern "C" __global__ void ssm_gates(float* beta, float* alpha, const float* dt, const float* a, u32 heads,
                                     u64 count) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        u32 h = (u32)(i % heads);
        beta[i] = def_sigmoid(beta[i]);
        alpha[i] = def_softplus(alpha[i] + dt[h]) * a[h];
    }
}

// The largest convolution kernel `ssm_conv` takes (`MAX_CONV` in src/kernels/cuda/forward.rs).
#define MAX_CONV 16

// conv_window (src/model/mod.rs): Model::linear_attention's convolution, then silu when `silu` is 1;
// lfm2's short convolution with `silu` 0. One thread per channel:
//   full = concat(state (taps - 1 rows), x (n rows)), rows of `width`
//   y[t][c] = sum over i in order of full[t + i][c] * w[c * taps + i], the sum from 0; silu of it if asked
//   state becomes the last taps - 1 rows of full
extern "C" __global__ void ssm_conv(const float* x, float* state, const float* w, float* y, u32 n, u32 width,
                                   u32 taps, u32 silu) {
    u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= width) return;
    u32 hist = taps - 1;
    for (u32 t = 0; t < n; t++) {
        float sum = 0.0f;
        for (u32 i = 0; i < taps; i++) {
            u32 row = t + i;
            float v = row < hist ? state[(u64)row * width + c] : x[(u64)(row - hist) * width + c];
            sum = sum + v * w[(u64)c * taps + i];
        }
        y[(u64)t * width + c] = silu ? sum / (1.0f + def_exp(-sum)) : sum;
    }
    // The new history: rows n .. n + hist - 1 of full, read before any is written.
    float keep[MAX_CONV];
    for (u32 r = 0; r < hist; r++) {
        u32 row = n + r;
        keep[r] = row < hist ? state[(u64)row * width + c] : x[(u64)(row - hist) * width + c];
    }
    for (u32 r = 0; r < hist; r++) state[(u64)r * width + c] = keep[r];
}

// `ssm_conv` for many tokens, in two launches. There a thread takes a channel through all its tokens one
// after another, and reads each value where it uses it; a warp issues its instructions in order, so it waits
// for memory `taps` times a token (qwen35, 512 tokens: 277 us). A token's sum does not depend on another's:
// here a thread takes one (token, channel), reads its values and weights first and then adds them in the
// same order. `state` is only read. Grid (ceil(width / block), n).
extern "C" __global__ void ssm_conv_tokens(const float* x, const float* state, const float* w, float* y,
                                          u32 width, u32 taps, u32 silu) {
    u32 c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c >= width) return;
    u32 hist = taps - 1;
    float v[MAX_CONV], k[MAX_CONV];
#pragma unroll
    for (u32 i = 0; i < MAX_CONV; i++) {
        u32 row = t + i;
        v[i] = k[i] = 0.0f;
        if (i < taps) {
            v[i] = row < hist ? state[(u64)row * width + c] : x[(u64)(row - hist) * width + c];
            k[i] = w[(u64)c * taps + i];
        }
    }
    float sum = 0.0f;
#pragma unroll
    for (u32 i = 0; i < MAX_CONV; i++) {
        if (i < taps) sum = sum + v[i] * k[i];
    }
    y[(u64)t * width + c] = silu ? sum / (1.0f + def_exp(-sum)) : sum;
}

// The end of `ssm_conv`, after `ssm_conv_tokens`: the new history, rows n .. n + taps - 2 of concat(state, x),
// read before any is written. One thread per channel.
extern "C" __global__ void ssm_conv_keep(const float* x, float* state, u32 n, u32 width, u32 taps) {
    u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= width) return;
    u32 hist = taps - 1;
    float keep[MAX_CONV];
    for (u32 r = 0; r < hist; r++) {
        u32 row = n + r;
        keep[r] = row < hist ? state[(u64)row * width + c] : x[(u64)(row - hist) * width + c];
    }
    for (u32 r = 0; r < hist; r++) state[(u64)r * width + c] = keep[r];
}

// The histories `ssm_conv` would leave after each of its tokens first .. n - 1, for a window of states
// (speculative decoding goes back to the state after the tokens it kept) or a checkpoint inside a call:
// snaps[t - first] = rows t + 1 .. t + taps - 1 of concat(state, x), the history after token t; launched before
// `state` changes. Copies, so exact. One thread per channel.
extern "C" __global__ void ssm_conv_history(const float* x, const float* state, float* snaps, u32 first, u32 n,
                                            u32 width, u32 taps) {
    u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= width) return;
    u32 hist = taps - 1;
    for (u32 t = first; t < n; t++) {
        for (u32 r = 0; r < hist; r++) {
            u32 row = t + 1 + r;
            float v = row < hist ? state[(u64)row * width + c] : x[(u64)(row - hist) * width + c];
            snaps[((u64)(t - first) * hist + r) * width + c] = v;
        }
    }
}

// Model::linear_attention's gated delta step, one block per value head and one thread per column j of
// the head's state (S threads). conv holds each token's row of `width`: q (key heads), k (key heads),
// v (value heads), each head S values. For each token in order, thread j does for its column what the
// CPU does for the whole matrix, in the same order:
//   S[i][j] *= exp(g)
//   read = sum over i in order of k[i] * S[i][j]
//   delta = (v[j] - read) * beta
//   S[i][j] += k[i] * delta
//   out[t][h][j] = (sum over i in order of q[i] * S[i][j]) / root
// Columns never meet, so the threads need no synchronisation.
//
// With `snap` 1, each of the three recurrence kernels also writes the states after token t to snaps + t * hv * S
// * S (the layout of `state`), for a window of states (speculative decoding); the operations are unchanged.
extern "C" __global__ void gated_delta(const float* conv, const float* g, const float* beta, float* state,
                                       float* out, u32 n, u32 hv, u32 hk, u32 width, float root, float* snaps,
                                       u32 snap) {
    u32 h = blockIdx.x, j = threadIdx.x, S = blockDim.x;
    u32 kh = h % hk, kd = hk * S;
    float* st = state + (u64)h * S * S;
    for (u32 t = 0; t < n; t++) {
        const float* row = conv + (u64)t * width;
        const float* qq = row + (u64)kh * S;
        const float* kk = row + kd + (u64)kh * S;
        float vj = row[2 * kd + (u64)h * S + j];
        float decay = def_exp(g[(u64)t * hv + h]);
        for (u32 i = 0; i < S; i++) st[(u64)i * S + j] = st[(u64)i * S + j] * decay;
        float read = 0.0f;
        for (u32 i = 0; i < S; i++) read = read + kk[i] * st[(u64)i * S + j];
        float delta = (vj - read) * beta[(u64)t * hv + h];
        for (u32 i = 0; i < S; i++) st[(u64)i * S + j] = st[(u64)i * S + j] + kk[i] * delta;
        if (snap) {
            float* sn = snaps + ((u64)t * hv + h) * S * S;
            for (u32 i = 0; i < S; i++) sn[(u64)i * S + j] = st[(u64)i * S + j];
        }
        float acc = 0.0f;
        for (u32 i = 0; i < S; i++) acc = acc + qq[i] * st[(u64)i * S + j];
        out[((u64)t * hv + h) * S + j] = acc / root;
    }
}

// Model::kda_attention's gates, in place: the decay factor of each key channel, f[i] = exp(sigmoid((f[i] + dt[c]) *
// a[c / s]) * lower) with c = i % (heads * s) (bailingmoe3's log decay is sigmoid(g * A) times
// kda_gate_lower_bound; its exp is the factor), for `count_f` values; and beta[i] = sigmoid(beta[i]) for
// `count_beta`. The CPU's operations in its order.
// UPSTREAM llama.cpp f6d944f6d5d3 src/models/bailingmoe3.cpp llama_model_bailingmoe3::graph::graph
extern "C" __global__ void kda_gates(float* f, float* beta, const float* dt, const float* a, u32 heads, u32 s,
                                     float lower, u64 count_f, u64 count_beta) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count_f) {
        u32 c = (u32)(i % ((u64)heads * s));
        f[i] = def_exp(def_sigmoid((f[i] + dt[c]) * a[c / s]) * lower);
    }
    if (i < count_beta) beta[i] = def_sigmoid(beta[i]);
}

// Model::kda_attention's delta rule (`gated_delta` of src/model/recurrent.rs with Decay::PerChannel): `gated_delta`
// with as many key heads as value heads, and row i of head h's state multiplied by its own factor
// decay[(t * hv + h) * S + i] before token t, where `gated_delta` multiplies the whole state by one. The same
// operations otherwise, in the same order; one block per head, one thread per column. With `snap` 1, the states
// after token t to snaps + t * hv * S * S.
extern "C" __global__ void gated_delta_kda(const float* conv, const float* decay, const float* beta, float* state,
                                           float* out, u32 n, u32 hv, u32 width, float root, float* snaps,
                                           u32 snap) {
    u32 h = blockIdx.x, j = threadIdx.x, S = blockDim.x;
    u32 kd = hv * S;
    float* st = state + (u64)h * S * S;
    for (u32 t = 0; t < n; t++) {
        const float* row = conv + (u64)t * width;
        const float* qq = row + (u64)h * S;
        const float* kk = row + kd + (u64)h * S;
        const float* dec = decay + ((u64)t * hv + h) * S;
        float vj = row[2 * kd + (u64)h * S + j];
        for (u32 i = 0; i < S; i++) st[(u64)i * S + j] = st[(u64)i * S + j] * dec[i];
        float read = 0.0f;
        for (u32 i = 0; i < S; i++) read = read + kk[i] * st[(u64)i * S + j];
        float delta = (vj - read) * beta[(u64)t * hv + h];
        for (u32 i = 0; i < S; i++) st[(u64)i * S + j] = st[(u64)i * S + j] + kk[i] * delta;
        if (snap) {
            float* sn = snaps + ((u64)t * hv + h) * S * S;
            for (u32 i = 0; i < S; i++) sn[(u64)i * S + j] = st[(u64)i * S + j];
        }
        float acc = 0.0f;
        for (u32 i = 0; i < S; i++) acc = acc + qq[i] * st[(u64)i * S + j];
        out[((u64)t * hv + h) * S + j] = acc / root;
    }
}

// `gated_delta` for a state of 128 values per row, kept in registers for all n tokens: thread j holds
// column j of its head's state (state[h][i][j] for every i), so that no step waits for memory. Each token's
// keys and queries (the same for every thread) are staged in shared memory, two tokens at a time. The
// operations and their order are those of `gated_delta` and the CPU; only where the values wait between
// them changes. One pass over the column takes this token's update and its output sum, then (for every token
// but the last) the next token's decay and its read sum, so that the two chains of additions, each still in
// key order, wait for each other's latency only. One block of 128 threads per value head, n >= 1.
//
// ROWS (bailingmoe3's KDA blocks, `gated_delta_kda_128`): `g` holds a decay factor per key channel, n * hv * 128 of
// them (`kda_gates`), and row i of the state is multiplied by its own, staged with the keys; otherwise `g` is the
// log decay of each head, and every row is multiplied by its exp. The operations on each value and their order
// are those of the CPU's `gated_delta` in either case.
#define DELTA_S 128
template <bool ROWS>
static __device__ __forceinline__ void delta_128(const float* conv, const float* g, const float* beta, float* state,
                                                 float* out, u32 n, u32 hv, u32 hk, u32 width, float root,
                                                 float* snaps, u32 snap) {
    __shared__ float ks[2][DELTA_S], qs[2][DELTA_S], ds[ROWS ? 2 : 1][DELTA_S];
    u32 h = blockIdx.x, j = threadIdx.x;
    u32 kh = h % hk, kd = hk * DELTA_S;
    float* st = state + (u64)h * DELTA_S * DELTA_S;
    float col[DELTA_S];
#pragma unroll
    for (u32 i = 0; i < DELTA_S; i++) col[i] = st[(u64)i * DELTA_S + j];
    // Token t's keys and queries into buffer b.
    auto stage = [&](u32 t, u32 b) {
        const float* row = conv + (u64)t * width;
        ks[b][j] = row[kd + (u64)kh * DELTA_S + j];
        qs[b][j] = row[(u64)kh * DELTA_S + j];
        if (ROWS) ds[b][j] = g[((u64)t * hv + h) * DELTA_S + j];
    };
    stage(0, 0);
    __syncthreads();
    // Token 0: `state *= exp(g)`, then the read sum `kk @ state`, key index in order.
    float decay = ROWS ? 0.0f : def_exp(g[h]);
    float read = 0.0f;
#pragma unroll
    for (u32 i = 0; i < DELTA_S; i++) {
        col[i] = col[i] * (ROWS ? ds[0][i] : decay);
        read = read + ks[0][i] * col[i];
    }
    for (u32 t = 0; t < n; t++) {
        u32 b = t & 1u;
        const float* row = conv + (u64)t * width;
        float vj = row[2 * kd + (u64)h * DELTA_S + j];
        float delta = (vj - read) * beta[(u64)t * hv + h];
        bool more = t + 1 < n;
        if (more) stage(t + 1, b ^ 1u);
        __syncthreads();
        float acc = 0.0f;
        float* sn = snaps + ((u64)t * hv + h) * DELTA_S * DELTA_S + j;
        if (more) {
            float next_decay = ROWS ? 0.0f : def_exp(g[(u64)(t + 1) * hv + h]);
            float next_read = 0.0f;
#pragma unroll
            for (u32 i = 0; i < DELTA_S; i++) {
                // `state += outer(kk, delta)`, then `qq @ state` for this token's output...
                col[i] = col[i] + ks[b][i] * delta;
                if (snap) sn[(u64)i * DELTA_S] = col[i];
                acc = acc + qs[b][i] * col[i];
                // ...then the next token's decay and read.
                col[i] = col[i] * (ROWS ? ds[b ^ 1u][i] : next_decay);
                next_read = next_read + ks[b ^ 1u][i] * col[i];
            }
            read = next_read;
        } else {
#pragma unroll
            for (u32 i = 0; i < DELTA_S; i++) {
                col[i] = col[i] + ks[b][i] * delta;
                if (snap) sn[(u64)i * DELTA_S] = col[i];
                acc = acc + qs[b][i] * col[i];
            }
        }
        out[((u64)t * hv + h) * DELTA_S + j] = acc / root;
        __syncthreads();
    }
#pragma unroll
    for (u32 i = 0; i < DELTA_S; i++) st[(u64)i * DELTA_S + j] = col[i];
}
extern "C" __global__ void __launch_bounds__(DELTA_S)
    gated_delta_128(const float* conv, const float* g, const float* beta, float* state, float* out, u32 n, u32 hv,
                    u32 hk, u32 width, float root, float* snaps, u32 snap) {
    delta_128<false>(conv, g, beta, state, out, n, hv, hk, width, root, snaps, snap);
}
extern "C" __global__ void __launch_bounds__(DELTA_S)
    gated_delta_kda_128(const float* conv, const float* g, const float* beta, float* state, float* out, u32 n,
                        u32 hv, u32 hk, u32 width, float root, float* snaps, u32 snap) {
    delta_128<true>(conv, g, beta, state, out, n, hv, hk, width, root, snaps, snap);
}

// `gated_delta_128` for many tokens. There a thread walks its whole column for every token, 1,280
// instructions one after another, and a warp issues one about every fourth cycle whatever they are: 1.5 us a
// token, with most of the card idle. Here DELTA_PARTS threads share a column, DELTA_ROWS rows each (lane l of
// warp w of block y: rows DELTA_ROWS (l % DELTA_PARTS) .. of column 16 y + 4 w + l / DELTA_PARTS), so the
// products and the state's updates take an eighth of the instructions; and each sum over the column, which
// must add its 128 terms in row order from 0, goes down the threads in DELTA_PARTS rounds: in every round
// each thread takes the sum so far from the thread before it (zero for the first) and adds its own terms in
// order. After round r the threads 0 .. r hold the sum of their rows and all before, which is the CPU's sum
// term for term; the last thread's is the column's. What is left is the 256 additions of a token's two sums,
// which no arrangement shortens. The operations on each value and their order are those of `gated_delta`.
// Keys and queries are staged DELTA_AHEAD tokens at a time, and what a token needs from global memory (its
// value, beta and decay) is read while the token before it is computed. Grid (hv, DELTA_PARTS): block (h, y)
// takes columns (128 / DELTA_PARTS) y .. of value head h with 128 threads, so that the heads spread over the
// multiprocessors; n >= 1.
//
// Tried and slower than 4 parts a column: 2 or 8 parts a column (by about 40 to 65%); the parts of a column in
// four warps that add only in their own round, handing the sums on through shared memory behind a barrier of
// two warps (about 70% slower: a third fewer instructions, but the rounds and each warp's update then lie on one
// path, and the warps wait). Every thread adds 256 terms a token however the column is split; the chain of a
// sum's 128 additions is the floor of any arrangement in the defined order. llama.cpp's speed comes from another
// arithmetic (chunks of tokens solved with tensor-core products in split bfloat16), which only a fast mode could
// take.
#define DELTA_AHEAD 8
#define DELTA_PARTS 4
#define DELTA_ROWS (DELTA_S / DELTA_PARTS)
// A staged row: each thread's DELTA_ROWS values followed by 4 unused floats, so that the DELTA_PARTS pieces
// one warp reads 16 bytes at a time lie in different banks.
#define DELTA_ROW (DELTA_S + 4 * DELTA_PARTS)
// Two such sums side by side (terms p and r): a sum is a chain of 128 additions, each waiting for the one
// before it, so two chains that take turns cost the time of one.
static __device__ __forceinline__ void delta_chains(const float* p, const float* r, u32 lane, float* sum_p,
                                                    float* sum_r) {
    float a = 0.0f, b = 0.0f;
#pragma unroll
    for (u32 round = 0; round < DELTA_PARTS; round++) {
        float before_a = __shfl_up_sync(0xffffffffu, a, 1), before_b = __shfl_up_sync(0xffffffffu, b, 1);
        a = lane % DELTA_PARTS == 0 ? 0.0f : before_a;
        b = lane % DELTA_PARTS == 0 ? 0.0f : before_b;
#pragma unroll
        for (u32 i = 0; i < DELTA_ROWS; i++) {
            a = a + p[i];
            b = b + r[i];
        }
    }
    // The column's sums, from its last thread to all of them.
    *sum_p = __shfl_sync(0xffffffffu, a, lane | (DELTA_PARTS - 1u));
    *sum_r = __shfl_sync(0xffffffffu, b, lane | (DELTA_PARTS - 1u));
}
// ROWS as for `delta_128`: the decay factors of each key channel are staged with the keys, a token ahead, and each
// thread reads its rows' factors through `r`, which holds nothing until the read sum's terms.
template <bool ROWS>
static __device__ __forceinline__ void delta_128_shared(const float* conv, const float* g, const float* beta,
                                                        float* state, float* out, u32 n, u32 hv, u32 hk, u32 width,
                                                        float root, float* snaps, u32 snap) {
    // Keys of the tokens staged and of the one after them; their queries; with ROWS, the decay factors of the same
    // tokens as the keys.
    __shared__ __align__(16) float ks[DELTA_AHEAD + 1][DELTA_ROW];
    __shared__ __align__(16) float qs[DELTA_AHEAD][DELTA_ROW];
    __shared__ __align__(16) float dr[ROWS ? DELTA_AHEAD + 1 : 1][DELTA_ROW];
    u32 h = blockIdx.x, tid = threadIdx.x, lane = tid % 32;
    u32 part = lane % DELTA_PARTS, i0 = DELTA_ROWS * part;
    u32 j = (DELTA_S / DELTA_PARTS) * blockIdx.y + (32 / DELTA_PARTS) * (tid / 32) + lane / DELTA_PARTS;
    u32 kh = h % hk, kd = hk * DELTA_S;
    float* st = state + (u64)h * DELTA_S * DELTA_S;
    // The thread's rows of its column, the terms of the sum in hand, and its rows of the keys of the token in
    // hand (read from shared memory 16 bytes at a time, once: as the next token's for its read sum, they stay
    // for its update).
    float col[DELTA_ROWS], p[DELTA_ROWS], r[DELTA_ROWS], k[DELTA_ROWS];
#pragma unroll
    for (u32 i = 0; i < DELTA_ROWS; i++) col[i] = st[(u64)(i0 + i) * DELTA_S + j];
    auto four = [&](const float* from, float* to) {
#pragma unroll
        for (u32 i = 0; i < DELTA_ROWS; i += 4) {
            float4 v = *(const float4*)&from[(DELTA_ROWS + 4) * part + i];
            to[i] = v.x, to[i + 1] = v.y, to[i + 2] = v.z, to[i + 3] = v.w;
        }
    };
    // The value and beta of the token in hand, and the log decay of the one after it.
    auto value_of = [&](u32 t) { return conv[(u64)t * width + 2 * kd + (u64)h * DELTA_S + j]; };
    float vj = value_of(0), bt = beta[h];
    // Staging: this thread's share of the keys of DELTA_AHEAD + 1 tokens and the queries of DELTA_AHEAD,
    // read from global memory into registers a group ahead (a warp issues its instructions in order, so a
    // value read and stored at once would hold it up for the whole way to memory, 17 times a group) and
    // stored when the group before is done.
    // With them, thread m < DELTA_AHEAD's log decay of token t0 + m + 1, whose exp it computes once at the
    // store for the whole block (`decays`): every thread computed each token's, 7% of the instructions.
    float staged[2 * DELTA_AHEAD + 1], g_ahead = 0.0f;
    float staged_rows[ROWS ? DELTA_AHEAD + 1 : 1];
    __shared__ float decays[DELTA_AHEAD];
    auto fetch = [&](u32 t0) {
#pragma unroll
        for (u32 m = 0; m < 2 * DELTA_AHEAD + 1; m++) {
            bool key = m <= DELTA_AHEAD;
            u32 t = t0 + (key ? m : m - DELTA_AHEAD - 1);
            staged[m] = t < n ? conv[(u64)t * width + (key ? kd : 0) + (u64)kh * DELTA_S + tid] : 0.0f;
        }
        if (ROWS) {
#pragma unroll
            for (u32 m = 0; m <= DELTA_AHEAD; m++) {
                u32 t = t0 + m;
                staged_rows[m] = t < n ? g[((u64)t * hv + h) * DELTA_S + tid] : 0.0f;
            }
        } else if (tid < DELTA_AHEAD && t0 + tid + 1 < n) {
            g_ahead = g[(u64)(t0 + tid + 1) * hv + h];
        }
    };
    auto store = [&]() {
        if (!ROWS && tid < DELTA_AHEAD) decays[tid] = def_exp(g_ahead);
        u32 at = tid + 4 * (tid / DELTA_ROWS);
#pragma unroll
        for (u32 m = 0; m < 2 * DELTA_AHEAD + 1; m++) {
            if (m <= DELTA_AHEAD) {
                ks[m][at] = staged[m];
            } else {
                qs[m - DELTA_AHEAD - 1][at] = staged[m];
            }
        }
        if (ROWS) {
#pragma unroll
            for (u32 m = 0; m <= DELTA_AHEAD; m++) dr[m][at] = staged_rows[m];
        }
    };
    fetch(0);
    float read = 0.0f, unused = 0.0f;
    for (u32 t0 = 0; t0 < n; t0 += DELTA_AHEAD) {
        // Nobody reads the tokens staged before any more (the barrier at the end of the loop).
        store();
        __syncthreads();
        if (t0 + DELTA_AHEAD < n) fetch(t0 + DELTA_AHEAD);
        if (t0 == 0) {
            // Token 0: `state *= exp(g)`, then the read sum `kk @ state`, key index in order.
            float decay = ROWS ? 0.0f : def_exp(g[h]);
            four(ks[0], k);
            if (ROWS) four(dr[0], r);
#pragma unroll
            for (u32 i = 0; i < DELTA_ROWS; i++) {
                col[i] = col[i] * (ROWS ? r[i] : decay);
                p[i] = k[i] * col[i];
                r[i] = 0.0f;
            }
            delta_chains(p, r, lane, &read, &unused);
        }
        u32 stop = min(n, t0 + DELTA_AHEAD);
        for (u32 t = t0; t < stop; t++) {
            u32 slot = t - t0;
            float delta = (vj - read) * bt;
            bool more = t + 1 < n;
            // The next token's value and beta, on their way while this one is summed; its decay.
            float decay = ROWS ? 0.0f : decays[slot];
            if (more) vj = value_of(t + 1), bt = beta[(u64)(t + 1) * hv + h];
            // `state += outer(kk, delta)`, then the terms of `qq @ state` for this token's output; then the
            // next token's decay and the terms of its read sum (zeros after the last token, whose sum nobody
            // reads).
            float q[DELTA_ROWS];
            four(qs[slot], q);
#pragma unroll
            for (u32 i = 0; i < DELTA_ROWS; i++) {
                col[i] = col[i] + k[i] * delta;
                p[i] = q[i] * col[i];
            }
            if (snap) {
                float* sn = snaps + ((u64)t * hv + h) * DELTA_S * DELTA_S + j;
#pragma unroll
                for (u32 i = 0; i < DELTA_ROWS; i++) sn[(u64)(i0 + i) * DELTA_S] = col[i];
            }
            if (more) {
                four(ks[slot + 1], k);
                if (ROWS) four(dr[slot + 1], r);
#pragma unroll
                for (u32 i = 0; i < DELTA_ROWS; i++) {
                    col[i] = col[i] * (ROWS ? r[i] : decay);
                    r[i] = k[i] * col[i];
                }
            }
            float acc;
            delta_chains(p, r, lane, &acc, &read);
            if (part == DELTA_PARTS - 1) out[((u64)t * hv + h) * DELTA_S + j] = acc / root;
        }
        __syncthreads();
    }
#pragma unroll
    for (u32 i = 0; i < DELTA_ROWS; i++) st[(u64)(i0 + i) * DELTA_S + j] = col[i];
}
extern "C" __global__ void __launch_bounds__(DELTA_S)
    gated_delta_128_shared(const float* conv, const float* g, const float* beta, float* state, float* out, u32 n,
                           u32 hv, u32 hk, u32 width, float root, float* snaps, u32 snap) {
    delta_128_shared<false>(conv, g, beta, state, out, n, hv, hk, width, root, snaps, snap);
}
extern "C" __global__ void __launch_bounds__(DELTA_S)
    gated_delta_kda_128_shared(const float* conv, const float* g, const float* beta, float* state, float* out, u32 n,
                               u32 hv, u32 hk, u32 width, float root, float* snaps, u32 snap) {
    delta_128_shared<true>(conv, g, beta, state, out, n, hv, hk, width, root, snaps, snap);
}

// ---- the best logits, chosen here so that the others stay ---------------------------------------------
//
// A sampler that starts with top_k needs the k best logits (and those of a few tokens it penalises), not
// all of them, and copying a vocabulary's logits to the host costs more than a small model's attention
// (152,000 floats: 134 us). These three kernels find a threshold that at least `k` logits reach and
// collect every logit that reaches it; the host orders the few it gets and keeps the k best, which are
// the k best of all (`Gpu::top_logits`). "Best" is f32::total_cmp's order, which `order_key` maps to
// unsigned integers: greater key, greater value.
//
//   top_maxima   the vocabulary in 256 strided groups (logit i is in group i % 256); each block writes the
//                greatest key of each group among its rows of 256 logits
//   top_select   one block: the greatest key of each group; then the k-th greatest of those 256 as the
//                threshold. At least k logits reach it (k groups' maxima do), so the k best of all do.
//   top_collect  every logit whose key reaches the threshold: its id and bits, in no particular order,
//                up to `cap` of them, and how many there were; and the logits of the ids in `also`.
//
// Striding the groups keeps neighbouring tokens, whose logits are alike, apart: with independent logits
// about as many reach the threshold as were asked for.

// f32::total_cmp as an order of unsigned integers: negative values (sign bit set) in reverse order of their
// bits, below the others.
static __device__ __forceinline__ u32 order_key(float x) {
    u32 bits = __float_as_uint(x);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// top_maxima(x, n, out, rows): block b takes logits b * rows * 256 .. (b + 1) * rows * 256 (below n), thread t
// those of group t, and writes out[b * 256 + t] = the greatest key among them, or 0 where it has none.
// Blocks of 256 threads, ceil(n / (rows * 256)) of them.
extern "C" __global__ void top_maxima(const float* x, u32 n, u32* out, u32 rows) {
    grid_start();
    u32 best = 0;
    for (u32 r = 0; r < rows; r++) {
        u64 i = ((u64)blockIdx.x * rows + r) * 256 + threadIdx.x;
        if (i < n) best = max(best, order_key(x[i]));
    }
    out[blockIdx.x * 256 + threadIdx.x] = best;
}

// top_select(maxima, blocks, k, state): one block of 256 threads. state[0] = the k-th greatest (1 <= k <=
// 256) of the 256 groups' greatest keys, state[1] = 0 (top_collect's count).
extern "C" __global__ void top_select(const u32* maxima, u32 blocks, u32 k, u32* state) {
    grid_start();
    __shared__ u32 group[256];
    u32 best = 0;
    for (u32 b = 0; b < blocks; b++) best = max(best, maxima[b * 256 + threadIdx.x]);
    group[threadIdx.x] = best;
    __syncthreads();
    // The k-th greatest is the key with fewer than k keys above it and at least k keys at or above it.
    u32 above = 0, at_or_above = 0;
    for (u32 j = 0; j < 256; j++) {
        above += group[j] > best;
        at_or_above += group[j] >= best;
    }
    if (above < k && k <= at_or_above) state[0] = best;
    if (threadIdx.x == 0) state[1] = 0;
}

// top_collect(x, n, state, cap, also, also_count): for every i < n with order_key(x[i]) >= state[0], a slot
// s (they are handed out in no particular order): state[2 + s] = i and state[2 + cap + s] = the bits of
// x[i], for s < cap; state[1] ends as the number of such i, which may be more than cap. And state[2 + 2 cap
// + j] = the bits of x[also[j]] for j < also_count. One thread per logit, and at least also_count threads.
extern "C" __global__ void top_collect(const float* x, u32 n, u32* state, u32 cap, const u32* also,
                                       u32 also_count) {
    grid_start();
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < also_count) state[2 + 2 * cap + i] = __float_as_uint(x[also[i]]);
    if (i < n && order_key(x[i]) >= state[0]) {
        u32 slot = atomicAdd(&state[1], 1u);
        if (slot < cap) {
            state[2 + slot] = (u32)i;
            state[2 + cap + slot] = __float_as_uint(x[i]);
        }
    }
}

// ---- FAST MODE ONLY: the attention of a few tokens in one pass (llama.cpp's vector kernel) ----
//
// The exact mode computes attention in its fixed two-pass order (attention_scores, the softmax,
// attention_values: three launches and the scores written out). The fast mode's decoding follows what
// llama.cpp's CUDA vector kernel does with an F16 cache: the query multiplied by the scale in float first; its
// products with the keys, widened from F16; an online softmax; the weighted sum over V, all in float, the keys
// in an order of its own. Not the exact mode's bits.
// UPSTREAM llama.cpp f6d944f6d5d3 ggml/src/ggml-cuda/fattn-vec.cuh flash_attn_ext_vec
//
// attention_decode_part_d<D>(q, kc, vc, range, part, out, n_head, n_head_kv, d, scale, parts, sinks, has_sinks)
//     Block (x, p): query head x % n_head of token x / n_head, keys lo + DECODE_SPAN p .. of its run lo .. hi
//     (range); heads of D = 32, 64 or 128 values. Two phases: a thread per key computes the key's whole product
//     with the query (16-byte loads, eight fetched before they are used, no shuffles, so that the span's keys
//     are all on their way at once), then the span's maximum, its weights and their sum; then groups of D / 8
//     threads, 8 values a thread, share the keys for the weighted sum over V (decode_values8), the groups' sums
//     added after. With one part the block finishes the row (the sink, if any, counted as a key
//     of no value, as kernels::softmax_with_sink counts it) and writes `out`; with more it writes (maximum, sum,
//     weighted sum) to `part`, rows of D + 2, which attention_decode_combine merges as an online softmax does.
//     Tried first and dropped: a warp walking its keys one by one, each score summed across the warp before
//     the next, and loops over D and the keys that did not unroll: every key waited its whole way to memory (47
//     to 52 us a layer at a context of 600, three times the three kernels').
// attention_decode_combine(part, out, n_head, d, parts, sinks, has_sinks)
//     Merges the parts of row x (block x, 32 threads) and finishes it as above: the parts' maximum and their
//     weights' sum across the warp, the weighted values part by part in order, DECODE_MAX_D columns at a time
//     (heads of up to 512, attention_decode_wide_d<D>'s).
#define DECODE_SPAN 128
#define DECODE_THREADS 128
#define DECODE_MAX_D 128
// Eight values of a quantised cache, from value `col` (a multiple of 8) of row `row` (rows of `width` values), as floats:
// T 1 Q8_0 and T 2 Q4_0 (its rows as kv_store_quant lays them out; d * q in float32, not rounded to F16 as llama.cpp's
// tensor-core path rounds them; its vector kernel for one query does not round them either). Loaded (cache8_load)
// apart from the arithmetic (cache8_values), so that a kernel can send the loads of several rows before it uses any.
struct Raw8 {
    uint2 codes;
    u16 d;
};
template <u32 T>
static __device__ __forceinline__ Raw8 cache8_load(const void* c, u64 row, u32 col, u32 width) {
    const unsigned char* base = (const unsigned char*)c + row * kv_row_bytes(width, T);
    const unsigned char* codes = base + kv_scales_bytes(width);
    Raw8 r;
    r.d = ((const u16*)base)[col / 32];
    r.codes = T == 1 ? *(const uint2*)(codes + col) : *(const uint2*)(codes + 16 * (col / 32) + ((col % 32) & 15u));
    return r;
}
// The 8 values from what cache8_load loaded for the same `col`.
template <u32 T>
static __device__ __forceinline__ void cache8_values(Raw8 r, u32 col, float* v) {
    float d = from_half(r.d);
    u32 w[2] = {r.codes.x, r.codes.y};
    if (T == 1) {
#pragma unroll
        for (u32 j = 0; j < 8; j++) v[j] = d * (float)(signed char)((w[j / 4] >> (8 * (j % 4))) & 255u);
    } else {
        u32 shift = col % 32 < 16 ? 0u : 4u;
#pragma unroll
        for (u32 j = 0; j < 8; j++) v[j] = ((float)((w[j / 4] >> (8 * (j % 4) + shift)) & 15u) - 8.0f) * d;
    }
}
static __device__ __forceinline__ void decode_finish(float m, float l, float* a, u32 per, float* out,
                                                     const float* sinks, u32 has_sinks, u32 head, u32 lane) {
    if (has_sinks) {
        float sink = sinks[head], top = fmaxf(m, sink);
        float c = m == __int_as_float(0xFF800000) ? 0.0f : expf(m - top);
        l = l * c + expf(sink - top);
        for (u32 i = 0; i < per; i++) a[i] = a[i] * c;
    }
    for (u32 i = 0; i < per; i++) out[32 * i + lane] = a[i] / l;
}
// The weighted values of a span, 8 values of a key a thread: thread (g, c8) of DECODE_THREADS takes values
// 8 c8 .. + 8 of keys g, g + G, ... (G = DECODE_THREADS / (D / 8) groups), eight keys' rows fetched before any is
// added, and writes its eight sums to sums[g][8 c8 ..]; the caller adds the G groups' sums. A thread a value read
// 2 bytes a key and walked a span's keys in rounds of eight, each round its whole way to memory (Qwen3-0.6B at a
// context of 4,000: 54 us a layer).
template <u32 D, u32 T>
static __device__ __forceinline__ void decode_values8(const float* es, const void* vcv, u64 row0, u64 row_step,
                                                      u32 count, float* sums, u64 first_row, u32 col0) {
    constexpr u32 PER_ROW = D / 8, G = DECODE_THREADS / PER_ROW;
    u32 tid = threadIdx.x, g = tid / PER_ROW, c8 = tid % PER_ROW;
    float a[8];
#pragma unroll
    for (u32 j = 0; j < 8; j++) a[j] = 0.0f;
    if (T != 0) {
        // Eight rows' codes and scales sent before any is added (cache8_load / cache8_values), the rows in the same
        // order, so the same sums: as decode_group's values.
        u32 col = col0 + 8 * c8;
        for (u32 k0 = g; k0 < count; k0 += 8 * G) {
            Raw8 raw[8];
#pragma unroll
            for (u32 u = 0; u < 8; u++) {
                u32 k = k0 + u * G;
                if (k < count) raw[u] = cache8_load<T>(vcv, first_row + k, col, (u32)row_step);
            }
#pragma unroll
            for (u32 u = 0; u < 8; u++) {
                u32 k = k0 + u * G;
                if (k >= count) break;
                float v[8], e = es[k];
                cache8_values<T>(raw[u], col, v);
#pragma unroll
                for (u32 j = 0; j < 8; j++) a[j] = fmaf(e, v[j], a[j]);
            }
        }
#pragma unroll
        for (u32 j = 0; j < 8; j++) sums[g * D + 8 * c8 + j] = a[j];
        return;
    }
    const u16* base = (const u16*)vcv + row0 + 8 * c8;
    for (u32 k0 = g; k0 < count; k0 += 8 * G) {
        uint4 r[8];
        float e[8];
#pragma unroll
        for (u32 u = 0; u < 8; u++) {
            u32 k = k0 + u * G;
            r[u] = k < count ? *(const uint4*)(base + (u64)k * row_step) : make_uint4(0, 0, 0, 0);
            e[u] = k < count ? es[k] : 0.0f;
        }
#pragma unroll
        for (u32 u = 0; u < 8; u++) {
            u32 w[4] = {r[u].x, r[u].y, r[u].z, r[u].w};
#pragma unroll
            for (u32 j = 0; j < 4; j++) {
                a[2 * j] = fmaf(e[u], from_half((u16)(w[j] & 0xFFFFu)), a[2 * j]);
                a[2 * j + 1] = fmaf(e[u], from_half((u16)(w[j] >> 16)), a[2 * j + 1]);
            }
        }
    }
#pragma unroll
    for (u32 j = 0; j < 8; j++) sums[g * D + 8 * c8 + j] = a[j];
}
template <u32 D, u32 T>
static __device__ __forceinline__ void decode_part(const float* q, const void* kc, const void* vc, const u32* range,
                                                   float* part, float* out, u32 n_head, u32 n_head_kv, float scale,
                                                   u32 parts, const float* sinks, u32 has_sinks) {
    grid_start();
    __shared__ __align__(16) float qs[D];
    __shared__ float es[DECODE_SPAN], red[DECODE_THREADS / 32], sums[8 * DECODE_THREADS];
    const float minus_inf = __int_as_float(0xFF800000);
    u32 x = blockIdx.x, t = x / n_head, h = x % n_head, p = blockIdx.y, tid = threadIdx.x;
    u32 kv = h / (n_head / n_head_kv), kvw = n_head_kv * D;
    u32 lo = range[2 * t], hi = range[2 * t + 1];
    u32 from = lo + p * DECODE_SPAN, to = min(hi, from + DECODE_SPAN), count = to > from ? to - from : 0;
    for (u32 c = tid; c < D; c += DECODE_THREADS) qs[c] = q[(u64)x * D + c] * scale;
    __syncthreads();
    // Phase 1: a thread per key, its whole product with the query, 8 halves at a time, the pieces of a group of
    // eight fetched before they are used.
    float top = minus_inf;
    for (u32 k = tid; k < count; k += DECODE_THREADS) {
        float s = 0.0f;
        if (T != 0) {
            // The key head's codes and scales in wide loads first, then the values as cache8_values makes them,
            // in order: as decode_group's keys.
            constexpr u32 NB = D / 32, CODE_BYTES = NB * (T == 1 ? 32 : 16);
            const unsigned char* kbase = (const unsigned char*)kc + (u64)(from + k) * kv_row_bytes(kvw, T);
            const uint4* kcodes = (const uint4*)(kbase + kv_scales_bytes(kvw) + (u64)kv * CODE_BYTES);
            u32 words[CODE_BYTES / 4];
#pragma unroll
            for (u32 u = 0; u < CODE_BYTES / 16; u++) {
                uint4 r = kcodes[u];
                words[4 * u] = r.x, words[4 * u + 1] = r.y, words[4 * u + 2] = r.z, words[4 * u + 3] = r.w;
            }
            u16 kscale[NB];
#pragma unroll
            for (u32 b = 0; b < NB; b++) kscale[b] = ((const u16*)kbase)[kv * NB + b];
#pragma unroll
            for (u32 c8 = 0; c8 < D / 8; c8++) {
                float v[8];
                u32 lc = 8 * c8, at = T == 1 ? lc : 16 * (lc / 32) + ((lc % 32) & 15u);
                Raw8 raw;
                raw.codes = make_uint2(words[at / 4], words[at / 4 + 1]);
                raw.d = kscale[lc / 32];
                cache8_values<T>(raw, lc, v);
#pragma unroll
                for (u32 j = 0; j < 8; j++) s = fmaf(qs[8 * c8 + j], v[j], s);
            }
            es[k] = s;
            top = fmaxf(top, s);
            continue;
        }
        const uint4* kj = (const uint4*)((const u16*)kc + (u64)(from + k) * kvw + (u64)kv * D);
#pragma unroll
        for (u32 c0 = 0; c0 < D / 8; c0 += 8) {
            uint4 h8[8];
#pragma unroll
            for (u32 u = 0; u < 8; u++) h8[u] = c0 + u < D / 8 ? kj[c0 + u] : make_uint4(0, 0, 0, 0);
#pragma unroll
            for (u32 u = 0; u < 8; u++) {
                if (c0 + u >= D / 8) break;
                u32 w[4] = {h8[u].x, h8[u].y, h8[u].z, h8[u].w};
#pragma unroll
                for (u32 e = 0; e < 4; e++) {
                    u32 c = 8 * (c0 + u) + 2 * e;
                    s = fmaf(qs[c], from_half((u16)(w[e] & 0xFFFFu)), s);
                    s = fmaf(qs[c + 1], from_half((u16)(w[e] >> 16)), s);
                }
            }
        }
        es[k] = s;
        top = fmaxf(top, s);
    }
    // The span's maximum, then its weights and their sum.
    for (u32 o = 16; o > 0; o /= 2) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
    if (tid % 32 == 0) red[tid / 32] = top;
    __syncthreads();
    top = red[0];
#pragma unroll
    for (u32 v = 1; v < DECODE_THREADS / 32; v++) top = fmaxf(top, red[v]);
    float total = 0.0f;
    for (u32 k = tid; k < count; k += DECODE_THREADS) {
        float e = expf(es[k] - top);
        es[k] = e;
        total += e;
    }
    for (u32 o = 16; o > 0; o /= 2) total += __shfl_xor_sync(0xffffffffu, total, o);
    __syncthreads();
    if (tid % 32 == 0) red[tid / 32] = total;
    __syncthreads();
    total = 0.0f;
#pragma unroll
    for (u32 v = 0; v < DECODE_THREADS / 32; v++) total += red[v];
    // Phase 2: the weighted sum over V (decode_values8), the groups' sums added after in order.
    u64 row0 = (u64)from * kvw + (u64)kv * D;
    float keep = 1.0f, l = total;
    if (has_sinks) {
        float sink = sinks[h], t2 = fmaxf(top, sink);
        keep = top == minus_inf ? 0.0f : expf(top - t2);
        l = total * keep + expf(sink - t2);
    }
    float* row = part + ((u64)x * parts + p) * (D + 2);
    static_assert(D <= DECODE_THREADS && DECODE_THREADS % (D / 8) == 0, "groups of D / 8 threads fill the block");
    constexpr u32 groups = DECODE_THREADS / (D / 8);
    u32 c = tid;
    decode_values8<D, T>(es, vc, row0, kvw, count, sums, from, kv * D);
    __syncthreads();
    if (c < D) {
        float all = 0.0f;
#pragma unroll
        for (u32 q2 = 0; q2 < groups; q2++) all += sums[q2 * D + c];
        if (parts == 1) {
            out[(u64)x * D + c] = all * keep / l;
        } else {
            row[2 + c] = all;
        }
    }
    if (parts > 1 && tid == 0) {
        row[0] = count == 0 ? minus_inf : top;
        row[1] = total;
    }
}
#define DECODE_PART(D, T, SUFFIX)                                                                           \
    extern "C" __global__ void __launch_bounds__(DECODE_THREADS) attention_decode_part_d##D##SUFFIX(         \
        const float* q, const void* kc, const void* vc, const u32* range, float* part, float* out, u32 n_head, \
        u32 n_head_kv, u32 d, float scale, u32 parts, const float* sinks, u32 has_sinks) {                   \
        decode_part<D, T>(q, kc, vc, range, part, out, n_head, n_head_kv, scale, parts, sinks, has_sinks);  \
    }
DECODE_PART(32, 0, )
DECODE_PART(64, 0, )
DECODE_PART(128, 0, )
DECODE_PART(32, 1, _q8_0)
DECODE_PART(64, 1, _q8_0)
DECODE_PART(128, 1, _q8_0)
DECODE_PART(32, 2, _q4_0)
DECODE_PART(64, 2, _q4_0)
DECODE_PART(128, 2, _q4_0)
extern "C" __global__ void attention_decode_combine(const float* part, float* out, u32 n_head, u32 d, u32 parts,
                                                    const float* sinks, u32 has_sinks) {
    grid_start();
    const float minus_inf = __int_as_float(0xFF800000);
    u32 x = blockIdx.x, lane = threadIdx.x, w = d + 2;
    const float* rows = part + (u64)x * parts * w;
    // The maximum over the parts, lane k reading parts k, k + 32, ... at once (one after another, each part's two
    // reads waited their whole way to memory: 12 us a layer at a context of 4,000, 32 parts).
    float top = minus_inf;
    for (u32 p = lane; p < parts; p += 32) top = fmaxf(top, rows[(u64)p * w]);
#pragma unroll
    for (u32 o = 16; o > 0; o /= 2) top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, o));
    // Lane k: the weights' sum of parts k, k + 32, ..., then across the warp.
    float total = 0.0f;
    for (u32 p = lane; p < parts; p += 32) {
        float m = rows[(u64)p * w];
        float c = m == minus_inf ? 0.0f : expf(m - top);
        if (c != 0.0f) total += rows[(u64)p * w + 1] * c;
    }
#pragma unroll
    for (u32 o = 16; o > 0; o /= 2) total += __shfl_xor_sync(0xFFFFFFFFu, total, o);
    // The weighted values DECODE_MAX_D columns at a time (heads of 256 and 512 in two and four rounds).
    for (u32 c0 = 0; c0 < d; c0 += DECODE_MAX_D) {
        u32 per = min(DECODE_MAX_D, d - c0) / 32;
        float a[DECODE_MAX_D / 32];
#pragma unroll
        for (u32 i = 0; i < DECODE_MAX_D / 32; i++) a[i] = 0.0f;
        for (u32 p0 = 0; p0 < parts; p0 += 32) {
            // Lane k: part p0 + k's weight against the maximum.
            u32 p = p0 + lane, n = min(32u, parts - p0);
            float m = p < parts ? rows[(u64)p * w] : minus_inf;
            float c = m == minus_inf ? 0.0f : expf(m - top);
            // The parts' weighted values, eight parts' rows fetched before any is added.
            for (u32 q0 = 0; q0 < n; q0 += 8) {
                float v[8][DECODE_MAX_D / 32], cs[8];
#pragma unroll
                for (u32 u = 0; u < 8; u++) {
                    u32 q = q0 + u;
                    cs[u] = __shfl_sync(0xFFFFFFFFu, c, q & 31u);
                    if (q >= n) cs[u] = 0.0f;
#pragma unroll
                    for (u32 i = 0; i < DECODE_MAX_D / 32; i++) {
                        v[u][i] = (cs[u] != 0.0f && i < per) ? rows[(u64)(p0 + q) * w + 2 + c0 + 32 * i + lane] : 0.0f;
                    }
                }
#pragma unroll
                for (u32 u = 0; u < 8; u++) {
                    if (cs[u] == 0.0f) continue;
#pragma unroll
                    for (u32 i = 0; i < DECODE_MAX_D / 32; i++) a[i] += v[u][i] * cs[u];
                }
            }
        }
        decode_finish(top, total, a, per, out + (u64)x * d + c0, sinks, has_sinks, x % n_head, lane);
    }
}

// attention_decode_group_d<D>(q, kc, vc, range, part, out, n_head, n_head_kv, d, scale, parts, sinks, has_sinks,
//                             group)
//     attention_decode_part_d<D> for the `group` query heads (1 to GROUP_MOST) that share a key head, in one block:
//     block (kv + n_head_kv * t, p) takes key head kv of token t, keys lo + GROUP_SPAN p .. of its run. A thread per
//     key reads the key's row once for all the group's products; then groups of D / 8 threads, 8 values each,
//     read each value once for all the group's weighted sums. The same steps a head as attention_decode_part_d<D> (its sums
//     of a span's weights by warps rather than the block), which reads a key head's keys and values once per query
//     head (four times for Llama-3.1-8B; at a context of 4,000 a token took 15.33 ms, 14.36 so). Part rows as
//     attention_decode_part_d<D>'s, for the query heads; attention_decode_combine merges them.
#define GROUP_SPAN 128
#define GROUP_MOST 8
// G: the group's size when known at compile time (4: Llama, Mistral and the others with 8 key heads to 32 query
// heads; 3: Phi-4-mini, 24 on 8; 2), else 0 and `group` says. With G the loops over the group's heads stop there; with 0 they run to GROUP_MOST
// with the heads past `group` predicated off, which the card still issues. The same arithmetic either way.
template <u32 D, u32 T, u32 G>
static __device__ __forceinline__ void decode_group(const float* q, const void* kc, const void* vc, const u32* range,
                                                    float* part, float* out, u32 n_head, u32 n_head_kv, float scale,
                                                    u32 parts, const float* sinks, u32 has_sinks, u32 group_given) {
    grid_start();
    constexpr u32 MOST = G != 0 ? G : GROUP_MOST;
    const u32 group = G != 0 ? G : group_given;
    __shared__ __align__(16) float qs[MOST][D];
    __shared__ float es[MOST][GROUP_SPAN];
    __shared__ float tops[MOST], totals[MOST];
    __shared__ float sums[DECODE_THREADS / 32][MOST][D];
    const float minus_inf = __int_as_float(0xFF800000);
    u32 kv = blockIdx.x % n_head_kv, t = blockIdx.x / n_head_kv, p = blockIdx.y, tid = threadIdx.x;
    u32 lane = tid % 32, warp = tid / 32, kvw = n_head_kv * D, h0 = kv * group;
    u32 lo = range[2 * t], hi = range[2 * t + 1];
    u32 from = lo + p * GROUP_SPAN, to = min(hi, from + GROUP_SPAN), count = to > from ? to - from : 0;
    for (u32 i = tid; i < group * D; i += DECODE_THREADS) {
        qs[i / D][i % D] = q[((u64)t * n_head + h0 + i / D) * D + i % D] * scale;
    }
    __syncthreads();
    // Phase 1: a thread per key, its products with the group's queries from one read of the key.
    if (tid < count && T != 0) {
        // The key head's codes (D / 32 blocks) in 16-byte loads and its scales, all sent before any is used; then
        // the values as cache8_values makes them, in order, so the same bits. DECISION: with a load per 8 values,
        // waited for in turn, and the values' rows one at a time below, Llama-3.1-8B with a Q4_0 store generated
        // 40.2 tokens a second after 32,000 tokens (F16: 42.3); with the loads sent ahead, 45.2 (Q8_0: 39.2 -> 43.1).
        // The kernel is then held by its arithmetic (the multiprocessors 72% busy, memory 30%), not by its reads;
        // converting the codes to floats without the conversion instruction gained nothing.
        constexpr u32 NB = D / 32, CODE_BYTES = NB * (T == 1 ? 32 : 16);
        const unsigned char* kbase = (const unsigned char*)kc + (u64)(from + tid) * kv_row_bytes(kvw, T);
        const uint4* kcodes = (const uint4*)(kbase + kv_scales_bytes(kvw) + (u64)kv * CODE_BYTES);
        u32 words[CODE_BYTES / 4];
#pragma unroll
        for (u32 u = 0; u < CODE_BYTES / 16; u++) {
            uint4 r = kcodes[u];
            words[4 * u] = r.x, words[4 * u + 1] = r.y, words[4 * u + 2] = r.z, words[4 * u + 3] = r.w;
        }
        u16 kscale[NB];
#pragma unroll
        for (u32 b = 0; b < NB; b++) kscale[b] = ((const u16*)kbase)[kv * NB + b];
        float s[MOST];
#pragma unroll
        for (u32 g = 0; g < MOST; g++) s[g] = 0.0f;
#pragma unroll
        for (u32 c8 = 0; c8 < D / 8; c8++) {
            float v[8];
            u32 lc = 8 * c8, at = T == 1 ? lc : 16 * (lc / 32) + ((lc % 32) & 15u);
            Raw8 raw;
            raw.codes = make_uint2(words[at / 4], words[at / 4 + 1]);
            raw.d = kscale[lc / 32];
            cache8_values<T>(raw, lc, v);
#pragma unroll
            for (u32 j = 0; j < 8; j++) {
#pragma unroll
                for (u32 g = 0; g < MOST; g++) {
                    if (g < group) s[g] = fmaf(qs[g][8 * c8 + j], v[j], s[g]);
                }
            }
        }
#pragma unroll
        for (u32 g = 0; g < MOST; g++) {
            if (g < group) es[g][tid] = s[g];
        }
    } else if (tid < count) {
        const uint4* kj = (const uint4*)((const u16*)kc + (u64)(from + tid) * kvw + (u64)kv * D);
        float s[MOST];
#pragma unroll
        for (u32 g = 0; g < MOST; g++) s[g] = 0.0f;
#pragma unroll
        for (u32 c0 = 0; c0 < D / 8; c0 += 8) {
            uint4 h8[8];
#pragma unroll
            for (u32 u = 0; u < 8; u++) h8[u] = c0 + u < D / 8 ? kj[c0 + u] : make_uint4(0, 0, 0, 0);
#pragma unroll
            for (u32 u = 0; u < 8; u++) {
                if (c0 + u >= D / 8) break;
                u32 w[4] = {h8[u].x, h8[u].y, h8[u].z, h8[u].w};
#pragma unroll
                for (u32 e = 0; e < 4; e++) {
                    u32 c = 8 * (c0 + u) + 2 * e;
                    float k0 = from_half((u16)(w[e] & 0xFFFFu)), k1 = from_half((u16)(w[e] >> 16));
#pragma unroll
                    for (u32 g = 0; g < MOST; g++) {
                        if (g < group) {
                            s[g] = fmaf(qs[g][c], k0, s[g]);
                            s[g] = fmaf(qs[g][c + 1], k1, s[g]);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (u32 g = 0; g < MOST; g++) {
            if (g < group) es[g][tid] = s[g];
        }
    }
    __syncthreads();
    // Each head's maximum, weights and sum: warp g % warps takes head g's scores.
    for (u32 g = warp; g < group; g += DECODE_THREADS / 32) {
        float top = minus_inf;
        for (u32 k = lane; k < count; k += 32) top = fmaxf(top, es[g][k]);
        for (u32 o = 16; o > 0; o /= 2) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
        float total = 0.0f;
        for (u32 k = lane; k < count; k += 32) {
            float e = expf(es[g][k] - top);
            es[g][k] = e;
            total += e;
        }
        for (u32 o = 16; o > 0; o /= 2) total += __shfl_xor_sync(0xffffffffu, total, o);
        if (lane == 0) tops[g] = top, totals[g] = total;
    }
    __syncthreads();
    // Phase 2: groups of D / 8 threads, 8 values of a key a thread, eight keys' rows fetched before any is added
    // (as decode_values8), every reader adding them to each head's sums; the readers of one warp added by shuffles,
    // then the warps' sums in order.
    constexpr u32 PER_ROW = D / 8, readers = DECODE_THREADS / PER_ROW, WARPS = DECODE_THREADS / 32;
    u32 r = tid / PER_ROW, c8 = tid % PER_ROW;
    float acc[MOST][8];
#pragma unroll
    for (u32 g = 0; g < MOST; g++) {
#pragma unroll
        for (u32 j = 0; j < 8; j++) acc[g][j] = 0.0f;
    }
    if (T != 0) {
        // Eight rows' codes and scales sent before any is added, as the F16 path below; the same rows in the same order.
        u32 vcol = kv * D + 8 * c8;
        for (u32 k0 = r; k0 < count; k0 += 8 * readers) {
            Raw8 raw[8];
#pragma unroll
            for (u32 u = 0; u < 8; u++) {
                u32 k = k0 + u * readers;
                if (k < count) raw[u] = cache8_load<T>(vc, (u64)from + k, vcol, kvw);
            }
#pragma unroll
            for (u32 u = 0; u < 8; u++) {
                u32 k = k0 + u * readers;
                if (k >= count) break;
                float v[8];
                cache8_values<T>(raw[u], vcol, v);
#pragma unroll
                for (u32 g = 0; g < MOST; g++) {
                    if (g < group) {
                        float e = es[g][k];
#pragma unroll
                        for (u32 j = 0; j < 8; j++) acc[g][j] = fmaf(e, v[j], acc[g][j]);
                    }
                }
            }
        }
    }
    const u16* base = (const u16*)vc + (u64)from * kvw + (u64)kv * D + 8 * c8;
    for (u32 k0 = r; T == 0 && k0 < count; k0 += 8 * readers) {
        uint4 rv[8];
#pragma unroll
        for (u32 u = 0; u < 8; u++) {
            u32 k = k0 + u * readers;
            rv[u] = k < count ? *(const uint4*)(base + (u64)k * kvw) : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (u32 u = 0; u < 8; u++) {
            u32 k = k0 + u * readers;
            if (k >= count) break;
            u32 w[4] = {rv[u].x, rv[u].y, rv[u].z, rv[u].w};
            float v[8];
#pragma unroll
            for (u32 j = 0; j < 4; j++) {
                v[2 * j] = from_half((u16)(w[j] & 0xFFFFu));
                v[2 * j + 1] = from_half((u16)(w[j] >> 16));
            }
#pragma unroll
            for (u32 g = 0; g < MOST; g++) {
                if (g < group) {
                    float e = es[g][k];
#pragma unroll
                    for (u32 j = 0; j < 8; j++) acc[g][j] = fmaf(e, v[j], acc[g][j]);
                }
            }
        }
    }
#pragma unroll
    for (u32 o = PER_ROW; o < 32; o *= 2) {
#pragma unroll
        for (u32 g = 0; g < MOST; g++) {
#pragma unroll
            for (u32 j = 0; j < 8; j++) acc[g][j] += __shfl_xor_sync(0xFFFFFFFFu, acc[g][j], o);
        }
    }
    if (lane < PER_ROW) {
#pragma unroll
        for (u32 g = 0; g < MOST; g++) {
            if (g < group) {
#pragma unroll
                for (u32 j = 0; j < 8; j++) sums[warp][g][8 * c8 + j] = acc[g][j];
            }
        }
    }
    __syncthreads();
    for (u32 i = tid; i < group * D; i += DECODE_THREADS) {
        u32 g = i / D, cc = i % D, h = h0 + g, x = t * n_head + h;
        float all = 0.0f;
#pragma unroll
        for (u32 q2 = 0; q2 < WARPS; q2++) all += sums[q2][g][cc];
        float top = tops[g], total = totals[g];
        if (parts == 1) {
            float keep = 1.0f, l = total;
            if (has_sinks) {
                float sink = sinks[h], t2 = fmaxf(top, sink);
                keep = top == minus_inf ? 0.0f : expf(top - t2);
                l = total * keep + expf(sink - t2);
            }
            out[(u64)x * D + cc] = all * keep / l;
        } else {
            float* row = part + ((u64)x * parts + p) * (D + 2);
            row[2 + cc] = all;
            if (cc == 0) row[0] = count == 0 ? minus_inf : top, row[1] = total;
        }
    }
}
#define DECODE_GROUP(D, T, SUFFIX)                                                                          \
    extern "C" __global__ void __launch_bounds__(DECODE_THREADS) attention_decode_group_d##D##SUFFIX(        \
        const float* q, const void* kc, const void* vc, const u32* range, float* part, float* out, u32 n_head, \
        u32 n_head_kv, u32 d, float scale, u32 parts, const float* sinks, u32 has_sinks, u32 group) {        \
        decode_group<D, T, 0>(q, kc, vc, range, part, out, n_head, n_head_kv, scale, parts, sinks, has_sinks, group); \
    }                                                                                                       \
    extern "C" __global__ void __launch_bounds__(DECODE_THREADS) attention_decode_group4_d##D##SUFFIX(       \
        const float* q, const void* kc, const void* vc, const u32* range, float* part, float* out, u32 n_head, \
        u32 n_head_kv, u32 d, float scale, u32 parts, const float* sinks, u32 has_sinks, u32 group) {        \
        decode_group<D, T, 4>(q, kc, vc, range, part, out, n_head, n_head_kv, scale, parts, sinks, has_sinks, group); \
    }                                                                                                       \
    extern "C" __global__ void __launch_bounds__(DECODE_THREADS) attention_decode_group3_d##D##SUFFIX(       \
        const float* q, const void* kc, const void* vc, const u32* range, float* part, float* out, u32 n_head, \
        u32 n_head_kv, u32 d, float scale, u32 parts, const float* sinks, u32 has_sinks, u32 group) {        \
        decode_group<D, T, 3>(q, kc, vc, range, part, out, n_head, n_head_kv, scale, parts, sinks, has_sinks, group); \
    }                                                                                                       \
    extern "C" __global__ void __launch_bounds__(DECODE_THREADS) attention_decode_group2_d##D##SUFFIX(       \
        const float* q, const void* kc, const void* vc, const u32* range, float* part, float* out, u32 n_head, \
        u32 n_head_kv, u32 d, float scale, u32 parts, const float* sinks, u32 has_sinks, u32 group) {        \
        decode_group<D, T, 2>(q, kc, vc, range, part, out, n_head, n_head_kv, scale, parts, sinks, has_sinks, group); \
    }
DECODE_GROUP(64, 0, )
DECODE_GROUP(128, 0, )
DECODE_GROUP(64, 1, _q8_0)
DECODE_GROUP(128, 1, _q8_0)
DECODE_GROUP(64, 2, _q4_0)
DECODE_GROUP(128, 2, _q4_0)

// attention_decode_wide_d<D>(the arguments of attention_decode_group_d<D>)
//     attention_decode_group_d<D> for heads of 256 and 512 values (gemma-4's sliding and global layers), whose keys do
//     not fit a thread's registers whole: block (kv + n_head_kv * t, p) as there but `span` keys (32 to GROUP_SPAN:
//     fewer where the keys are few, so that a short context or a sliding window still makes blocks for every
//     multiprocessor; with 128 always, gemma-4-E2B after 382 tokens generated 149 tokens a second, 158 before), `group` query heads
//     (1 to GROUP_MOST) sharing key head kv. Phase 1: a thread per key, its products with the group's queries, the
//     key read four blocks of 32 values at a time (the four's codes and scales sent before any is used), each value
//     d * q in float as cache8_values makes it and multiplied by the group's queries from shared memory, laid out
//     value by value (two 16-byte reads for the eight heads, the same address across the warp). Each head's weights
//     as attention_decode_group_d<D>. Phase 2: groups of D / 8 threads, 8 values of a key a thread, eight keys' rows
//     sent before any is added (as decode_values8), so 4 readers for 256 and 2 for 512, each adding to all the
//     group's sums; readers 1 .. write theirs to shared memory (where the queries were) and reader 0 adds them in
//     order. Part rows as attention_decode_part_d<D>'s; attention_decode_combine merges them. Before these, a quantised
//     cache's heads of 256 and 512 were converted to F16 from row 0 for every token and read by the three-step kernels:
//     gemma-4-E2B generated 49.7 tokens a second after 29,000 tokens, llama.cpp 134.6.
template <u32 D, u32 T>
static __device__ __forceinline__ void decode_wide(const float* q, const void* kc, const void* vc, const u32* range,
                                                   float* part, float* out, u32 n_head, u32 n_head_kv, float scale,
                                                   u32 parts, const float* sinks, u32 has_sinks, u32 group, u32 span) {
    grid_start();
    constexpr u32 MOST = GROUP_MOST, PER_ROW = D / 8, READERS = DECODE_THREADS / PER_ROW;
    constexpr u32 QS = MOST * D, SUMS = (READERS - 1) * MOST * D, SHARED = QS > SUMS ? QS : SUMS;
    static_assert(PER_ROW >= 32 && DECODE_THREADS % PER_ROW == 0, "whole warps a reader");
    // The queries, value c of head g at qt[MOST * c + g]; after phase 1, readers 1 .. sums.
    __shared__ __align__(16) float qt[SHARED];
    __shared__ float es[MOST][GROUP_SPAN];
    __shared__ float tops[MOST], totals[MOST];
    const float minus_inf = __int_as_float(0xFF800000);
    u32 kv = blockIdx.x % n_head_kv, t = blockIdx.x / n_head_kv, p = blockIdx.y, tid = threadIdx.x;
    u32 lane = tid % 32, warp = tid / 32, kvw = n_head_kv * D, h0 = kv * group;
    u32 lo = range[2 * t], hi = range[2 * t + 1];
    u32 from = lo + p * span, to = min(hi, from + span), count = to > from ? to - from : 0;
    for (u32 i = tid; i < MOST * D; i += DECODE_THREADS) {
        u32 g = i % MOST, c = i / MOST;
        qt[i] = g < group ? q[((u64)t * n_head + h0 + g) * D + c] * scale : 0.0f;
    }
    __syncthreads();
    // Phase 1: a thread per key.
    if (tid < count) {
        float s[MOST];
#pragma unroll
        for (u32 g = 0; g < MOST; g++) s[g] = 0.0f;
        const float4* q4 = (const float4*)qt;
        if (T != 0) {
            constexpr u32 NB = D / 32, BYTES = T == 1 ? 32 : 16, PIECES = BYTES / 16;
            const unsigned char* kbase = (const unsigned char*)kc + (u64)(from + tid) * kv_row_bytes(kvw, T);
            const u16* kscales = (const u16*)kbase + kv * NB;
            const uint4* kcodes = (const uint4*)(kbase + kv_scales_bytes(kvw) + (u64)kv * NB * BYTES);
            for (u32 b0 = 0; b0 < NB; b0 += 4) {
                uint4 cw[4][PIECES];
                u16 sc[4];
#pragma unroll
                for (u32 u = 0; u < 4; u++) {
                    sc[u] = kscales[b0 + u];
#pragma unroll
                    for (u32 i = 0; i < PIECES; i++) cw[u][i] = kcodes[(b0 + u) * PIECES + i];
                }
#pragma unroll
                for (u32 u = 0; u < 4; u++) {
                    float d = from_half(sc[u]);
                    u32 w[4 * PIECES];
#pragma unroll
                    for (u32 i = 0; i < PIECES; i++) {
                        w[4 * i] = cw[u][i].x, w[4 * i + 1] = cw[u][i].y, w[4 * i + 2] = cw[u][i].z, w[4 * i + 3] = cw[u][i].w;
                    }
#pragma unroll
                    for (u32 j = 0; j < 32; j++) {
                        float v;
                        if (T == 1) {
                            v = d * (float)(signed char)((w[j / 4] >> (8 * (j % 4))) & 255u);
                        } else {
                            u32 jj = j % 16;
                            v = ((float)((w[jj / 4] >> (8 * (jj % 4) + (j < 16 ? 0u : 4u))) & 15u) - 8.0f) * d;
                        }
                        u32 c = 32 * (b0 + u) + j;
                        float4 qa = q4[2 * c], qb = q4[2 * c + 1];
                        s[0] = fmaf(qa.x, v, s[0]), s[1] = fmaf(qa.y, v, s[1]);
                        s[2] = fmaf(qa.z, v, s[2]), s[3] = fmaf(qa.w, v, s[3]);
                        s[4] = fmaf(qb.x, v, s[4]), s[5] = fmaf(qb.y, v, s[5]);
                        s[6] = fmaf(qb.z, v, s[6]), s[7] = fmaf(qb.w, v, s[7]);
                    }
                }
            }
        } else {
            const uint4* kj = (const uint4*)((const u16*)kc + (u64)(from + tid) * kvw + (u64)kv * D);
            for (u32 c0 = 0; c0 < D / 8; c0 += 8) {
                uint4 h8[8];
#pragma unroll
                for (u32 u = 0; u < 8; u++) h8[u] = kj[c0 + u];
#pragma unroll
                for (u32 u = 0; u < 8; u++) {
                    u32 w[4] = {h8[u].x, h8[u].y, h8[u].z, h8[u].w};
#pragma unroll
                    for (u32 e = 0; e < 8; e++) {
                        float v = from_half((u16)(w[e / 2] >> (16 * (e % 2))));
                        u32 c = 8 * (c0 + u) + e;
                        float4 qa = q4[2 * c], qb = q4[2 * c + 1];
                        s[0] = fmaf(qa.x, v, s[0]), s[1] = fmaf(qa.y, v, s[1]);
                        s[2] = fmaf(qa.z, v, s[2]), s[3] = fmaf(qa.w, v, s[3]);
                        s[4] = fmaf(qb.x, v, s[4]), s[5] = fmaf(qb.y, v, s[5]);
                        s[6] = fmaf(qb.z, v, s[6]), s[7] = fmaf(qb.w, v, s[7]);
                    }
                }
            }
        }
#pragma unroll
        for (u32 g = 0; g < MOST; g++) {
            if (g < group) es[g][tid] = s[g];
        }
    }
    __syncthreads();
    // Each head's maximum, weights and sum: warp g % warps takes head g's scores.
    for (u32 g = warp; g < group; g += DECODE_THREADS / 32) {
        float top = minus_inf;
        for (u32 k = lane; k < count; k += 32) top = fmaxf(top, es[g][k]);
        for (u32 o = 16; o > 0; o /= 2) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
        float total = 0.0f;
        for (u32 k = lane; k < count; k += 32) {
            float e = expf(es[g][k] - top);
            es[g][k] = e;
            total += e;
        }
        for (u32 o = 16; o > 0; o /= 2) total += __shfl_xor_sync(0xffffffffu, total, o);
        if (lane == 0) tops[g] = top, totals[g] = total;
    }
    __syncthreads();
    // Phase 2: reader r takes keys r, r + READERS, ..., eight rows sent before any is added.
    u32 r = tid / PER_ROW, c8 = tid % PER_ROW;
    float acc[MOST][8];
#pragma unroll
    for (u32 g = 0; g < MOST; g++) {
#pragma unroll
        for (u32 j = 0; j < 8; j++) acc[g][j] = 0.0f;
    }
    for (u32 k0 = r; k0 < count; k0 += 8 * READERS) {
        float v8[8][8];
        if (T != 0) {
            u32 vcol = kv * D + 8 * c8;
            Raw8 raw[8];
#pragma unroll
            for (u32 u = 0; u < 8; u++) {
                u32 k = k0 + u * READERS;
                if (k < count) raw[u] = cache8_load<T>(vc, (u64)from + k, vcol, kvw);
            }
#pragma unroll
            for (u32 u = 0; u < 8; u++) {
                if (k0 + u * READERS < count) cache8_values<T>(raw[u], vcol, v8[u]);
            }
        } else {
            const u16* base = (const u16*)vc + (u64)from * kvw + (u64)kv * D + 8 * c8;
            uint4 rv[8];
#pragma unroll
            for (u32 u = 0; u < 8; u++) {
                u32 k = k0 + u * READERS;
                rv[u] = k < count ? *(const uint4*)(base + (u64)k * kvw) : make_uint4(0, 0, 0, 0);
            }
#pragma unroll
            for (u32 u = 0; u < 8; u++) {
                u32 w[4] = {rv[u].x, rv[u].y, rv[u].z, rv[u].w};
#pragma unroll
                for (u32 j = 0; j < 8; j++) v8[u][j] = from_half((u16)(w[j / 2] >> (16 * (j % 2))));
            }
        }
#pragma unroll
        for (u32 u = 0; u < 8; u++) {
            u32 k = k0 + u * READERS;
            if (k >= count) break;
#pragma unroll
            for (u32 g = 0; g < MOST; g++) {
                if (g < group) {
                    float e = es[g][k];
#pragma unroll
                    for (u32 j = 0; j < 8; j++) acc[g][j] = fmaf(e, v8[u][j], acc[g][j]);
                }
            }
        }
    }
    // Readers 1 .. put their sums where the queries were (phase 1 is over: the barrier above); reader 0 adds them
    // in order and finishes the rows.
    if (r > 0) {
#pragma unroll
        for (u32 g = 0; g < MOST; g++) {
            if (g < group) {
#pragma unroll
                for (u32 j = 0; j < 8; j++) qt[((r - 1) * MOST + g) * D + 8 * c8 + j] = acc[g][j];
            }
        }
    }
    __syncthreads();
    if (r == 0) {
#pragma unroll
        for (u32 g = 0; g < MOST; g++) {
            if (g >= group) continue;
            u32 h = h0 + g, x = t * n_head + h;
            float top = tops[g], total = totals[g];
            float keep = 1.0f, l = total;
            if (parts == 1 && has_sinks) {
                float sink = sinks[h], t2 = fmaxf(top, sink);
                keep = top == minus_inf ? 0.0f : expf(top - t2);
                l = total * keep + expf(sink - t2);
            }
            float* row = part + ((u64)x * parts + p) * (D + 2);
#pragma unroll
            for (u32 j = 0; j < 8; j++) {
                u32 cc = 8 * c8 + j;
                float all = acc[g][j];
#pragma unroll
                for (u32 q2 = 1; q2 < READERS; q2++) all += qt[((q2 - 1) * MOST + g) * D + cc];
                if (parts == 1) {
                    out[(u64)x * D + cc] = all * keep / l;
                } else {
                    row[2 + cc] = all;
                }
            }
            if (parts > 1 && c8 == 0) row[0] = count == 0 ? minus_inf : top, row[1] = total;
        }
    }
}
#define DECODE_WIDE(D, T, SUFFIX)                                                                           \
    extern "C" __global__ void __launch_bounds__(DECODE_THREADS) attention_decode_wide_d##D##SUFFIX(         \
        const float* q, const void* kc, const void* vc, const u32* range, float* part, float* out, u32 n_head, \
        u32 n_head_kv, u32 d, float scale, u32 parts, const float* sinks, u32 has_sinks, u32 group, u32 span) { \
        decode_wide<D, T>(q, kc, vc, range, part, out, n_head, n_head_kv, scale, parts, sinks, has_sinks, group, \
                          span);                                                                            \
    }
DECODE_WIDE(256, 0, )
DECODE_WIDE(512, 0, )
DECODE_WIDE(256, 1, _q8_0)
DECODE_WIDE(512, 1, _q8_0)
DECODE_WIDE(256, 2, _q4_0)
DECODE_WIDE(512, 2, _q4_0)

// ---- the vision towers (src/vision/qwen3vl.rs, gemma4v.rs): what is not a product or a norm of the pass ----
//
// A picture's patches go through the tower's blocks on the GPU in the bits of the CPU (`vision::Tower::embed`):
// each kernel here follows a step of it. The products are linear.cu's and exact.cu's, the RMS norms and the
// residual `add` and `geglu` the pass's own; these are the rest.

// vision layer_norm: (x - mean) / sqrt(variance + eps) * w + b over each row of x into the same row of y, the mean
// and the variance as the defined sum and the defined dot of the centred row with itself divided by the width.
// One warp a row (block of 32 threads, grid of rows).
extern "C" __global__ void __launch_bounds__(32)
vision_layer_norm(const float* x, float* y, const float* w, const float* b, u32 width, float eps) {
    const float* src = x + (u64)blockIdx.x * width;
    float* row = y + (u64)blockIdx.x * width;
    u32 lane = threadIdx.x;
    u32 whole = width - width % 32;
    float acc = 0.0f;
    for (u32 i = lane; i < whole; i += 32) acc = acc + src[i];
    acc = reduce_lanes(acc);
    if (lane == 0) {
        for (u32 i = whole; i < width; i++) acc = acc + src[i];
    }
    acc = __shfl_sync(0xffffffffu, acc, 0);
    float mean = acc / (float)width;
    for (u32 i = lane; i < width; i += 32) row[i] = src[i] - mean;
    __syncwarp();
    float variance = warp_dot(row, row, width, lane) / (float)width;
    float scale = sqrtf(variance + eps);
    for (u32 i = lane; i < width; i += 32) row[i] = row[i] / scale * w[i] + b[i];
}

// y[i] = y[i] + bias[i % width] (the bias of a product, which the CPU adds as `v * 1 + b`).
extern "C" __global__ void vision_add_bias(float* y, const float* bias, u64 count, u32 width) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) y[i] = y[i] + bias[i % width];
}

// y = clamp(x, low, high) (Gemma4ClippableLinear); NaN stays NaN, as f32::clamp leaves it. x and y may be the same.
extern "C" __global__ void vision_clamp(const float* x, float* y, u64 count, float low, float high) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        float v = x[i];
        y[i] = v < low ? low : (v > high ? high : v);
    }
}

// x = clamp(x, low, high) in place.
extern "C" __global__ void vision_clamp_in_place(float* x, u64 count, float low, float high) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        float v = x[i];
        x[i] = v < low ? low : (v > high ? high : v);
    }
}

// The exact GELU in float32: `kernels/gelu.rs`'s operations and its constants.
static __device__ inline float gelu_erf32(float x) {
    float a = fabsf(x);
    float t = 1.0f / (1.0f + 0.3f * a);
    float q = 0.03840757f;
    q = q * t + -0.1693083f;
    q = q * t + 0.22895342f;
    q = q * t + -0.076841444f;
    q = q * t + 0.14276643f;
    q = q * t + 0.094585404f;
    q = q * t + 0.12194537f;
    q = q * t + 0.11948419f;
    q = q * t + 7.3731444e-6f;
    q = q * def_exp(-0.5f * a * a);
    return x < 0.0f ? x * q : x - x * q;
}

// The exact GELU gate, in place on g: g = gelu(g) * u.
extern "C" __global__ void geglu_erf(float* g, const float* u, u64 count) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        g[i] = gelu_erf32(g[i]) * u[i];
    }
}

// The exact GELU, in place.
extern "C" __global__ void vision_gelu_exact(float* x, u64 count) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) x[i] = gelu_erf32(x[i]);
}

// The tower's GELU, in place: 0.5 * x * (1 + tanh(k * x * (1 + 0.044715 * x * x))), k = sqrt(2 / pi) as the CPU
// has it (passed in). `geglu` without the second factor.
extern "C" __global__ void vision_gelu_tanh(float* x, u64 count, float k) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        float v = x[i];
        x[i] = 0.5f * v * (1.0f + def_tanh(k * v * (1.0f + 0.044715f * v * v)));
    }
}

// A product's rows as the heads see them, with their rotary positions where `turns` is given:
//
//   src: [n, stride] (the head h of patch p at p * stride + off + h * d)    dst: [heads, n, d]
//
// A head is `d / part` parts of `part` values; in each, value i of the first half is paired with value i of the
// second, and rotated by the patch's (cos, sin) for pair j = part_index * part / 2 + i, turns[p][j]:
// (a, b) -> (a * cos - b * sin, a * sin + b * cos). Qwen3.5's tower has one part a head, Gemma 4's two. Without
// `turns` the head is copied. A thread a pair.
extern "C" __global__ void vision_by_head(const float* src, u64 stride, u32 off, float* dst, const float* turns,
                                          u32 n, u32 heads, u32 d, u32 part) {
    u64 id = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u32 pairs = d / 2;
    if (id >= (u64)n * heads * pairs) return;
    u32 j = id % pairs;
    u64 ph = id / pairs;
    u32 h = ph % heads;
    u32 p = ph / heads;
    u32 half = part / 2, a = (j / half) * part + j % half, b = a + half;
    const float* from = src + (u64)p * stride + off + (u64)h * d;
    float* to = dst + ((u64)h * n + p) * d;
    float x = from[a], y = from[b];
    if (turns) {
        float c = turns[((u64)p * pairs + j) * 2], s = turns[((u64)p * pairs + j) * 2 + 1];
        to[a] = x * c - y * s;
        to[b] = x * s + y * c;
    } else {
        to[a] = x;
        to[b] = y;
    }
}

// The scores of a tile of queries against all n keys: scores[(t * heads + h) * stride + key] = dot(q_h[q_first + t], k_h[key]),
// for GPUs without attention_scores_stream (before RTX 30). q and k are laid out by head ([heads, n, d]).
// As `attention_scores_tiled` above: block (x, h, z) takes queries 16 x .. + 16 of the tile's `count` and keys 32 z .. + 32,
// staged in shared memory, and thread i computes four dot products, queries i / 16 and i / 16 + 8 by keys i % 16 and
// i % 16 + 16. Each is dot.rs's: 32 running sums with a fused multiply-add each, formed four lanes at a time over the whole head
// twice, each four that step 2 adds together added as soon as they are complete; then steps 3 to 5, then the tail. Launch
// with SCORE_TILE_THREADS threads, grid (ceil(count / 16), heads, ceil(n / 32)); d a multiple of 4, at most SCORE_TILE_D.
extern "C" __global__ void __launch_bounds__(SCORE_TILE_THREADS)
vision_scores(const float* q, const float* k, float* scores, u32 n, u32 heads, u32 d, u32 q_first, u32 count, u64 stride) {
    __shared__ __align__(16) float qt[SCORE_TILE_Q][SCORE_TILE_ROW];
    __shared__ __align__(16) float kt[SCORE_TILE_K][SCORE_TILE_ROW];
    u32 t0 = blockIdx.x * SCORE_TILE_Q, h = blockIdx.y, k0 = blockIdx.z * SCORE_TILE_K, tid = threadIdx.x, pieces = d / 4;
    const float *qbase = q + ((u64)h * n + q_first + t0) * d, *kbase = k + ((u64)h * n + k0) * d;
    const float4 none = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (u32 i = tid; i < SCORE_TILE_Q * pieces; i += SCORE_TILE_THREADS) {
        u32 row = i / pieces, at = 4 * (i % pieces);
        *(float4*)&qt[row][at] = t0 + row < count ? *(const float4*)(qbase + (u64)row * d + at) : none;
    }
    for (u32 i = tid; i < SCORE_TILE_K * pieces; i += SCORE_TILE_THREADS) {
        u32 row = i / pieces, at = 4 * (i % pieces);
        *(float4*)&kt[row][at] = k0 + row < n ? *(const float4*)(kbase + (u64)row * d + at) : none;
    }
    __syncthreads();
    u32 qa = tid / 16, ka = tid % 16, whole = d - d % 32;
    const float* qr[2] = {qt[qa], qt[qa + 8]};
    const float* kr[2] = {kt[ka], kt[ka + 16]};
    // s8[x][y][i]: step 2's sum i of the dot product of query x and key y.
    float s8[2][2][8];
#pragma unroll
    for (u32 half = 0; half < 2; half++) {
        // Running sums 4 half + 8 j + i, for j < 4 and i < 4.
        float acc[2][2][4][4];
#pragma unroll
        for (u32 x = 0; x < 2; x++)
#pragma unroll
            for (u32 y = 0; y < 2; y++)
#pragma unroll
                for (u32 j = 0; j < 4; j++)
#pragma unroll
                    for (u32 i = 0; i < 4; i++) acc[x][y][j][i] = 0.0f;
        for (u32 c = 0; c < whole; c += 32) {
#pragma unroll
            for (u32 j = 0; j < 4; j++) {
                u32 at = c + 8 * j + 4 * half;
                float4 a0 = *(const float4*)&qr[0][at], a1 = *(const float4*)&qr[1][at];
                float4 b0 = *(const float4*)&kr[0][at], b1 = *(const float4*)&kr[1][at];
                float a[2][4] = {{a0.x, a0.y, a0.z, a0.w}, {a1.x, a1.y, a1.z, a1.w}};
                float b[2][4] = {{b0.x, b0.y, b0.z, b0.w}, {b1.x, b1.y, b1.z, b1.w}};
#pragma unroll
                for (u32 x = 0; x < 2; x++)
#pragma unroll
                    for (u32 y = 0; y < 2; y++)
#pragma unroll
                        for (u32 i = 0; i < 4; i++) acc[x][y][j][i] = fmaf(a[x][i], b[y][i], acc[x][y][j][i]);
            }
        }
#pragma unroll
        for (u32 x = 0; x < 2; x++)
#pragma unroll
            for (u32 y = 0; y < 2; y++)
#pragma unroll
                for (u32 i = 0; i < 4; i++)
                    s8[x][y][4 * half + i] = (acc[x][y][0][i] + acc[x][y][1][i]) + (acc[x][y][2][i] + acc[x][y][3][i]);
    }
#pragma unroll
    for (u32 x = 0; x < 2; x++) {
        u32 t = t0 + qa + 8 * x;
        if (t >= count) continue;
#pragma unroll
        for (u32 y = 0; y < 2; y++) {
            u32 key = k0 + ka + 16 * y;
            if (key >= n) continue;
            float s4[4];
#pragma unroll
            for (u32 i = 0; i < 4; i++) s4[i] = s8[x][y][i] + s8[x][y][i + 4];
            float sum = (s4[0] + s4[2]) + (s4[1] + s4[3]);
            for (u32 i = whole; i < d; i++) sum = fmaf(qr[x][i], kr[y][i], sum);
            scores[((u64)t * heads + h) * stride + key] = sum;
        }
    }
}

// The attention's kernels share what they read between queries. (Until 2026-12-26 each query's scores and weighted sums read
// every key and every value again: 3.3 of the 5.4 seconds of NemoChonk's tower on a picture of 3,120 patches.) The scores are
// attention_scores_stream's (exact.cu) where the GPU has it, and those of `vision_scores` above where it has not.
//
// `vision_lanes` puts the stream's inputs in its lane order: the first `whole` values (a multiple of 32) of rows first .. first +
// count of each head of src ([heads, n, d]) into dst ([heads, count, whole]). A thread a value.
extern "C" __global__ void vision_lanes(const float* src, float* dst, u32 n, u32 first, u32 count, u32 heads, u32 d,
                                        u32 whole) {
    u64 e = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= (u64)heads * count * whole) return;
    u32 p = (u32)(e % whole);
    u64 row = e / whole;
    u32 h = (u32)(row / count), t = (u32)(row % count);
    dst[e] = src[((u64)h * n + first + t) * d + lane_column(p, 8)];
}

// The last step of dot.rs's dot, for heads the stream took only the first `whole` values of: the values whole .. d of query and
// key added to each of its scores in order, with a fused multiply-add each. Block (x, h, z) takes queries 16 x .. + 16 of the
// tile's `count` and keys 64 z .. + 64, a thread four pairs. Launch with 256 threads, grid (ceil(count / 16), heads, ceil(n /
// 64)); fewer than 32 values left.
extern "C" __global__ void __launch_bounds__(256)
vision_scores_tail(const float* q, const float* k, float* scores, u32 n, u32 heads, u32 d, u32 whole, u32 q_first, u32 count,
                   u64 stride) {
    __shared__ float qt[16][32], kt[64][32];
    u32 t0 = blockIdx.x * 16, h = blockIdx.y, k0 = blockIdx.z * 64, tid = threadIdx.x, left = d - whole;
    for (u32 i = tid; i < 16 * left; i += 256) {
        u32 row = t0 + i / left;
        qt[i / left][i % left] = row < count ? q[((u64)h * n + q_first + row) * d + whole + i % left] : 0.0f;
    }
    for (u32 i = tid; i < 64 * left; i += 256) {
        u32 row = k0 + i / left;
        kt[i / left][i % left] = row < n ? k[((u64)h * n + row) * d + whole + i % left] : 0.0f;
    }
    __syncthreads();
    u32 t = t0 + tid / 16;
    if (t >= count) return;
    float* row = scores + ((u64)t * heads + h) * stride + k0;
#pragma unroll
    for (u32 i = 0; i < 4; i++) {
        u32 key = tid % 16 + 16 * i;
        if (k0 + key >= n) break;
        float sum = row[key];
        for (u32 c = 0; c < left; c++) sum = fmaf(qt[tid / 16][c], kt[key][c], sum);
        row[key] = sum;
    }
}

// The softmax of `rows` rows of n scores, `stride` apart, each score first divided by `divisor`: kernels::softmax up to
// its division. In place, exp(s / divisor - max) of each, and the row's sum into totals: `vision_values` divides by it as it
// reads. The largest of the quotients is the quotient of the largest, as division by a positive number keeps the order.
// A warp a row, lane k taking the scores k, k + 32, ... in order, as the sum's definition has them; VISION_AHEAD of them read
// before the first is used. Grid ceil(rows / 4), 128 threads.
#define VISION_AHEAD 8
extern "C" __global__ void __launch_bounds__(128)
vision_softmax(float* scores, float* totals, u32 rows, u32 n, u64 stride, float divisor) {
    u32 lane = threadIdx.x % 32, x = blockIdx.x * 4 + threadIdx.x / 32;
    if (x >= rows) return;
    float* s = scores + (u64)x * stride;
    float mx = __int_as_float(0xFF800000);  // the fold's start
#pragma unroll 8
    for (u32 m = lane; m < n; m += 32) mx = fmaxf(mx, s[m]);
    for (u32 o = 16; o > 0; o /= 2) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    mx = mx / divisor;
    u32 whole = n - n % 32;
    float acc = 0.0f, last = 0.0f;
    for (u32 m0 = lane; m0 < n; m0 += 32 * VISION_AHEAD) {
        float v[VISION_AHEAD];
#pragma unroll
        for (u32 i = 0; i < VISION_AHEAD; i++) v[i] = m0 + 32 * i < n ? s[m0 + 32 * i] : 0.0f;
#pragma unroll
        for (u32 i = 0; i < VISION_AHEAD; i++) {
            u32 m = m0 + 32 * i;
            if (m >= n) break;
            float e = def_exp(v[i] / divisor - mx);
            s[m] = e;
            if (m < whole) {
                acc = acc + e;
            } else {
                last = e;
            }
        }
    }
    acc = reduce_lanes(acc);
    // The tail in order: lane 0 takes each of the others' last value in turn.
    float sum = acc;
    for (u32 k = 0; k < n - whole; k++) sum = sum + __shfl_sync(0xffffffffu, last, k);
    if (lane == 0) totals[x] = sum;
}

// The weighted sum of the values, dot.rs's `weighted_sum` (32 running sums from 0, sum k taking the keys k, k + 32, ... in order
// with a fused multiply-add each, then steps 2 to 5; no tail). A block takes 16 queries of head blockIdx.y by 64 values (blockIdx.z), and stages 64 keys at
// a time for all of them in shared memory, two stages deep, the next read into registers while one is summed (as
// attention_values_block_* above, for a run that every query sees and values in 32 bits). Warp w sums queries 8 (w / 8)
// .. + 8 by values 8 (w % 8) .. + 8; lane k takes the keys k, k + 32, ..., the definition's sum k. The scores are
// vision_softmax's, divided by their row's total as they are read. Launch with 512 threads, grid (ceil(count / 16), heads,
// ceil(d / 64)) for the queries q_first .. + count; d a multiple of 8. (Heads of 72 and 80 whole to a block gained under 2%.)
extern "C" __global__ void __launch_bounds__(512)
vision_values(const float* scores, const float* totals, const float* v, float* out, u32 n, u32 heads, u32 d, u32 q_first,
              u32 count, u64 stride) {
    constexpr u32 T = 512, UNITS = 16, VALUES = 64, KEYS = 64, PROW = UNITS + 4, VROW = VALUES + 4;
    constexpr u32 PP = UNITS * KEYS / T, PV = KEYS * (VALUES / 4) / T;
    __shared__ __align__(16) float ps[2][KEYS][PROW];
    __shared__ __align__(16) float vs[2][KEYS][VROW];
    __shared__ float whole_of[UNITS];
    u32 tid = threadIdx.x, lane = tid % 32, warp = tid / 32, h = blockIdx.y, ub = blockIdx.x * UNITS, cb = blockIdx.z * VALUES;
    if (tid < UNITS) whole_of[tid] = ub + tid < count ? totals[(ub + tid) * heads + h] : 1.0f;
    __syncthreads();
    u32 us = 8 * (warp / 8), vsub = 8 * (warp % 8);
    const float* vbase = v + (u64)h * n * d + cb;
    float pr[PP];
    float4 vr[PV];
    auto fetch = [&](u32 first) {
#pragma unroll
        for (u32 i = 0; i < PP; i++) {
            u32 f = tid + T * i, u = f / KEYS, key = first + f % KEYS;
            pr[i] = ub + u < count && key < n ? scores[((u64)(ub + u) * heads + h) * stride + key] : 0.0f;
        }
#pragma unroll
        for (u32 i = 0; i < PV; i++) {
            u32 q = tid + T * i, key = first + q / (VALUES / 4), at = 4 * (q % (VALUES / 4));
            vr[i] = key < n && cb + at < d ? *(const float4*)(vbase + (u64)key * d + at) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    };
    auto store = [&](u32 b) {
#pragma unroll
        for (u32 i = 0; i < PP; i++) {
            u32 f = tid + T * i;
            ps[b][f % KEYS][f / KEYS] = pr[i] / whole_of[f / KEYS];
        }
#pragma unroll
        for (u32 i = 0; i < PV; i++) {
            u32 q = tid + T * i;
            *(float4*)&vs[b][q / (VALUES / 4)][4 * (q % (VALUES / 4))] = vr[i];
        }
    };
    float acc[8][8];
#pragma unroll
    for (u32 u = 0; u < 8; u++) {
#pragma unroll
        for (u32 e = 0; e < 8; e++) acc[u][e] = 0.0f;
    }
    u32 b = 0;
    fetch(0);
    store(0);
    __syncthreads();
    for (u32 first = 0; first < n; first += KEYS) {
        bool more = first + KEYS < n;
        if (more) fetch(first + KEYS);
#pragma unroll
        for (u32 r = 0; r < KEYS / 32; r++) {
            u32 k = lane + 32 * r;
            // A key past the last adds nothing, not even a zero, which could turn a sum of -0 into +0.
            if (first + k < n) {
                float4 va = *(const float4*)&vs[b][k][vsub], vc = *(const float4*)&vs[b][k][vsub + 4];
                float4 pa = *(const float4*)&ps[b][k][us], pc = *(const float4*)&ps[b][k][us + 4];
                float v8[8] = {va.x, va.y, va.z, va.w, vc.x, vc.y, vc.z, vc.w};
                float p8[8] = {pa.x, pa.y, pa.z, pa.w, pc.x, pc.y, pc.z, pc.w};
#pragma unroll
                for (u32 u = 0; u < 8; u++) {
#pragma unroll
                    for (u32 e = 0; e < 8; e++) acc[u][e] = fmaf(p8[u], v8[e], acc[u][e]);
                }
            }
        }
        // The other stage's readers were done at the barrier before this pass, so it is free to write.
        if (more) store(b ^ 1u);
        __syncthreads();
        b ^= 1u;
    }
    // Steps 2 to 5, as attention_values_block_* ends.
    float* a64 = acc[0];
    halve_lanes<64>(a64, 8, lane);
    halve_lanes<32>(a64, 16, lane);
    halve_lanes<16>(a64, 4, lane);
    halve_lanes<8>(a64, 2, lane);
    halve_lanes<4>(a64, 1, lane);
    u32 u = ub + us + (((lane >> 3) & 1u) << 2 | ((lane >> 4) & 1u) << 1 | ((lane >> 2) & 1u));
    u32 at = cb + vsub + (((lane >> 1) & 1u) << 2 | (lane & 1u) << 1);
    if (u < count && at < d) *(float2*)&out[((u64)(q_first + u) * heads + h) * d + at] = make_float2(a64[0], a64[1]);
}

// ---- inkling2_loop (src/model/inkling.rs) ----------------------------------------------------------------

// dot.rs's dot of a[0..n] and b[0..n] by one thread, as `attention_scores` computes it: 32 running sums with a fused
// multiply-add each, steps 2 to 5, then the tail. `half` reads b as halves.
static __device__ __forceinline__ float thread_dot(const float* a, const float* b, u32 n) {
    float acc[32];
#pragma unroll
    for (u32 k = 0; k < 32; k++) acc[k] = 0.0f;
    u32 whole = n - n % 32;
    for (u32 c = 0; c < whole; c += 32) {
#pragma unroll
        for (u32 k = 0; k < 32; k++) acc[k] = fmaf(a[c + k], b[c + k], acc[k]);
    }
    float s8[8], s4[4];
#pragma unroll
    for (u32 k = 0; k < 8; k++) s8[k] = (acc[k] + acc[8 + k]) + (acc[16 + k] + acc[24 + k]);
#pragma unroll
    for (u32 k = 0; k < 4; k++) s4[k] = s8[k] + s8[k + 4];
    float sum = (s4[0] + s4[2]) + (s4[1] + s4[3]);
    for (u32 i = whole; i < n; i++) sum = fmaf(a[i], b[i], sum);
    return sum;
}

// The most states `ink_mix` takes (the blocks of a pass and the current state).
#define INK_MIX_MAX 64

// inkling.rs `mix`: for token t (of rows t0 + t of the states) and query j, softmax over the states s of
// dot(state_s, query_j) / root (kernels::softmax: the max, exp, the defined sum, the division), then
// out[t, j] = sum over s of w_s * state_s, from 0 in the states' order. `states` holds `count` already normalised
// states, `stride` floats apart, each rows of `embd`; out holds nq columns of n rows. One block per (t, j), grid (n,
// nq); count <= INK_MIX_MAX.
extern "C" __global__ void ink_mix(const float* states, u32 count, u64 stride, u32 t0, const float* query, float* out,
                                   u32 nq, u32 embd, float root) {
    __shared__ float w[INK_MIX_MAX];
    u32 t = blockIdx.x, j = blockIdx.y, lane = threadIdx.x % 32, warp = threadIdx.x / 32, warps = blockDim.x / 32;
    const float* qj = query + (u64)j * embd;
    for (u32 s = warp; s < count; s += warps) {
        float d = warp_dot(states + s * stride + (u64)(t0 + t) * embd, qj, embd, lane);
        if (lane == 0) w[s] = d / root;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float max = __int_as_float(0xFF800000);
        for (u32 s = 0; s < count; s++) max = fmaxf(max, w[s]);
        for (u32 s = 0; s < count; s++) w[s] = def_exp(w[s] - max);
        // dot::sum of fewer than 32 values (or more): 32 running sums, their fixed order, then the tail.
        float acc[32];
        for (u32 k = 0; k < 32; k++) acc[k] = 0.0f;
        u32 whole = count - count % 32;
        for (u32 c = 0; c < whole; c += 32)
            for (u32 k = 0; k < 32; k++) acc[k] = acc[k] + w[c + k];
        float s8[8], s4[4];
        for (u32 k = 0; k < 8; k++) s8[k] = (acc[k] + acc[8 + k]) + (acc[16 + k] + acc[24 + k]);
        for (u32 k = 0; k < 4; k++) s4[k] = s8[k] + s8[k + 4];
        float sum = (s4[0] + s4[2]) + (s4[1] + s4[3]);
        for (u32 s = whole; s < count; s++) sum = sum + w[s];
        for (u32 s = 0; s < count; s++) w[s] = w[s] / sum;
    }
    __syncthreads();
    // Column j of the result, a run of n rows (n = gridDim.x).
    float* o = out + ((u64)j * gridDim.x + t) * embd;
    for (u32 i = threadIdx.x; i < embd; i += blockDim.x) {
        float acc = 0.0f;
        for (u32 s = 0; s < count; s++) acc = acc + w[s] * states[s * stride + (u64)(t0 + t) * embd + i];
        o[i] = acc;
    }
}

// inkling.rs `clipn`, with the per-channel scale before it (`has_scale`: scale[h * width + i], the query's and the
// relative query's clip weights) and tau after it (`has_tau`: each token's factor of a full-attention layer): each
// head of `width` values times scale, then times limit / max(sqrt(dot(head, head)), limit), then times tau[t]. A warp
// per (token, head), `heads` heads a token; rows * heads warps, four to a block of 128 threads.
extern "C" __global__ void ink_clip(float* x, const float* scale, u32 has_scale, const float* tau, u32 has_tau,
                                    u32 rows, u32 heads, u32 width, float limit) {
    u32 lane = threadIdx.x % 32, unit = blockIdx.x * 4 + threadIdx.x / 32;
    if (unit >= rows * heads) return;
    u32 t = unit / heads, h = unit % heads;
    float* xh = x + (u64)unit * width;
    if (has_scale) {
        for (u32 i = lane; i < width; i += 32) xh[i] = xh[i] * scale[h * width + i];
        __syncwarp();
    }
    float s = warp_dot(xh, xh, width, lane);
    float f = limit / fmaxf(sqrtf(s), limit);
    for (u32 i = lane; i < width; i += 32) {
        float v = xh[i] * f;
        if (has_tau) v = v * tau[t];
        xh[i] = v;
    }
}

// inkling.rs `convolve` of n rows of `width` channels: y = the causal convolution of the window (the history's
// nc - 1 rows, oldest first, then the row), from 0 adding tap 0's product, then tap 1's, ... (kernel[c * nc + i]);
// with `has_taps`, plus for each lag the input `lag` rows back times taps[(t * heads + head) * nc + lag]; then out =
// (x + y) / root. `hist` holds the last nc - 1 inputs before the call and after it; with `snap`, the history after
// token t is also written to snaps + (first + t) * snap_stride (a speculative check's window of states). A thread per
// channel; nc <= MAX_CONV. `out` must not be `x`.
extern "C" __global__ void ink_conv(const float* x, const float* kernel, const float* taps, u32 has_taps, float* hist,
                                    float* out, u32 n, u32 width, u32 nc, u32 heads, float root, float* snaps, u32 snap,
                                    u64 snap_stride, u64 first) {
    u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= width) return;
    float win[MAX_CONV];
    for (u32 i = 0; i + 1 < nc; i++) win[i] = hist[(u64)i * width + c];
    u32 head = c / (width / heads);
    for (u32 t = 0; t < n; t++) {
        float xt = x[(u64)t * width + c];
        win[nc - 1] = xt;
        float y = 0.0f;
        for (u32 i = 0; i < nc; i++) y = y + win[i] * kernel[(u64)c * nc + i];
        if (has_taps) {
            for (u32 lag = 0; lag < nc; lag++) y = y + win[nc - 1 - lag] * taps[((u64)t * heads + head) * nc + lag];
        }
        out[(u64)t * width + c] = (xt + y) / root;
        for (u32 i = 0; i + 1 < nc; i++) win[i] = win[i + 1];
        if (snap) {
            for (u32 i = 0; i + 1 < nc; i++) snaps[(first + t) * snap_stride + (u64)i * width + c] = win[i];
        }
    }
    for (u32 i = 0; i + 1 < nc; i++) hist[(u64)i * width + c] = win[i];
}

// inkling.rs `control`'s last step, value by value: forget = cur - tanh(forget) * cur + tanh(gain) * msg.
extern "C" __global__ void ink_control(float* forget, const float* cur, const float* gain, const float* msg,
                                       u64 count) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float f = def_tanh(forget[i]), g = def_tanh(gain[i]), c = cur[i];
    forget[i] = c - f * c + g * msg[i];
}

// The rest of inkling.rs `attend`'s scores, in place: for token t, query head h and cached token j = lo + m of its run,
// `scores` holds dot(q, k_j) (`attention_scores` and its kin with a scale of 1) and becomes dot / root + bias, the bias
// r . rel_bias[e] - sink for the distance e = pos[t] - cpos[j] below `extent`, and 0 - sink at or past it. Grid
// (n * n_head, ceil(longest run / 128)), 128 threads.
extern "C" __global__ void ink_bias(const float* r, const float* sink, const float* rel_bias, const u32* cpos,
                                    const u32* pos, const u32* range, float* scores, u32 n_head, u32 n_rel, u32 extent,
                                    float root, u64 stride) {
    u32 unit = blockIdx.x, t = unit / n_head;
    u32 lo = range[2 * t], hi = range[2 * t + 1], m = blockIdx.y * blockDim.x + threadIdx.x;
    if (m >= hi - lo) return;
    u32 e = min(pos[t] - cpos[lo + m], extent);
    float sk = sink[unit];
    float bias = e < extent ? thread_dot(r + (u64)unit * n_rel, rel_bias + (u64)e * n_rel, n_rel) - sk : 0.0f - sk;
    float* s = scores + (u64)unit * stride + m;
    *s = *s / root + bias;
}

// ---- nemochonk (model/nemochonk.rs) ---------------------------------------------------------------------------

// nemochonk::relu2_clamped: x = max(tanh(x / limit) limit, 0)^2, in place (`inv` is 1 / limit).
extern "C" __global__ void relu_sqr_clamped(float* x, float limit, float inv, u64 count) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        float r = fmaxf(def_tanh(x[i] * inv) * limit, 0.0f);
        x[i] = r * r;
    }
}

// Model::chonk_read before its norm: out[i] = the sum in stream order, from 0, of streams[s][from + i] w[s], for `hc`
// streams `stride` values apart.
extern "C" __global__ void streams_read(const float* streams, const float* w, float* out, u32 hc, u64 stride, u64 from,
                                        u64 count) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        float acc = 0.0f;
        for (u32 s = 0; s < hc; s++) acc = acc + streams[(u64)s * stride + from + i] * w[s];
        out[i] = acc;
    }
}

// Model::chonk_write, in place: stream s becomes the sum over the streams r of streams[r] m[s hc + r], from 0 and leaving
// out the weights that are 0, plus y m[hc hc + s]. At most 4 streams, `stride` values apart, of `count` values.
#define STREAMS_MAX 4
extern "C" __global__ void streams_write(float* streams, const float* y, const float* m, u32 hc, u64 stride, u64 count) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        float x[STREAMS_MAX];
        for (u32 s = 0; s < hc; s++) x[s] = streams[(u64)s * stride + i];
        for (u32 s = 0; s < hc; s++) {
            float acc = 0.0f;
            for (u32 r = 0; r < hc; r++) {
                float w = m[s * hc + r];
                if (w != 0.0f) acc = acc + x[r] * w;
            }
            streams[(u64)s * stride + i] = acc + y[i] * m[hc * hc + s];
        }
    }
}

// Model::chonk_delta's gates, in place: alpha = softplus(alpha + dt[h]) a[h], the log decay, for `count_a` values of
// `heads` a token; beta = sigmoid(beta) for `count_b`.
extern "C" __global__ void delta_product_gates(float* alpha, float* beta, const float* dt, const float* a, u32 heads,
                                               u64 count_a, u64 count_b) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count_a) {
        u32 h = (u32)(i % heads);
        alpha[i] = def_softplus(alpha[i] + dt[h]) * a[h];
    }
    if (i < count_b) beta[i] = def_sigmoid(beta[i]);
}

// nemochonk::delta_product for three updates a token, keys of 128 values and values of 64: one block a head, one thread
// a column of its state (state[h][i][j], i the key's index), which stays in registers for all n tokens as in
// `delta_128`. A row of `conv` (`width` values) is Q (heads x 128), then the three updates' K, then their V (heads x 64);
// `g` the log decay of each token and head, applied before the first update; `beta` a token's first update of every
// head, then the second's, then the third's. One pass over a column takes an update and, unless it is the last, the next
// one's read sum (with its token's decay where it is a first update); a token's third update takes its output sum too.
// The operations on each value and their order are the CPU's. With `snap` 1, the states after token t to snaps + t heads
// 128 64.
#define PRODUCT_D 128
#define PRODUCT_V 64
#define PRODUCT_U 3
extern "C" __global__ void __launch_bounds__(PRODUCT_V)
    delta_product(const float* conv, const float* g, const float* beta, float* state, float* out, u32 n, u32 heads,
                  u32 width, float root, float* snaps, u32 snap) {
    __shared__ float ks[2][PRODUCT_D], qs[PRODUCT_D];
    u32 h = blockIdx.x, j = threadIdx.x, steps = n * PRODUCT_U;
    float* st = state + (u64)h * PRODUCT_D * PRODUCT_V;
    float col[PRODUCT_D];
#pragma unroll
    for (u32 i = 0; i < PRODUCT_D; i++) col[i] = st[(u64)i * PRODUCT_V + j];
    // The key of step `s` (token s / 3, update s % 3) into buffer b.
    auto stage = [&](u32 s, u32 b) {
        const float* key = conv + (u64)(s / PRODUCT_U) * width + (u64)heads * PRODUCT_D * (1 + s % PRODUCT_U) +
                           (u64)h * PRODUCT_D;
        ks[b][j] = key[j];
        ks[b][j + PRODUCT_V] = key[j + PRODUCT_V];
    };
    stage(0, 0);
    __syncthreads();
    float decay = def_exp(g[h]), read = 0.0f;
#pragma unroll
    for (u32 i = 0; i < PRODUCT_D; i++) {
        col[i] = col[i] * decay;
        read = read + ks[0][i] * col[i];
    }
    for (u32 s = 0; s < steps; s++) {
        u32 t = s / PRODUCT_U, u = s % PRODUCT_U, b = s & 1u;
        const float* row = conv + (u64)t * width;
        float vj = row[(u64)heads * (PRODUCT_D * (1 + PRODUCT_U) + PRODUCT_V * u) + (u64)h * PRODUCT_V + j];
        float delta = (vj - read) * beta[((u64)t * PRODUCT_U + u) * heads + h];
        bool more = s + 1 < steps, last = u == PRODUCT_U - 1;
        if (more) stage(s + 1, b ^ 1u);
        if (last) {
            qs[j] = row[(u64)h * PRODUCT_D + j];
            qs[j + PRODUCT_V] = row[(u64)h * PRODUCT_D + j + PRODUCT_V];
        }
        __syncthreads();
        float next_read = 0.0f;
        if (!last) {
#pragma unroll
            for (u32 i = 0; i < PRODUCT_D; i++) {
                col[i] = col[i] + ks[b][i] * delta;
                next_read = next_read + ks[b ^ 1u][i] * col[i];
            }
        } else {
            float acc = 0.0f;
            float* sn = snaps + ((u64)t * heads + h) * PRODUCT_D * PRODUCT_V + j;
            float next_decay = more ? def_exp(g[(u64)(t + 1) * heads + h]) : 1.0f;
#pragma unroll
            for (u32 i = 0; i < PRODUCT_D; i++) {
                col[i] = col[i] + ks[b][i] * delta;
                if (snap) sn[(u64)i * PRODUCT_V] = col[i];
                acc = acc + qs[i] * col[i];
                if (more) {
                    col[i] = col[i] * next_decay;
                    next_read = next_read + ks[b ^ 1u][i] * col[i];
                }
            }
            out[((u64)t * heads + h) * PRODUCT_V + j] = acc / root;
        }
        read = next_read;
        __syncthreads();
    }
#pragma unroll
    for (u32 i = 0; i < PRODUCT_D; i++) st[(u64)i * PRODUCT_V + j] = col[i];
}
