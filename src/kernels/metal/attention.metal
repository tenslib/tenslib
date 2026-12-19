// Attention over the KV cache on an Apple GPU, the CPU's bits (model/attention.rs): for query token t and head h,
// over the cached keys lo .. hi of t's run (bounds[2 t], bounds[2 t + 1]):
//
//   s_p = kq_scale * dot(q, k_(lo + p))     k widened from half; dot tensmath's defined one
//   s   = softmax(s), or with a sink        tensmath's: max (from the sink), s - max, its exp, its defined sum (plus
//                                           exp(sink - max) after it), the divisions
//   o   = weighted_sum(s_p, v_(lo + p))     tensmath's weighted_sum_halves: lane j mod 32 of the cache index adds its
//                                           keys' terms in order, the lanes reduced in the defined order
//
// Three kernels on the queue, the scores written out between them (scores[(t * n_head + h) * stride + p]). The
// shared definitions (reduce_lanes, def_exp) come first (tensmath-metal's HEADERS).

struct AttentionShape {
    uint n;
    uint n_head;
    uint n_head_kv;
    uint d;
    uint stride;     // the scores' room a (token, head): the longest run, rounded up
    float kq_scale;
    uint has_sinks;
};

#define KEYS_PER_SIMD 8

// grid (ceil(longest / 64), n_head, n): threadgroups of 8 SIMD groups, a SIMD group 8 keys of a run, its lanes the
// definition's 32 lanes over the head's values.
kernel void attention_scores(device const float* q [[buffer(0)]], device const half* kc [[buffer(1)]],
                             device const uint* bounds [[buffer(2)]], device float* scores [[buffer(3)]],
                             constant AttentionShape& s [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                             uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint t = tg.z, h = tg.y;
    uint lo = bounds[2 * t], hi = bounds[2 * t + 1], len = hi - lo;
    uint p0 = tg.x * 64 + simd * KEYS_PER_SIMD;
    if (p0 >= len) return;
    uint kvw = s.n_head_kv * s.d, kv_head = h / (s.n_head / s.n_head_kv);
    device const float* qh = q + (ulong(t) * s.n_head + h) * s.d;
    device float* sc = scores + (ulong(t) * s.n_head + h) * s.stride;
    if (s.d == 128) {
        // A head of 128 (the common size): the lane's four values of q in registers, the eight keys' values loaded
        // before any is used, then each key's sum in the definition's order.
        float qv[4];
        for (uint m = 0; m < 4; m++) qv[m] = qh[lane + 32 * m];
        float kv[KEYS_PER_SIMD][4];
        for (uint k = 0; k < KEYS_PER_SIMD; k++) {
            uint p = min(p0 + k, len - 1);
            device const half* key = kc + ulong(lo + p) * kvw + ulong(kv_head) * s.d;
            for (uint m = 0; m < 4; m++) kv[k][m] = float(key[lane + 32 * m]);
        }
        for (uint k = 0; k < KEYS_PER_SIMD; k++) {
            float acc = 0.0f;
            for (uint m = 0; m < 4; m++) acc = fma(qv[m], kv[k][m], acc);
            float dot = reduce_lanes(acc);
            if (lane == 0 && p0 + k < len) sc[p0 + k] = s.kq_scale * dot;
        }
        return;
    }
    uint whole = s.d - s.d % 32;
    for (uint k = 0; k < KEYS_PER_SIMD; k++) {
        uint p = p0 + k;
        if (p >= len) break;
        device const half* key = kc + ulong(lo + p) * kvw + ulong(kv_head) * s.d;
        float acc = 0.0f;
        for (uint i = lane; i < whole; i += 32) acc = fma(qh[i], float(key[i]), acc);
        float dot = reduce_lanes(acc);
        if (lane == 0) {
            for (uint i = whole; i < s.d; i++) dot = fma(qh[i], float(key[i]), dot);
            sc[p] = s.kq_scale * dot;
        }
    }
}

// grid (n_head, n) threadgroups of 8 SIMD groups. The maximum (any order) and the exps by every thread; the defined
// sum by the first SIMD group alone (lane k the positions k mod 32, in order); the sink's term after it; the
// divisions by all.
kernel void attention_softmax(device float* scores [[buffer(0)]], device const uint* bounds [[buffer(1)]],
                              device const float* sinks [[buffer(2)]], constant AttentionShape& s [[buffer(3)]],
                              uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                              uint2 threads2 [[threads_per_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    uint threads = threads2.x;
    threadgroup float shared[8];
    threadgroup float total_shared;
    uint h = tg.x, t = tg.y;
    uint len = bounds[2 * t + 1] - bounds[2 * t];
    device float* sc = scores + (ulong(t) * s.n_head + h) * s.stride;
    float sink = s.has_sinks != 0 ? sinks[h] : -INFINITY;
    float m = -INFINITY;
    for (uint p = tid; p < len; p += threads) m = fmax(m, sc[p]);
    m = simd_max(m);
    if (lane == 0) shared[simd] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = sink;
    for (uint k = 0; k < threads / 32; k++) m = fmax(m, shared[k]);
    for (uint p = tid; p < len; p += threads) sc[p] = def_exp(sc[p] - m);
    threadgroup_barrier(mem_flags::mem_device);
    if (simd == 0) {
        uint whole = len - len % 32;
        float acc = 0.0f;
        for (uint p = lane; p < whole; p += 32) acc = acc + sc[p];
        float total = reduce_lanes(acc);
        if (lane == 0) {
            for (uint p = whole; p < len; p++) total = total + sc[p];
            if (s.has_sinks != 0) total = total + def_exp(sink - m);
            total_shared = total;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = total_shared;
    for (uint p = tid; p < len; p += threads) sc[p] = precise::divide(sc[p], total);
}

// grid (ceil(d / 8), n_head_kv, n) threadgroups of one SIMD group, which takes the query heads that share KV head g
// (8 at a time) and eight columns: each value row read once for all of them. Lane k adds the terms of the keys whose
// cache index is k mod 32, in order, for every (head, column).
kernel void attention_weigh(device const float* scores [[buffer(0)]], device const half* vc [[buffer(1)]],
                            device const uint* bounds [[buffer(2)]], device float* out [[buffer(3)]],
                            constant AttentionShape& s [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    uint g = tg.y, t = tg.z, i0 = 8 * tg.x;
    if (i0 >= s.d) return;
    uint lo = bounds[2 * t], hi = bounds[2 * t + 1];
    uint kvw = s.n_head_kv * s.d, group = s.n_head / s.n_head_kv;
    uint first = lo + (lane + 32 - lo % 32) % 32;
    for (uint hh0 = 0; hh0 < group; hh0 += 8) {
        uint heads = min(8u, group - hh0);
        float acc[8][8];
        for (uint a = 0; a < 8; a++)
            for (uint c = 0; c < 8; c++) acc[a][c] = 0.0f;
        for (uint j = first; j < hi; j += 32) {
            device const half* row = vc + ulong(j) * kvw + ulong(g) * s.d + i0;
            float v[8];
            for (uint c = 0; c < 8; c++) v[c] = i0 + c < s.d ? float(row[c]) : 0.0f;
            for (uint a = 0; a < 8; a++) {
                if (a >= heads) break;
                float w = scores[(ulong(t) * s.n_head + g * group + hh0 + a) * s.stride + (j - lo)];
                for (uint c = 0; c < 8; c++) acc[a][c] = fma(w, v[c], acc[a][c]);
            }
        }
        for (uint a = 0; a < 8; a++) {
            if (a >= heads) break;
            for (uint c = 0; c < 8; c++) {
                float o = reduce_lanes(acc[a][c]);
                if (lane == 0 && i0 + c < s.d) out[(ulong(t) * s.n_head + g * group + hh0 + a) * s.d + i0 + c] = o;
            }
        }
    }
}

// ---- a prompt's attention: 32 sums reduced together ------------------------------------------------------
//
// The kernels above end each sum with reduce_lanes: five shuffles a sum, as much as the work itself when a run is a
// few hundred keys. These hold 32 sums in every lane, split over the lanes as the definition splits them, and add the
// lanes of all 32 together (reduce32): at each of reduce_lanes's steps (lane offsets 8, 16, 4, 2, 1) a lane keeps half
// of its sums and hands the other half to its partner, which adds the two. Each sum is added in the same pairs, in
// the same order, as reduce_lanes adds it (an addition is the same either way round): the same bits, in 31 shuffles
// for 32 sums. For heads of a multiple of 32 values (attention.rs); the kernels above take the others.

// The sums a lane holds after reduce32: sum (lane & 8) * 2 + (lane & 16) / 2 + lane % 8 of the 32.
static inline uint reduced_index(uint lane) {
    return ((lane & 8u) << 1) | ((lane & 16u) >> 1) | (lane & 7u);
}

// One step of reduce32 over the first 2 * HALF sums of v: the lanes with `offset` set keep the upper half.
template <uint HALF>
static inline void reduce_step(thread float* v, uint lane, ushort offset) {
    bool upper = (lane & offset) != 0;
    for (uint i = 0; i < HALF; i++) {
        float give = upper ? v[i] : v[i + HALF];
        float keep = upper ? v[i + HALF] : v[i];
        v[i] = keep + simd_shuffle_xor(give, offset);
    }
}

// reduce_lanes of the 32 sums v holds across the SIMD group; lane l returns sum reduced_index(l).
static inline float reduce32(thread float* v, uint lane) {
    reduce_step<16>(v, lane, 8);
    reduce_step<8>(v, lane, 16);
    reduce_step<4>(v, lane, 4);
    reduce_step<2>(v, lane, 2);
    reduce_step<1>(v, lane, 1);
    return v[0];
}

// grid (ceil(longest / (32 / H)), n_head_kv * ceil(group / H), n), a SIMD group a threadgroup: 32 / H keys of token
// t's run from 32 / H tg.x, for H heads of one key head (each key read once for all of them). Lane l holds each
// sum's chain fma(q[l + 32 m], k[l + 32 m], ...) over m, as attention_scores does; then reduce32.
template <uint H>
kernel void attention_scores_rows(device const float* q [[buffer(0)]], device const half* kc [[buffer(1)]],
                                  device const uint* bounds [[buffer(2)]], device float* scores [[buffer(3)]],
                                  constant AttentionShape& s [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint K = 32 / H;
    uint t = tg.z, group = s.n_head / s.n_head_kv, chunks = (group + H - 1) / H;
    uint g = tg.y / chunks, h0 = g * group + (tg.y % chunks) * H;
    uint heads = min(H, g * group + group - h0);
    uint lo = bounds[2 * t], len = bounds[2 * t + 1] - lo;
    uint p0 = tg.x * K;
    if (p0 >= len) return;
    uint kvw = s.n_head_kv * s.d, per = s.d / 32;
    device const float* qh = q + (ulong(t) * s.n_head + h0) * s.d;
    float acc[32];
    for (uint i = 0; i < 32; i++) acc[i] = 0.0f;
    for (uint m = 0; m < per; m++) {
        uint e = lane + 32 * m;
        float qv[H];
        for (uint a = 0; a < H; a++) qv[a] = a < heads ? qh[a * s.d + e] : 0.0f;
        for (uint k = 0; k < K; k++) {
            float kv = float(kc[ulong(lo + min(p0 + k, len - 1)) * kvw + ulong(g) * s.d + e]);
            for (uint a = 0; a < H; a++) acc[a * K + k] = fma(qv[a], kv, acc[a * K + k]);
        }
    }
    uint o = reduced_index(lane);
    float dot = reduce32(acc, lane);
    uint a = o / K, k = o % K;
    if (a < heads && p0 + k < len) scores[(ulong(t) * s.n_head + h0 + a) * s.stride + p0 + k] = s.kq_scale * dot;
}

// grid (d / (32 / H), n_head_kv * ceil(group / H), n), a SIMD group a threadgroup: value columns c0 .. + 32 / H of H
// heads of one key head of token t. Lane l holds each sum's chain fma(w_j, v_j, ...) over the cache rows j = l (mod
// 32) of the run in order, as attention_weigh does; then reduce32.
template <uint H>
kernel void attention_weigh_rows(device const float* scores [[buffer(0)]], device const half* vc [[buffer(1)]],
                                 device const uint* bounds [[buffer(2)]], device float* out [[buffer(3)]],
                                 constant AttentionShape& s [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint C = 32 / H;
    uint t = tg.z, group = s.n_head / s.n_head_kv, chunks = (group + H - 1) / H;
    uint g = tg.y / chunks, h0 = g * group + (tg.y % chunks) * H;
    uint heads = min(H, g * group + group - h0);
    uint lo = bounds[2 * t], hi = bounds[2 * t + 1];
    uint kvw = s.n_head_kv * s.d, c0 = tg.x * C;
    device const float* w0 = scores + (ulong(t) * s.n_head + h0) * s.stride;
    float acc[32];
    for (uint i = 0; i < 32; i++) acc[i] = 0.0f;
    for (uint j = lo + (lane + 32 - lo % 32) % 32; j < hi; j += 32) {
        device const half* row = vc + ulong(j) * kvw + ulong(g) * s.d + c0;
        float v[C];
        for (uint c = 0; c < C; c++) v[c] = float(row[c]);
        for (uint a = 0; a < H; a++) {
            float w = a < heads ? w0[a * s.stride + (j - lo)] : 0.0f;
            for (uint c = 0; c < C; c++) acc[a * C + c] = fma(w, v[c], acc[a * C + c]);
        }
    }
    uint o = reduced_index(lane);
    float sum = reduce32(acc, lane);
    uint a = o / C, c = o % C;
    if (a < heads) out[(ulong(t) * s.n_head + h0 + a) * s.d + c0 + c] = sum;
}

#define ROWS_KERNELS(H)                                                                                             \
    template [[host_name("attention_scores_rows" #H)]] kernel void attention_scores_rows<H>(                       \
        device const float*, device const half*, device const uint*, device float*, constant AttentionShape&,     \
        uint3, uint);                                                                                             \
    template [[host_name("attention_weigh_rows" #H)]] kernel void attention_weigh_rows<H>(                         \
        device const float*, device const half*, device const uint*, device float*, constant AttentionShape&,     \
        uint3, uint);
ROWS_KERNELS(1)
ROWS_KERNELS(2)
ROWS_KERNELS(4)
ROWS_KERNELS(8)
