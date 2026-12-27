
// ---- a vision tower's steps (src/vision): NVIDIA's kernels' arithmetic (forward.cu's vision_*), so the CPU's bits ----

struct VisionCount {
    uint count;
    uint width;
    float a;
    float b;
};

// y[i] = y[i] + bias[i % width] (the bias of a product, which the CPU adds as `v * 1 + b`).
kernel void vision_add_bias(device float* y [[buffer(0)]], device const float* bias [[buffer(1)]],
                            constant VisionCount& s [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < s.count) y[i] = y[i] + bias[i % s.width];
}

// y = clamp(x, low, high) (Gemma4ClippableLinear); NaN stays NaN, as f32::clamp leaves it. x and y may be the same.
kernel void vision_clamp(device const float* x [[buffer(0)]], device float* y [[buffer(1)]],
                         constant VisionCount& s [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < s.count) {
        float v = x[i];
        y[i] = v < s.a ? s.a : (v > s.b ? s.b : v);
    }
}

// The exact GELU in float32: `kernels/gelu.rs`'s operations and its constants.
static inline float gelu_erf32(float x) {
    float a = fabs(x);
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
kernel void geglu_erf(device float* g [[buffer(0)]], device const float* u [[buffer(1)]],
                      constant VisionCount& s [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < s.count) {
        g[i] = gelu_erf32(g[i]) * u[i];
    }
}

// The exact GELU, in place.
kernel void vision_gelu_exact(device float* x [[buffer(0)]], constant VisionCount& s [[buffer(1)]],
                              uint i [[thread_position_in_grid]]) {
    if (i < s.count) x[i] = gelu_erf32(x[i]);
}

// The tower's GELU, in place: 0.5 * x * (1 + tanh(k * x * (1 + 0.044715 * x * x))), k = sqrt(2 / pi) (s.a).
kernel void vision_gelu_tanh(device float* x [[buffer(0)]], constant VisionCount& s [[buffer(1)]],
                             uint i [[thread_position_in_grid]]) {
    if (i < s.count) {
        float v = x[i];
        x[i] = 0.5f * v * (1.0f + def_tanh(s.a * v * (1.0f + 0.044715f * v * v)));
    }
}

// The layer norm of row `group` (a SIMD group a row): mean = the defined sum / width; row = x - mean; variance = the
// defined dot of row with itself / width; y = row / sqrt(variance + eps) * w + b. y holds the centred row between.
kernel void vision_layer_norm(device const float* x [[buffer(0)]], device float* y [[buffer(1)]],
                              device const float* w [[buffer(2)]], device const float* b [[buffer(3)]],
                              constant VisionCount& s [[buffer(4)]], uint group [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    device const float* src = x + ulong(group) * s.width;
    device float* row = y + ulong(group) * s.width;
    uint whole = s.width - s.width % 32;
    float acc = 0.0f;
    for (uint i = lane; i < whole; i += 32) acc = acc + src[i];
    acc = reduce_lanes(acc);
    if (lane == 0)
        for (uint i = whole; i < s.width; i++) acc = acc + src[i];
    acc = simd_broadcast(acc, ushort(0));
    float mean = precise::divide(acc, float(s.width));
    for (uint i = lane; i < s.width; i += 32) row[i] = src[i] - mean;
    simdgroup_barrier(mem_flags::mem_device);
    float dot = simd_dot(row, row, s.width, lane);
    float variance = precise::divide(simd_broadcast(dot, ushort(0)), float(s.width));
    float scale = precise::sqrt(variance + s.a);
    simdgroup_barrier(mem_flags::mem_device);
    for (uint i = lane; i < s.width; i += 32) row[i] = precise::divide(row[i], scale) * w[i] + b[i];
}

// ops::rms_norm of row `group` (a threadgroup a row), as tensmath-metal's rms_norm: out = x * (1 / sqrt(dot(x, x) /
// width + eps)) * w; `out` may be `x`.
kernel void vision_rms_norm(device const float* x [[buffer(0)]], device float* out [[buffer(1)]],
                            device const float* w [[buffer(2)]], constant VisionCount& s [[buffer(3)]],
                            uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                            uint threads [[threads_per_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scale;
    device const float* row = x + ulong(group) * s.width;
    if (simd == 0) {
        uint whole = s.width - s.width % 32;
        float acc = 0.0f;
        for (uint i = lane; i < whole; i += 32) acc = fma(row[i], row[i], acc);
        float sum = reduce_lanes(acc);
        if (lane == 0) {
            for (uint i = whole; i < s.width; i++) sum = fma(row[i], row[i], sum);
            float mean = precise::divide(sum, float(s.width));
            scale = precise::divide(1.0f, precise::sqrt(mean + s.a));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float* o = out + ulong(group) * s.width;
    for (uint i = tid; i < s.width; i += threads) o[i] = row[i] * scale * w[i];
}

struct ByHead {
    ulong stride;
    uint off;
    uint n;
    uint heads;
    uint d;
    uint part;
    uint turned;
};

// A product's rows as the heads see them, with their rotary positions where `turned`: src [n, stride] (head h of patch
// p at p * stride + off + h * d), dst [heads, n, d]. A head is d / part parts of `part` values; in each, value i of the
// first half pairs with value i of the second, rotated by the patch's (cos, sin) for pair j: turns[p][j]. A thread a
// pair.
kernel void vision_by_head(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
                           device const float* turns [[buffer(2)]], constant ByHead& s [[buffer(3)]],
                           uint id [[thread_position_in_grid]]) {
    uint pairs = s.d / 2;
    if (ulong(id) >= ulong(s.n) * s.heads * pairs) return;
    uint j = id % pairs, ph = id / pairs, h = ph % s.heads, p = ph / s.heads;
    uint half_part = s.part / 2, a = (j / half_part) * s.part + j % half_part, b = a + half_part;
    device const float* from = src + ulong(p) * s.stride + s.off + ulong(h) * s.d;
    device float* to = dst + (ulong(h) * s.n + p) * s.d;
    float x = from[a], y = from[b];
    if (s.turned != 0) {
        float c = turns[(ulong(p) * pairs + j) * 2], sn = turns[(ulong(p) * pairs + j) * 2 + 1];
        to[a] = x * c - y * sn;
        to[b] = x * sn + y * c;
    } else {
        to[a] = x;
        to[b] = y;
    }
}

struct VisionScores {
    uint n;
    uint heads;
    uint d;
    uint q_first;
    ulong stride;
    float divisor;
};

// ---- the attention over every patch, 32 sums reduced together (as attention.metal's *_rows kernels) ------------
//
// NVIDIA's vision_scores and vision_weighted take a query a block, so every key and value row is read again for every
// query (on the M6 they took 60% of a picture's time). These keep each sum's definition, split over a SIMD group's
// lanes as dot.rs splits it, and add the lanes of 32 sums at once with reduce32 (attention.metal): every sum added in
// reduce_lanes's pairs and order, the same bits as NVIDIA's.

// VisionScores and the tile's queries (`tile`), as one set of bytes.
struct VisionRows {
    VisionScores s;
    uint tile;
};

// grid (ceil(n / 8), ceil(t / 4), heads), a SIMD group a threadgroup: keys 8 tg.x .., queries q_first + 4 tg.y .. of
// head tg.z. Lane l holds each score's chain fma(q[l + 32 m], k[l + 32 m], ...) over the whole groups of 32; after
// reduce32 the lane owning a score adds the tail (d % 32 values) in order, then divides by the divisor.
kernel void vision_scores_rows(device const float* q [[buffer(0)]], device const float* k [[buffer(1)]],
                               device float* scores [[buffer(2)]], constant VisionRows& r [[buffer(3)]],
                               uint3 tg [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
    constant VisionScores& s = r.s;
    uint tile = r.tile;
    uint h = tg.z, k0 = tg.x * 8, t0 = tg.y * 4;
    device const float* qb = q + ulong(h) * s.n * s.d;
    device const float* kb = k + ulong(h) * s.n * s.d;
    uint whole = s.d - s.d % 32;
    float acc[32];
    for (uint i = 0; i < 32; i++) acc[i] = 0.0f;
    for (uint e = lane; e < whole; e += 32) {
        float qv[4];
        for (uint a = 0; a < 4; a++) qv[a] = t0 + a < tile ? qb[ulong(s.q_first + t0 + a) * s.d + e] : 0.0f;
        for (uint j = 0; j < 8; j++) {
            float kv = k0 + j < s.n ? kb[ulong(k0 + j) * s.d + e] : 0.0f;
            for (uint a = 0; a < 4; a++) acc[a * 8 + j] = fma(qv[a], kv, acc[a * 8 + j]);
        }
    }
    uint o = reduced_index(lane);
    float sum = reduce32(acc, lane);
    uint a = o / 8, j = o % 8;
    if (t0 + a >= tile || k0 + j >= s.n) return;
    device const float* qrow = qb + ulong(s.q_first + t0 + a) * s.d;
    device const float* krow = kb + ulong(k0 + j) * s.d;
    for (uint i = whole; i < s.d; i++) sum = fma(qrow[i], krow[i], sum);
    scores[(ulong(t0 + a) * s.heads + h) * s.stride + k0 + j] = precise::divide(sum, s.divisor);
}

// grid (ceil(d / 8), ceil(t / 4), heads), a SIMD group a threadgroup: columns 8 tg.x .. of queries q_first + 4 tg.y
// .. of head tg.z. Lane l holds each sum's chain fma(w_key, v_key, ...) over the keys key = l (mod 32) in order (the
// weighted sum's lanes); then reduce32.
kernel void vision_weighted_rows(device const float* scores [[buffer(0)]], device const float* v [[buffer(1)]],
                                 device float* out [[buffer(2)]], constant VisionRows& r [[buffer(3)]],
                                 uint3 tg [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    constant VisionScores& s = r.s;
    uint tile = r.tile;
    uint h = tg.z, c0 = tg.x * 8, t0 = tg.y * 4;
    device const float* vb = v + ulong(h) * s.n * s.d;
    float acc[32];
    for (uint i = 0; i < 32; i++) acc[i] = 0.0f;
    for (uint key = lane; key < s.n; key += 32) {
        float vv[8];
        for (uint c = 0; c < 8; c++) vv[c] = c0 + c < s.d ? vb[ulong(key) * s.d + c0 + c] : 0.0f;
        for (uint a = 0; a < 4; a++) {
            float w = t0 + a < tile ? scores[(ulong(t0 + a) * s.heads + h) * s.stride + key] : 0.0f;
            for (uint c = 0; c < 8; c++) acc[a * 8 + c] = fma(w, vv[c], acc[a * 8 + c]);
        }
    }
    uint o = reduced_index(lane);
    float sum = reduce32(acc, lane);
    uint a = o / 8, c = o % 8;
    if (t0 + a < tile && c0 + c < s.d) out[(ulong(s.q_first + t0 + a) * s.heads + h) * s.d + c0 + c] = sum;
}
