
// ---- rows by index, and mixtures of experts, on an Apple GPU: NVIDIA's kernels' arithmetic (cuda/graph/forward.cu) --

struct GatherShape {
    uint width;
    uint count;
};

// dst row r is src row idx[r], rows of `width`, `count` values of dst (a copy: exact).
kernel void gather_rows(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
                        device const uint* idx [[buffer(2)]], constant GatherShape& s [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
    if (i < s.count) dst[i] = src[ulong(idx[i / s.width]) * s.width + i % s.width];
}

struct CombineShape {
    uint k;
    uint width;
    uint count;
    uint has_bias;
};

// Model::moe's last step: each token's sum over its k experts in the order chosen, out[t][j] = 0 + (g[rows[t k]][j]
// s[t k]) w[t k] + ..., each product and sum rounded, left to right. With has_bias each expert row first takes its
// expert's bias, bias[ids[row] * width + j].
kernel void moe_combine(device float* out [[buffer(0)]], device const float* g [[buffer(1)]],
                        device const uint* rows [[buffer(2)]], device const float* w [[buffer(3)]],
                        device const float* sc [[buffer(4)]], device const uint* ids [[buffer(5)]],
                        device const float* bias [[buffer(6)]], constant CombineShape& c [[buffer(7)]],
                        uint i [[thread_position_in_grid]]) {
    if (i >= c.count) return;
    uint t = i / c.width, j = i % c.width;
    float o = 0.0f;
    for (uint slot = 0; slot < c.k; slot++) {
        uint is = t * c.k + slot, row = rows[is];
        float v = g[ulong(row) * c.width + j];
        if (c.has_bias != 0) v = v + bias[ulong(ids[row]) * c.width + j];
        o = o + v * sc[is] * w[is];
    }
    out[i] = o;
}

struct RouteShape {
    uint n;
    uint n_expert;
    uint k;
    uint gating;        // 0 softmax, 1 sigmoid, 2 gpt-oss's softmax over the chosen
    uint has_bias;
    uint has_scales;
    uint rows_at;
    uint weights_at;
    float floor;
    uint renormalise;   // 0, 1 (by max(sum, floor)), 2 (by sum + floor)
    float weights_scale;
    uint n_groups;
    uint n_group_used;
};

#define MAX_EXPERTS 1024
#define MAX_GROUPS 64

// A float's key in total order: the sign bit flipped for positive values, all bits for negative ones.
static inline uint total_key(float v) {
    uint b = as_type<uint>(v);
    return (b & 0x80000000u) != 0 ? ~b : (b | 0x80000000u);
}

// Model::route, a threadgroup a token (a thread an expert, whole SIMD groups): from the router's logits p (made the
// probabilities in place) the k experts the token uses, in the order chosen, and their weights:
//   ids[t k + s] the expert of slot s; table[rows_at + t k + s] the slot's row, t k + s (uint bits); table[weights_at
//   + ...] its weight (p / max(sum, floor), p / (sum + floor), or p; then times weights_scale unless 1); table[weights_at
//   + n k + ...] the expert's down scale (1 without scales).
// As on the CPU: softmax (max, exp, the defined sum, the divisions) or sigmoid; the chosen are the k largest of p + bias
// in total order, the lower expert first among equal ones; the sum adds their p in the order chosen; with groups, only
// the experts of the n_group_used groups whose two largest p + bias sum highest (the lower group first on ties).
kernel void moe_route(device float* p [[buffer(0)]], device const float* bias [[buffer(1)]],
                      device const float* down_scales [[buffer(2)]], device uint* ids [[buffer(3)]],
                      device float* table [[buffer(4)]], constant RouteShape& r [[buffer(5)]],
                      uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint threads [[threads_per_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sel[MAX_EXPERTS], ps[MAX_EXPERTS];
    threadgroup uint chosen[MAX_EXPERTS], keys[MAX_EXPERTS];
    threadgroup float group_score[MAX_GROUPS];
    if (t >= r.n) return;
    device float* pt = p + ulong(t) * r.n_expert;
    if (simd == 0) {
        if (r.gating == 2) {
        } else if (r.gating == 1) {
            for (uint e = lane; e < r.n_expert; e += 32) pt[e] = def_sigmoid(pt[e]);
        } else {
            float mx = -INFINITY;
            for (uint e = lane; e < r.n_expert; e += 32) mx = fmax(mx, pt[e]);
            for (ushort o = 16; o > 0; o /= 2) mx = fmax(mx, simd_shuffle_xor(mx, o));
            for (uint e = lane; e < r.n_expert; e += 32) pt[e] = def_exp(pt[e] - mx);
            simdgroup_barrier(mem_flags::mem_device);
            uint whole = r.n_expert - r.n_expert % 32;
            float acc = 0.0f;
            for (uint e = lane; e < whole; e += 32) acc = acc + pt[e];
            acc = reduce_lanes(acc);
            if (lane == 0)
                for (uint e = whole; e < r.n_expert; e++) acc = acc + pt[e];
            float total = simd_broadcast(acc, ushort(0));
            for (uint e = lane; e < r.n_expert; e += 32) pt[e] = precise::divide(pt[e], total);
        }
        for (uint e = lane; e < r.n_expert; e += 32) {
            ps[e] = pt[e];
            sel[e] = r.has_bias != 0 ? pt[e] + bias[e] : pt[e];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (r.n_groups > 1) {
            uint per = r.n_expert / r.n_groups;
            for (uint g = lane; g < r.n_groups; g += 32) {
                float a = -INFINITY, b = a;
                uint ka = total_key(a), kb = ka;
                for (uint e = g * per; e < (g + 1) * per; e++) {
                    uint key = total_key(sel[e]);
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
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint g = lane; g < r.n_groups; g += 32) {
                uint kg = total_key(group_score[g]), better = 0;
                for (uint o = 0; o < r.n_groups; o++) {
                    uint ko = total_key(group_score[o]);
                    better += (ko > kg || (ko == kg && o < g)) ? 1u : 0u;
                }
                if (better >= r.n_group_used)
                    for (uint e = g * per; e < (g + 1) * per; e++) sel[e] = -INFINITY;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < r.n_expert; e += threads) keys[e] = total_key(sel[e]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < r.n_expert; e += threads) {
        uint key = keys[e], rank = 0;
        for (uint o = 0; o < r.n_expert; o++) rank += (keys[o] > key || (keys[o] == key && o < e)) ? 1u : 0u;
        if (rank < r.k) chosen[rank] = e;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s2 = tid; s2 < r.k; s2 += threads) ids[ulong(t) * r.k + s2] = chosen[s2];
    if (tid != 0) return;
    device uint* rows = (device uint*)table;
    if (r.gating == 2) {
        float mx = -INFINITY;
        for (uint s = 0; s < r.k; s++) mx = fmax(mx, ps[chosen[s]]);
        float acc[32];
        for (uint l = 0; l < 32; l++) acc[l] = 0.0f;
        uint whole = r.k - r.k % 32;
        for (uint s = 0; s < whole; s++) acc[s % 32] = acc[s % 32] + def_exp(ps[chosen[s]] - mx);
        float s8[8], s4[4];
        for (uint l = 0; l < 8; l++) s8[l] = (acc[l] + acc[8 + l]) + (acc[16 + l] + acc[24 + l]);
        for (uint l = 0; l < 4; l++) s4[l] = s8[l] + s8[l + 4];
        float total = (s4[0] + s4[2]) + (s4[1] + s4[3]);
        for (uint s = whole; s < r.k; s++) total = total + def_exp(ps[chosen[s]] - mx);
        for (uint s = 0; s < r.k; s++) {
            ulong i = ulong(t) * r.k + s;
            uint e = chosen[s];
            rows[r.rows_at + i] = uint(i);
            table[r.weights_at + i] = precise::divide(def_exp(ps[e] - mx), total);
            table[r.weights_at + ulong(r.n) * r.k + i] = r.has_scales != 0 ? down_scales[e] : 1.0f;
        }
    } else {
        float sum = -0.0f;
        for (uint s = 0; s < r.k; s++) sum = sum + ps[chosen[s]];
        for (uint s = 0; s < r.k; s++) {
            ulong i = ulong(t) * r.k + s;
            uint e = chosen[s];
            rows[r.rows_at + i] = uint(i);
            float w = r.renormalise == 2   ? precise::divide(ps[e], sum + r.floor)
                      : r.renormalise != 0 ? precise::divide(ps[e], fmax(sum, r.floor))
                                           : ps[e];
            table[r.weights_at + i] = r.weights_scale != 1.0f ? w * r.weights_scale : w;
            table[r.weights_at + ulong(r.n) * r.k + i] = r.has_scales != 0 ? down_scales[e] : 1.0f;
        }
    }
}
