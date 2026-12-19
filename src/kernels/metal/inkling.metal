
// ---- inkling2_loop's steps (src/model/inkling.rs): NVIDIA's kernels' arithmetic (forward.cu's ink_*), the CPU's bits --

// dot.rs's dot of a[0 .. n] and b[0 .. n] by one thread: 32 running sums with an fma each, steps 2 to 5, then the tail.
static inline float thread_dot(device const float* a, device const float* b, uint n) {
    float acc[32];
    for (uint k = 0; k < 32; k++) acc[k] = 0.0f;
    uint whole = n - n % 32;
    for (uint c = 0; c < whole; c += 32)
        for (uint k = 0; k < 32; k++) acc[k] = fma(a[c + k], b[c + k], acc[k]);
    float s8[8], s4[4];
    for (uint k = 0; k < 8; k++) s8[k] = (acc[k] + acc[8 + k]) + (acc[16 + k] + acc[24 + k]);
    for (uint k = 0; k < 4; k++) s4[k] = s8[k] + s8[k + 4];
    float sum = (s4[0] + s4[2]) + (s4[1] + s4[3]);
    for (uint i = whole; i < n; i++) sum = fma(a[i], b[i], sum);
    return sum;
}

// thread_dot with b read as halves (exactly widened).
static inline float thread_dot_half(device const float* a, device const half* b, uint n) {
    float acc[32];
    for (uint k = 0; k < 32; k++) acc[k] = 0.0f;
    uint whole = n - n % 32;
    for (uint c = 0; c < whole; c += 32)
        for (uint k = 0; k < 32; k++) acc[k] = fma(a[c + k], float(b[c + k]), acc[k]);
    float s8[8], s4[4];
    for (uint k = 0; k < 8; k++) s8[k] = (acc[k] + acc[8 + k]) + (acc[16 + k] + acc[24 + k]);
    for (uint k = 0; k < 4; k++) s4[k] = s8[k] + s8[k + 4];
    float sum = (s4[0] + s4[2]) + (s4[1] + s4[3]);
    for (uint i = whole; i < n; i++) sum = fma(a[i], float(b[i]), sum);
    return sum;
}

// The most states ink_mix takes (inkling.rs's INK_MIX_MAX on the Rust side).
#define INK_MIX_MAX 64

struct InkMix {
    uint count;
    uint t0;
    ulong stride;
    uint nq;
    uint embd;
    float root;
    uint n;
};

// inkling.rs `mix`: for token t (rows t0 + t of the states) and query j, the softmax over the states s of dot(state_s,
// query_j) / root (the max, exp, the defined sum, the division), then out[t, j] = sum over s of w_s * state_s, from 0 in
// the states' order. A threadgroup a (t, j), grid (n, nq); count <= INK_MIX_MAX.
kernel void ink_mix(device const float* states [[buffer(0)]], device const float* query [[buffer(1)]],
                    device float* out [[buffer(2)]], constant InkMix& m [[buffer(3)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint2 threads2 [[threads_per_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float w[INK_MIX_MAX];
    uint t = tg.x, j = tg.y, threads = threads2.x, simds = threads / 32;
    device const float* qj = query + ulong(j) * m.embd;
    for (uint s = simd; s < m.count; s += simds) {
        float d = simd_dot(states + s * m.stride + ulong(m.t0 + t) * m.embd, qj, m.embd, lane);
        if (lane == 0) w[s] = precise::divide(d, m.root);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float mx = -INFINITY;
        for (uint s = 0; s < m.count; s++) mx = fmax(mx, w[s]);
        for (uint s = 0; s < m.count; s++) w[s] = def_exp(w[s] - mx);
        float acc[32];
        for (uint k = 0; k < 32; k++) acc[k] = 0.0f;
        uint whole = m.count - m.count % 32;
        for (uint c = 0; c < whole; c += 32)
            for (uint k = 0; k < 32; k++) acc[k] = acc[k] + w[c + k];
        float s8[8], s4[4];
        for (uint k = 0; k < 8; k++) s8[k] = (acc[k] + acc[8 + k]) + (acc[16 + k] + acc[24 + k]);
        for (uint k = 0; k < 4; k++) s4[k] = s8[k] + s8[k + 4];
        float sum = (s4[0] + s4[2]) + (s4[1] + s4[3]);
        for (uint s = whole; s < m.count; s++) sum = sum + w[s];
        for (uint s = 0; s < m.count; s++) w[s] = precise::divide(w[s], sum);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float* o = out + (ulong(j) * m.n + t) * m.embd;
    for (uint i = tid; i < m.embd; i += threads) {
        float acc = 0.0f;
        for (uint s = 0; s < m.count; s++) acc = acc + w[s] * states[s * m.stride + ulong(m.t0 + t) * m.embd + i];
        o[i] = acc;
    }
}

struct InkClip {
    uint has_scale;
    uint has_tau;
    uint rows;
    uint heads;
    uint width;
    float limit;
};

// inkling.rs `clipn` with the per-channel scale before it (scale[h * width + i]) and tau after it (each token's factor):
// each head of `width` values times scale, then times limit / max(sqrt(dot(head, head)), limit), then times tau[t]. A
// SIMD group a (token, head); four to a threadgroup of 128.
kernel void ink_clip(device float* x [[buffer(0)]], device const float* scale [[buffer(1)]],
                     device const float* tau [[buffer(2)]], constant InkClip& c [[buffer(3)]],
                     uint tg [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    uint unit = tg * 4 + simd;
    if (unit >= c.rows * c.heads) return;
    uint t = unit / c.heads, h = unit % c.heads;
    device float* xh = x + ulong(unit) * c.width;
    if (c.has_scale != 0) {
        for (uint i = lane; i < c.width; i += 32) xh[i] = xh[i] * scale[h * c.width + i];
        simdgroup_barrier(mem_flags::mem_device);
    }
    float s = simd_dot(xh, xh, c.width, lane);
    float f = precise::divide(c.limit, fmax(precise::sqrt(s), c.limit));
    simdgroup_barrier(mem_flags::mem_device);
    for (uint i = lane; i < c.width; i += 32) {
        float v = xh[i] * f;
        if (c.has_tau != 0) v = v * tau[t];
        xh[i] = v;
    }
}

struct InkConv {
    uint has_taps;
    uint n;
    uint width;
    uint nc;
    uint heads;
    float root;
    uint snap;
    ulong snap_stride;
    ulong first;
};

// inkling.rs `convolve` of n rows of `width` channels: y = the causal convolution of the window (the history's nc - 1
// rows, oldest first, then the row), from 0 adding tap 0's product, then tap 1's, ... (kernel[c * nc + i]); with taps,
// plus for each lag the input lag rows back times taps[(t * heads + head) * nc + lag]; then out = (x + y) / root. `hist`
// holds the last nc - 1 inputs before and after; with snap, the history after token t also goes to snaps + (first + t)
// * snap_stride. A thread a channel; nc <= MAX_CONV. `out` must not be `x`.
kernel void ink_conv(device const float* x [[buffer(0)]], device const float* kernelw [[buffer(1)]],
                     device const float* taps [[buffer(2)]], device float* hist [[buffer(3)]],
                     device float* out [[buffer(4)]], device float* snaps [[buffer(5)]],
                     constant InkConv& k [[buffer(6)]], uint c [[thread_position_in_grid]]) {
    if (c >= k.width) return;
    float win[MAX_CONV];
    for (uint i = 0; i + 1 < k.nc; i++) win[i] = hist[ulong(i) * k.width + c];
    uint head = c / (k.width / k.heads);
    for (uint t = 0; t < k.n; t++) {
        float xt = x[ulong(t) * k.width + c];
        win[k.nc - 1] = xt;
        float y = 0.0f;
        for (uint i = 0; i < k.nc; i++) y = y + win[i] * kernelw[ulong(c) * k.nc + i];
        if (k.has_taps != 0)
            for (uint lag = 0; lag < k.nc; lag++) y = y + win[k.nc - 1 - lag] * taps[(ulong(t) * k.heads + head) * k.nc + lag];
        out[ulong(t) * k.width + c] = precise::divide(xt + y, k.root);
        for (uint i = 0; i + 1 < k.nc; i++) win[i] = win[i + 1];
        if (k.snap != 0)
            for (uint i = 0; i + 1 < k.nc; i++) snaps[(k.first + t) * k.snap_stride + ulong(i) * k.width + c] = win[i];
    }
    for (uint i = 0; i + 1 < k.nc; i++) hist[ulong(i) * k.width + c] = win[i];
}

struct InkCount {
    uint count;
};

// inkling.rs `control`'s last step, value by value: forget = cur - tanh(forget) * cur + tanh(gain) * msg.
kernel void ink_control(device float* forget [[buffer(0)]], device const float* cur [[buffer(1)]],
                        device const float* gain [[buffer(2)]], device const float* msg [[buffer(3)]],
                        constant InkCount& s [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= s.count) return;
    float f = def_tanh(forget[i]), g = def_tanh(gain[i]), cv = cur[i];
    forget[i] = cv - f * cv + g * msg[i];
}

struct InkScores {
    uint n_head;
    uint n_head_kv;
    uint d;
    uint n_rel;
    uint extent;
    float root;
    ulong stride;
};

// inkling.rs `attend`'s scores: for token t, query head h and cached token j = lo + m of its run, dot(q, k_j) / root +
// bias, the bias r . rel_bias[e] - sink for the distance e = pos[t] - cpos[j] below `extent`, and 0 - sink at or past
// it. Each dot one thread's (dot.rs's definition). Grid (n * n_head, ceil(stride / 128)), 128 threads; the scores of
// each (token, head) `stride` apart, as attention_softmax reads them.
kernel void ink_scores(device const float* q [[buffer(0)]], device const half* kc [[buffer(1)]],
                       device const float* r [[buffer(2)]], device const float* sink [[buffer(3)]],
                       device const float* rel_bias [[buffer(4)]], device const uint* cpos [[buffer(5)]],
                       device const uint* pos [[buffer(6)]], device const uint* range [[buffer(7)]],
                       device float* scores [[buffer(8)]], constant InkScores& s [[buffer(9)]],
                       uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint unit = tg.x, t = unit / s.n_head, h = unit % s.n_head;
    uint lo = range[2 * t], hi = range[2 * t + 1], m = tg.y * 128 + tid;
    if (m >= hi - lo) return;
    uint j = lo + m, kv = h / (s.n_head / s.n_head_kv);
    float dot = thread_dot_half(q + ulong(unit) * s.d, kc + (ulong(j) * s.n_head_kv + kv) * s.d, s.d);
    uint e = min(pos[t] - cpos[j], s.extent);
    float sk = sink[unit];
    float bias = e < s.extent ? thread_dot(r + ulong(unit) * s.n_rel, rel_bias + ulong(e) * s.n_rel, s.n_rel) - sk : 0.0f - sk;
    scores[ulong(unit) * s.stride + m] = precise::divide(dot, s.root) + bias;
}
