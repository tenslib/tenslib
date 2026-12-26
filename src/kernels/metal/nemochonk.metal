// ---- nemochonk on an Apple GPU (model/nemochonk.rs): NVIDIA's kernels' arithmetic (cuda/graph/forward.cu), the CPU's
// bits ----------------------------------------------------------------------------------------------------------------

struct ClampShape {
    float limit;
    float inv;
    uint count;
};

// nemochonk::relu2_clamped: x = max(tanh(x / limit) limit, 0)^2, in place (`inv` is 1 / limit).
kernel void relu_sqr_clamped(device float* x [[buffer(0)]], constant ClampShape& s [[buffer(1)]],
                             uint i [[thread_position_in_grid]]) {
    if (i < s.count) {
        float r = fmax(def_tanh(x[i] * s.inv) * s.limit, 0.0f);
        x[i] = r * r;
    }
}

struct ChonkStreams {
    uint hc;
    uint stride;
    uint first;
    uint count;
};

#define STREAMS_MAX 4

// Model::chonk_read before its norm: out[i] = the sum in stream order, from 0, of streams[s][first + i] w[s], for `hc`
// streams `stride` values apart.
kernel void streams_read(device const float* streams [[buffer(0)]], device const float* w [[buffer(1)]],
                         device float* out [[buffer(2)]], constant ChonkStreams& s [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
    if (i >= s.count) return;
    float acc = 0.0f;
    for (uint k = 0; k < s.hc; k++) acc = acc + streams[ulong(k) * s.stride + s.first + i] * w[k];
    out[i] = acc;
}

// Model::chonk_write, in place: stream k = the sum in stream order, from 0, of the streams r whose weight m[k][r] is not 0,
// each times it, plus y m[hc hc + k].
kernel void streams_write(device float* streams [[buffer(0)]], device const float* y [[buffer(1)]],
                          device const float* m [[buffer(2)]], constant ChonkStreams& s [[buffer(3)]],
                          uint i [[thread_position_in_grid]]) {
    if (i >= s.count) return;
    float x[STREAMS_MAX];
    for (uint k = 0; k < s.hc; k++) x[k] = streams[ulong(k) * s.stride + i];
    for (uint k = 0; k < s.hc; k++) {
        float acc = 0.0f;
        for (uint r = 0; r < s.hc; r++) {
            float w = m[k * s.hc + r];
            if (w != 0.0f) acc = acc + x[r] * w;
        }
        streams[ulong(k) * s.stride + i] = acc + y[i] * m[s.hc * s.hc + k];
    }
}

struct ChonkGates {
    uint heads;
    uint count_a;
    uint count_b;
};

// Model::chonk_delta's gates, in place: alpha = softplus(alpha + dt[h]) a[h], the log decay, for `count_a` values of
// `heads` a token; beta = sigmoid(beta) for `count_b`.
kernel void delta_product_gates(device float* alpha [[buffer(0)]], device float* beta [[buffer(1)]],
                                device const float* dt [[buffer(2)]], device const float* a [[buffer(3)]],
                                constant ChonkGates& s [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i < s.count_a) {
        uint h = i % s.heads;
        alpha[i] = def_softplus(alpha[i] + dt[h]) * a[h];
    }
    if (i < s.count_b) beta[i] = def_sigmoid(beta[i]);
}

struct ProductShape {
    uint n;
    uint heads;
    uint width;
    float root;
    uint snap;
};

#define PRODUCT_D 128
#define PRODUCT_V 64
#define PRODUCT_U 3

// nemochonk::delta_product for three updates a token, keys of 128 values and values of 64: a threadgroup a head, a thread a
// column j of its state (state[h][i][j], i the key's index), held in the thread's own memory for all n tokens. A row of
// `conv` (`width` values) is Q (heads x 128), then the three updates' K, then their V (heads x 64); `g` the log decay of
// each token and head, applied before the first update; `beta` a token's first update of every head, then the second's,
// then the third's. A pass over the column takes an update and the read sum of the token's next one, or after the third
// its output sum. The operations on each value and their order are the CPU's; columns never meet, so no barriers. With
// `snap`, the states after token t to snaps + t heads 128 64.
kernel void delta_product(device const float* conv [[buffer(0)]], device const float* g [[buffer(1)]],
                          device const float* beta [[buffer(2)]], device float* state [[buffer(3)]],
                          device float* out [[buffer(4)]], device float* snaps [[buffer(5)]],
                          constant ProductShape& s [[buffer(6)]], uint h [[threadgroup_position_in_grid]],
                          uint j [[thread_index_in_threadgroup]]) {
    device float* st = state + ulong(h) * PRODUCT_D * PRODUCT_V + j;
    float col[PRODUCT_D];
    for (uint i = 0; i < PRODUCT_D; i++) col[i] = st[i * PRODUCT_V];
    for (uint t = 0; t < s.n; t++) {
        device const float* row = conv + ulong(t) * s.width;
        device const float* q = row + ulong(h) * PRODUCT_D;
        device const float* keys = q + ulong(s.heads) * PRODUCT_D;
        device const float* values =
            row + ulong(s.heads) * PRODUCT_D * (1 + PRODUCT_U) + ulong(h) * PRODUCT_V + j;
        float decay = def_exp(g[ulong(t) * s.heads + h]), read = 0.0f;
        for (uint i = 0; i < PRODUCT_D; i++) {
            col[i] = col[i] * decay;
            read = read + keys[i] * col[i];
        }
        for (uint u = 0; u < PRODUCT_U; u++) {
            device const float* k = keys + ulong(u) * s.heads * PRODUCT_D;
            float v = values[ulong(u) * s.heads * PRODUCT_V];
            float delta = (v - read) * beta[(ulong(t) * PRODUCT_U + u) * s.heads + h];
            device const float* next = u + 1 < PRODUCT_U ? k + ulong(s.heads) * PRODUCT_D : q;
            read = 0.0f;
            for (uint i = 0; i < PRODUCT_D; i++) {
                col[i] = col[i] + k[i] * delta;
                read = read + next[i] * col[i];
            }
        }
        if (s.snap != 0) {
            device float* sn = snaps + (ulong(t) * s.heads + h) * PRODUCT_D * PRODUCT_V + j;
            for (uint i = 0; i < PRODUCT_D; i++) sn[i * PRODUCT_V] = col[i];
        }
        out[(ulong(t) * s.heads + h) * PRODUCT_V + j] = precise::divide(read, s.root);
    }
    for (uint i = 0; i < PRODUCT_D; i++) st[i * PRODUCT_V] = col[i];
}
