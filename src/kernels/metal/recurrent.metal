
// ---- recurrent blocks on an Apple GPU: NVIDIA's kernels' arithmetic (cuda/graph/forward.cu), the CPU's bits -------

#define MAX_CONV 16

struct ConvShape {
    uint n;
    uint width;
    uint taps;
    uint silu;
    uint first;
};

// conv_window (Model::linear_attention's convolution, then silu when asked; lfm2's short convolution without): a thread
// a channel, full = concat(state (taps - 1 rows), x (n rows)), y[t][c] = sum over i in order of full[t + i][c] *
// w[c * taps + i] (each product rounded, then added), and the new state the last taps - 1 rows of full.
kernel void ssm_conv(device const float* x [[buffer(0)]], device float* state [[buffer(1)]],
                     device const float* w [[buffer(2)]], device float* y [[buffer(3)]],
                     constant ConvShape& s [[buffer(4)]], uint c [[thread_position_in_grid]]) {
    if (c >= s.width) return;
    uint hist = s.taps - 1;
    for (uint t = 0; t < s.n; t++) {
        float sum = 0.0f;
        for (uint i = 0; i < s.taps; i++) {
            uint row = t + i;
            float v = row < hist ? state[ulong(row) * s.width + c] : x[ulong(row - hist) * s.width + c];
            sum = sum + v * w[ulong(c) * s.taps + i];
        }
        y[ulong(t) * s.width + c] = s.silu != 0 ? precise::divide(sum, 1.0f + def_exp(-sum)) : sum;
    }
    float keep[MAX_CONV];
    for (uint r = 0; r < hist; r++) {
        uint row = s.n + r;
        keep[r] = row < hist ? state[ulong(row) * s.width + c] : x[ulong(row - hist) * s.width + c];
    }
    for (uint r = 0; r < hist; r++) state[ulong(r) * s.width + c] = keep[r];
}

// ssm_conv's sums for many tokens, a thread a (token, channel), `state` only read; ssm_conv_keep then writes the new
// history. Grid (ceil(width / 256), n).
kernel void ssm_conv_tokens(device const float* x [[buffer(0)]], device const float* state [[buffer(1)]],
                            device const float* w [[buffer(2)]], device float* y [[buffer(3)]],
                            constant ConvShape& s [[buffer(4)]], uint2 id [[thread_position_in_grid]]) {
    uint c = id.x, t = id.y;
    if (c >= s.width) return;
    uint hist = s.taps - 1;
    float sum = 0.0f;
    for (uint i = 0; i < s.taps; i++) {
        uint row = t + i;
        float v = row < hist ? state[ulong(row) * s.width + c] : x[ulong(row - hist) * s.width + c];
        sum = sum + v * w[ulong(c) * s.taps + i];
    }
    y[ulong(t) * s.width + c] = s.silu != 0 ? precise::divide(sum, 1.0f + def_exp(-sum)) : sum;
}

kernel void ssm_conv_keep(device const float* x [[buffer(0)]], device float* state [[buffer(1)]],
                          constant ConvShape& s [[buffer(2)]], uint c [[thread_position_in_grid]]) {
    if (c >= s.width) return;
    uint hist = s.taps - 1;
    float keep[MAX_CONV];
    for (uint r = 0; r < hist; r++) {
        uint row = s.n + r;
        keep[r] = row < hist ? state[ulong(row) * s.width + c] : x[ulong(row - hist) * s.width + c];
    }
    for (uint r = 0; r < hist; r++) state[ulong(r) * s.width + c] = keep[r];
}

// The histories ssm_conv would leave after each of its tokens first .. n - 1: snaps[t - first] = rows t + 1 .. t +
// taps - 1 of concat(state, x). Copies. A thread a channel, before `state` changes.
kernel void ssm_conv_history(device const float* x [[buffer(0)]], device const float* state [[buffer(1)]],
                             device float* snaps [[buffer(2)]], constant ConvShape& s [[buffer(3)]],
                             uint c [[thread_position_in_grid]]) {
    if (c >= s.width) return;
    uint hist = s.taps - 1;
    for (uint t = s.first; t < s.n; t++)
        for (uint r = 0; r < hist; r++) {
            uint row = t + 1 + r;
            float v = row < hist ? state[ulong(row) * s.width + c] : x[ulong(row - hist) * s.width + c];
            snaps[(ulong(t - s.first) * hist + r) * s.width + c] = v;
        }
}

struct GateShape {
    uint heads;
    uint count;
};

// Model::linear_attention's gates, in place: beta = sigmoid(beta), alpha = softplus(alpha + dt[h]) * a[h].
kernel void ssm_gates(device float* beta [[buffer(0)]], device float* alpha [[buffer(1)]],
                      device const float* dt [[buffer(2)]], device const float* a [[buffer(3)]],
                      constant GateShape& s [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= s.count) return;
    uint h = i % s.heads;
    beta[i] = def_sigmoid(beta[i]);
    alpha[i] = def_softplus(alpha[i] + dt[h]) * a[h];
}

struct DeltaShape {
    uint n;
    uint hv;
    uint hk;
    uint width;
    float root;
    uint snap;
};

// Model::linear_attention's gated delta step, a threadgroup a value head and a thread a column j of its state (S
// threads). A token's row of `width` holds q (key heads), k (key heads), v (value heads), S values a head. For each token
// in order, thread j does for its column what the CPU does for the whole matrix, in the same order:
//   S[i][j] *= exp(g); read = sum over i in order of k[i] * S[i][j]; delta = (v[j] - read) * beta;
//   S[i][j] += k[i] * delta; out[t][h][j] = (sum over i in order of q[i] * S[i][j]) / root
// With `snap`, the states after token t to snaps + t * hv * S * S. Columns never meet: no barriers.
kernel void gated_delta(device const float* conv [[buffer(0)]], device const float* g [[buffer(1)]],
                        device const float* beta [[buffer(2)]], device float* state [[buffer(3)]],
                        device float* out [[buffer(4)]], device float* snaps [[buffer(5)]],
                        constant DeltaShape& s [[buffer(6)]], uint h [[threadgroup_position_in_grid]],
                        uint j [[thread_index_in_threadgroup]], uint S [[threads_per_threadgroup]]) {
    uint kh = h % s.hk, kd = s.hk * S;
    device float* st = state + ulong(h) * S * S;
    for (uint t = 0; t < s.n; t++) {
        device const float* row = conv + ulong(t) * s.width;
        device const float* qq = row + ulong(kh) * S;
        device const float* kk = row + kd + ulong(kh) * S;
        float vj = row[2 * kd + ulong(h) * S + j];
        float decay = def_exp(g[ulong(t) * s.hv + h]);
        for (uint i = 0; i < S; i++) st[ulong(i) * S + j] = st[ulong(i) * S + j] * decay;
        float read = 0.0f;
        for (uint i = 0; i < S; i++) read = read + kk[i] * st[ulong(i) * S + j];
        float delta = (vj - read) * beta[ulong(t) * s.hv + h];
        for (uint i = 0; i < S; i++) st[ulong(i) * S + j] = st[ulong(i) * S + j] + kk[i] * delta;
        if (s.snap != 0) {
            device float* sn = snaps + (ulong(t) * s.hv + h) * S * S;
            for (uint i = 0; i < S; i++) sn[ulong(i) * S + j] = st[ulong(i) * S + j];
        }
        float acc = 0.0f;
        for (uint i = 0; i < S; i++) acc = acc + qq[i] * st[ulong(i) * S + j];
        out[(ulong(t) * s.hv + h) * S + j] = precise::divide(acc, s.root);
    }
}

// Model::kda_attention's delta rule: gated_delta with as many key heads as value heads, and row i of head h's state
// multiplied by its own factor decay[(t * hv + h) * S + i] before token t. The same operations otherwise, in order.
kernel void gated_delta_kda(device const float* conv [[buffer(0)]], device const float* decay [[buffer(1)]],
                            device const float* beta [[buffer(2)]], device float* state [[buffer(3)]],
                            device float* out [[buffer(4)]], device float* snaps [[buffer(5)]],
                            constant DeltaShape& s [[buffer(6)]], uint h [[threadgroup_position_in_grid]],
                            uint j [[thread_index_in_threadgroup]], uint S [[threads_per_threadgroup]]) {
    uint kd = s.hv * S;
    device float* st = state + ulong(h) * S * S;
    for (uint t = 0; t < s.n; t++) {
        device const float* row = conv + ulong(t) * s.width;
        device const float* qq = row + ulong(h) * S;
        device const float* kk = row + kd + ulong(h) * S;
        device const float* dec = decay + (ulong(t) * s.hv + h) * S;
        float vj = row[2 * kd + ulong(h) * S + j];
        for (uint i = 0; i < S; i++) st[ulong(i) * S + j] = st[ulong(i) * S + j] * dec[i];
        float read = 0.0f;
        for (uint i = 0; i < S; i++) read = read + kk[i] * st[ulong(i) * S + j];
        float delta = (vj - read) * beta[ulong(t) * s.hv + h];
        for (uint i = 0; i < S; i++) st[ulong(i) * S + j] = st[ulong(i) * S + j] + kk[i] * delta;
        if (s.snap != 0) {
            device float* sn = snaps + (ulong(t) * s.hv + h) * S * S;
            for (uint i = 0; i < S; i++) sn[ulong(i) * S + j] = st[ulong(i) * S + j];
        }
        float acc = 0.0f;
        for (uint i = 0; i < S; i++) acc = acc + qq[i] * st[ulong(i) * S + j];
        out[(ulong(t) * s.hv + h) * S + j] = precise::divide(acc, s.root);
    }
}

struct KdaGates {
    uint heads;
    uint s;
    float lower;
    uint count_f;
    uint count_beta;
};

// Model::kda_attention's gates, in place: f[i] = exp(sigmoid((f[i] + dt[c]) * a[c / s]) * lower), c = i % (heads * s),
// for count_f values; beta[i] = sigmoid(beta[i]) for count_beta.
kernel void kda_gates(device float* f [[buffer(0)]], device float* beta [[buffer(1)]],
                      device const float* dt [[buffer(2)]], device const float* a [[buffer(3)]],
                      constant KdaGates& k [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i < k.count_f) {
        uint c = i % (k.heads * k.s);
        f[i] = def_exp(def_sigmoid((f[i] + dt[c]) * a[c / k.s]) * k.lower);
    }
    if (i < k.count_beta) beta[i] = def_sigmoid(beta[i]);
}

struct EachShape {
    uint count;
    uint width;
};

// nemotron_h::relu2: x = max(x, 0)^2, in place.
kernel void relu_sqr(device float* x [[buffer(0)]], constant EachShape& s [[buffer(1)]],
                     uint i [[thread_position_in_grid]]) {
    if (i < s.count) {
        float r = fmax(x[i], 0.0f);
        x[i] = r * r;
    }
}

// kernels::silu, in place: x = x / (1 + exp(-x)).
kernel void silu_inplace(device float* x [[buffer(0)]], constant EachShape& s [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) {
    if (i < s.count) x[i] = precise::divide(x[i], 1.0f + def_exp(-x[i]));
}

// Model::nemotron_mamba's convolution output: y = silu(y + b[c]), c the column of rows of `width`, in place.
kernel void bias_silu(device float* y [[buffer(0)]], device const float* b [[buffer(1)]],
                      constant EachShape& s [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < s.count) {
        float v = y[i] + b[i % s.width];
        y[i] = precise::divide(v, 1.0f + def_exp(-v));
    }
}

// spark2_5's head gate: a = a * sigmoid(g[i / d]), a gate value a head of d values (`width`), in place on a.
kernel void head_gate(device float* a [[buffer(0)]], device const float* g [[buffer(1)]],
                      constant EachShape& s [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < s.count) a[i] = a[i] * def_sigmoid(g[i / s.width]);
}

struct ScanShape {
    uint n;
    uint heads;
    uint p;
    uint groups;
    uint ns;
    uint ch;
    uint zw;
    uint dt_at;
    uint t0;
};

// nemotron_h::ssm_scan and the skip after it (Model::nemotron_mamba), tokens t0 .. t0 + n, as NVIDIA's kernel: a thread
// a row r = h * p + i of a head (heads of p rows), through the tokens in order. Token t's x is xbc[t * ch + r], its B
// and C (group g = h / (heads / groups), ns values each) follow the heads * p x values, its dt zx[t * zw + dt_at + h] +
// dt_bias[h]. With s = softplus(dt): each of the row's ns state values becomes state * exp(s a[h]) + B[j] (x s); the
// output is their dot product with C summed in order from 0, plus x d[h]. The state is [head][j][row of the head].
kernel void mamba2_scan(device const float* xbc [[buffer(0)]], device const float* zx [[buffer(1)]],
                        device const float* dt_bias [[buffer(2)]], device const float* a [[buffer(3)]],
                        device const float* d [[buffer(4)]], device float* state [[buffer(5)]],
                        device float* y [[buffer(6)]], constant ScanShape& s [[buffer(7)]],
                        uint r [[thread_position_in_grid]]) {
    if (r >= s.heads * s.p) return;
    uint h = r / s.p, i = r % s.p, g = h / (s.heads / s.groups), di = s.heads * s.p;
    device float* st = state + ulong(h) * s.ns * s.p + i;
    for (uint t = s.t0; t < s.t0 + s.n; t++) {
        float sp = def_softplus(zx[ulong(t) * s.zw + s.dt_at + h] + dt_bias[h]);
        float decay = def_exp(sp * a[h]);
        float xv = xbc[ulong(t) * s.ch + r];
        float xs = xv * sp;
        device const float* B = xbc + ulong(t) * s.ch + di + ulong(g) * s.ns;
        device const float* C = B + ulong(s.groups) * s.ns;
        float sum = 0.0f;
        for (uint j = 0; j < s.ns; j++) {
            float v = st[ulong(j) * s.p] * decay + B[j] * xs;
            st[ulong(j) * s.p] = v;
            sum = sum + v * C[j];
        }
        y[ulong(t) * di + r] = sum + xv * d[h];
    }
}

struct StreamShape {
    uint hc;
    uint d;
    float inv;
    uint count;
};

// qwen4exp's Model::hc_mix last step: out[t][j] = (g[t][0][j] + g[t][1][j] + ... in stream order) * inv, for count =
// tokens * d outputs, g holding hc streams of d values a token.
kernel void hc_mean(device const float* g [[buffer(0)]], device float* out [[buffer(1)]],
                    constant StreamShape& s [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= s.count) return;
    ulong t = i / s.d, j = i % s.d;
    device const float* row = g + t * s.hc * s.d + j;
    float acc = row[0];
    for (uint k = 1; k < s.hc; k++) acc = acc + row[ulong(k) * s.d];
    out[i] = acc * s.inv;
}

// qwen4exp's Model::hc_combine, in place on the streams r (tokens of hc streams of d values): stream s of token t adds
// o[t] times 2 * sigmoid(inject[t][s]).
kernel void hc_combine(device float* r [[buffer(0)]], device const float* o [[buffer(1)]],
                       device const float* inject [[buffer(2)]], constant StreamShape& s [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) {
    if (i >= s.count) return;
    ulong t = i / (ulong(s.hc) * s.d), k = (i / s.d) % s.hc, j = i % s.d;
    float scale = 2.0f * def_sigmoid(inject[t * s.hc + k]);
    r[i] = r[i] + o[t * s.d + j] * scale;
}
