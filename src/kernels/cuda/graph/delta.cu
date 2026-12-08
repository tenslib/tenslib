// FAST MODE ONLY: the gated delta rule of a prompt in chunks of 16 tokens on the tensor cores, as llama.cpp's
// CUDA backend computes it. It needs sm_80 (bfloat16 mma.sync);
// `tools/build_cuda_kernels.sh` compiles this file for compute_80, and tenslib loads it only where the driver
// accepts it and takes it only where llama.cpp does (`Gpu::gated_delta`).
//
// THIS FILE IS NOT BOUND TO THE CPU'S BITS. The reference is the gated delta rule's recurrence, token by
// token, which the exact mode and the CPU compute (forward.cu, gated_delta_128_shared). This kernel is
// algebraically the same and rounds otherwise: every operand of a product is carried as two bfloat16 parts,
// the products are tensor-core MMAs whose internal order of additions NVIDIA does not specify, and the gates'
// prefix sums and the triangular solve are F32 in their own order. This file follows llama.cpp's kernel at
// 7bcbc04fbf47 step for step; where a rounding is not evident from the algorithm, llama.cpp's code decides
// (noted at each place).
// UPSTREAM llama.cpp 7bcbc04fbf47 ggml/src/ggml-cuda/gated-delta-net-mma.cu gdn_single
//
// THE STEPS, per value head and chunk of C = 16 tokens (D = 128 keys and values), the state S [D keys x D
// values] kept in F32 across chunks. A last chunk of `valid` < 16 tokens reads q, k, v, g and beta as 0 for the
// tokens past it, and writes nothing for them.
//   1. q is multiplied by scale = 1 / sqrtf(128) in F32.
//   2. Every matrix that enters a product is stored split, hi = bf16(x) and lo = bf16(x - hi), both to nearest
//      even (`Split::store`): q, k, S (anew each chunk), delta, P, the inverse and solved. A product on an F32
//      accumulator takes the summed dimension 16 at a time in increasing order, each step three MMAs in this
//      order: lo(A) hi(B), hi(A) lo(B), hi(A) hi(B) (`product`).
//   3. prefix: the inclusive prefix sum of g over the chunk, one warp, a Hillis-Steele scan (lanes add the
//      value 1, 2, 4, 8, 16 places back), then + 0 (llama.cpp's carry between blocks of 32, here always 0).
//   4. qs = Q S, ks = K S; delta[t] = beta[t] * (v[t] - expf(prefix[t]) * ks[t]), the subtraction and the
//      product one fused multiply-add (llama.cpp's build contracts them), then split; base[t] =
//      expf(prefix[t]) * qs[t], kept in F32.
//   5. G = K K^T and H = Q K^T; for c <= r < valid, x = G or H times expf(prefix[r] - prefix[c]): A[r][c] =
//      x * beta[r] for c < r (F32, not split), P[r][c] = x (split); zero elsewhere.
//   6. (I + A)^-1 by forward substitution, F32, a row at a time: x[c] = -A[r][c] for c < r, x[r] = 1, then for
//      pivot p = r - 1 down to 1: x[c] -= x[p] * A[p][c] for c < p, one fused multiply-add (as llama.cpp's
//      build); the row is split.
//   7. solved = inverse x delta, split.
//   8. out[t] = base[t] + (P x solved)[t].
//   9. u[t] = (hi + lo of solved[t]) * expf(prefix[valid - 1] - prefix[t]), split; S = S * expf(prefix[valid -
//      1]), then S += K^T x u on its accumulators.
// expf is CUDA's, as llama.cpp's (the exact mode uses the defined exp of tensmath's src/math.rs instead).
//
// SPEED. On 512-token prompts this kernel takes a block in a little over half the time of the token-by-token
// recurrence, and about 1.3 times llama.cpp's kernel (llama.cpp takes one block per head on wider models, which
// forms the Gram products and the solve once per head where this shape does them once per 32 columns). Within
// 2e-6 (root mean square) of an emulation of llama.cpp's steps (`chunked_gated_delta_follows_its_reference_steps`).
// Tried and no faster: the next chunk's q and k in registers (registers then limit a multiprocessor to one
// block).
//
// LAYOUT. Block (h, y): value head h, value columns 32 y .. 32 y + 31; 256 threads (8 warps). The state's 8 x
// 4 tiles of 16 keys by 8 values are the accumulators of the warps, tile w + 8 j in warp w. Warps 0 to 3 form
// the Gram products, warps 4 to 7 the projections (step 4) and the output (step 8), as llama.cpp's shape with
// 32 values does.
//
// gated_delta_chunked(conv, g, beta, state, out, n, hv, hk, width)
//     conv: n rows of `width` floats, a token's q (hk heads of 128), k (hk heads), v (hv heads) from 0, hk * 128
//     and 2 hk * 128; g, beta: n rows of hv; state: hv matrices of 128 x 128, [key][value], read and written;
//     out: n rows of hv * 128. Value head h reads key head h % hk. Grid (hv, 4), blocks of 256 threads.

typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

#define D 128
#define C 16
#define V 32
// Shared rows padded by 8 halves.
#define PAD 8

// x to bfloat16, to nearest even (finite values; the inputs here are finite).
static __device__ __forceinline__ u16 bf16_rn(float x) {
    u32 u = __float_as_uint(x);
    return (u16)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
static __device__ __forceinline__ float bf16_value(u16 h) { return __uint_as_float((u32)h << 16); }

// A matrix of R x W values as two bfloat16 parts.
template <int R, int W>
struct Split {
    u16 hi[R][W + PAD], lo[R][W + PAD];
    __device__ __forceinline__ void store(int r, int c, float x) {
        u16 h = bf16_rn(x);
        hi[r][c] = h;
        lo[r][c] = bf16_rn(x - bf16_value(h));
    }
    // (r, c) and (r, c + 1), c even: one 32-bit read (rows of W + PAD halves start 4-byte aligned).
    __device__ __forceinline__ u32 pair(bool low, int r, int c) const {
        const u16* row = low ? lo[r] : hi[r];
        return *(const u32*)&row[c];
    }
    __device__ __forceinline__ u32 pair_down(bool low, int r, int c) const {  // (r, c) and (r + 1, c)
        const u16(*m)[W + PAD] = low ? lo : hi;
        return (u32)m[r][c] | ((u32)m[r + 1][c] << 16);
    }
};

// The state, delta (later u) and solved are kept transposed ([value][key or token]), so that as the B of a
// product each register of a fragment is one 32-bit read, not two 16-bit ones; the values are the same.
struct Shared {
    Split<C, D> q, k;
    Split<V, D> state;
    Split<C, C> p, inverse;
    Split<V, C> delta, solved;
    float lower[C][C];
    float prefix[C], beta[C];
};

// c += A B, m16n8k16, bfloat16 operands, F32 accumulator.
static __device__ __forceinline__ void mma(float* c, const u32* a, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// The accumulator's element e of lane `lane`: row r0 + row, column c0 + col.
static __device__ __forceinline__ int acc_row(int lane, int e) { return lane / 4 + (e >= 2 ? 8 : 0); }
static __device__ __forceinline__ int acc_col(int lane, int e) { return 2 * (lane % 4) + (e & 1); }

// c (16 x 8 at rows r0, columns c0 of the result) += A B over K values, step 2's three MMAs a step. A is a's
// rows r0 .. (TA: a's columns, a holding A transposed); B is b's columns c0 .. along b's rows (TB: b holding B
// as [K][N]) or b's rows c0 .. along b's columns (b holding B transposed, [N][K]).
template <int K, bool TA, bool TB, int AR, int AW, int BR, int BW>
static __device__ __forceinline__ void product(float* c, const Split<AR, AW>& a, const Split<BR, BW>& b, int r0,
                                               int c0, int lane) {
    const int g = lane / 4, t = lane % 4;
#pragma unroll 2
    for (int k0 = 0; k0 < K; k0 += 16) {
        u32 ah[4], al[4], bh[2], bl[2];
#pragma unroll 2
        for (int half = 0; half < 2; half++) {
            bool low = half == 1;
            u32* A = low ? al : ah;
            u32* B = low ? bl : bh;
            if (TA) {
                // A[m][k] = a[k][m]: a pair along k is a pair down a's rows.
                A[0] = a.pair_down(low, k0 + 2 * t, r0 + g);
                A[1] = a.pair_down(low, k0 + 2 * t, r0 + g + 8);
                A[2] = a.pair_down(low, k0 + 2 * t + 8, r0 + g);
                A[3] = a.pair_down(low, k0 + 2 * t + 8, r0 + g + 8);
            } else {
                A[0] = a.pair(low, r0 + g, k0 + 2 * t);
                A[1] = a.pair(low, r0 + g + 8, k0 + 2 * t);
                A[2] = a.pair(low, r0 + g, k0 + 2 * t + 8);
                A[3] = a.pair(low, r0 + g + 8, k0 + 2 * t + 8);
            }
            if (TB) {
                B[0] = b.pair_down(low, k0 + 2 * t, c0 + g);
                B[1] = b.pair_down(low, k0 + 2 * t + 8, c0 + g);
            } else {
                B[0] = b.pair(low, c0 + g, k0 + 2 * t);
                B[1] = b.pair(low, c0 + g, k0 + 2 * t + 8);
            }
        }
        mma(c, al, bh[0], bh[1]);
        mma(c, ah, bl[0], bl[1]);
        mma(c, ah, bh[0], bh[1]);
    }
}

extern "C" __global__ void __launch_bounds__(256, 2)
    gated_delta_chunked(const float* conv, const float* g, const float* beta, float* state, float* out, u32 n,
                        u32 hv, u32 hk, u32 width) {
    extern __shared__ __align__(16) unsigned char bytes[];
    Shared& s = *reinterpret_cast<Shared*>(bytes);
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, tid = threadIdx.x;
    const u32 h = blockIdx.x, v0 = V * blockIdx.y, kh = h % hk, kd = hk * D;
    const float scale = 1.0f / sqrtf((float)D);
    float* st = state + (u64)h * D * D;
    // The warp's 4 tiles of the state: tile w + 8 j is keys 16 ((w + 8 j) / 4) .., values 8 ((w + 8 j) % 4) ..
    float S[4][4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int ti = warp + 8 * j, r0 = 16 * (ti / 4), c0 = 8 * (ti % 4);
#pragma unroll
        for (int e = 0; e < 4; e++) S[j][e] = st[(u64)(r0 + acc_row(lane, e)) * D + v0 + c0 + acc_col(lane, e)];
    }
    // A chunk's q and k (8 values of each a thread: element tid + 256 m of the chunk's 16 x 128), and in warp 0 its
    // gates and betas, read into registers a chunk ahead: read when needed, every chunk waited for memory first.
    float ga = 0.0f, ba = 0.0f;
    auto fetch = [&](u32 t0) {
        const int valid = (int)min((u32)C, n - t0);
        if (warp == 0) {
            ga = lane < valid ? g[(u64)(t0 + lane) * hv + h] : 0.0f;
            ba = lane < valid ? beta[(u64)(t0 + lane) * hv + h] : 0.0f;
        }
    };
    fetch(0);
    for (u32 t0 = 0; t0 < n; t0 += C) {
        const int valid = (int)min((u32)C, n - t0);
        // Step 1, and q and k split (step 2): 16 tokens x 128, 8 values a thread.
        {
            float qa[C * D / 256], ka[C * D / 256];
#pragma unroll
            for (int m = 0; m < C * D / 256; m++) {
                int i = tid + 256 * m, t = i / D, d = i % D;
                qa[m] = ka[m] = 0.0f;
                if (t < valid) {
                    const float* row = conv + (u64)(t0 + t) * width;
                    qa[m] = row[(u64)kh * D + d];
                    ka[m] = row[kd + (u64)kh * D + d];
                }
            }
#pragma unroll
            for (int m = 0; m < C * D / 256; m++) {
                int i = tid + 256 * m, t = i / D, d = i % D;
                s.q.store(t, d, qa[m] * scale);
                s.k.store(t, d, ka[m]);
            }
        }
        // Step 3.
        if (warp == 0) {
            int t = lane;
            float gv = ga, bv = ba;
#pragma unroll
            for (int offset = 1; offset < 32; offset *= 2) {
                float previous = __shfl_up_sync(0xffffffffu, gv, offset);
                if (lane >= offset) gv = gv + previous;
            }
            gv = gv + 0.0f;
            if (t < C) {
                s.prefix[t] = gv;
                s.beta[t] = bv;
            }
        }
        // The state split, for step 4's products.
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int ti = warp + 8 * j, r0 = 16 * (ti / 4), c0 = 8 * (ti % 4);
#pragma unroll
            for (int e = 0; e < 4; e++) s.state.store(c0 + acc_col(lane, e), r0 + acc_row(lane, e), S[j][e]);
        }
        __syncthreads();
        if (t0 + C < n) fetch(t0 + C);
        float base[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (warp < 4) {
            // Step 5: tiles (rows 0..15, columns 8 (warp % 2) ..) of K K^T (warps 0, 1) and Q K^T (2, 3).
            const bool gram = warp < 2;
            const int c0 = 8 * (warp % 2);
            float x[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (gram) {
                product<D, false, false>(x, s.k, s.k, 0, c0, lane);
            } else {
                product<D, false, false>(x, s.q, s.k, 0, c0, lane);
            }
#pragma unroll
            for (int e = 0; e < 4; e++) {
                int r = acc_row(lane, e), c = c0 + acc_col(lane, e);
                float v = r < valid && c <= r ? x[e] * expf(s.prefix[r] - s.prefix[c]) : 0.0f;
                if (gram) {
                    s.lower[r][c] = c < r ? v * s.beta[r] : 0.0f;
                } else {
                    s.p.store(r, c, v);
                }
            }
        } else {
            // Step 4: values 8 (warp - 4) .. of all 16 tokens.
            const int c0 = 8 * (warp - 4);
            // The values, asked for before the products so that they arrive meanwhile.
            float vv[4];
#pragma unroll
            for (int e = 0; e < 4; e++) {
                int t = acc_row(lane, e), c = c0 + acc_col(lane, e);
                vv[e] = t < valid ? conv[(u64)(t0 + t) * width + 2 * kd + (u64)h * D + v0 + c] : 0.0f;
            }
            float qs[4] = {0.0f, 0.0f, 0.0f, 0.0f}, ks[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            product<D, false, false>(qs, s.q, s.state, 0, c0, lane);
            product<D, false, false>(ks, s.k, s.state, 0, c0, lane);
#pragma unroll
            for (int e = 0; e < 4; e++) {
                int t = acc_row(lane, e), c = c0 + acc_col(lane, e);
                float decay = expf(s.prefix[t]);
                s.delta.store(c, t, s.beta[t] * fmaf(-decay, ks[e], vv[e]));
                base[e] = decay * qs[e];
            }
        }
        __syncthreads();
        // Step 6: rows `warp` and `warp + 8`, lane c holding column c.
        for (int row = warp; row < C; row += 8) {
            float x = lane == row ? 1.0f : (lane < row ? -s.lower[row][lane & (C - 1)] : 0.0f);
            for (int pivot = row - 1; pivot > 0; --pivot) {
                float xp = __shfl_sync(0xffffffffu, x, pivot);
                if (lane < pivot) x = fmaf(-xp, s.lower[pivot][lane], x);
            }
            if (lane < C) s.inverse.store(row, lane, x);
        }
        __syncthreads();
        // Step 7.
        if (warp < 4) {
            const int c0 = 8 * warp;
            float x[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            product<C, false, false>(x, s.inverse, s.delta, 0, c0, lane);
#pragma unroll
            for (int e = 0; e < 4; e++) s.solved.store(c0 + acc_col(lane, e), acc_row(lane, e), x[e]);
        }
        __syncthreads();
        // Step 8.
        if (warp >= 4) {
            const int c0 = 8 * (warp - 4);
            float x[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            product<C, false, false>(x, s.p, s.solved, 0, c0, lane);
#pragma unroll
            for (int e = 0; e < 4; e++) {
                int t = acc_row(lane, e), c = c0 + acc_col(lane, e);
                if (t < valid) out[((u64)(t0 + t) * hv + h) * D + v0 + c] = base[e] + x[e];
            }
        }
        // Step 9: u into the delta's place (nobody reads delta any more).
        const float last = s.prefix[valid - 1];
        for (int i = tid; i < C * V; i += 256) {
            int t = i / V, c = i % V;
            float x = bf16_value(s.solved.hi[c][t]) + bf16_value(s.solved.lo[c][t]);
            s.delta.store(c, t, x * expf(last - s.prefix[t]));
        }
        __syncthreads();
        const float decay = expf(last);
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int ti = warp + 8 * j, r0 = 16 * (ti / 4), c0 = 8 * (ti % 4);
#pragma unroll
            for (int e = 0; e < 4; e++) S[j][e] = S[j][e] * decay;
            product<C, true, false>(S[j], s.k, s.delta, r0, c0, lane);
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int ti = warp + 8 * j, r0 = 16 * (ti / 4), c0 = 8 * (ti % 4);
#pragma unroll
        for (int e = 0; e < 4; e++) st[(u64)(r0 + acc_row(lane, e)) * D + v0 + c0 + acc_col(lane, e)] = S[j][e];
    }
}
