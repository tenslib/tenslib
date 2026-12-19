
// ---- a quantised KV cache (q8_0 and q4_0), on an Apple GPU: NVIDIA's kernels' arithmetic (cuda/graph/forward.cu) --
//
// A cache row is one token's K (or V) for all its heads, `width` values (a multiple of 32), in blocks of 32: the row's
// blocks' half-precision scales first, padded to a multiple of 16 bytes, then its blocks' codes in order. Type 1: Q8_0
// (32 int8 a block); 2: Q4_0 (16 bytes of nibbles, value j in the low nibble of byte j, j + 16 in its high nibble).
// `CacheType::row_bytes` gives the same size.

static inline ulong kv_scales_bytes(uint width) { return (ulong(width / 32) * 2 + 15) / 16 * 16; }
static inline ulong kv_row_bytes(uint width, uint type) {
    return kv_scales_bytes(width) + ulong(width / 32) * (type == 1 ? 32 : 16);
}

struct KvShape {
    uint rows;
    uint width;
    uint type;
    uint first;
};

// `rows` rows of `width` floats of src stored as `type`, a thread a block of 32: Q8_0 with d = amax / 127 and q =
// rint(x * (127 / amax)); Q4_0 with d = (the value of largest magnitude, the first on ties) / -8 and q = min(15,
// int(x * (1 / d) + 8.5)). The scales rounded to half, ties to even.
kernel void kv_store_quant(device const float* src [[buffer(0)]], device uchar* dst [[buffer(1)]],
                           constant KvShape& s [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    uint nb = s.width / 32;
    if (i >= s.rows * nb) return;
    uint row = i / nb, blk = i % nb;
    device const float* x = src + ulong(row) * s.width + 32 * blk;
    device uchar* base = dst + ulong(row) * kv_row_bytes(s.width, s.type);
    device half* scale = (device half*)base + blk;
    if (s.type == 1) {
        device char* q = (device char*)(base + kv_scales_bytes(s.width)) + 32 * blk;
        float amax = 0.0f;
        for (uint j = 0; j < 32; j++) amax = fmax(amax, fabs(x[j]));
        float d = precise::divide(amax, 127.0f);
        float id = amax != 0.0f ? precise::divide(127.0f, amax) : 0.0f;
        *scale = half(d);
        for (uint j = 0; j < 32; j++) q[j] = char(rint(x[j] * id));
    } else {
        device uchar* q = base + kv_scales_bytes(s.width) + 16 * blk;
        float amax = 0.0f, mx = 0.0f;
        for (uint j = 0; j < 32; j++) {
            if (amax < fabs(x[j])) {
                amax = fabs(x[j]);
                mx = x[j];
            }
        }
        float d = precise::divide(mx, -8.0f);
        float id = d != 0.0f ? precise::divide(1.0f, d) : 0.0f;
        *scale = half(d);
        for (uint j = 0; j < 16; j++) {
            uint a = min(15u, uint(int(x[j] * id + 8.5f)));
            uint c = min(15u, uint(int(x[j + 16] * id + 8.5f)));
            q[j] = uchar(a | (c << 4));
        }
    }
}

// Rows first .. rows of a quantised cache as half precision, at their own places of dst (what the attention reads):
// Q8_0 d * q, Q4_0 (q - 8) * d, each rounded to half. A thread a value.
kernel void kv_dequant_half(device const uchar* src [[buffer(0)]], device half* dst [[buffer(1)]],
                            constant KvShape& s [[buffer(2)]], uint id [[thread_position_in_grid]]) {
    ulong i = ulong(s.first) * s.width + id;
    if (i >= ulong(s.rows) * s.width) return;
    uint row = uint(i / s.width), col = uint(i % s.width), b = col / 32, j = col % 32;
    device const uchar* base = src + ulong(row) * kv_row_bytes(s.width, s.type);
    float d = float(((device const half*)base)[b]);
    device const uchar* codes = base + kv_scales_bytes(s.width);
    if (s.type == 1) {
        dst[i] = half(d * float(((device const char*)codes)[col]));
    } else {
        uint byte = codes[16 * b + j % 16];
        uint nib = j < 16 ? byte & 15u : byte >> 4;
        dst[i] = half((float(nib) - 8.0f) * d);
    }
}
