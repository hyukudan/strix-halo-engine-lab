#include <metal_stdlib>
using namespace metal;

#pragma METAL fp contract(off)

struct MatrixParameters {
    uint width;
    uint rows;
    uint index_or_count;
    uint format;
    ulong row_bytes;
};

struct RopeParameters {
    uint width;
    uint heads;
    uint pairs;
};

// Original little-endian blocks. A row or code plane need not be vector
// aligned. Decode binary16 via bits so its subnormals do not run in half.
inline uint load_le16(device const uchar* p) {
    return uint(p[0]) | (uint(p[1]) << 8u);
}

inline float scale_f32(device const uchar* p) {
    uint h = load_le16(p);
    uint sign = (h & 0x8000u) << 16u;
    uint exponent = (h >> 10u) & 31u;
    uint fraction = h & 1023u;
    if (exponent == 0u) return as_type<float>(sign | as_type<uint>(float(fraction) * 5.9604644775390625e-8f));
    uint field = exponent == 31u ? 255u : exponent + 112u;
    return as_type<float>(sign | (field << 23u) | (fraction << 13u));
}

inline int signed_code(uchar v) {
    return v < 128u ? int(v) : int(v) - 256;
}

// MatrixFormat is admitted on the host. Match the shared ggml_exact decoder
// at each coefficient, before multiplying by the activation.
inline float matrix_value(device const uchar* row, uint format, uint column) {
    if (format == 0u) {
        device const uchar* p = row + ulong(column) * 4u;
        return as_type<float>(load_le16(p) | (load_le16(p + 2) << 16u));
    }
    if (format == 1u) {
        device const uchar* b = row + ulong(column / 32u) * 34u;
        return scale_f32(b) * float(signed_code(b[2u + column % 32u]));
    }
    uint i = column % 256u;
    if (format == 2u) {
        device const uchar* b = row + ulong(column / 256u) * 144u;
        device const uchar* s = b + 4;
        uint j = i / 32u;
        uint scale = j < 4u ? s[j] & 63u : (s[j + 4u] & 15u) | ((uint(s[j - 4u]) >> 6u) << 4u);
        uint minimum = j < 4u ? s[j + 4u] & 63u : (uint(s[j + 4u]) >> 4u) | ((uint(s[j]) >> 6u) << 4u);
        uint packed = b[16u + (i / 64u) * 32u + i % 32u];
        uint code = (packed >> ((j & 1u) * 4u)) & 15u;
        return scale_f32(b) * float(scale * code) - scale_f32(b + 2) * float(minimum);
    }
    device const uchar* b = row + ulong(column / 256u) * 210u;
    uint side = i / 128u, quarter = (i % 128u) / 32u, pos = i % 32u;
    uint low = b[side * 64u + pos + (quarter & 1u) * 32u];
    uint high = b[128u + side * 32u + pos];
    uint code = ((low >> (quarter >= 2u ? 4u : 0u)) & 15u) | (((high >> (2u * quarter)) & 3u) << 4u);
    return scale_f32(b + 208) * float(signed_code(b[192u + i / 16u]) * (int(code) - 32));
}

kernel void gather_row(device const uchar* weights [[buffer(1)]],
                       device float* y [[buffer(2)]],
                       constant MatrixParameters& params [[buffer(3)]],
                       uint col [[thread_position_in_grid]]) {
    if (col >= params.width) return;
    device const uchar* row = weights + params.index_or_count * params.row_bytes;
    y[col] = matrix_value(row, params.format, col);
}

// Lane l owns 16-element chunks l, l+32, ... . Share each decoded weight
// across the live activations. Only the last incomplete chunk adds zeros.
template <uint C>
inline void project_tile(device const float* x, device const uchar* row, device float* y,
                         constant MatrixParameters& params, uint lane, uint live) {
    float sums[C] = {0.0f};
    for (ulong chunk = lane * 16u; chunk < params.width; chunk += 512u) {
        for (uint e = 0u; e < 16u; ++e) {
            ulong i = chunk + e;
            if (i < params.width) {
                float w = matrix_value(row, params.format, uint(i));
                for (uint r = 0u; r < C; ++r)
                    if (r < live) sums[r] += w * x[ulong(r) * params.width + i];
            } else {
                for (uint r = 0u; r < C; ++r) sums[r] += 0.0f;
            }
        }
    }
    for (uint r = 0u; r < C; ++r) {
        if (r >= live) break;
        float sum = sums[r];
        for (ushort d = 16; d != 0; d >>= 1) sum += simd_shuffle_xor(sum, d);
        if (lane == 0u) y[ulong(r) * params.rows] = sum;
    }
}

// One 32-lane SIMD group per output column and tile. A short tile uses
// the smallest accumulator bucket that covers it, without padding memory.
kernel void dense_linear(device const float* x [[buffer(0)]],
                         device const uchar* weights [[buffer(1)]],
                         device float* y [[buffer(2)]],
                         constant MatrixParameters& params [[buffer(3)]],
                         uint2 group [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    uint first = group.y * 8u;
    if (group.x >= params.rows || first >= params.index_or_count) return;
    uint live = min(8u, params.index_or_count - first);
    device const uchar* row = weights + group.x * params.row_bytes;
    device const float* in = x + ulong(first) * params.width;
    device float* out = y + ulong(first) * params.rows + group.x;
    if (live == 1u) project_tile<1>(in, row, out, params, lane, live);
    else if (live == 2u) project_tile<2>(in, row, out, params, lane, live);
    else if (live <= 4u) project_tile<4>(in, row, out, params, lane, live);
    else project_tile<8>(in, row, out, params, lane, live);
}

kernel void rope_pairs(device const float* x [[buffer(0)]],
                       device const float* angles [[buffer(1)]],
                       device float* y [[buffer(2)]],
                       constant RopeParameters& params [[buffer(3)]],
                       uint2 pos [[thread_position_in_grid]]) {
    uint split = params.width / 2u;
    if (pos.x >= split || pos.y >= params.heads) return;
    ulong i = ulong(pos.y) * params.width + pos.x;
    float a = x[i], b = x[i + split];
    if (pos.x < params.pairs) {
        float cs = angles[2u * pos.x], sn = angles[2u * pos.x + 1u];
        y[i] = a * cs - b * sn;
        y[i + split] = b * cs + a * sn;
    } else {
        y[i] = a;
        y[i + split] = b;
    }
}
