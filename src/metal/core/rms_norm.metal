#include <metal_stdlib>
using namespace metal;

struct RmsNormParameters {
    uint width;
    uint rows;
    uint use_scale;
    float epsilon;
};

// The original safe-math control permits a contraction within a statement.
// Keep that policy for both source and offline builds, including packed rows
// and distributed stores. The inverse remains a separate sqrt and division.
#pragma METAL fp contract(on)
inline float ordered_inverse(device const float* x, constant RmsNormParameters& params) {
    float sum = 0.0f;
    for (uint i = 0; i < params.width; ++i) sum += x[i] * x[i];
    float mean = sum / float(params.width) + params.epsilon;
    return isfinite(mean) ? 1.0f / sqrt(mean) : as_type<float>(0x7fc00000u);
}

inline void write_columns(device const float* x, device const float* w, device float* y,
                          constant RmsNormParameters& params, float inv, uint lane, uint stride) {
    // Slot 1 is a distinct, retained one-float allocation when use_scale is
    // zero. Never index it by column in that case, even for the final tail.
    for (ulong i = lane; i < params.width; i += stride) {
        float weight = params.use_scale != 0u ? w[i] : 1.0f;
        y[i] = (x[i] * inv) * weight;
    }
}

kernel void rms_norm(device const float* x [[buffer(0)]],
                     device const float* w [[buffer(1)]],
                     device float* y [[buffer(2)]],
                     constant RmsNormParameters& params [[buffer(3)]],
                     uint row [[thread_position_in_grid]]) {
    if (row >= params.rows) return;
    uint base = row * params.width;
    write_columns(x + base, w, y + base, params, ordered_inverse(x + base, params), 0u, 1u);
}

// One complete SIMD group per row. Lane zero performs the original fold.
kernel void rms_norm_columns(device const float* x [[buffer(0)]],
                             device const float* w [[buffer(1)]],
                             device float* y [[buffer(2)]],
                             constant RmsNormParameters& params [[buffer(3)]],
                             uint row [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint lanes [[threads_per_simdgroup]]) {
    if (row >= params.rows) return;
    uint base = row * params.width;
    float inv = lane == 0u ? ordered_inverse(x + base, params) : 0.0f;
    inv = simd_broadcast(inv, ushort(0));
    write_columns(x + base, w, y + base, params, inv, lane, lanes);
}

#pragma METAL fp contract(off)

inline float wave_inverse(float sum, constant RmsNormParameters& params) {
    float mean = sum / float(params.width) + params.epsilon;
    return isfinite(mean) ? precise::rsqrt(mean) : as_type<float>(0x7fc00000u);
}

// Separate 32-lane contract with one value per lane per iteration and
// separate FP32 multiply/add. All lanes participate, including empty tails.
kernel void rms_norm_wave32(device const float* x [[buffer(0)]],
                            device const float* w [[buffer(1)]],
                            device float* y [[buffer(2)]],
                            constant RmsNormParameters& params [[buffer(3)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint simd_lane [[thread_index_in_simdgroup]],
                            uint lanes [[threads_per_simdgroup]]) {
    if (row >= params.rows) return;
    uint base = row * params.width;
    uint lane = lanes == 32u ? simd_lane : tid;
    float sum = 0.0f;
    for (ulong i = lane; i < params.width; i += 32u) {
        float v = x[base + i];
        sum += v * v;
    }
    float inv = 0.0f;
    threadgroup float partial[32];
    if (lanes == 32u) {
        for (ushort d = 16; d != 0; d >>= 1) sum += simd_shuffle_xor(sum, d);
        if (lane == 0u) inv = wave_inverse(sum, params);
        inv = simd_broadcast(inv, ushort(0));
    } else {
        // A different physical width must still execute the same 32-lane tree.
        partial[lane] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint d = 16u; d > 1u; d >>= 1u) {
            if (lane < d) partial[lane] += partial[lane + d];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // The last producer publishes the inverse with the final sum's barrier.
        if (lane == 0u) partial[0] = wave_inverse(partial[0] + partial[1], params);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        inv = partial[0];
    }
    write_columns(x + base, w, y + base, params, inv, lane, 32u);
}
