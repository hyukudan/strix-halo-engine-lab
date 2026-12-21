// Live HIP (gfx1151) verification & microbenchmark for strix::moe::ragged::CompactLayer.
// Compacts NemoChonk-Flash-422B-planar moe-05.bin (read-only) in memory, verifies
// numerical parity (cos, maxabs, rel_err) and real GPU latency speedup at T=1 and T=32 (top-k=10).
//
// Build on cluster1:
//   hipcc -O3 -fopenmp --offload-arch=gfx1151 -Iinclude \
//         tests/moe_ragged_compact_hip_bench.cpp -o /tmp/ragged_test/bench
//
// Usage:
//   /tmp/ragged_test/bench <path-to-moe-05.bin>
//   /tmp/ragged_test/bench --scan-all <path-to-model-dir>   # times moe-00..15.bin compaction
#include "strix/moe/ragged_compact.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#define HIP_CHECK(call)                                                                            \
    do {                                                                                           \
        hipError_t err__ = (call);                                                                 \
        if (err__ != hipSuccess) {                                                                 \
            std::fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__,                      \
                         hipGetErrorString(err__));                                                \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

using strix::moe::ragged::CompactLayer;
using strix::moe::ragged::CompactLayerView;
using strix::moe::ragged::ExpertMeta;
using strix::moe::ragged::Geometry;
using strix::moe::ragged::e8m0_to_float;
using strix::moe::ragged::mxfp4_e2m1_decode;

static constexpr std::uint32_t kH = 7168;
static constexpr std::uint32_t kL = 1536;
static constexpr std::uint32_t kE = 512;
static constexpr std::uint32_t kG = 32;
static constexpr std::uint32_t kTopK = 10;
static constexpr int kWarpSize = 32;
static constexpr int kBlockRows = 4;
static constexpr int kBlockRowsW2Cmp = 8;
static constexpr int kMaxSharedAlive = 7168;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor(v, offset, 32);
    }
    return v;
}

__device__ __forceinline__ float dev_e2m1(std::uint32_t nib) {
    // Branchless-ish LUT in register/constant space.
    static constexpr float kLut[16] = {
        0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F,
        -0.0F, -0.5F, -1.0F, -1.5F, -2.0F, -3.0F, -4.0F, -6.0F};
    return kLut[nib & 0xFU];
}

__device__ __forceinline__ float dev_e8m0(std::uint8_t e) {
    if (e == 0U) return 0.0F;
    return __uint_as_float(std::uint32_t(e) << 23);
}

// ============================================================================
// Uncompacted kernels
// ============================================================================

// Computes h[slot, j] = relu2(dot(w1[e, j, :], x[t, :])) for j in [0, H)
__global__ void k_w1_uncompacted(const std::uint8_t* __restrict__ experts_raw,
                                 std::size_t expert_stride, std::size_t w1_s_off,
                                 const float* __restrict__ x,          // [T, L]
                                 const std::int32_t* __restrict__ exp_ids, // [T * K]
                                 float* __restrict__ h,                // [T * K, H]
                                 std::uint32_t topk) {
    __shared__ float s_x[kL];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int slot = blockIdx.y;
    const int tok = slot / topk;
    const int e = exp_ids[slot];

    const float* x_row = x + std::size_t(tok) * kL;
    for (int i = tid; i < int(kL); i += blockDim.x) {
        s_x[i] = x_row[i];
    }
    __syncthreads();

    const int j = blockIdx.x * kBlockRows + warp;
    if (j >= int(kH)) return;

    const std::uint8_t* e_base = experts_raw + std::size_t(e) * expert_stride;
    const std::uint32_t* w_row =
        reinterpret_cast<const std::uint32_t*>(e_base + std::size_t(j) * (kL / 2));
    const std::uint8_t* s_row = e_base + w1_s_off + std::size_t(j) * (kL / kG);

    float acc = 0.0F;
    // L = 1536 -> 768 bytes = 192 uint32 = 6 iterations * 32 lanes.
    // Each uint32 holds 8 nibbles all belonging to group (it * 8 + (lane >> 2)).
#pragma unroll
    for (int it = 0; it < 6; ++it) {
        const std::uint32_t w = w_row[it * 32 + lane];
        const int g = it * 8 + (lane >> 2);
        const float sc = dev_e8m0(s_row[g]);
        const int col = (it * 32 + lane) * 8;
        float part = 0.0F;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            part += dev_e2m1(w >> (n * 4)) * s_x[col + n];
        }
        acc += part * sc;
    }

    acc = warp_sum(acc);
    if (lane == 0) {
        const float r = acc <= 0.0F ? 0.0F : acc;
        h[std::size_t(slot) * kH + j] = r * r;
    }
}

// Computes y_slot[slot, r] = dot(w2[e, r, :], h[slot, :]) for r in [0, L)
__global__ void k_w2_uncompacted(const std::uint8_t* __restrict__ experts_raw,
                                 std::size_t expert_stride, std::size_t w2_w_off,
                                 std::size_t w2_s_off,
                                 const float* __restrict__ h,              // [T * K, H]
                                 const std::int32_t* __restrict__ exp_ids, // [T * K]
                                 float* __restrict__ y_slot) {             // [T * K, L]
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int slot = blockIdx.y;
    const int e = exp_ids[slot];
    const int r = blockIdx.x * kBlockRows + warp;
    if (r >= int(kL)) return;

    const std::uint8_t* e_base = experts_raw + std::size_t(e) * expert_stride;
    const std::uint32_t* w_row =
        reinterpret_cast<const std::uint32_t*>(e_base + w2_w_off + std::size_t(r) * (kH / 2));
    const std::uint8_t* s_row = e_base + w2_s_off + std::size_t(r) * (kH / kG);
    const float* h_row = h + std::size_t(slot) * kH;

    float acc = 0.0F;
    // H = 7168 -> 3584 bytes = 896 uint32 = 28 iterations * 32 lanes.
    for (int it = 0; it < 28; ++it) {
        const std::uint32_t w = w_row[it * 32 + lane];
        const int g = it * 8 + (lane >> 2);
        const float sc = dev_e8m0(s_row[g]);
        const int col = (it * 32 + lane) * 8;
        float part = 0.0F;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            part += dev_e2m1(w >> (n * 4)) * h_row[col + n];
        }
        acc += part * sc;
    }

    acc = warp_sum(acc);
    if (lane == 0) {
        y_slot[std::size_t(slot) * kL + r] = acc;
    }
}

// ============================================================================
// Compacted kernels (lossless exact E8M0)
// ============================================================================

__global__ void k_w1_compacted(CompactLayerView view,
                               const float* __restrict__ x,              // [T, L]
                               const std::int32_t* __restrict__ exp_ids, // [T * K]
                               float* __restrict__ h,                    // [T * K, H_stride]
                               std::uint32_t h_stride, std::uint32_t topk) {
    __shared__ float s_x[kL];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int slot = blockIdx.y;
    const int tok = slot / topk;
    const int e = exp_ids[slot];

    const float* x_row = x + std::size_t(tok) * kL;
    for (int i = tid; i < int(kL); i += blockDim.x) {
        s_x[i] = x_row[i];
    }
    __syncthreads();

    const ExpertMeta m = view.meta[e];
    const int k = blockIdx.x * kBlockRows + warp;
    if (k >= int(m.alive_count)) return;

    const std::uint32_t* w_row =
        reinterpret_cast<const std::uint32_t*>(view.w1_w + m.w1_w_offset + std::size_t(k) * (kL / 2));
    const std::uint8_t* s_row = view.w1_s + m.w1_s_offset + std::size_t(k) * (kL / kG);

    float acc = 0.0F;
#pragma unroll
    for (int it = 0; it < 6; ++it) {
        const std::uint32_t w = w_row[it * 32 + lane];
        const int g = it * 8 + (lane >> 2);
        const float sc = dev_e8m0(s_row[g]);
        const int col = (it * 32 + lane) * 8;
        float part = 0.0F;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            part += dev_e2m1(w >> (n * 4)) * s_x[col + n];
        }
        acc += part * sc;
    }

    acc = warp_sum(acc);
    if (lane == 0) {
        const float r = acc <= 0.0F ? 0.0F : acc;
        h[std::size_t(slot) * h_stride + k] = r * r;
    }
}

__global__ void k_w2_compacted(CompactLayerView view,
                               const float* __restrict__ h,              // [T * K, H_stride]
                               std::uint32_t h_stride,
                               const std::int32_t* __restrict__ exp_ids, // [T * K]
                               float* __restrict__ y_slot) {             // [T * K, L]
    extern __shared__ std::uint8_t smem[];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int slot = blockIdx.y;
    const int e = exp_ids[slot];

    const ExpertMeta m = view.meta[e];
    const std::uint32_t alive = m.alive_count;
    const std::uint32_t padded = m.padded_count;

    // Shared memory layout: [s_h: padded floats (4B aligned)] [s_grp: padded uint8_t]
    float* s_h = reinterpret_cast<float*>(smem);
    std::uint8_t* s_grp = smem + std::size_t(padded) * sizeof(float);

    const std::uint16_t* aidx = view.alive_idx + m.alive_offset;
    const float* h_row = h + std::size_t(slot) * h_stride;

    // Collaboratively load h_row and group index (aidx >> 5) once for all warps in block.
    for (std::uint32_t k = tid; k < alive; k += blockDim.x) {
        s_h[k] = h_row[k];
        s_grp[k] = static_cast<std::uint8_t>(aidx[k] >> 5);
    }
    for (std::uint32_t k = alive + tid; k < padded; k += blockDim.x) {
        s_h[k] = 0.0F;
        s_grp[k] = 0U;
    }
    __syncthreads();

    const int r = blockIdx.x * kBlockRowsW2Cmp + warp;
    if (r >= int(kL)) return;

    const std::uint32_t row_bytes = padded / 2;
    const std::uint8_t* w_row_bytes = view.w2_w + m.w2_w_offset + std::size_t(r) * row_bytes;
    const std::uint8_t* s_row = view.w2_s + m.w2_s_offset + std::size_t(r) * (kH / kG);

    float acc = 0.0F;
    const std::uint32_t n_u32 = padded / 8; // padded is a multiple of 32
    const std::uint32_t* w_row_u32 = reinterpret_cast<const std::uint32_t*>(w_row_bytes);

    // Branchless, LDS-cached group lookup; trailing padded elements have s_h == 0.
    for (std::uint32_t u = lane; u < n_u32; u += 32) {
        const std::uint32_t w = w_row_u32[u];
        const std::uint32_t k0 = u * 8;
        const std::uint64_t g8 = *reinterpret_cast<const std::uint64_t*>(s_grp + k0);
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const std::uint8_t g = static_cast<std::uint8_t>((g8 >> (n * 8)) & 0xFFU);
            const float sc = dev_e8m0(s_row[g]);
            acc += (dev_e2m1(w >> (n * 4)) * sc) * s_h[k0 + n];
        }
    }

    acc = warp_sum(acc);
    if (lane == 0) {
        y_slot[std::size_t(slot) * kL + r] = acc;
    }
}

__global__ void k_combine(const float* __restrict__ y_slot,        // [T * K, L]
                          const float* __restrict__ exp_weights,   // [T * K]
                          float* __restrict__ out,                 // [T, L]
                          std::uint32_t T, std::uint32_t topk) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    const int tok = blockIdx.y;
    if (r >= int(kL) || tok >= int(T)) return;
    float acc = 0.0F;
    for (std::uint32_t s = 0; s < topk; ++s) {
        const std::size_t slot = std::size_t(tok) * topk + s;
        acc += exp_weights[slot] * y_slot[slot * kL + r];
    }
    out[std::size_t(tok) * kL + r] = acc;
}

// ============================================================================
// Helpers
// ============================================================================

static std::vector<std::uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        std::fprintf(stderr, "Failed to open %s\n", path.c_str());
        std::exit(1);
    }
    const std::size_t sz = static_cast<std::size_t>(f.tellg());
    f.seekg(0, std::ios::beg);
    std::vector<std::uint8_t> buf(sz);
    if (!f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz))) {
        std::fprintf(stderr, "Failed to read %s\n", path.c_str());
        std::exit(1);
    }
    return buf;
}

struct ParityStats {
    double cos_sim = 1.0;
    double max_abs = 0.0;
    double rel_err = 0.0;
};

static ParityStats compare(const std::vector<float>& ref, const std::vector<float>& got) {
    double dot = 0.0, nr = 0.0, ng = 0.0, diff2 = 0.0, max_abs = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double a = ref[i];
        const double b = got[i];
        dot += a * b;
        nr += a * a;
        ng += b * b;
        const double d = std::abs(a - b);
        diff2 += d * d;
        if (d > max_abs) max_abs = d;
    }
    ParityStats s;
    s.cos_sim = (nr > 0.0 && ng > 0.0) ? (dot / (std::sqrt(nr) * std::sqrt(ng))) : 1.0;
    s.max_abs = max_abs;
    s.rel_err = (nr > 0.0) ? std::sqrt(diff2 / nr) : 0.0;
    return s;
}

static void run_scan_all(const std::string& model_dir) {
    Geometry g{kH, kL, kE, kG, 32};
    const double orig_layer_gib = double(g.layer_bytes_orig()) / double(1ULL << 30);
    double total_orig_gib = 0.0;
    double total_compact_gib = 0.0;
    double total_compact_exact_s2_saved_gib = 0.0;
    double total_read_s = 0.0;
    double total_compact_s = 0.0;

    std::printf("Slot | Read(s) | Compact(s) | Dead%%  | Orig GiB | Exact-s2 GiB | Saved GiB\n");
    std::printf("-----|---------|------------|--------|----------|--------------|----------\n");
    for (int i = 0; i < 16; ++i) {
        char name[512];
        std::snprintf(name, sizeof(name), "%s/moe-%02d.bin", model_dir.c_str(), i);
        auto t0 = std::chrono::steady_clock::now();
        auto raw = read_file(name);
        auto t1 = std::chrono::steady_clock::now();
        CompactLayer cl = strix::moe::ragged::compact_layer(g, raw.data());
        auto t2 = std::chrono::steady_clock::now();

        const double read_s = std::chrono::duration<double>(t1 - t0).count();
        const double comp_s = std::chrono::duration<double>(t2 - t1).count();
        const double comp_gib = double(cl.total_bytes()) / double(1ULL << 30);
        const double dead_pct =
            100.0 * (1.0 - double(cl.total_alive_neurons()) / double(std::uint64_t(kE) * kH));
        const double saved_gib = orig_layer_gib - comp_gib;

        total_orig_gib += orig_layer_gib;
        total_compact_gib += comp_gib;
        total_compact_exact_s2_saved_gib += saved_gib;
        total_read_s += read_s;
        total_compact_s += comp_s;

        std::printf("  %02d | %7.3f | %10.3f | %5.2f%% | %8.3f | %12.3f | %9.3f\n",
                    i, read_s, comp_s, dead_pct, orig_layer_gib, comp_gib, saved_gib);
        std::fflush(stdout);
    }
    std::printf("-----|---------|------------|--------|----------|--------------|----------\n");
    std::printf("ALL  | %7.3f | %10.3f |        | %8.3f | %12.3f | %9.3f\n",
                total_read_s, total_compact_s, total_orig_gib, total_compact_gib,
                total_compact_exact_s2_saved_gib);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <moe-05.bin> | --scan-all <model-dir>\n", argv[0]);
        return 1;
    }
    if (std::strcmp(argv[1], "--scan-all") == 0) {
        if (argc < 3) {
            std::fprintf(stderr, "Missing model dir\n");
            return 1;
        }
        run_scan_all(argv[2]);
        return 0;
    }

    const std::string path = argv[1];
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("Device: %s (%s), CUs=%d\n", prop.name, prop.gcnArchName, prop.multiProcessorCount);

    Geometry g32{kH, kL, kE, kG, 32};
    Geometry g1{kH, kL, kE, kG, 1};

    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::uint8_t> raw = read_file(path);
    auto t1 = std::chrono::steady_clock::now();
    if (raw.size() != g32.layer_bytes_orig()) {
        std::fprintf(stderr, "Unexpected file size: %zu vs %zu\n", raw.size(), g32.layer_bytes_orig());
        return 1;
    }

    CompactLayer cl = strix::moe::ragged::compact_layer(g32, raw.data());
    auto t2 = std::chrono::steady_clock::now();
    CompactLayer cl_nopad = strix::moe::ragged::compact_layer(g1, raw.data());
    auto t3 = std::chrono::steady_clock::now();

    const double read_s = std::chrono::duration<double>(t1 - t0).count();
    const double comp_s = std::chrono::duration<double>(t2 - t1).count();
    const double comp_np_s = std::chrono::duration<double>(t3 - t2).count();
    const double dead_pct =
        100.0 * (1.0 - double(cl.total_alive_neurons()) / double(std::uint64_t(kE) * kH));
    std::uint32_t max_alive = 0, min_alive = kH;
    for (const auto& m : cl.meta) {
        max_alive = std::max(max_alive, m.alive_count);
        min_alive = std::min(min_alive, m.alive_count);
    }
    const std::uint32_t h_stride = g32.pad_count(max_alive);

    const double orig_gib = double(raw.size()) / double(1ULL << 30);
    const double comp_gib = double(cl.total_bytes()) / double(1ULL << 30);
    const double comp_np_gib = double(cl_nopad.total_bytes()) / double(1ULL << 30);
    const double w1w_gib = double(cl.w1_w.size()) / double(1ULL << 30);
    const double w1s_gib = double(cl.w1_s.size()) / double(1ULL << 30);
    const double w2w_gib = double(cl.w2_w.size()) / double(1ULL << 30);
    const double w2s_gib = double(cl.w2_s.size()) / double(1ULL << 30);
    const double meta_gib = double(cl.total_metadata_bytes()) / double(1ULL << 30);
    const double theo_w1w2_gib = orig_gib * (1.0 - dead_pct / 100.0);

    std::printf("\n=== Compaction Summary (%s) ===\n", path.c_str());
    std::printf("Read time:        %.3f s (%.2f GiB/s)\n", read_s, orig_gib / read_s);
    std::printf("Compact (pad32):  %.3f s (%.2f GiB/s)\n", comp_s, orig_gib / comp_s);
    std::printf("Compact (no pad): %.3f s\n", comp_np_s);
    std::printf("Dead neurons:     %.2f%% (min alive=%u, max alive=%u, padded max=%u)\n",
                dead_pct, min_alive, max_alive, h_stride);
    std::printf("Original size:    %.4f GiB (%zu B)\n", orig_gib, raw.size());
    std::printf("Compacted(pad32): %.4f GiB (%.2f%% reduction, w1_w=%.3f w1_s=%.3f w2_w=%.3f w2_s=%.3f meta=%.4f)\n",
                comp_gib, 100.0 * (1.0 - comp_gib / orig_gib),
                w1w_gib, w1s_gib, w2w_gib, w2s_gib, meta_gib);
    std::printf("Compacted(nopad): %.4f GiB (%.2f%% reduction)\n",
                comp_np_gib, 100.0 * (1.0 - comp_np_gib / orig_gib));
    std::printf("Theo pure w1+w2:  %.4f GiB (%.2f%% reduction; exact-s2 delta = +%.4f GiB)\n",
                theo_w1w2_gib, dead_pct, comp_np_gib - theo_w1w2_gib);

    // Upload uncompacted & compacted buffers to GPU.
    std::uint8_t* d_raw = nullptr;
    HIP_CHECK(hipMalloc(&d_raw, raw.size()));
    HIP_CHECK(hipMemcpy(d_raw, raw.data(), raw.size(), hipMemcpyHostToDevice));

    ExpertMeta* d_meta = nullptr;
    std::uint16_t* d_aidx = nullptr;
    std::uint8_t *d_w1w = nullptr, *d_w1s = nullptr, *d_w2w = nullptr, *d_w2s = nullptr;
    HIP_CHECK(hipMalloc(&d_meta, cl.meta.size() * sizeof(ExpertMeta)));
    HIP_CHECK(hipMalloc(&d_aidx, cl.alive_idx.size() * sizeof(std::uint16_t)));
    HIP_CHECK(hipMalloc(&d_w1w, cl.w1_w.size()));
    HIP_CHECK(hipMalloc(&d_w1s, cl.w1_s.size()));
    HIP_CHECK(hipMalloc(&d_w2w, cl.w2_w.size()));
    HIP_CHECK(hipMalloc(&d_w2s, cl.w2_s.size()));
    HIP_CHECK(hipMemcpy(d_meta, cl.meta.data(), cl.meta.size() * sizeof(ExpertMeta), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_aidx, cl.alive_idx.data(), cl.alive_idx.size() * sizeof(std::uint16_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_w1w, cl.w1_w.data(), cl.w1_w.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_w1s, cl.w1_s.data(), cl.w1_s.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_w2w, cl.w2_w.data(), cl.w2_w.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_w2s, cl.w2_s.data(), cl.w2_s.size(), hipMemcpyHostToDevice));

    CompactLayerView d_view;
    d_view.geom = g32;
    d_view.meta = d_meta;
    d_view.alive_idx = d_aidx;
    d_view.w1_w = d_w1w;
    d_view.w1_s = d_w1s;
    d_view.w2_w = d_w2w;
    d_view.w2_s = d_w2s;

    const std::size_t expert_stride = g32.expert_stride_orig();
    const std::size_t w1_s_off = g32.w1_s_off_orig();
    const std::size_t w2_w_off = g32.w2_w_off_orig();
    const std::size_t w2_s_off = g32.w2_s_off_orig();

    auto bench_T = [&](std::uint32_t T, int warmup, int iters, int n_seeds) {
        const std::uint32_t slots = T * kTopK;
        float *d_x = nullptr, *d_h_ref = nullptr, *d_h_cmp = nullptr;
        float *d_ys_ref = nullptr, *d_ys_cmp = nullptr;
        float *d_out_ref = nullptr, *d_out_cmp = nullptr, *d_ew = nullptr;
        std::int32_t* d_eid = nullptr;

        HIP_CHECK(hipMalloc(&d_x, std::size_t(T) * kL * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_h_ref, std::size_t(slots) * kH * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_h_cmp, std::size_t(slots) * h_stride * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_ys_ref, std::size_t(slots) * kL * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_ys_cmp, std::size_t(slots) * kL * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_out_ref, std::size_t(T) * kL * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_out_cmp, std::size_t(T) * kL * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_ew, std::size_t(slots) * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_eid, std::size_t(slots) * sizeof(std::int32_t)));

        const dim3 blk(kBlockRows * kWarpSize);
        const dim3 blk_w2_cmp(kBlockRowsW2Cmp * kWarpSize);
        const dim3 grid_w1_ref((kH + kBlockRows - 1) / kBlockRows, slots);
        const dim3 grid_w1_cmp((h_stride + kBlockRows - 1) / kBlockRows, slots);
        const dim3 grid_w2((kL + kBlockRows - 1) / kBlockRows, slots);
        const dim3 grid_w2_cmp((kL + kBlockRowsW2Cmp - 1) / kBlockRowsW2Cmp, slots);
        const std::size_t w2_cmp_smem = std::size_t(h_stride) * (sizeof(float) + sizeof(std::uint8_t));
        const dim3 blk_comb(256);
        const dim3 grid_comb((kL + 255) / 256, T);

        double worst_cos = 1.0, worst_maxabs = 0.0, worst_rel = 0.0;
        std::vector<float> h_out_ref(std::size_t(T) * kL);
        std::vector<float> h_out_cmp(std::size_t(T) * kL);

        for (int seed = 0; seed < n_seeds; ++seed) {
            std::mt19937 rng(12345u + seed * 997u + T * 31u);
            std::normal_distribution<float> nd(0.0F, 1.0F);
            std::uniform_int_distribution<int> ed(0, int(kE) - 1);
            std::uniform_real_distribution<float> wd(0.05F, 1.0F);

            std::vector<float> h_x(std::size_t(T) * kL);
            for (auto& v : h_x) v = nd(rng);
            std::vector<std::int32_t> h_eid(slots);
            std::vector<float> h_ew(slots);
            for (std::uint32_t t = 0; t < T; ++t) {
                float wsum = 0.0F;
                for (std::uint32_t s = 0; s < kTopK; ++s) {
                    h_eid[t * kTopK + s] = ed(rng);
                    const float w = wd(rng);
                    h_ew[t * kTopK + s] = w;
                    wsum += w;
                }
                for (std::uint32_t s = 0; s < kTopK; ++s) h_ew[t * kTopK + s] /= wsum;
            }

            HIP_CHECK(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_eid, h_eid.data(), h_eid.size() * sizeof(std::int32_t), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_ew, h_ew.data(), h_ew.size() * sizeof(float), hipMemcpyHostToDevice));

            hipLaunchKernelGGL(k_w1_uncompacted, grid_w1_ref, blk, 0, 0,
                               d_raw, expert_stride, w1_s_off, d_x, d_eid, d_h_ref, kTopK);
            hipLaunchKernelGGL(k_w2_uncompacted, grid_w2, blk, 0, 0,
                               d_raw, expert_stride, w2_w_off, w2_s_off, d_h_ref, d_eid, d_ys_ref);
            hipLaunchKernelGGL(k_combine, grid_comb, blk_comb, 0, 0, d_ys_ref, d_ew, d_out_ref, T, kTopK);

            hipLaunchKernelGGL(k_w1_compacted, grid_w1_cmp, blk, 0, 0,
                               d_view, d_x, d_eid, d_h_cmp, h_stride, kTopK);
            hipLaunchKernelGGL(k_w2_compacted, grid_w2_cmp, blk_w2_cmp, w2_cmp_smem, 0,
                               d_view, d_h_cmp, h_stride, d_eid, d_ys_cmp);
            hipLaunchKernelGGL(k_combine, grid_comb, blk_comb, 0, 0, d_ys_cmp, d_ew, d_out_cmp, T, kTopK);

            HIP_CHECK(hipDeviceSynchronize());
            HIP_CHECK(hipMemcpy(h_out_ref.data(), d_out_ref, h_out_ref.size() * sizeof(float), hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(h_out_cmp.data(), d_out_cmp, h_out_cmp.size() * sizeof(float), hipMemcpyDeviceToHost));

            ParityStats ps = compare(h_out_ref, h_out_cmp);
            worst_cos = std::min(worst_cos, ps.cos_sim);
            worst_maxabs = std::max(worst_maxabs, ps.max_abs);
            worst_rel = std::max(worst_rel, ps.rel_err);
        }

        // Timing via HIP events
        hipEvent_t ev0, ev1, ev2, ev3;
        HIP_CHECK(hipEventCreate(&ev0));
        HIP_CHECK(hipEventCreate(&ev1));
        HIP_CHECK(hipEventCreate(&ev2));
        HIP_CHECK(hipEventCreate(&ev3));

        for (int i = 0; i < warmup; ++i) {
            hipLaunchKernelGGL(k_w1_uncompacted, grid_w1_ref, blk, 0, 0,
                               d_raw, expert_stride, w1_s_off, d_x, d_eid, d_h_ref, kTopK);
            hipLaunchKernelGGL(k_w2_uncompacted, grid_w2, blk, 0, 0,
                               d_raw, expert_stride, w2_w_off, w2_s_off, d_h_ref, d_eid, d_ys_ref);
            hipLaunchKernelGGL(k_combine, grid_comb, blk_comb, 0, 0, d_ys_ref, d_ew, d_out_ref, T, kTopK);

            hipLaunchKernelGGL(k_w1_compacted, grid_w1_cmp, blk, 0, 0,
                               d_view, d_x, d_eid, d_h_cmp, h_stride, kTopK);
            hipLaunchKernelGGL(k_w2_compacted, grid_w2_cmp, blk_w2_cmp, w2_cmp_smem, 0,
                               d_view, d_h_cmp, h_stride, d_eid, d_ys_cmp);
            hipLaunchKernelGGL(k_combine, grid_comb, blk_comb, 0, 0, d_ys_cmp, d_ew, d_out_cmp, T, kTopK);
        }
        HIP_CHECK(hipDeviceSynchronize());

        float ref_w1_ms = 0.0F, ref_w2_ms = 0.0F, ref_tot_ms = 0.0F;
        float cmp_w1_ms = 0.0F, cmp_w2_ms = 0.0F, cmp_tot_ms = 0.0F;
        for (int i = 0; i < iters; ++i) {
            float a = 0.0F, b = 0.0F, c = 0.0F;
            HIP_CHECK(hipEventRecord(ev0));
            hipLaunchKernelGGL(k_w1_uncompacted, grid_w1_ref, blk, 0, 0,
                               d_raw, expert_stride, w1_s_off, d_x, d_eid, d_h_ref, kTopK);
            HIP_CHECK(hipEventRecord(ev1));
            hipLaunchKernelGGL(k_w2_uncompacted, grid_w2, blk, 0, 0,
                               d_raw, expert_stride, w2_w_off, w2_s_off, d_h_ref, d_eid, d_ys_ref);
            HIP_CHECK(hipEventRecord(ev2));
            hipLaunchKernelGGL(k_combine, grid_comb, blk_comb, 0, 0, d_ys_ref, d_ew, d_out_ref, T, kTopK);
            HIP_CHECK(hipEventRecord(ev3));
            HIP_CHECK(hipEventSynchronize(ev3));
            HIP_CHECK(hipEventElapsedTime(&a, ev0, ev1));
            HIP_CHECK(hipEventElapsedTime(&b, ev1, ev2));
            HIP_CHECK(hipEventElapsedTime(&c, ev0, ev3));
            ref_w1_ms += a;
            ref_w2_ms += b;
            ref_tot_ms += c;

            HIP_CHECK(hipEventRecord(ev0));
            hipLaunchKernelGGL(k_w1_compacted, grid_w1_cmp, blk, 0, 0,
                               d_view, d_x, d_eid, d_h_cmp, h_stride, kTopK);
            HIP_CHECK(hipEventRecord(ev1));
            hipLaunchKernelGGL(k_w2_compacted, grid_w2_cmp, blk_w2_cmp, w2_cmp_smem, 0,
                               d_view, d_h_cmp, h_stride, d_eid, d_ys_cmp);
            HIP_CHECK(hipEventRecord(ev2));
            hipLaunchKernelGGL(k_combine, grid_comb, blk_comb, 0, 0, d_ys_cmp, d_ew, d_out_cmp, T, kTopK);
            HIP_CHECK(hipEventRecord(ev3));
            HIP_CHECK(hipEventSynchronize(ev3));
            HIP_CHECK(hipEventElapsedTime(&a, ev0, ev1));
            HIP_CHECK(hipEventElapsedTime(&b, ev1, ev2));
            HIP_CHECK(hipEventElapsedTime(&c, ev0, ev3));
            cmp_w1_ms += a;
            cmp_w2_ms += b;
            cmp_tot_ms += c;
        }
        ref_w1_ms /= iters;
        ref_w2_ms /= iters;
        ref_tot_ms /= iters;
        cmp_w1_ms /= iters;
        cmp_w2_ms /= iters;
        cmp_tot_ms /= iters;

        const double ref_bytes = double(slots) * double(expert_stride);
        const double avg_cmp_bytes = double(slots) * (double(cl.total_bytes()) / double(kE));
        const double ref_gbs = (ref_bytes / 1e9) / (ref_tot_ms / 1e3);
        const double cmp_gbs = (avg_cmp_bytes / 1e9) / (cmp_tot_ms / 1e3);

        std::printf("\n=== T=%u, top-k=%u (%d seeds parity, %d iters bench) ===\n", T, kTopK, n_seeds, iters);
        std::printf("Parity (worst):   cos=%.9f  maxabs=%.6e  rel_err=%.6e\n",
                    worst_cos, worst_maxabs, worst_rel);
        std::printf("Uncompacted:      w1=%.4f ms  w2=%.4f ms  total=%.4f ms  (%.1f GB/s eff)\n",
                    ref_w1_ms, ref_w2_ms, ref_tot_ms, ref_gbs);
        std::printf("Compacted:        w1=%.4f ms  w2=%.4f ms  total=%.4f ms  (%.1f GB/s eff)\n",
                    cmp_w1_ms, cmp_w2_ms, cmp_tot_ms, cmp_gbs);
        std::printf("Speedup:          w1=%.2fx     w2=%.2fx     total=%.2fx\n",
                    ref_w1_ms / cmp_w1_ms, ref_w2_ms / cmp_w2_ms, ref_tot_ms / cmp_tot_ms);

        HIP_CHECK(hipEventDestroy(ev0));
        HIP_CHECK(hipEventDestroy(ev1));
        HIP_CHECK(hipEventDestroy(ev2));
        HIP_CHECK(hipEventDestroy(ev3));
        HIP_CHECK(hipFree(d_x));
        HIP_CHECK(hipFree(d_h_ref));
        HIP_CHECK(hipFree(d_h_cmp));
        HIP_CHECK(hipFree(d_ys_ref));
        HIP_CHECK(hipFree(d_ys_cmp));
        HIP_CHECK(hipFree(d_out_ref));
        HIP_CHECK(hipFree(d_out_cmp));
        HIP_CHECK(hipFree(d_ew));
        HIP_CHECK(hipFree(d_eid));
    };

    bench_T(1, 20, 100, 5);
    bench_T(32, 10, 40, 3);

    HIP_CHECK(hipFree(d_raw));
    HIP_CHECK(hipFree(d_meta));
    HIP_CHECK(hipFree(d_aidx));
    HIP_CHECK(hipFree(d_w1w));
    HIP_CHECK(hipFree(d_w1s));
    HIP_CHECK(hipFree(d_w2w));
    HIP_CHECK(hipFree(d_w2s));
    return 0;
}
