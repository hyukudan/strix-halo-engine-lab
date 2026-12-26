// Standalone Blackwell (sm_120a) probe for:
//   1. four_lt_fp8.cuh (on-the-fly INT4 -> FP8 E4M3 scratch-stripe cuBLASLt GEMM)
//   2. gqa_fa_wide.cuh (double-buffered cp.async wide FP16 HMMA FlashAttention GQA)
//
// Build (Windows / Linux, CUDA 13.0+):
//   nvcc -O3 -std=c++20 -arch=sm_120a -Iinclude -Isrc --ptxas-options=-v \
//        tools/bench/sm120_fp8_gqa_probe.cu -lcublasLt -o sm120_fp8_gqa_probe

#include "cuda/core/arch/sm120/four_lt_fp8.cuh"
#include "cuda/core/arch/sm120/four_prefill.cuh"
#include "cuda/core/arch/sm120/gqa_fa_wide.cuh"
#include "cuda/core/arch/sm120/gqa_rows.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check_cu(cudaError_t err) {
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}

template <class T>
T* alloc_upload(const std::vector<T>& h) {
    T* d = nullptr;
    check_cu(cudaMalloc(&d, h.size() * sizeof(T)));
    check_cu(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

template <class T>
std::vector<T> download(const T* d, std::size_t n) {
    std::vector<T> h(n);
    check_cu(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

// Deterministic PRNG in [-1, 1]
struct Rng {
    std::uint64_t s = 0x9e3779b97f4a7c15ULL;
    std::uint32_t next_u32() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return static_cast<std::uint32_t>((s * 2685821657736338717ULL) >> 32);
    }
    float next_f32() {
        return (static_cast<float>(next_u32() & 0xFFFFFFU) / 8388608.0f) - 1.0f;
    }
};

// Exact FP32 reference for INT4 GEMM (supports parts=1 and parts=2).
__global__ void ref_int4_gemm_f32(const unsigned* codes, const __half* scales,
                                  const __half* offsets, const float* input,
                                  float* out, unsigned n, unsigned k,
                                  unsigned rows, unsigned parts) {
    const unsigned col = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned row = blockIdx.y;
    if (col >= n || row >= rows) return;
    const unsigned panel = k / parts;
    double acc = 0.0;
    for (unsigned p = 0; p < parts; ++p) {
        for (unsigned pk = 0; pk < panel; pk += 8) {
            const std::size_t wi = (std::size_t{p} * n + col) * panel + pk;
            const std::size_t g = wi / 256U;
            const float s = __half2float(scales[g]);
            const float off = __half2float(offsets[g]);
            const unsigned word = codes[wi / 8U];
            const float* xp = input + std::size_t{row} * k + p * panel + pk;
            for (unsigned b = 0; b < 8; ++b) {
                const unsigned nib = (word >> (4U * b)) & 15U;
                const float w = (float(nib) + off) * s;
                acc += double(w) * double(xp[b]);
            }
        }
    }
    out[std::size_t{row} * n + col] = static_cast<float>(acc);
}

struct ErrStats {
    double max_abs = 0.0;
    double rel_l2 = 0.0;
    double ref_rms = 0.0;
};

ErrStats compute_err(const std::vector<float>& ref, const std::vector<float>& got) {
    double max_abs = 0.0, diff_sq = 0.0, ref_sq = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        double d = std::fabs(double(got[i]) - double(ref[i]));
        if (d > max_abs) max_abs = d;
        diff_sq += d * d;
        ref_sq += double(ref[i]) * double(ref[i]);
    }
    ErrStats st;
    st.max_abs = max_abs;
    st.rel_l2 = std::sqrt(diff_sq / std::max(ref_sq, 1e-30));
    st.ref_rms = std::sqrt(ref_sq / std::max<std::size_t>(1, ref.size()));
    return st;
}

void verify_fp8_accuracy(unsigned n, unsigned k, unsigned rows, unsigned parts, bool fast_accum) {
    Rng rng;
    std::vector<unsigned> h_codes(std::size_t{n} * k / 8U);
    for (auto& w : h_codes) w = rng.next_u32();
    const std::size_t groups = std::size_t{n} * k / 256U;
    std::vector<__half> h_scales(groups), h_offsets(groups);
    for (std::size_t g = 0; g < groups; ++g) {
        // Realistic LLM weight scales in [0.005, 0.05] with occasional 4x channel outlier
        float s = 0.005f + 0.045f * (0.5f + 0.5f * rng.next_f32());
        if ((g % 197U) == 0U) s *= 4.0f;
        float off = -7.5f + 0.5f * rng.next_f32();
        h_scales[g] = __float2half(s);
        h_offsets[g] = __float2half(off);
    }
    std::vector<float> h_x(std::size_t{rows} * k);
    for (auto& v : h_x) v = rng.next_f32() * 1.5f;

    auto* d_codes = alloc_upload(h_codes);
    auto* d_scales = alloc_upload(h_scales);
    auto* d_offsets = alloc_upload(h_offsets);
    auto* d_x = alloc_upload(h_x);
    float* d_ref = nullptr;
    float* d_out = nullptr;
    check_cu(cudaMalloc(&d_ref, std::size_t{rows} * n * sizeof(float)));
    check_cu(cudaMalloc(&d_out, std::size_t{rows} * n * sizeof(float)));

    ref_int4_gemm_f32<<<dim3((n + 255U) / 256U, rows), 256>>>(
        d_codes, d_scales, d_offsets, d_x, d_ref, n, k, rows, parts);

    strix::cuda::core::nvfp4::sm120::FourLtFp8Rows runner(
        rows, {{n, k}}, 48ULL << 20, fast_accum);
    if (!runner.project(d_codes, d_scales, d_offsets, d_x, d_out, n, k, rows, parts, nullptr))
        throw std::runtime_error("FourLtFp8Rows::project returned false");
    check_cu(cudaDeviceSynchronize());

    auto h_ref = download(d_ref, std::size_t{rows} * n);
    auto h_out = download(d_out, std::size_t{rows} * n);
    auto err = compute_err(h_ref, h_out);
    std::printf("  [ACCURACY] N=%u K=%u R=%u parts=%u fast_accum=%d | max_abs=%.5f rel_l2=%.5f (ref_rms=%.4f)\n",
                n, k, rows, parts, int(fast_accum), err.max_abs, err.rel_l2, err.ref_rms);

    cudaFree(d_codes); cudaFree(d_scales); cudaFree(d_offsets);
    cudaFree(d_x); cudaFree(d_ref); cudaFree(d_out);
}

void bench_fp8_gemm(unsigned n, unsigned k, unsigned rows, unsigned parts,
                    std::size_t stripe_mb, bool fast_accum) {
    Rng rng;
    std::vector<unsigned> h_codes(std::size_t{n} * k / 8U);
    for (auto& w : h_codes) w = rng.next_u32();
    const std::size_t groups = std::size_t{n} * k / 256U;
    std::vector<__half> h_scales(groups, __float2half(0.02f));
    std::vector<__half> h_offsets(groups, __float2half(-7.5f));
    std::vector<float> h_x(std::size_t{rows} * k);
    for (auto& v : h_x) v = rng.next_f32();

    auto* d_codes = alloc_upload(h_codes);
    auto* d_scales = alloc_upload(h_scales);
    auto* d_offsets = alloc_upload(h_offsets);
    auto* d_x = alloc_upload(h_x);
    float* d_out = nullptr;
    __nv_bfloat16* d_bf = nullptr;
    check_cu(cudaMalloc(&d_out, std::size_t{rows} * n * sizeof(float)));
    check_cu(cudaMalloc(&d_bf, std::size_t{rows} * n * sizeof(__nv_bfloat16)));

    strix::cuda::core::nvfp4::sm120::FourLtFp8Rows runner(
        rows, {{n, k}}, stripe_mb << 20, fast_accum);

    cudaEvent_t ev0, ev1;
    check_cu(cudaEventCreate(&ev0));
    check_cu(cudaEventCreate(&ev1));

    const double flops = 2.0 * double(rows) * double(n) * double(k);
    const int warmup = 6;
    const int iters = 25;

    // 1. FourLtFp8Rows float* output (includes amax + dequant + quant_x + cuBLASLt + BF16->FP32 widen)
    for (int i = 0; i < warmup; ++i)
        runner.project(d_codes, d_scales, d_offsets, d_x, d_out, n, k, rows, parts, nullptr);
    check_cu(cudaDeviceSynchronize());
    check_cu(cudaEventRecord(ev0));
    for (int i = 0; i < iters; ++i)
        runner.project(d_codes, d_scales, d_offsets, d_x, d_out, n, k, rows, parts, nullptr);
    check_cu(cudaEventRecord(ev1));
    check_cu(cudaEventSynchronize(ev1));
    float ms_f32 = 0.0f;
    check_cu(cudaEventElapsedTime(&ms_f32, ev0, ev1));
    ms_f32 /= iters;
    double tflops_f32 = (flops / (ms_f32 * 1e-3)) * 1e-12;

    // 2. FourLtFp8Rows BF16 output (no widen)
    for (int i = 0; i < warmup; ++i)
        runner.project_bf16(d_codes, d_scales, d_offsets, d_x, d_bf, n, k, rows, parts, nullptr);
    check_cu(cudaDeviceSynchronize());
    check_cu(cudaEventRecord(ev0));
    for (int i = 0; i < iters; ++i)
        runner.project_bf16(d_codes, d_scales, d_offsets, d_x, d_bf, n, k, rows, parts, nullptr);
    check_cu(cudaEventRecord(ev1));
    check_cu(cudaEventSynchronize(ev1));
    float ms_bf16 = 0.0f;
    check_cu(cudaEventElapsedTime(&ms_bf16, ev0, ev1));
    ms_bf16 /= iters;
    double tflops_bf16 = (flops / (ms_bf16 * 1e-3)) * 1e-12;

    // 3. Baseline four_prefill<false> (INT4 -> BF16 HMMA)
    for (int i = 0; i < warmup; ++i) {
        strix::cuda::core::nvfp4::sm120::project_four<false>(
            d_codes, d_scales, d_offsets, d_x, nullptr, d_out, n, k, rows, parts, 1.0f, nullptr);
    }
    check_cu(cudaDeviceSynchronize());
    check_cu(cudaEventRecord(ev0));
    for (int i = 0; i < iters; ++i) {
        strix::cuda::core::nvfp4::sm120::project_four<false>(
            d_codes, d_scales, d_offsets, d_x, nullptr, d_out, n, k, rows, parts, 1.0f, nullptr);
    }
    check_cu(cudaEventRecord(ev1));
    check_cu(cudaEventSynchronize(ev1));
    float ms_base = 0.0f;
    check_cu(cudaEventElapsedTime(&ms_base, ev0, ev1));
    ms_base /= iters;
    double tflops_base = (flops / (ms_base * 1e-3)) * 1e-12;

    std::printf("  N=%5u K=%5u R=%4u p=%u stripe=%2zuMB fa=%d | "
                "FP8(f32): %6.3f ms (%6.1f TF) | FP8(bf16): %6.3f ms (%6.1f TF) | "
                "Base(four_prefill): %6.3f ms (%5.1f TF) | Speedup: %.2fx\n",
                n, k, rows, parts, runner.stripe_bytes_for(n, k) >> 20, int(fast_accum),
                ms_f32, tflops_f32, ms_bf16, tflops_bf16, ms_base, tflops_base, ms_base / ms_f32);

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_codes); cudaFree(d_scales); cudaFree(d_offsets);
    cudaFree(d_x); cudaFree(d_out); cudaFree(d_bf);
}

// ============================================================================
// Part B: GQA FlashAttention Wide accuracy & 8K prefill benchmark
// ============================================================================

template <unsigned GroupH, unsigned QRows, unsigned Bc>
void verify_gqa_case(const char* label, unsigned start_pos, unsigned rows,
                     unsigned window, unsigned capacity, unsigned heads, unsigned kv) {
    Rng rng;
    const std::size_t q_elems = std::size_t{rows} * heads * 128U;
    const std::size_t kv_elems = std::size_t{capacity} * kv * 256U;
    std::vector<float> h_q(q_elems), h_gate(q_elems);
    for (auto& v : h_q) v = rng.next_f32() * 0.8f;
    for (auto& v : h_gate) v = rng.next_f32() * 1.5f;
    std::vector<__half> h_cache(kv_elems);
    for (auto& v : h_cache) v = __float2half(rng.next_f32() * 0.8f);

    auto* d_q_ref = alloc_upload(h_q);
    auto* d_q_new = alloc_upload(h_q);
    auto* d_gate = alloc_upload(h_gate);
    auto* d_cache = alloc_upload(h_cache);
    unsigned* d_start = alloc_upload(std::vector<unsigned>{start_pos});

    // Exact FP32 reference: causal_rows
    strix::cuda::core::sm120::causal_rows<<<dim3(heads, (rows + 15U) / 16U), 256>>>(
        d_q_ref, d_gate, d_cache, d_start, capacity, window, heads, kv, rows);
    check_cu(strix::cuda::core::sm120::launch_gqa_fa_wide_cfg<GroupH, QRows, Bc>(
        d_q_new, d_gate, d_cache, d_start, capacity, window, heads, kv, rows, nullptr));
    check_cu(cudaDeviceSynchronize());

    auto ref = download(d_q_ref, q_elems);
    auto got = download(d_q_new, q_elems);
    auto err = compute_err(ref, got);
    std::printf("  [GQA ACC <%u,%u,%u>] %-24s start=%4u R=%3u win=%4u cap=%4u | max_abs=%.5f rel_l2=%.5f\n",
                GroupH, QRows, Bc, label, start_pos, rows, window, capacity, err.max_abs, err.rel_l2);

    cudaFree(d_q_ref); cudaFree(d_q_new); cudaFree(d_gate); cudaFree(d_cache); cudaFree(d_start);
}

// Compute exact attention FLOPs for 8K prefill (39 local window=2048 + 13 global).
double total_8k_attn_flops(unsigned seq_len, unsigned window, unsigned heads, unsigned n_local, unsigned n_global) {
    double local_pairs = 0.0, global_pairs = 0.0;
    for (unsigned pos = 0; pos < seq_len; ++pos) {
        global_pairs += double(pos + 1U);
        local_pairs += double(std::min(pos + 1U, window));
    }
    return 4.0 * 128.0 * double(heads) * (n_local * local_pairs + n_global * global_pairs);
}

template <class Launcher>
float bench_8k_gqa(const char* name, unsigned rows_per_tile, Launcher launch_fn) {
    constexpr unsigned seq_len = 8192;
    constexpr unsigned heads = 32;
    constexpr unsigned kv = 2;
    constexpr unsigned window = 2048;
    constexpr unsigned n_local = 39;
    constexpr unsigned n_global = 13;
    const unsigned local_cap = window + rows_per_tile;
    const unsigned global_cap = seq_len;
    const unsigned tiles = seq_len / rows_per_tile;

    std::vector<float> h_q(std::size_t{rows_per_tile} * heads * 128U, 0.25f);
    std::vector<float> h_gate(std::size_t{rows_per_tile} * heads * 128U, 0.5f);
    std::vector<__half> h_cache(std::size_t{global_cap} * kv * 256U, __float2half(0.25f));
    std::vector<unsigned> h_starts(tiles);
    for (unsigned t = 0; t < tiles; ++t) h_starts[t] = t * rows_per_tile;

    auto* d_q = alloc_upload(h_q);
    auto* d_gate = alloc_upload(h_gate);
    auto* d_cache = alloc_upload(h_cache);
    auto* d_starts = alloc_upload(h_starts);

    cudaEvent_t ev0, ev1;
    check_cu(cudaEventCreate(&ev0));
    check_cu(cudaEventCreate(&ev1));

    auto run_layer_set = [&](unsigned win, unsigned cap, int reps) -> float {
        // Warmup
        for (unsigned t = 0; t < tiles; ++t)
            launch_fn(d_q, d_gate, d_cache, d_starts + t, cap, win, heads, kv, rows_per_tile);
        check_cu(cudaDeviceSynchronize());
        check_cu(cudaEventRecord(ev0));
        for (int r = 0; r < reps; ++r) {
            for (unsigned t = 0; t < tiles; ++t)
                launch_fn(d_q, d_gate, d_cache, d_starts + t, cap, win, heads, kv, rows_per_tile);
        }
        check_cu(cudaEventRecord(ev1));
        check_cu(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        check_cu(cudaEventElapsedTime(&ms, ev0, ev1));
        return ms / float(reps);
    };

    float ms_1_local = run_layer_set(window, local_cap, 5);
    float ms_1_global = run_layer_set(0U, global_cap, 5);
    float total_ms = n_local * ms_1_local + n_global * ms_1_global;
    double flops = total_8k_attn_flops(seq_len, window, heads, n_local, n_global);
    double tflops = (flops / (total_ms * 1e-3)) * 1e-12;

    std::printf("  %-26s R=%4u | 1xLocal: %6.3f ms | 1xGlobal: %6.3f ms | "
                "52-Layer 8K: %7.2f ms (%6.1f TF)\n",
                name, rows_per_tile, ms_1_local, ms_1_global, total_ms, tflops);

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_q); cudaFree(d_gate); cudaFree(d_cache); cudaFree(d_starts);
    return total_ms;
}

}  // namespace

int main() try {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int count = 0;
    check_cu(cudaGetDeviceCount(&count));
    int dev = 0;
    cudaDeviceProp prop{};
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp p{};
        check_cu(cudaGetDeviceProperties(&p, i));
        if (p.major >= 12) {
            dev = i;
            prop = p;
            break;
        }
        if (i == 0) prop = p;
    }
    check_cu(cudaSetDevice(dev));
    std::printf("Device [%d/%d]: %s (SM %d.%d, %d SMs, %.1f GiB, L2 %.1f MiB)\n\n",
                dev, count, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                double(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0),
                double(prop.l2CacheSize) / (1024.0 * 1024.0));

    std::printf("=== PART A: FourLtFp8Rows (INT4 -> FP8 E4M3 Scratch Stripe + cuBLASLt) ===\n");
    verify_fp8_accuracy(6656, 6656, 256, 1, false);
    verify_fp8_accuracy(6656, 19968, 256, 2, false);
    verify_fp8_accuracy(19968, 6656, 256, 1, false);
    verify_fp8_accuracy(6656, 6656, 256, 1, true);
    std::printf("\n");

    const std::pair<unsigned, unsigned> shapes[] = {
        {65536, 6656},
        {19968, 6656},
        {6656, 19968},
        {6656, 6656},
    };
    const unsigned shape_parts[] = {1, 1, 2, 1};
    const unsigned row_counts[] = {256, 512, 1024};

    for (unsigned r : row_counts) {
        std::printf("--- R = %u (stripe=64MB, autotune=1) ---\n", r);
        for (int s = 0; s < 4; ++s) {
            bench_fp8_gemm(shapes[s].first, shapes[s].second, r, shape_parts[s], 64, false);
        }
    }
    std::printf("\n--- Stripe & fast_accum sweep (R=1024, N=65536, K=6656) ---\n");
    bench_fp8_gemm(65536, 6656, 1024, 1, 48, false);
    bench_fp8_gemm(65536, 6656, 1024, 1, 64, false);
    bench_fp8_gemm(65536, 6656, 1024, 1, 96, false);
    bench_fp8_gemm(65536, 6656, 1024, 1, 128, false);
    bench_fp8_gemm(65536, 6656, 1024, 1, 96, true);

    std::printf("\n--- Stage breakdown (R=1024, N=65536, K=6656, stripe=96MB) ---\n");
    {
        const unsigned n = 65536, k = 6656;
        std::vector<unsigned> h_codes(std::size_t{n} * k / 8U, 0x12345678U);
        std::vector<__half> h_scales(std::size_t{n} * k / 256U, __float2half(0.02f));
        std::vector<__half> h_offsets(std::size_t{n} * k / 256U, __float2half(-7.5f));
        auto* d_codes = alloc_upload(h_codes);
        auto* d_scales = alloc_upload(h_scales);
        auto* d_offsets = alloc_upload(h_offsets);
        uint4* d_fp8 = nullptr;
        check_cu(cudaMalloc(&d_fp8, 96ULL << 20));
        strix::cuda::core::nvfp4::sm120::fp8_detail::AmaxState* d_st = nullptr;
        check_cu(cudaMalloc(&d_st, sizeof(*d_st)));
        check_cu(cudaMemset(d_st, 0, sizeof(*d_st)));
        cudaEvent_t e0, e1;
        check_cu(cudaEventCreate(&e0));
        check_cu(cudaEventCreate(&e1));
        const unsigned n_stripe = 13184; // ~87.7 MB (5 stripes for 65536)
        auto run_deq = [&]() {
            for (unsigned n0 = 0; n0 < n; n0 += n_stripe) {
                unsigned nc = std::min(n_stripe, n - n0);
                unsigned kg = k / 256U;
                strix::cuda::core::nvfp4::sm120::fp8_detail::reduce_int4_stripe_amax<<<128, 256>>>(
                    d_scales, d_offsets, n, n0, nc, kg, 1U, d_st);
                unsigned th = nc * (k >> 5U);
                strix::cuda::core::nvfp4::sm120::fp8_detail::dequant_int4_to_fp8_stripe<1U><<<(th + 255U) / 256U, 256>>>(
                    d_codes, d_scales, d_offsets, d_fp8, d_st, n, n0, nc, k);
            }
        };
        for (int i = 0; i < 5; ++i) run_deq();
        check_cu(cudaDeviceSynchronize());
        check_cu(cudaEventRecord(e0));
        for (int i = 0; i < 25; ++i) run_deq();
        check_cu(cudaEventRecord(e1));
        check_cu(cudaEventSynchronize(e1));
        float ms_deq = 0.0f;
        check_cu(cudaEventElapsedTime(&ms_deq, e0, e1));
        ms_deq /= 25.0f;
        double bw_gbs = (double(n) * k * 1.5) / (ms_deq * 1e-3) * 1e-9; // 0.5B read + 1B write
        std::printf("  dequant_only (65536x6656): %.3f ms (eff %.0f GB/s)\n", ms_deq, bw_gbs);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(d_codes); cudaFree(d_scales); cudaFree(d_offsets); cudaFree(d_fp8); cudaFree(d_st);
    }

    std::printf("\n=== PART B: gqa_fa_wide.cuh (Double-Buffered cp.async FP16 HMMA GQA) ===\n");
    verify_gqa_case<4, 16, 64>("global_causal", 512, 512, 0, 8192, 32, 2);
    verify_gqa_case<4, 16, 64>("local_ring_wrap", 2304, 512, 2048, 2560, 32, 2);
    verify_gqa_case<4, 16, 64>("local_tail_80", 2400, 80, 2048, 2560, 32, 2);
    verify_gqa_case<2, 32, 64>("local_ring_wrap_2x32", 2304, 512, 2048, 2560, 32, 2);
    verify_gqa_case<4, 32, 64>("local_ring_wrap_4x32", 2304, 512, 2048, 2560, 32, 2);
    verify_gqa_case<8, 16, 64>("local_ring_wrap_8x16", 2304, 512, 2048, 2560, 32, 2);
    verify_gqa_case<4, 16, 32>("local_ring_wrap_Bc32", 2304, 512, 2048, 2560, 32, 2);
    std::printf("\n");

    for (unsigned r : {512U, 1024U}) {
        std::printf("--- Synthetic 8K Prefill (39 local w=2048 + 13 global, R=%u) ---\n", r);
        float base_ms = bench_8k_gqa("baseline tensor_attention", r,
            [](float* q, const float* g, const __half* c, const unsigned* st,
               unsigned cap, unsigned win, unsigned h, unsigned kv, unsigned rows) {
                strix::cuda::core::sm120::tensor_attention<<<dim3(h, (rows + 63U) / 64U), 128>>>(
                    q, g, c, st, cap, win, h, kv, rows);
            });
        auto test_cfg = [&]<unsigned GH, unsigned QR, unsigned BC>(const char* label) {
            float ms = bench_8k_gqa(label, r,
                [](float* q, const float* g, const __half* c, const unsigned* st,
                   unsigned cap, unsigned win, unsigned h, unsigned kv, unsigned rows) {
                    check_cu(strix::cuda::core::sm120::launch_gqa_fa_wide_cfg<GH, QR, BC>(
                        q, g, c, st, cap, win, h, kv, rows, nullptr));
                });
            std::printf("    -> Speedup vs tensor_attention: %.2fx (%.2f ms -> %.2f ms)\n",
                        base_ms / ms, base_ms, ms);
        };
        test_cfg.template operator()<1, 64, 64>("gqa_fa_wide <1,64,64>");
        test_cfg.template operator()<2, 32, 64>("gqa_fa_wide <2,32,64>");
        test_cfg.template operator()<4, 16, 64>("gqa_fa_wide <4,16,64>");
        test_cfg.template operator()<4, 32, 64>("gqa_fa_wide <4,32,64>");
        test_cfg.template operator()<8, 16, 64>("gqa_fa_wide <8,16,64>");
        test_cfg.template operator()<4, 16, 32>("gqa_fa_wide <4,16,32>");
        test_cfg.template operator()<8, 16, 32>("gqa_fa_wide <8,16,32>");
        std::printf("\n");
    }

    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FATAL: %s\n", e.what());
    return 1;
}
