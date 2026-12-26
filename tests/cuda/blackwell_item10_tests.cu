// Blackwell sm_120a Item #10 exactness tests and isolated (< 256 MiB VRAM) microbenchmarks:
//   1. moe_mxfp4: enqueue_mxfp4_ptrs / enqueue_mxfp4_stage / enqueue_mxfp4_subset / enqueue_mxfp4 bit-exact parity
//   2. GGUF K-quant (Q8_0, Q4_K, Q5_K, Q6_K) -> NVFP4 & planar MXFP8 GPU repack == host oracles bit-for-bit + nonfinite check
//   3. Packed Int4G16 / NVFP4 KV decode microbench (exactness also verified by strix-cuda-kv-nvfp4-decode-test)
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "strix/cuda/core/nvfp4_a8.hpp"
#include "strix/cuda/core/nvfp4_a8_cuda.hpp"
#include "strix/cuda/moe_mxfp4.hpp"
#include "strix/cuda_core/attention.hpp"
#include "strix/weight/formats/scalar_float.hpp"

namespace a8 = strix::cuda::core::nvfp4_a8;
namespace cc = strix::cuda_core;
namespace mx = strix::cuda::core;
namespace sf = strix::weight::scalar_float;

namespace {

int g_failures = 0;

#define CHECK(cond, ...)                                                                         \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            ++g_failures;                                                                        \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                            \
            std::fprintf(stderr, __VA_ARGS__);                                                   \
            std::fprintf(stderr, "\n");                                                          \
        }                                                                                        \
    } while (0)

void ck(cudaError_t err, const char* what) {
    if (err != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
}

template <class T>
struct DevBuf {
    T* ptr = nullptr;
    std::size_t count = 0;
    DevBuf() = default;
    explicit DevBuf(std::size_t n) : count(n) {
        if (n) ck(cudaMalloc(&ptr, n * sizeof(T)), "cudaMalloc");
    }
    ~DevBuf() {
        if (ptr) cudaFree(ptr);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    void upload(const std::vector<T>& h) {
        ck(cudaMemcpy(ptr, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "H2D");
    }
    std::vector<T> download(std::size_t n) const {
        std::vector<T> h(n);
        ck(cudaMemcpy(h.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost), "D2H");
        return h;
    }
};

std::uint16_t half_bits(float f) {
    if (f == 0.0F) return 0U;
    int e = 0;
    const float m = std::frexp(std::fabs(f), &e);
    const std::uint32_t man = static_cast<std::uint32_t>(std::lround((m * 2.0F - 1.0F) * 1024.0F));
    const std::uint16_t bits = static_cast<std::uint16_t>(((e - 1 + 15) << 10) | (man & 1023U));
    return f < 0.0F ? static_cast<std::uint16_t>(bits | 0x8000U) : bits;
}

std::vector<std::uint8_t> make_ggml_tensor(std::uint32_t ggml_type, std::uint32_t n, std::uint32_t k,
                                           std::mt19937& rng, bool inject_nan = false) {
    const std::uint32_t blk_elems = (ggml_type == 8U) ? 32U : 256U;
    const std::uint32_t blk_bytes = (ggml_type == 8U) ? 34U : (ggml_type == 12U) ? 144U : (ggml_type == 13U) ? 176U : 210U;
    const std::size_t blocks = std::size_t{n} * (k / blk_elems);
    std::vector<std::uint8_t> buf(blocks * blk_bytes, 0U);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> scale_dist(2e-4F, 4e-2F);
    for (std::size_t b = 0; b < blocks; ++b) {
        std::uint8_t* p = buf.data() + b * blk_bytes;
        const bool zero_blk = (b % 37U == 5U);
        if (ggml_type == 8U) {
            const std::uint16_t h = zero_blk ? 0U : half_bits((b % 19U == 0U ? -1.0F : 1.0F) * scale_dist(rng));
            std::memcpy(p, &h, 2);
            for (std::uint32_t j = 2; j < 34U; ++j) p[j] = static_cast<std::uint8_t>(byte_dist(rng));
        } else if (ggml_type == 12U || ggml_type == 13U) {
            const std::uint16_t hd = zero_blk ? 0U : half_bits(scale_dist(rng));
            const std::uint16_t hm = zero_blk ? 0U : half_bits(scale_dist(rng) * 0.5F);
            std::memcpy(p, &hd, 2);
            std::memcpy(p + 2, &hm, 2);
            for (std::uint32_t j = 4; j < blk_bytes; ++j) p[j] = static_cast<std::uint8_t>(byte_dist(rng));
        } else {
            // Q6_K: 210 bytes, fp16 d at offset 208
            for (std::uint32_t j = 0; j < 208U; ++j) p[j] = static_cast<std::uint8_t>(byte_dist(rng));
            const std::uint16_t hd = zero_blk ? 0U : half_bits(scale_dist(rng));
            std::memcpy(p + 208, &hd, 2);
        }
    }
    if (inject_nan && blocks > 0) {
        const std::uint16_t qnan = 0x7E00U;
        const std::size_t off = (ggml_type == 14U) ? 208U : 0U;
        std::memcpy(buf.data() + (blocks / 2U) * blk_bytes + off, &qnan, 2);
    }
    return buf;
}

void test_kquant_repack_exactness(std::mt19937& rng) {
    struct Case {
        std::uint32_t type;
        const char* name;
    };
    const Case cases[] = {{8U, "Q8_0"}, {12U, "Q4_K"}, {13U, "Q5_K"}, {14U, "Q6_K"}};
    constexpr std::uint32_t n = 96U, k = 1024U;
    DevBuf<float> scratch(1);

    for (const auto& c : cases) {
        const auto raw = make_ggml_tensor(c.type, n, k, rng, false);
        DevBuf<std::uint8_t> d_src(raw.size());
        d_src.upload(raw);

        // (1) NVFP4 repack bit-exactness vs host oracle
        std::vector<std::uint8_t> h_codes(std::size_t{n} * (k / 2U));
        std::vector<std::uint8_t> h_scales(std::size_t{n} * (k / 16U));
        float h_ts = 0.0F;
        a8::reference_convert_ggml_nvfp4(c.type, raw.data(), n, k, h_codes.data(), h_scales.data(), &h_ts);

        DevBuf<std::uint8_t> d_codes(h_codes.size()), d_scales(h_scales.size());
        a8::Image img{};
        img.codes = d_codes.ptr;
        img.scales = d_scales.ptr;
        ck(a8::convert_ggml_nvfp4(c.type, d_src.ptr, n, k, img, scratch.ptr, nullptr), "convert_ggml_nvfp4");
        ck(cudaDeviceSynchronize(), "sync nvfp4");
        const auto g_codes = d_codes.download(h_codes.size());
        const auto g_scales = d_scales.download(h_scales.size());
        CHECK(std::memcmp(&h_ts, &img.tensor_scale, 4) == 0, "%s NVFP4 tensor_scale mismatch (%g vs %g)", c.name, h_ts,
              img.tensor_scale);
        std::size_t bad_c = 0, bad_s = 0;
        for (std::size_t i = 0; i < h_codes.size(); ++i) bad_c += (g_codes[i] != h_codes[i]);
        for (std::size_t i = 0; i < h_scales.size(); ++i) bad_s += (g_scales[i] != h_scales[i]);
        CHECK(bad_c == 0 && bad_s == 0, "%s NVFP4 repack mismatch: %zu codes, %zu scales differ", c.name, bad_c, bad_s);

        // (2) Planar MXFP8 repack bit-exactness vs host oracle
        std::vector<std::uint8_t> hm_codes(std::size_t{n} * k);
        std::vector<std::uint8_t> hm_scales(std::size_t{n} * (k / 32U));
        a8::reference_convert_ggml_mxfp8(c.type, raw.data(), n, k, hm_codes.data(), hm_scales.data());

        DevBuf<std::uint8_t> dm_codes(hm_codes.size()), dm_scales(hm_scales.size());
        a8::Mxfp8Image mimg{};
        mimg.codes = dm_codes.ptr;
        mimg.scales = dm_scales.ptr;
        ck(a8::convert_ggml_mxfp8(c.type, d_src.ptr, n, k, mimg, nullptr), "convert_ggml_mxfp8");
        ck(cudaDeviceSynchronize(), "sync mxfp8");
        const auto gm_codes = dm_codes.download(hm_codes.size());
        const auto gm_scales = dm_scales.download(hm_scales.size());
        std::size_t bad_mc = 0, bad_ms = 0;
        for (std::size_t i = 0; i < hm_codes.size(); ++i) bad_mc += (gm_codes[i] != hm_codes[i]);
        for (std::size_t i = 0; i < hm_scales.size(); ++i) bad_ms += (gm_scales[i] != hm_scales[i]);
        CHECK(bad_mc == 0 && bad_ms == 0, "%s MXFP8 repack mismatch: %zu codes, %zu scales differ", c.name, bad_mc, bad_ms);

        // (3) Nonfinite rejection test (both NVFP4 & MXFP8 must throw std::invalid_argument)
        const auto nan_raw = make_ggml_tensor(c.type, 4U, 256U, rng, true);
        DevBuf<std::uint8_t> d_nan(nan_raw.size());
        d_nan.upload(nan_raw);
        bool caught_nvfp4 = false, caught_mxfp8 = false;
        try {
            a8::Image nimg{d_codes.ptr, d_scales.ptr, 1.0F, 0, 0};
            ck(a8::convert_ggml_nvfp4(c.type, d_nan.ptr, 4U, 256U, nimg, scratch.ptr, nullptr), "nan nvfp4");
        } catch (const std::invalid_argument&) {
            caught_nvfp4 = true;
        }
        try {
            a8::Mxfp8Image nmimg{dm_codes.ptr, dm_scales.ptr, 0, 0};
            ck(a8::convert_ggml_mxfp8(c.type, d_nan.ptr, 4U, 256U, nmimg, nullptr), "nan mxfp8");
        } catch (const std::invalid_argument&) {
            caught_mxfp8 = true;
        }
        CHECK(caught_nvfp4 && caught_mxfp8, "%s nonfinite rejection failed (nvfp4=%d mxfp8=%d)", c.name, caught_nvfp4,
              caught_mxfp8);
        std::printf("[kquant-repack] %s %ux%u: NVFP4=0-bit-diff, MXFP8=0-bit-diff, nonfinite-reject=OK\n", c.name, n, k);
    }
}

void test_moe_mxfp4_ptrs_and_stage_parity(std::mt19937& rng) {
    constexpr unsigned H = 512U, I = 256U, S = H * I, B = 3U * S / 2U + 3U * S / 32U, E = 4U;
    std::vector<std::uint8_t> h_arena(std::size_t{E} * B);
    for (unsigned e = 0; e < E; ++e) {
        for (unsigned i = 0; i < B; ++i)
            h_arena[std::size_t{e} * B + i] = static_cast<std::uint8_t>(i < 3U * S / 2U ? (rng() & 255U) : (120U + (rng() & 3U)));
    }
    DevBuf<std::uint8_t> d_arena(h_arena.size());
    d_arena.upload(h_arena);
    std::vector<const std::uint8_t*> h_ptrs(E);
    for (unsigned e = 0; e < E; ++e) h_ptrs[e] = d_arena.ptr + std::size_t{e} * B;
    DevBuf<const std::uint8_t*> d_ptrs(E);
    d_ptrs.upload(h_ptrs);

    for (unsigned R : {1U, 4U, 8U, 12U, 20U}) {
        constexpr unsigned K = 2U;
        const unsigned entries = R * K;
        std::vector<float> h_x(std::size_t{R} * H);
        for (float& v : h_x) v = (static_cast<int>(rng() % 201) - 100) * 0.03F;
        DevBuf<float> d_x(h_x.size()), d_act(std::size_t{entries} * I), d_raw(std::size_t{entries} * H);
        d_x.upload(h_x);

        // Route all R rows to experts 0 and 1 (so group 0 and group 1 each get R entries, testing Tiles=1, 2, 4).
        std::vector<unsigned> meta(6U + 2U * entries, 0U);
        meta[0] = 0U;
        meta[1] = 1U;
        meta[2] = 0U;
        meta[3] = R;
        meta[4] = entries;
        meta[5] = 2U;
        for (unsigned i = 0; i < R; ++i) {
            meta[6U + i] = i;
            meta[6U + R + i] = i;
            meta[6U + entries + i] = 2U * i;
            meta[6U + entries + R + i] = 2U * i + 1U;
        }
        DevBuf<unsigned> d_meta(meta.size());
        d_meta.upload(meta);
        DevBuf<std::uint8_t> d_packed(mx::mxfp4_prompt_bytes(R, H, entries, I));

        mx::Mxfp4Routes v{d_arena.ptr, d_meta.ptr, d_meta.ptr + 2, d_meta.ptr + 6, d_meta.ptr + 6 + entries, d_meta.ptr + 5,
                          d_x.ptr, d_act.ptr, d_raw.ptr, H, I, 2U, 10.0F, nullptr, 0U, d_packed.ptr, R, entries};

        // Reference: packed decode_input_ready enqueue_mxfp4
        ck(cudaMemset(d_act.ptr, 0xFF, d_act.count * sizeof(float)), "memset act");
        ck(cudaMemset(d_raw.ptr, 0xFF, d_raw.count * sizeof(float)), "memset raw");
        ck(mx::pack_mxfp4_decode_input(v, nullptr), "pack_mxfp4_decode_input");
        v.decode_input_ready = true;
        ck(mx::enqueue_mxfp4(v, nullptr, true), "enqueue_mxfp4 decode_packed");
        ck(cudaDeviceSynchronize(), "sync ref");
        const auto ref_act = d_act.download(d_act.count);
        const auto ref_raw = d_raw.download(d_raw.count);

        // Check enqueue_mxfp4_ptrs (unpacked inline quantize + vectorized multi-tile)
        mx::Mxfp4Routes vp = v;
        vp.decode_input_ready = false;
        vp.packed_x = nullptr;
        ck(cudaMemset(d_act.ptr, 0xFF, d_act.count * sizeof(float)), "memset act ptrs");
        ck(cudaMemset(d_raw.ptr, 0xFF, d_raw.count * sizeof(float)), "memset raw ptrs");
        ck(mx::enqueue_mxfp4_ptrs(vp, d_ptrs.ptr, E, nullptr, nullptr, true), "enqueue_mxfp4_ptrs inline");
        ck(cudaDeviceSynchronize(), "sync ptrs inline");
        const auto ptrs_act = d_act.download(d_act.count);
        const auto ptrs_raw = d_raw.download(d_raw.count);
        CHECK(std::memcmp(ptrs_act.data(), ref_act.data(), ref_act.size() * sizeof(float)) == 0 &&
                  std::memcmp(ptrs_raw.data(), ref_raw.data(), ref_raw.size() * sizeof(float)) == 0,
              "R=%u enqueue_mxfp4_ptrs (inline) differs from enqueue_mxfp4", R);

        // Check enqueue_mxfp4_ptrs (decode_input_ready packed)
        ck(cudaMemset(d_act.ptr, 0xFF, d_act.count * sizeof(float)), "memset act ptrs packed");
        ck(cudaMemset(d_raw.ptr, 0xFF, d_raw.count * sizeof(float)), "memset raw ptrs packed");
        ck(mx::enqueue_mxfp4_ptrs(v, d_ptrs.ptr, E, nullptr, nullptr, true), "enqueue_mxfp4_ptrs packed");
        ck(cudaDeviceSynchronize(), "sync ptrs packed");
        const auto ptrsp_act = d_act.download(d_act.count);
        const auto ptrsp_raw = d_raw.download(d_raw.count);
        CHECK(std::memcmp(ptrsp_act.data(), ref_act.data(), ref_act.size() * sizeof(float)) == 0 &&
                  std::memcmp(ptrsp_raw.data(), ref_raw.data(), ref_raw.size() * sizeof(float)) == 0,
              "R=%u enqueue_mxfp4_ptrs (packed) differs from enqueue_mxfp4", R);

        // Check enqueue_mxfp4_subset
        mx::Mxfp4Subset sub{};
        static_cast<mx::Mxfp4Routes&>(sub) = v;
        sub.groups = 2U;
        sub.index[0] = 0U;
        sub.index[1] = 1U;
        ck(cudaMemset(d_act.ptr, 0xFF, d_act.count * sizeof(float)), "memset act subset");
        ck(cudaMemset(d_raw.ptr, 0xFF, d_raw.count * sizeof(float)), "memset raw subset");
        ck(mx::enqueue_mxfp4_subset(sub, nullptr), "enqueue_mxfp4_subset");
        ck(cudaDeviceSynchronize(), "sync subset");
        const auto sub_act = d_act.download(d_act.count);
        const auto sub_raw = d_raw.download(d_raw.count);
        CHECK(std::memcmp(sub_act.data(), ref_act.data(), ref_act.size() * sizeof(float)) == 0 &&
                  std::memcmp(sub_raw.data(), ref_raw.data(), ref_raw.size() * sizeof(float)) == 0,
              "R=%u enqueue_mxfp4_subset differs from enqueue_mxfp4", R);

        // Check enqueue_mxfp4_stage (direct single-expert stage)
        ck(cudaMemset(d_act.ptr, 0xFF, d_act.count * sizeof(float)), "memset act stage");
        ck(cudaMemset(d_raw.ptr, 0xFF, d_raw.count * sizeof(float)), "memset raw stage");
        for (unsigned g = 0; g < 2U; ++g) {
            mx::Mxfp4Routes vs = vp;
            vs.groups = 1U;
            vs.first = g;
            vs.arena = d_arena.ptr + std::size_t{g} * B;
            ck(mx::enqueue_mxfp4_stage(vs, nullptr, true, true), "enqueue_mxfp4_stage gate");
            ck(mx::enqueue_mxfp4_stage(vs, nullptr, true, false), "enqueue_mxfp4_stage down");
        }
        ck(cudaDeviceSynchronize(), "sync stage");
        const auto stg_act = d_act.download(d_act.count);
        const auto stg_raw = d_raw.download(d_raw.count);
        CHECK(std::memcmp(stg_act.data(), ref_act.data(), ref_act.size() * sizeof(float)) == 0 &&
                  std::memcmp(stg_raw.data(), ref_raw.data(), ref_raw.size() * sizeof(float)) == 0,
              "R=%u enqueue_mxfp4_stage differs from enqueue_mxfp4", R);

        // Check enqueue_mxfp4_stage (device-resolved single-expert stage, direct=false)
        ck(cudaMemset(d_act.ptr, 0xFF, d_act.count * sizeof(float)), "memset act stage indirect");
        ck(cudaMemset(d_raw.ptr, 0xFF, d_raw.count * sizeof(float)), "memset raw stage indirect");
        for (unsigned g = 0; g < 2U; ++g) {
            mx::Mxfp4Routes vs = vp;
            vs.groups = 1U;
            vs.first = g;
            ck(mx::enqueue_mxfp4_stage(vs, nullptr, true, true, false), "enqueue_mxfp4_stage indirect gate");
            ck(mx::enqueue_mxfp4_stage(vs, nullptr, true, false, false), "enqueue_mxfp4_stage indirect down");
        }
        ck(cudaDeviceSynchronize(), "sync stage indirect");
        const auto istg_act = d_act.download(d_act.count);
        const auto istg_raw = d_raw.download(d_raw.count);
        CHECK(std::memcmp(istg_act.data(), ref_act.data(), ref_act.size() * sizeof(float)) == 0 &&
                  std::memcmp(istg_raw.data(), ref_raw.data(), ref_raw.size() * sizeof(float)) == 0,
              "R=%u enqueue_mxfp4_stage(direct=false) differs from enqueue_mxfp4", R);
    }
    std::printf("[moe-mxfp4] ptrs(inline/packed) == subset == stage(direct/indirect) == decode_packed: 0-bit-diff (R=1..20)\n");
}

void bench_all(std::mt19937& rng) {
    cudaEvent_t t0{}, t1{};
    ck(cudaEventCreate(&t0), "ev0");
    ck(cudaEventCreate(&t1), "ev1");

    // 1. moe_mxfp4 microbench (< 160 MiB VRAM: H=4096, I=1536, N=16 experts = 153 MiB)
    {
        constexpr unsigned H = 4096U, I = 1536U, S = H * I, B = 3U * S / 2U + 3U * S / 32U, N = 16U, K = 6U;
        std::vector<std::uint8_t> h_one(B);
        for (unsigned i = 0; i < B; ++i)
            h_one[i] = static_cast<std::uint8_t>(i < 3U * S / 2U ? (rng() & 255U) : (120U + (rng() & 3U)));
        DevBuf<std::uint8_t> d_arena(std::size_t{N} * B);
        for (unsigned e = 0; e < N; ++e)
            ck(cudaMemcpy(d_arena.ptr + std::size_t{e} * B, h_one.data(), B, cudaMemcpyHostToDevice), "upload e");
        std::vector<const std::uint8_t*> h_ptrs(N);
        for (unsigned e = 0; e < N; ++e) h_ptrs[e] = d_arena.ptr + std::size_t{e} * B;
        DevBuf<const std::uint8_t*> d_ptrs(N);
        d_ptrs.upload(h_ptrs);
        std::vector<float> h_x(16U * H);
        for (float& v : h_x) v = (static_cast<int>(rng() % 201) - 100) * 0.01F;
        DevBuf<float> d_x(h_x.size()), d_act(16U * K * I), d_raw(16U * K * H);
        d_x.upload(h_x);
        DevBuf<std::uint8_t> d_packed(mx::mxfp4_prompt_bytes(16U, H, 16U * K, I));
        DevBuf<unsigned> d_meta(512U);

        for (unsigned R : {1U, 4U, 8U, 16U}) {
            const unsigned n_grp = std::min(N, K * R);
            std::vector<unsigned> meta(512U, 0U);
            unsigned pos = 0U;
            for (unsigned e = 0; e < n_grp; ++e) {
                const unsigned first = pos;
                for (unsigned i = 0; i < R * K; ++i) {
                    const unsigned id = (i % K == 0) ? 0U : (1U + ((i / K) * (K - 1U) + (i % K) - 1U) % (n_grp - 1U));
                    if (id != e) continue;
                    meta[80U + pos] = i / K;
                    meta[240U + pos++] = i;
                }
                if (first != pos) {
                    const unsigned g = meta[480U]++;
                    meta[g] = e;
                    meta[32U + g] = first;
                    meta[33U + g] = pos;
                }
            }
            const unsigned groups = meta[480U];
            d_meta.upload(meta);
            mx::Mxfp4Routes v{d_arena.ptr, d_meta.ptr, d_meta.ptr + 32, d_meta.ptr + 80, d_meta.ptr + 240, d_meta.ptr + 480,
                              d_x.ptr, d_act.ptr, d_raw.ptr, H, I, groups, 10.0F, nullptr, 0U, d_packed.ptr, R, R * K};
            // Warmup & time enqueue_mxfp4_ptrs (inline quantize — DS41 zero-sync CUDA Graph call!)
            mx::Mxfp4Routes vp = v;
            vp.packed_x = nullptr;
            vp.decode_input_ready = false;
            for (int w = 0; w < 5; ++w) ck(mx::enqueue_mxfp4_ptrs(vp, d_ptrs.ptr, N, nullptr, nullptr, true), "warm ptrs");
            ck(cudaDeviceSynchronize(), "warm sync");
            constexpr int iters = 40;
            ck(cudaEventRecord(t0), "rec0");
            for (int it = 0; it < iters; ++it)
                ck(mx::enqueue_mxfp4_ptrs(vp, d_ptrs.ptr, N, nullptr, nullptr, true), "bench ptrs");
            ck(cudaEventRecord(t1), "rec1");
            ck(cudaEventSynchronize(t1), "sync1");
            float ms_ptrs = 0.0F;
            ck(cudaEventElapsedTime(&ms_ptrs, t0, t1), "elapsed");
            ms_ptrs /= iters;

            // Time enqueue_mxfp4_subset
            mx::Mxfp4Subset sub{};
            static_cast<mx::Mxfp4Routes&>(sub) = v;
            sub.decode_input_ready = true;
            sub.groups = groups;
            for (unsigned g = 0; g < groups; ++g) sub.index[g] = static_cast<unsigned char>(g);
            for (int w = 0; w < 5; ++w) {
                ck(mx::pack_mxfp4_decode_input(v, nullptr), "warm pack");
                ck(mx::enqueue_mxfp4_subset(sub, nullptr), "warm sub");
            }
            ck(cudaDeviceSynchronize(), "warm sync sub");
            ck(cudaEventRecord(t0), "rec0s");
            for (int it = 0; it < iters; ++it) {
                ck(mx::pack_mxfp4_decode_input(v, nullptr), "bench pack");
                ck(mx::enqueue_mxfp4_subset(sub, nullptr), "bench sub");
            }
            ck(cudaEventRecord(t1), "rec1s");
            ck(cudaEventSynchronize(t1), "sync1s");
            float ms_sub = 0.0F;
            ck(cudaEventElapsedTime(&ms_sub, t0, t1), "elapsed sub");
            ms_sub /= iters;

            const double bytes = double(groups) * double(B);
            std::printf("[bench moe_mxfp4] H=%u I=%u R=%2u grp=%2u | ptrs=%.4f ms (%.1f GB/s) | subset=%.4f ms (%.1f GB/s)\n",
                        H, I, R, groups, ms_ptrs, bytes / 1e6 / ms_ptrs, ms_sub, bytes / 1e6 / ms_sub);
        }
    }

    // 2. K-quant repack microbench (4096 x 4096 = 16.77M weights, < 64 MiB VRAM)
    {
        constexpr std::uint32_t N = 4096U, K = 4096U;
        DevBuf<float> scratch(1);
        DevBuf<std::uint8_t> d_nv_codes(std::size_t{N} * (K / 2U)), d_nv_scales(std::size_t{N} * (K / 16U));
        DevBuf<std::uint8_t> d_mx_codes(std::size_t{N} * K), d_mx_scales(std::size_t{N} * (K / 32U));
        DevBuf<int> d_nf(1);
        struct Case {
            std::uint32_t type;
            const char* name;
        };
        for (const auto& c : {Case{8U, "Q8_0"}, Case{12U, "Q4_K"}, Case{13U, "Q5_K"}, Case{14U, "Q6_K"}}) {
            const auto raw = make_ggml_tensor(c.type, N, K, rng, false);
            DevBuf<std::uint8_t> d_src(raw.size());
            d_src.upload(raw);
            a8::Image nimg{d_nv_codes.ptr, d_nv_scales.ptr, 1.0F, 0, 0};
            ck(a8::convert_ggml_nvfp4(c.type, d_src.ptr, N, K, nimg, scratch.ptr, nullptr), "warm nvfp4");
            ck(cudaDeviceSynchronize(), "warm sync nvfp4");
            constexpr int iters = 30;
            ck(cudaEventRecord(t0), "r0");
            for (int it = 0; it < iters; ++it)
                ck(a8::quantize_ggml_nvfp4_enqueue(c.type, d_src.ptr, N, K, nimg.tensor_scale, d_nv_codes.ptr,
                                                   d_nv_scales.ptr, nullptr),
                   "bench nvfp4");
            ck(cudaEventRecord(t1), "r1");
            ck(cudaEventSynchronize(t1), "s1");
            float ms_nv = 0.0F;
            ck(cudaEventElapsedTime(&ms_nv, t0, t1), "el nv");
            ms_nv /= iters;

            ck(a8::quantize_ggml_mxfp8_enqueue(c.type, d_src.ptr, N, K, d_mx_codes.ptr, d_mx_scales.ptr, d_nf.ptr, nullptr),
               "warm mxfp8");
            ck(cudaDeviceSynchronize(), "warm sync mxfp8");
            ck(cudaEventRecord(t0), "r0m");
            for (int it = 0; it < iters; ++it)
                ck(a8::quantize_ggml_mxfp8_enqueue(c.type, d_src.ptr, N, K, d_mx_codes.ptr, d_mx_scales.ptr, d_nf.ptr, nullptr),
                   "bench mxfp8");
            ck(cudaEventRecord(t1), "r1m");
            ck(cudaEventSynchronize(t1), "s1m");
            float ms_mx = 0.0F;
            ck(cudaEventElapsedTime(&ms_mx, t0, t1), "el mx");
            ms_mx /= iters;

            const double rw_nv = double(raw.size() + a8::image_bytes(N, K));
            const double rw_mx = double(raw.size() + a8::mxfp8_image_bytes(N, K));
            std::printf("[bench kquant-repack] %s %ux%u | ->NVFP4=%.4f ms (%.1f GB/s) | ->MXFP8=%.4f ms (%.1f GB/s)\n",
                        c.name, N, K, ms_nv, rw_nv / 1e6 / ms_nv, ms_mx, rw_mx / 1e6 / ms_mx);
        }
    }

    // 3. Packed Int4G16 & NVFP4 KV decode microbench (16K ctx, 24 Q / 4 KV / D=256, < 110 MiB VRAM)
    {
        cc::AttentionDims d{};
        d.heads = 24U;
        d.kv_heads = 4U;
        d.head_dim = 256U;
        d.scale = 1.0F / 16.0F;
        d.max_positions = 16384U;
        const std::size_t bf16_elems = std::size_t{d.kv_heads} * d.max_positions * d.head_dim;
        std::vector<std::uint16_t> hk(bf16_elems), hv(bf16_elems);
        std::normal_distribution<float> nd(0.0F, 1.0F);
        for (std::size_t i = 0; i < bf16_elems; ++i) {
            hk[i] = sf::bf16_encode(nd(rng));
            hv[i] = sf::bf16_encode(nd(rng));
        }
        DevBuf<std::uint16_t> dk(bf16_elems), dv(bf16_elems);
        dk.upload(hk);
        dv.upload(hv);
        DevBuf<unsigned> dfail(1);
        ck(cudaMemset(dfail.ptr, 0, 4), "zero fail");
        constexpr unsigned R = 4U;
        std::vector<float> hq(std::size_t{R} * d.heads * d.head_dim);
        for (float& x : hq) x = nd(rng) * 0.4F;
        DevBuf<float> dq(hq.size()), dout(hq.size());
        dq.upload(hq);
        DevBuf<float> dscr(cc::attention_decode_nvfp4_scratch_floats(d, R));
        std::vector<std::uint32_t> hpos = {16380U, 16381U, 16382U, 16383U};
        DevBuf<std::uint32_t> dpos(R);
        dpos.upload(hpos);
        const cc::GroupedView qv{R, d.heads, d.head_dim, d.heads * d.head_dim, d.head_dim};
        const cc::RowMap rm{dpos.ptr, nullptr, 0, nullptr};

        for (bool use_int4 : {true, false}) {
            const std::size_t pbytes = cc::kv_shadow_nvfp4_plane_bytes(d, use_int4);
            DevBuf<std::uint8_t> dkb(pbytes), dvb(pbytes);
            const cc::KvShadowNvfp4 sh{dkb.ptr, dvb.ptr, dfail.ptr, use_int4, false};
            ck(cc::kv_shadow_nvfp4(d, reinterpret_cast<const __nv_bfloat16*>(dk.ptr),
                                   reinterpret_cast<const __nv_bfloat16*>(dv.ptr), sh, 0, d.max_positions, nullptr),
               "fill shadow");
            ck(cudaDeviceSynchronize(), "sync shadow");
            for (int w = 0; w < 5; ++w)
                ck(cc::attention_decode_nvfp4(d, dq.ptr, qv, nullptr, qv,
                                              reinterpret_cast<const __nv_bfloat16*>(dk.ptr),
                                              reinterpret_cast<const __nv_bfloat16*>(dv.ptr), sh, nullptr, R,
                                              dout.ptr, dscr.ptr, nullptr, rm),
                   "warm kv4");
            ck(cudaDeviceSynchronize(), "warm sync kv4");
            constexpr int iters = 40;
            ck(cudaEventRecord(t0), "r0kv");
            for (int it = 0; it < iters; ++it)
                ck(cc::attention_decode_nvfp4(d, dq.ptr, qv, nullptr, qv,
                                              reinterpret_cast<const __nv_bfloat16*>(dk.ptr),
                                              reinterpret_cast<const __nv_bfloat16*>(dv.ptr), sh, nullptr, R,
                                              dout.ptr, dscr.ptr, nullptr, rm),
                   "bench kv4");
            ck(cudaEventRecord(t1), "r1kv");
            ck(cudaEventSynchronize(t1), "s1kv");
            float ms = 0.0F;
            ck(cudaEventElapsedTime(&ms, t0, t1), "el kv4");
            ms /= iters;
            const double kv_bytes = double(R) * 2.0 * double(pbytes);
            std::printf("[bench packed-kv] %s ctx=%u R=%u | %.4f ms (eff %.1f GB/s)\n",
                        use_int4 ? "Int4G16" : "NVFP4  ", d.max_positions, R, ms, kv_bytes / 1e6 / ms);
        }
    }

    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
}

}  // namespace

int main(int argc, char** argv) {
    int devs = 0;
    if (cudaGetDeviceCount(&devs) != cudaSuccess || devs == 0) {
        std::puts("SKIP: no CUDA device");
        return 77;
    }
    bool run_bench = false;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--bench") == 0) run_bench = true;
    std::mt19937 rng(20261224U);
    try {
        test_kquant_repack_exactness(rng);
        test_moe_mxfp4_ptrs_and_stage_parity(rng);
        if (run_bench) bench_all(rng);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "EXCEPTION: %s\n", e.what());
        return 1;
    }
    std::printf("blackwell_item10_tests: %s (%d failures)\n", g_failures ? "FAIL" : "PASS", g_failures);
    return g_failures ? 1 : 0;
}
