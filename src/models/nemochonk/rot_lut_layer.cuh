#pragma once

// Opt-in device resident layer for NemoChonk-Flash-422B routed experts stored in
// the shared H64 rot-lut pair formats (rot-lut225 / rot-lut275 / rot-lut325).
//
// Compiles cleanly under both HIP (gfx1151, via hip_rot_lut{225,275,325}_launcher.hpp)
// and CUDA (sm_120, via strix/cuda/core/rot_lut{225,275,325}.hpp).
//
// Does NOT alter the default planar MXFP4+E8M0 or ragged compaction paths.
// Home: model (nemochonk).
#if defined(__HIPCC__) || defined(__CUDACC__)

#include "strix/nemochonk/rot_lut_experts.hpp"

#if defined(__HIPCC__)
#include "strix/hip_rot_lut225_launcher.hpp"
#include "strix/hip_rot_lut275_launcher.hpp"
#include "strix/hip_rot_lut325_launcher.hpp"
#include <hip/hip_runtime.h>
#elif defined(__CUDACC__)
#include "strix/cuda/core/rot_lut225.hpp"
#include "strix/cuda/core/rot_lut275.hpp"
#include "strix/cuda/core/rot_lut325.hpp"
#include <cuda_runtime.h>
#endif

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::nemochonk::rot_lut::device {

#if defined(__HIPCC__)
using Stream = hipStream_t;
using Error = hipError_t;
inline constexpr Error kSuccess = hipSuccess;
inline Error dev_malloc(void** p, std::size_t n) { return hipMalloc(p, n); }
inline void dev_free(void* p) noexcept { if (p) (void)hipFree(p); }
inline Error dev_memcpy_h2d(void* dst, const void* src, std::size_t n) { return hipMemcpy(dst, src, n, hipMemcpyHostToDevice); }
inline const char* err_str(Error e) { return hipGetErrorString(e); }
#else
using Stream = cudaStream_t;
using Error = cudaError_t;
inline constexpr Error kSuccess = cudaSuccess;
inline Error dev_malloc(void** p, std::size_t n) { return cudaMalloc(p, n); }
inline void dev_free(void* p) noexcept { if (p) (void)cudaFree(p); }
inline Error dev_memcpy_h2d(void* dst, const void* src, std::size_t n) { return cudaMemcpy(dst, src, n, cudaMemcpyHostToDevice); }
inline const char* err_str(Error e) { return cudaGetErrorString(e); }
#endif

inline void check_dev(Error e, const char* what) {
    if (e != kSuccess) throw std::runtime_error(std::string("nemochonk rot-lut: ") + what + ": " + err_str(e));
}

// Map global routed expert IDs to local [0, expert_count) indices for EP slices.
// Out-of-slice slots are flagged in local_mask[s]=0 and mapped to expert 0 (safe read, zeroed on output).
__global__ void map_ep_slots_kernel(const std::uint32_t* __restrict__ routed_ids,
                                    std::uint32_t first_expert,
                                    std::uint32_t expert_count,
                                    std::uint32_t top_k,
                                    std::uint32_t* __restrict__ local_ids,
                                    std::uint8_t* __restrict__ local_mask) {
    const std::uint32_t s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= top_k) return;
    const std::uint32_t gid = routed_ids[s];
    const bool hit = (gid >= first_expert) && (gid < first_expert + expert_count);
    local_mask[s] = hit ? 1U : 0U;
    local_ids[s] = hit ? (gid - first_expert) : 0U;
}

// Matches gguf_nano::apply_sq_clamp exactly on active slots; zeroes inactive EP slots.
__global__ void sq_clamp_slots_kernel(float* __restrict__ h_slots,
                                      const std::uint8_t* __restrict__ local_mask,
                                      std::uint32_t top_k,
                                      std::uint32_t hidden,
                                      float clamp) {
    const std::size_t idx = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    const std::size_t total = std::size_t{top_k} * hidden;
    if (idx >= total) return;
    const std::uint32_t s = static_cast<std::uint32_t>(idx / hidden);
    if (!local_mask[s]) {
        h_slots[idx] = 0.0F;
        return;
    }
    float v = h_slots[idx];
    if (clamp >= 0.0F) {
        v = fmaxf(v, 0.0F);
        if (clamp > 0.0F) v = clamp * tanhf(v / clamp);
        v *= v;
    }
    h_slots[idx] = v;
}

// Scale each active slot's W2 projection by (accum_scale * wts[s]) and zero out-of-slice EP slots.
__global__ void scale_slots_kernel(float* __restrict__ y_slots,
                                   const std::uint8_t* __restrict__ local_mask,
                                   const float* __restrict__ wts,
                                   std::uint32_t top_k,
                                   std::uint32_t latent,
                                   float accum_scale) {
    const std::size_t idx = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    const std::size_t total = std::size_t{top_k} * latent;
    if (idx >= total) return;
    const std::uint32_t s = static_cast<std::uint32_t>(idx / latent);
    y_slots[idx] = local_mask[s] ? (accum_scale * wts[s] * y_slots[idx]) : 0.0F;
}

class RotLutResidentLayer {
public:
    RotLutResidentLayer() = default;
    RotLutResidentLayer(const RotLutResidentLayer&) = delete;
    RotLutResidentLayer& operator=(const RotLutResidentLayer&) = delete;
    RotLutResidentLayer(RotLutResidentLayer&& o) noexcept { move_from(o); }
    RotLutResidentLayer& operator=(RotLutResidentLayer&& o) noexcept {
        if (this != &o) {
            release();
            move_from(o);
        }
        return *this;
    }
    ~RotLutResidentLayer() { release(); }

    void release() noexcept {
        dev_free(w1_tiles_);
        dev_free(w2_tiles_);
        dev_free(x_codes_);
        dev_free(x_steps_);
        dev_free(a_codes_);
        dev_free(a_steps_);
        dev_free(local_ids_);
        dev_free(local_mask_);
        w1_tiles_ = w2_tiles_ = nullptr;
        x_codes_ = a_codes_ = nullptr;
        x_steps_ = a_steps_ = nullptr;
        local_ids_ = nullptr;
        local_mask_ = nullptr;
        w1_bytes_ = w2_bytes_ = 0;
        scratch_top_k_ = 0;
    }

    [[nodiscard]] Bits bits() const noexcept { return bits_; }
    [[nodiscard]] std::uint32_t first_expert() const noexcept { return first_expert_; }
    [[nodiscard]] std::uint32_t expert_count() const noexcept { return expert_count_; }
    [[nodiscard]] std::uint32_t hidden() const noexcept { return hidden_; }
    [[nodiscard]] std::uint32_t latent() const noexcept { return latent_; }
    [[nodiscard]] std::size_t total_bytes() const noexcept { return w1_bytes_ + w2_bytes_; }

    void load_from_file(const std::string& path,
                        std::uint32_t expected_first,
                        std::uint32_t expected_count,
                        std::uint32_t max_top_k = kTopK) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("nemochonk rot-lut: cannot open " + path);
        const LayerFileHeader hdr = read_layer_header(f);
        if (hdr.first_expert != expected_first || hdr.expert_count != expected_count) {
            throw std::runtime_error("nemochonk rot-lut: EP slice mismatch in " + path);
        }
        std::vector<std::uint8_t> w1(hdr.w1_bytes), w2(hdr.w2_bytes);
        f.read(reinterpret_cast<char*>(w1.data()), static_cast<std::streamsize>(w1.size()));
        if (static_cast<std::size_t>(f.gcount()) != w1.size())
            throw std::runtime_error("nemochonk rot-lut: short W1 read on " + path);
        f.read(reinterpret_cast<char*>(w2.data()), static_cast<std::streamsize>(w2.size()));
        if (static_cast<std::size_t>(f.gcount()) != w2.size())
            throw std::runtime_error("nemochonk rot-lut: short W2 read on " + path);
        upload(static_cast<Bits>(hdr.bits), hdr.first_expert, hdr.expert_count, hdr.hidden, hdr.latent, w1, w2, max_top_k);
    }

    void upload(Bits bits,
                std::uint32_t first_expert,
                std::uint32_t expert_count,
                std::uint32_t hidden,
                std::uint32_t latent,
                std::span<const std::uint8_t> w1_tiles,
                std::span<const std::uint8_t> w2_tiles,
                std::uint32_t max_top_k = kTopK) {
        const auto expected = byte_summary(bits, expert_count, hidden, latent, 1U);
        if (w1_tiles.size() != expected.w1_bytes || w2_tiles.size() != expected.w2_bytes)
            throw std::invalid_argument("nemochonk rot-lut: tile bank size mismatch");
        release();
        bits_ = bits;
        first_expert_ = first_expert;
        expert_count_ = expert_count;
        hidden_ = hidden;
        latent_ = latent;
        w1_bytes_ = w1_tiles.size();
        w2_bytes_ = w2_tiles.size();
        check_dev(dev_malloc(reinterpret_cast<void**>(&w1_tiles_), w1_bytes_), "malloc w1_tiles");
        check_dev(dev_malloc(reinterpret_cast<void**>(&w2_tiles_), w2_bytes_), "malloc w2_tiles");
        check_dev(dev_memcpy_h2d(w1_tiles_, w1_tiles.data(), w1_bytes_), "copy w1_tiles");
        check_dev(dev_memcpy_h2d(w2_tiles_, w2_tiles.data(), w2_bytes_), "copy w2_tiles");
        reserve_scratch(max_top_k);
    }

    // Single-token routed execution matching k_planar_w1_routed_kernel + k_planar_w2_routed_kernel contract:
    //   x: [latent], h_slots: [top_k, hidden], y_slots: [top_k, latent].
    void run_routed_slots(const std::uint32_t* d_routed_ids,
                          std::uint32_t top_k,
                          const float* d_x,
                          float* d_h_slots,
                          float* d_y_slots,
                          float clamp,
                          float accum_scale,
                          const float* d_wts,
                          Stream stream) {
#if defined(STRIX_NANO_NO_FLASH_ROT_LUT)
        throw std::runtime_error("Flash rot-lut unavailable in Linux HIP Nano builds");
#else
        if (top_k > scratch_top_k_) reserve_scratch(top_k);
        map_ep_slots_kernel<<<(top_k + 31U) / 32U, 32U, 0, stream>>>(
            d_routed_ids, first_expert_, expert_count_, top_k, local_ids_, local_mask_);

        const std::size_t x_n = latent_;
        const std::size_t x_g = latent_ / core::rot_lut_pair::kGroup;
        const std::size_t h_n = std::size_t{top_k} * hidden_;
        const std::size_t h_g = h_n / core::rot_lut_pair::kGroup;
        const std::size_t y_n = std::size_t{top_k} * latent_;

        const core::rot_lut325::StageA8Launch stage_x{1U, latent_, {d_x, x_n}, {x_codes_, x_n}, {x_steps_, x_g}};
        const core::rot_lut325::StageA8Launch stage_h{top_k, hidden_, {d_h_slots, h_n}, {a_codes_, h_n}, {a_steps_, h_g}};
        const core::rot_lut325::PairList w1_pairs{nullptr, local_ids_, nullptr, nullptr, top_k, top_k, false};
        const core::rot_lut325::PairList w2_pairs{nullptr, local_ids_, nullptr, nullptr, top_k, top_k, true};

        dispatch_stage(stage_x, stream);
        dispatch_project(hidden_, latent_, w1_tiles_, w1_bytes_, 1U, {x_codes_, x_n}, {x_steps_, x_g},
                         {d_h_slots, h_n}, w1_pairs, stream);
        sq_clamp_slots_kernel<<<static_cast<unsigned>((h_n + 255U) / 256U), 256U, 0, stream>>>(
            d_h_slots, local_mask_, top_k, hidden_, clamp);
        dispatch_stage(stage_h, stream);
        dispatch_project(latent_, hidden_, w2_tiles_, w2_bytes_, top_k, {a_codes_, h_n}, {a_steps_, h_g},
                         {d_y_slots, y_n}, w2_pairs, stream);
        scale_slots_kernel<<<static_cast<unsigned>((y_n + 255U) / 256U), 256U, 0, stream>>>(
            d_y_slots, local_mask_, d_wts, top_k, latent_, accum_scale);
#endif
    }

private:
    void move_from(RotLutResidentLayer& o) noexcept {
        bits_ = o.bits_;
        first_expert_ = o.first_expert_;
        expert_count_ = o.expert_count_;
        hidden_ = o.hidden_;
        latent_ = o.latent_;
        w1_bytes_ = o.w1_bytes_;
        w2_bytes_ = o.w2_bytes_;
        scratch_top_k_ = o.scratch_top_k_;
        w1_tiles_ = o.w1_tiles_;
        w2_tiles_ = o.w2_tiles_;
        x_codes_ = o.x_codes_;
        x_steps_ = o.x_steps_;
        a_codes_ = o.a_codes_;
        a_steps_ = o.a_steps_;
        local_ids_ = o.local_ids_;
        local_mask_ = o.local_mask_;
        o.w1_tiles_ = o.w2_tiles_ = nullptr;
        o.x_codes_ = o.a_codes_ = nullptr;
        o.x_steps_ = o.a_steps_ = nullptr;
        o.local_ids_ = nullptr;
        o.local_mask_ = nullptr;
        o.w1_bytes_ = o.w2_bytes_ = 0;
        o.scratch_top_k_ = 0;
    }

    void reserve_scratch(std::uint32_t top_k) {
        dev_free(x_codes_);
        dev_free(x_steps_);
        dev_free(a_codes_);
        dev_free(a_steps_);
        dev_free(local_ids_);
        dev_free(local_mask_);
        const std::size_t h_n = std::size_t{top_k} * hidden_;
        const std::size_t x_n = latent_;
        check_dev(dev_malloc(reinterpret_cast<void**>(&x_codes_), x_n), "malloc x_codes");
        check_dev(dev_malloc(reinterpret_cast<void**>(&x_steps_), (x_n / core::rot_lut_pair::kGroup) * sizeof(float)), "malloc x_steps");
        check_dev(dev_malloc(reinterpret_cast<void**>(&a_codes_), h_n), "malloc a_codes");
        check_dev(dev_malloc(reinterpret_cast<void**>(&a_steps_), (h_n / core::rot_lut_pair::kGroup) * sizeof(float)), "malloc a_steps");
        check_dev(dev_malloc(reinterpret_cast<void**>(&local_ids_), std::size_t{top_k} * sizeof(std::uint32_t)), "malloc local_ids");
        check_dev(dev_malloc(reinterpret_cast<void**>(&local_mask_), std::size_t{top_k}), "malloc local_mask");
        scratch_top_k_ = top_k;
    }

#if !defined(STRIX_NANO_NO_FLASH_ROT_LUT)
    void dispatch_stage(const core::rot_lut325::StageA8Launch& args, Stream stream) {
#if defined(__HIPCC__)
        switch (bits_) {
        case Bits::b225: check_dev(hip_rot_lut225::stage_a8(args, stream), "stage_a8(225)"); return;
        case Bits::b275: check_dev(hip_rot_lut275::stage_a8(args, stream), "stage_a8(275)"); return;
        case Bits::b325: check_dev(hip_rot_lut325::stage_a8(args, stream), "stage_a8(325)"); return;
        }
#else
        switch (bits_) {
        case Bits::b225: check_dev(cuda::core::rot_lut225::stage_a8(args, stream), "stage_a8(225)"); return;
        case Bits::b275: check_dev(cuda::core::rot_lut275::stage_a8(args, stream), "stage_a8(275)"); return;
        case Bits::b325: check_dev(cuda::core::rot_lut325::stage_a8(args, stream), "stage_a8(325)"); return;
        }
#endif
    }

    template <class ShapeT>
    static core::rot_lut325::WalkA8Launch make_walk(std::uint32_t rows,
                                                    std::uint32_t cols,
                                                    std::uint32_t experts,
                                                    const std::uint8_t* tiles,
                                                    std::size_t bytes,
                                                    unsigned input_rows,
                                                    std::span<const std::int8_t> codes,
                                                    std::span<const float> steps,
                                                    std::span<float> out,
                                                    const core::rot_lut325::PairList& pairs) {
        return {ShapeT{rows, cols, experts}, {{tiles, bytes}, {}}, input_rows, codes, steps, out, pairs, 1U};
    }

    void dispatch_project(std::uint32_t rows,
                          std::uint32_t cols,
                          const std::uint8_t* tiles,
                          std::size_t bytes,
                          unsigned input_rows,
                          std::span<const std::int8_t> codes,
                          std::span<const float> steps,
                          std::span<float> out,
                          const core::rot_lut325::PairList& pairs,
                          Stream stream) {
#if defined(__HIPCC__)
        switch (bits_) {
        case Bits::b225:
            check_dev(hip_rot_lut225::project_a8(
                          make_walk<core::rot_lut225::Shape>(rows, cols, expert_count_, tiles, bytes, input_rows, codes, steps, out, pairs),
                          stream),
                      "project_a8(225)");
            return;
        case Bits::b275:
            check_dev(hip_rot_lut275::project_a8(
                          make_walk<core::rot_lut275::Shape>(rows, cols, expert_count_, tiles, bytes, input_rows, codes, steps, out, pairs),
                          stream),
                      "project_a8(275)");
            return;
        case Bits::b325:
            check_dev(hip_rot_lut325::project_a8(
                          make_walk<core::rot_lut325::Shape>(rows, cols, expert_count_, tiles, bytes, input_rows, codes, steps, out, pairs),
                          stream),
                      "project_a8(325)");
            return;
        }
#else
        switch (bits_) {
        case Bits::b225:
            check_dev(cuda::core::rot_lut225::project_a8(
                          make_walk<core::rot_lut225::Shape>(rows, cols, expert_count_, tiles, bytes, input_rows, codes, steps, out, pairs),
                          stream),
                      "project_a8(225)");
            return;
        case Bits::b275:
            check_dev(cuda::core::rot_lut275::project_a8(
                          make_walk<core::rot_lut275::Shape>(rows, cols, expert_count_, tiles, bytes, input_rows, codes, steps, out, pairs),
                          stream),
                      "project_a8(275)");
            return;
        case Bits::b325:
            check_dev(cuda::core::rot_lut325::project_a8(
                          make_walk<core::rot_lut325::Shape>(rows, cols, expert_count_, tiles, bytes, input_rows, codes, steps, out, pairs),
                          stream),
                      "project_a8(325)");
            return;
        }
#endif
    }

#endif

    Bits bits_ = Bits::b325;
    std::uint32_t first_expert_ = 0;
    std::uint32_t expert_count_ = 0;
    std::uint32_t hidden_ = 0;
    std::uint32_t latent_ = 0;
    std::size_t w1_bytes_ = 0;
    std::size_t w2_bytes_ = 0;
    std::uint32_t scratch_top_k_ = 0;
    std::uint8_t* w1_tiles_ = nullptr;
    std::uint8_t* w2_tiles_ = nullptr;
    std::int8_t* x_codes_ = nullptr;
    float* x_steps_ = nullptr;
    std::int8_t* a_codes_ = nullptr;
    float* a_steps_ = nullptr;
    std::uint32_t* local_ids_ = nullptr;
    std::uint8_t* local_mask_ = nullptr;
};

}  // namespace strix::nemochonk::rot_lut::device

#endif  // defined(__HIPCC__) || defined(__CUDACC__)
