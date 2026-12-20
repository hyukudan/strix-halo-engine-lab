#pragma once
// Native CUDA sm_120a backend for MiniMax-H3-Image (strix-h3-image-cuda).
// Strictly separate from HIP targets so HIP builds remain 100% untouched.

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "h3/block/host_ref.hpp"
#include "h3/block/image_policy.hpp"

namespace strix::h3::cuda {

// ---- Low-level kernel launchers (defined in h3_cuda_*.cu) ----

void launch_convrot_quantize(const std::uint16_t* d_x, std::uint64_t x_ld,
                             std::uint32_t rows, std::uint32_t k,
                             std::int8_t* d_q, float* d_scale,
                             unsigned* d_flushed, void* stream);

void launch_int8_imma_gemm(const std::int8_t* d_q, const float* d_row_scale,
                           const std::int8_t* d_w, const float* d_ch_scale,
                           std::uint32_t m, std::uint32_t n, std::uint32_t k,
                           std::uint16_t* d_y, bool fuse_swiglu,
                           const std::uint16_t* d_silu_table, void* stream);

void launch_bf16_mma_linear(const std::uint16_t* d_x, std::uint32_t m,
                            const std::uint16_t* d_w, const std::uint16_t* d_b,
                            std::uint32_t n, std::uint32_t k,
                            std::uint16_t* d_y, void* stream);

void launch_f16_mma_linear(const std::uint16_t* d_x, std::uint32_t m,
                           const std::uint16_t* d_w, const std::uint16_t* d_b,
                           std::uint32_t n, std::uint32_t k,
                           std::uint16_t* d_y, void* stream);

void launch_flash_attn_bf16_d128(const std::uint16_t* d_q, const std::uint16_t* d_k,
                                 const std::uint16_t* d_v, std::uint64_t v_stride,
                                 std::uint32_t rows, std::uint32_t keys,
                                 std::uint16_t* d_out, void* stream);

void launch_flash_attn_f16_d64(const std::uint16_t* d_qkv, std::uint32_t rows,
                               std::uint32_t heads, std::uint16_t* d_out,
                               void* stream);

void launch_flash_attn_f16_d64_batched(const std::uint16_t* d_qkv, std::uint32_t batch,
                                       std::uint32_t rows, std::uint32_t heads,
                                       std::uint16_t* d_out, void* stream);

void launch_rmsnorm_mod(const std::uint16_t* x, const std::uint16_t* w,
                        const std::uint32_t* mod_row, const std::uint16_t* s1,
                        const std::uint16_t* shift, std::uint32_t rows,
                        std::uint32_t n, float eps, std::uint16_t* h, void* stream);

void launch_gate_residual(std::uint16_t* x, const std::uint16_t* o,
                          const std::uint32_t* mod_row, const std::uint16_t* g,
                          std::uint32_t rows, std::uint32_t n, void* stream);

void launch_qk_norm_rope(const std::uint16_t* qkv, std::uint32_t S,
                         const std::uint16_t* qw, const std::uint16_t* kw,
                         const std::uint16_t* c, const std::uint16_t* s,
                         float eps, std::uint16_t* q, std::uint16_t* k,
                         void* stream);

void launch_transpose_v(const std::uint16_t* qkv, std::uint32_t S,
                        std::uint16_t* vt, std::uint64_t vt_pitch, void* stream);

void launch_add_residual(std::uint16_t* x, const std::uint16_t* o,
                         std::uint64_t n, void* stream);

void launch_swiglu(const std::uint16_t* f1, std::uint32_t rows, std::uint32_t ffn,
                   const std::uint16_t* silu_table, std::uint16_t* out, void* stream);

void launch_linear_f64(const float* x, std::uint32_t x_rs, std::uint32_t m,
                       const float* w, const float* b, std::uint32_t n,
                       std::uint32_t k, float* y, void* stream);

void launch_mod_vectors(const float* ada, std::uint32_t rows,
                        std::uint16_t* const out[6], void* stream);

void launch_patch_proj(const float* rows, std::uint32_t m, std::uint32_t k,
                       const float* w, const float* b,
                       const std::int32_t* dst_row, std::uint16_t* h, void* stream);

void launch_final_mod(const std::uint16_t* x, std::uint32_t row0, std::uint32_t m,
                      const std::uint16_t* w, const float* shift,
                      const float* scale, float eps, float* f, void* stream);

// ---- High-level DiT forward engine (all 50 blocks resident in VRAM) ----

struct DitTimings {
    double refine_ms = 0.0;
    double step_ms = 0.0;
    std::uint64_t flushed_groups = 0;
    double resident_gb = 0.0;
};

class CudaDitEngine {
public:
    explicit CudaDitEngine(const block::GlobalWeights& g);
    ~CudaDitEngine();

    CudaDitEngine(const CudaDitEngine&) = delete;
    CudaDitEngine& operator=(const CudaDitEngine&) = delete;

    // Upload all 50 blocks into GPU VRAM (permutes fc1 rows for fused SwiGLU!).
    void load_blocks(block::BlockSource& source, std::uint32_t max_rows);

    // 2-layer BF16 Token Refiner on Tensor Cores.
    std::vector<std::uint16_t> refine_text(const std::uint16_t* text_bf16,
                                           std::uint32_t text_len,
                                           double* out_ms = nullptr);

    // Full 50-block DiT forward (single step, persistent workspace, zero per-step mallocs).
    block::StreamOutputs forward_step(const block::PackedLayout& L,
                                      const block::ForwardPlan& plan,
                                      const block::StreamInputs& in,
                                      const block::PddContext* pdd,
                                      DitTimings* timings = nullptr);

    std::uint64_t resident_bytes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// ---- High-level GPU FP16 Image VAE Decoder (24-layer ViT, D64) ----

class CudaVaeDecoder {
public:
    explicit CudaVaeDecoder(const std::string& safetensors_path);
    ~CudaVaeDecoder();

    CudaVaeDecoder(const CudaVaeDecoder&) = delete;
    CudaVaeDecoder& operator=(const CudaVaeDecoder&) = delete;

    // Decode a single spatial tile: latent [H/16 * W/16][24] FP32 -> RGB planar [3][H][W] FP32.
    std::vector<float> decode_tile(const std::vector<float>& patch_q, int h_px, int w_px);

    // Decode a batch of equal-sized spatial tiles in one GPU pass (amortizes 768 MB weight reads).
    std::vector<std::vector<float>> decode_tiles_batch(const std::vector<const float*>& patch_q_ptrs,
                                                       int h_px, int w_px);

    std::uint64_t resident_bytes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strix::h3::cuda
