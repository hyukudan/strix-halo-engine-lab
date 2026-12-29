// MiniMax-H3-Image CUDA sm_120a FP16 Image VAE Decoder (24-layer ViT, width=1024, 16x64 heads).
// Fixes all 5 VAE correctness bugs vs src/h3/vae/precision.hpp:
//   1. Transposes post_quant [24][np] -> [np][24] before x_embedder.
//   2. Uses head-interleaved to_qkv [L][heads][3][64] (h*192 + 0/64/128).
//   3. Applies per-head unit-weight Q/K RMSNorm (eps=1e-5) + split-half RoPE (p, p+pairs).
//   4. Appends suffix [4x register_tokens, 1x zero_row] (not [mask, 4x reg]).
//   5. Outputs raw proj_out values without double 0.5*v+0.5 shift before ImageNet denorm.
// Supports batched decoding (decode_tiles_batch) to amortize 768 MB weight reads across 16-25 tiles.

#include "h3_cuda_backend.hpp"
#include "h3_cuda_common.cuh"
#include "h3/block/safetensors.hpp"
#include "h3/block/checkpoint_names.hpp"
#include "h3/vae/image.hpp"
#include "h3/vae/vae_ref.hpp"

#include "cuda/core/vae_vit_f16_kernels.cuh"
#include "strix/env_flags.hpp"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::h3::cuda {

namespace {

using namespace strix::cuda::core::vae_vit_f16;

std::vector<std::uint16_t> read_f16_vec(const block::SafeTensors& st, const std::string& name) {
    const auto& t = st.at(name);
    if (t.dtype == block::StDtype::f16) return st.read_vec<std::uint16_t>(name, block::StDtype::f16);
    const auto f = block::detail::read_as_f32(st, name, false);
    std::vector<std::uint16_t> out(f.size());
    for (std::size_t i = 0; i < f.size(); ++i) out[i] = vae::f2h(f[i]);
    return out;
}

struct VaeLayerDev {
    DevBuf norm1, norm2, scale1, scale2;
    DevBuf qkv_w, qkv_b, out_w, out_b, w1_w, w1_b, w2_w, w2_b;
};

}  // namespace

struct CudaVaeDecoder::Impl {
    cudaStream_t stream = nullptr;
    std::uint64_t resident = 0;

    DevBuf x_embed_w, x_embed_b;
    DevBuf register_tokens;
    DevBuf norm_out_w, norm_out_b;
    DevBuf proj_out_w, proj_out_b;
    std::vector<VaeLayerDev> layers;

    // Workspace (sized for max total_rows = B * L)
    std::uint32_t cap_rows = 0;
    std::uint32_t cap_patch_rows = 0;
    std::uint64_t cap_rgb_elems = 0;
    DevBuf d_in_f32, d_in, d_emb, d_x, d_h, d_qkv, d_ao, d_o, d_f1, d_sw, d_patch, d_proj, d_rgb;

    // Cached RoPE table keyed by (ny, nx)
    int cached_ny = -1, cached_nx = -1;
    std::uint32_t cached_pairs = 0;
    DevBuf d_rc, d_rs;

    // Reusable host staging buffers
    std::vector<float> h_in_f32;
    std::vector<std::uint16_t> h_in;

    explicit Impl(const std::string& path) {
        cuda_check(cudaStreamCreate(&stream), "vae create stream");
        block::SafeTensors st(path, block::CheckpointNames::image_vae);

        auto up = [&](const std::string& name) {
            auto v = read_f16_vec(st, name);
            auto b = upload_vec(v, stream);
            resident += b.bytes;
            return b;
        };

        x_embed_w = up("decoder.x_embedder.weight");
        x_embed_b = up("decoder.x_embedder.bias");
        register_tokens = up("decoder.register_tokens");
        norm_out_w = up("decoder.norm_out.weight");
        norm_out_b = up("decoder.norm_out.bias");
        proj_out_w = up("decoder.proj_out.weight");
        proj_out_b = up("decoder.proj_out.bias");

        layers.resize(kVaeLayers);
        for (std::uint32_t i = 0; i < kVaeLayers; ++i) {
            const std::string p = "decoder.transformer_blocks." + std::to_string(i) + ".";
            auto& l = layers[i];
            l.norm1 = up(p + "norm1.weight");
            l.norm2 = up(p + "norm2.weight");
            l.scale1 = up(p + "scale1");
            l.scale2 = up(p + "scale2");
            l.qkv_w = up(p + "attn.to_qkv.weight");
            l.qkv_b = up(p + "attn.to_qkv.bias");
            l.out_w = up(p + "attn.to_out.weight");
            l.out_b = up(p + "attn.to_out.bias");
            l.w1_w = up(p + "ff.w1.weight");
            l.w1_b = up(p + "ff.w1.bias");
            l.w2_w = up(p + "ff.w2.weight");
            l.w2_b = up(p + "ff.w2.bias");
        }
        cuda_check(cudaStreamSynchronize(stream), "vae load sync");
    }

    ~Impl() {
        if (stream) cudaStreamDestroy(stream);
    }

    void ensure(std::uint32_t total_rows, std::uint32_t total_patch_rows) {
        if (total_rows > cap_rows) {
            d_x.alloc(static_cast<std::size_t>(total_rows) * kVaeDim * 2);
            d_h.alloc(static_cast<std::size_t>(total_rows) * kVaeDim * 2);
            d_qkv.alloc(static_cast<std::size_t>(total_rows) * 3U * kVaeDim * 2);
            d_ao.alloc(static_cast<std::size_t>(total_rows) * kVaeDim * 2);
            d_o.alloc(static_cast<std::size_t>(total_rows) * kVaeDim * 2);
            d_f1.alloc(static_cast<std::size_t>(total_rows) * 2U * kVaeFfn * 2);
            d_sw.alloc(static_cast<std::size_t>(total_rows) * kVaeFfn * 2);
            cap_rows = total_rows;
        }
        if (total_patch_rows > cap_patch_rows) {
            d_in_f32.alloc(static_cast<std::size_t>(total_patch_rows) * 24 * sizeof(float));
            d_in.alloc(static_cast<std::size_t>(total_patch_rows) * 24 * 2);
            d_emb.alloc(static_cast<std::size_t>(total_patch_rows) * kVaeDim * 2);
            d_patch.alloc(static_cast<std::size_t>(total_patch_rows) * kVaeDim * 2);
            d_proj.alloc(static_cast<std::size_t>(total_patch_rows) * kVaePatchOut * 2);
            cap_patch_rows = total_patch_rows;
        }
    }

    void ensure_rgb(std::uint64_t total_rgb_elems) {
        if (total_rgb_elems > cap_rgb_elems) {
            d_rgb.alloc(static_cast<std::size_t>(total_rgb_elems) * sizeof(float));
            cap_rgb_elems = total_rgb_elems;
        }
    }

    void ensure_rope(int ny, int nx) {
        if (ny == cached_ny && nx == cached_nx) return;
        const auto rope = vae::image_rope_table(ny, nx, false, 2);
        std::vector<std::uint16_t> h_rc(rope.c.size()), h_rs(rope.s.size());
        for (std::size_t i = 0; i < rope.c.size(); ++i) {
            h_rc[i] = vae::f2h(rope.c[i]);
            h_rs[i] = vae::f2h(rope.s[i]);
        }
        d_rc.alloc(h_rc.size() * 2);
        d_rs.alloc(h_rs.size() * 2);
        cuda_check(cudaMemcpyAsync(d_rc.p, h_rc.data(), h_rc.size() * 2, cudaMemcpyHostToDevice, stream), "vae rc");
        cuda_check(cudaMemcpyAsync(d_rs.p, h_rs.data(), h_rs.size() * 2, cudaMemcpyHostToDevice, stream), "vae rs");
        cached_ny = ny;
        cached_nx = nx;
        cached_pairs = static_cast<std::uint32_t>(rope.pairs);
    }
};

CudaVaeDecoder::CudaVaeDecoder(const std::string& path) : impl_(std::make_unique<Impl>(path)) {}
CudaVaeDecoder::~CudaVaeDecoder() = default;

std::uint64_t CudaVaeDecoder::resident_bytes() const { return impl_->resident; }

std::vector<std::vector<float>> CudaVaeDecoder::decode_tiles_batch(
    const std::vector<const float*>& patch_q_ptrs, int h_px, int w_px) {
    if (patch_q_ptrs.empty()) return {};
    auto& I = *impl_;
    const std::uint32_t B = static_cast<std::uint32_t>(patch_q_ptrs.size());
    const int ny = h_px / 16;
    const int nx = w_px / 16;
    const std::uint32_t np = static_cast<std::uint32_t>(ny * nx);
    const std::uint32_t L = np + kVaeSuffix;
    const std::uint32_t total_rows = B * L;
    const std::uint32_t total_patch = B * np;

    // Default ON (GPU transpose + unpatchify). Set STRIX_H3_VAE_DEVICE_FINALIZE=0
    // (or legacy STRIX_H3_VAE_HOST_FINALIZE=1) to force the host fallback.
    static const bool host_finalize = []() {
        const char* dev = strix::envcfg::lookup_unrecorded("STRIX_H3_VAE_DEVICE_FINALIZE");
        if (dev != nullptr && dev[0] != '\0') return std::strcmp(dev, "0") == 0;
        const char* host = strix::envcfg::lookup_unrecorded("STRIX_H3_VAE_HOST_FINALIZE");
        return host != nullptr && std::strcmp(host, "1") == 0;
    }();

    I.ensure_rope(ny, nx);
    I.ensure(total_rows, total_patch);

    if (host_finalize) {
        // Host fallback: transpose each tile's post_quant [24][np] -> [np][24] and convert FP32 -> FP16
        I.h_in.resize(static_cast<std::size_t>(total_patch) * 24);
        for (std::uint32_t b = 0; b < B; ++b) {
            const float* pq = patch_q_ptrs[b];
            std::uint16_t* dst = I.h_in.data() + static_cast<std::size_t>(b) * np * 24;
            for (std::uint32_t p = 0; p < np; ++p) {
                for (std::uint32_t c = 0; c < 24U; ++c) {
                    dst[static_cast<std::size_t>(p) * 24U + c] = vae::f2h(pq[static_cast<std::size_t>(c) * np + p]);
                }
            }
        }
        cuda_check(cudaMemcpyAsync(I.d_in.p, I.h_in.data(), I.h_in.size() * 2, cudaMemcpyHostToDevice, I.stream), "vae in");
    } else {
        // GPU path: contiguous copy into staging buffer, H2D, then transpose + FP32->FP16 on GPU.
        const std::size_t tile_in_elems = static_cast<std::size_t>(np) * 24U;
        I.h_in_f32.resize(static_cast<std::size_t>(total_patch) * 24U);
        for (std::uint32_t b = 0; b < B; ++b) {
            std::memcpy(I.h_in_f32.data() + static_cast<std::size_t>(b) * tile_in_elems,
                        patch_q_ptrs[b], tile_in_elems * sizeof(float));
        }
        cuda_check(cudaMemcpyAsync(I.d_in_f32.p, I.h_in_f32.data(), I.h_in_f32.size() * sizeof(float),
                                   cudaMemcpyHostToDevice, I.stream), "vae in f32");
        const std::uint64_t total_in = static_cast<std::uint64_t>(total_patch) * 24U;
        vae_transpose_f32_to_f16_kernel<<<div_up(total_in, 256), 256, 0, I.stream>>>(
            I.d_in_f32.as<float>(), B, np, I.d_in.as<std::uint16_t>());
        check_launch("vae_transpose_f32_to_f16");
    }

    // 1. x_embedder on [B*np][24] -> scatter into [B][L][1024] + [4x register_tokens, 1x zero_row]
    launch_f16_mma_linear(I.d_in.as<std::uint16_t>(), total_patch,
                          I.x_embed_w.as<std::uint16_t>(), I.x_embed_b.as<std::uint16_t>(),
                          kVaeDim, 24, I.d_emb.as<std::uint16_t>(), I.stream);

    const std::uint64_t total_elems = static_cast<std::uint64_t>(total_rows) * kVaeDim;
    const std::uint64_t total_patch_elems = static_cast<std::uint64_t>(total_patch) * kVaeDim;
    const std::uint64_t total_ffn = static_cast<std::uint64_t>(total_rows) * kVaeFfn;

    vae_scatter_suffix_f16_kernel<<<div_up(total_elems, 256), 256, 0, I.stream>>>(
        I.d_emb.as<std::uint16_t>(), I.register_tokens.as<std::uint16_t>(),
        B, np, L, I.d_x.as<std::uint16_t>());

    // 2. Run 24 ViT blocks batched across all B tiles simultaneously
    const bool fuse_residual = strix::envcfg::flag("STRIX_H3_CUDA_VAE_RESIDUAL_RMS", false);
    for (const auto& l : I.layers) {
        vae_rmsnorm_f16_kernel<<<div_up(total_rows, 8), 256, 0, I.stream>>>(
            I.d_x.as<std::uint16_t>(), l.norm1.as<std::uint16_t>(), total_rows, kVaeDim, kVaeEps, I.d_h.as<std::uint16_t>());
        launch_f16_mma_linear(I.d_h.as<std::uint16_t>(), total_rows,
                              l.qkv_w.as<std::uint16_t>(), l.qkv_b.as<std::uint16_t>(),
                              3U * kVaeDim, kVaeDim, I.d_qkv.as<std::uint16_t>(), I.stream);
        vae_norm_rope_qkv_f16_kernel<<<dim3(total_rows, kVaeHeads), dim3(32, 2), 0, I.stream>>>(
            I.d_qkv.as<std::uint16_t>(), total_rows, L,
            I.d_rc.as<std::uint16_t>(), I.d_rs.as<std::uint16_t>(), I.cached_pairs);
        launch_flash_attn_f16_d64_batched(I.d_qkv.as<std::uint16_t>(), B, L, kVaeHeads,
                                          I.d_ao.as<std::uint16_t>(), I.stream);
        launch_f16_mma_linear(I.d_ao.as<std::uint16_t>(), total_rows,
                              l.out_w.as<std::uint16_t>(), l.out_b.as<std::uint16_t>(),
                              kVaeDim, kVaeDim, I.d_o.as<std::uint16_t>(), I.stream);
        if (fuse_residual) {
            vae_rmsnorm_f16_kernel<true><<<div_up(total_rows, 8), 256, 0, I.stream>>>(
                I.d_x.as<std::uint16_t>(), l.norm2.as<std::uint16_t>(), total_rows, kVaeDim, kVaeEps,
                I.d_h.as<std::uint16_t>(), I.d_o.as<std::uint16_t>(), l.scale1.as<std::uint16_t>());
        } else {
            vae_scaled_residual_f16_kernel<<<div_up(total_elems, 256), 256, 0, I.stream>>>(
                I.d_x.as<std::uint16_t>(), I.d_o.as<std::uint16_t>(), l.scale1.as<std::uint16_t>(), total_rows, kVaeDim);

            vae_rmsnorm_f16_kernel<<<div_up(total_rows, 8), 256, 0, I.stream>>>(
                I.d_x.as<std::uint16_t>(), l.norm2.as<std::uint16_t>(), total_rows, kVaeDim, kVaeEps, I.d_h.as<std::uint16_t>());
        }
        launch_f16_mma_linear(I.d_h.as<std::uint16_t>(), total_rows,
                              l.w1_w.as<std::uint16_t>(), l.w1_b.as<std::uint16_t>(),
                              2U * kVaeFfn, kVaeDim, I.d_f1.as<std::uint16_t>(), I.stream);
        vae_swiglu_f16_kernel<<<div_up(total_ffn, 256), 256, 0, I.stream>>>(
            I.d_f1.as<std::uint16_t>(), total_rows, kVaeFfn, I.d_sw.as<std::uint16_t>());
        launch_f16_mma_linear(I.d_sw.as<std::uint16_t>(), total_rows,
                              l.w2_w.as<std::uint16_t>(), l.w2_b.as<std::uint16_t>(),
                              kVaeDim, kVaeFfn, I.d_o.as<std::uint16_t>(), I.stream);
        vae_scaled_residual_f16_kernel<<<div_up(total_elems, 256), 256, 0, I.stream>>>(
            I.d_x.as<std::uint16_t>(), I.d_o.as<std::uint16_t>(), l.scale2.as<std::uint16_t>(), total_rows, kVaeDim);
    }

    // 3. Gather patch rows [0, np) from each tile, apply final layernorm + proj_out
    vae_gather_patch_f16_kernel<<<div_up(total_patch_elems, 256), 256, 0, I.stream>>>(
        I.d_x.as<std::uint16_t>(), B, np, L, I.d_patch.as<std::uint16_t>());
    vae_layernorm_f16_kernel<<<div_up(total_patch, 8), 256, 0, I.stream>>>(
        I.d_patch.as<std::uint16_t>(), I.norm_out_w.as<std::uint16_t>(), I.norm_out_b.as<std::uint16_t>(),
        total_patch, kVaeDim, kVaeEps, I.d_emb.as<std::uint16_t>());
    launch_f16_mma_linear(I.d_emb.as<std::uint16_t>(), total_patch,
                          I.proj_out_w.as<std::uint16_t>(), I.proj_out_b.as<std::uint16_t>(),
                          kVaePatchOut, kVaeDim, I.d_proj.as<std::uint16_t>(), I.stream);

    const std::size_t plane = static_cast<std::size_t>(h_px) * w_px;
    const std::size_t tile_rgb_elems = static_cast<std::size_t>(3) * plane;
    std::vector<std::vector<float>> out(B);

    if (host_finalize) {
        const auto h_proj = download_vec<std::uint16_t>(I.d_proj.p, static_cast<std::size_t>(total_patch) * kVaePatchOut, I.stream);

        // 4. Host fallback unpatchify [B][ny*nx][3*16*16] -> B x RGB planar [3][h_px][w_px] (raw, no 0.5*v+0.5 shift!)
        for (std::uint32_t b = 0; b < B; ++b) {
            auto& rgb = out[b];
            rgb.resize(tile_rgb_elems);
            const std::uint16_t* bp = h_proj.data() + static_cast<std::size_t>(b) * np * kVaePatchOut;
            for (int py = 0; py < ny; ++py) {
                for (int px = 0; px < nx; ++px) {
                    const std::size_t tok = static_cast<std::size_t>(py * nx + px) * kVaePatchOut;
                    for (int c = 0; c < 3; ++c) {
                        for (int dy = 0; dy < 16; ++dy) {
                            for (int dx = 0; dx < 16; ++dx) {
                                const float v = vae::h2f(bp[tok + (static_cast<std::size_t>(c) * 16 + dy) * 16 + dx]);
                                rgb[static_cast<std::size_t>(c) * plane + static_cast<std::size_t>(py * 16 + dy) * w_px + (px * 16 + dx)] = v;
                            }
                        }
                    }
                }
            }
        }
    } else {
        // 4. GPU unpatchify [B][ny*nx][3*16*16] FP16 -> [B][3][h_px][w_px] FP32 planar (bit-exact with vae::h2f).
        const std::uint64_t total_rgb = static_cast<std::uint64_t>(B) * tile_rgb_elems;
        I.ensure_rgb(total_rgb);
        const dim3 block(32U, 8U);
        const dim3 grid(div_up(static_cast<std::uint32_t>(w_px), 32U),
                        div_up(static_cast<std::uint32_t>(h_px), 8U),
                        B * 3U);
        vae_unpatchify_f16_to_f32_kernel<<<grid, block, 0, I.stream>>>(
            I.d_proj.as<std::uint16_t>(), B,
            static_cast<std::uint32_t>(ny), static_cast<std::uint32_t>(nx),
            static_cast<std::uint32_t>(h_px), static_cast<std::uint32_t>(w_px),
            I.d_rgb.as<float>());
        check_launch("vae_unpatchify_f16_to_f32");

        const float* d_rgb_p = I.d_rgb.as<float>();
        for (std::uint32_t b = 0; b < B; ++b) {
            out[b].resize(tile_rgb_elems);
            cuda_check(cudaMemcpyAsync(out[b].data(),
                                       d_rgb_p + static_cast<std::size_t>(b) * tile_rgb_elems,
                                       tile_rgb_elems * sizeof(float),
                                       cudaMemcpyDeviceToHost, I.stream), "vae rgb D2H");
        }
        cuda_check(cudaStreamSynchronize(I.stream), "vae rgb sync");
    }
    return out;
}

std::vector<float> CudaVaeDecoder::decode_tile(const std::vector<float>& patch_q, int h_px, int w_px) {
    std::vector<const float*> ptrs{patch_q.data()};
    auto res = decode_tiles_batch(ptrs, h_px, w_px);
    return std::move(res[0]);
}

}  // namespace strix::h3::cuda
