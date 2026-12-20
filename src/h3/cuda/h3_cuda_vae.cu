// MiniMax-H3-Image CUDA sm_120a FP16 Image VAE Decoder (24-layer ViT, width=1024, 16x64 heads).
// Reuses launch_f16_mma_linear (mma.sync m16n8k16 f16) and launch_flash_attn_f16_d64.

#include "h3_cuda_backend.hpp"
#include "h3_cuda_common.cuh"
#include "h3/block/safetensors.hpp"
#include "h3/block/checkpoint_names.hpp"
#include "h3/vae/image.hpp"
#include "h3/vae/vae_ref.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::h3::cuda {

namespace {

constexpr std::uint32_t kVaeDim = 1024;
constexpr std::uint32_t kVaeHeads = 16;
constexpr std::uint32_t kVaeHeadDim = 64;
constexpr std::uint32_t kVaeFfn = 4096;
constexpr std::uint32_t kVaeLayers = 24;
constexpr std::uint32_t kVaeSuffix = 5;  // 1 mask_token + 4 register_tokens
constexpr std::uint32_t kVaePatchOut = 768;  // 3 * 16 * 16
constexpr float kVaeEps = 1e-6F;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffU, v, m);
    return v;
}

__global__ void vae_rmsnorm_f16_kernel(
    const std::uint16_t* __restrict__ x, const std::uint16_t* __restrict__ w,
    std::uint32_t rows, std::uint32_t n, float eps, std::uint16_t* __restrict__ y) {
    const std::uint32_t r = blockIdx.x * 8U + (threadIdx.x >> 5U);
    const unsigned lane = threadIdx.x & 31U;
    if (r >= rows) return;
    const std::uint16_t* xr = x + static_cast<std::uint64_t>(r) * n;
    std::uint16_t* yr = y + static_cast<std::uint64_t>(r) * n;
    float ss = 0.0F;
    for (std::uint32_t c = lane; c < n; c += 32U) {
        const float v = dev_f16_to_f32(xr[c]);
        ss += v * v;
    }
    ss = warp_sum(ss);
    const float inv = rsqrtf(ss / static_cast<float>(n) + eps);
    for (std::uint32_t c = lane; c < n; c += 32U) {
        const float v = dev_f16_to_f32(xr[c]) * inv * (w ? dev_f16_to_f32(w[c]) : 1.0F);
        yr[c] = dev_f32_to_f16_rne(v);
    }
}

__global__ void vae_layernorm_f16_kernel(
    const std::uint16_t* __restrict__ x, const std::uint16_t* __restrict__ w,
    const std::uint16_t* __restrict__ b, std::uint32_t rows, std::uint32_t n,
    float eps, std::uint16_t* __restrict__ y) {
    const std::uint32_t r = blockIdx.x * 8U + (threadIdx.x >> 5U);
    const unsigned lane = threadIdx.x & 31U;
    if (r >= rows) return;
    const std::uint16_t* xr = x + static_cast<std::uint64_t>(r) * n;
    std::uint16_t* yr = y + static_cast<std::uint64_t>(r) * n;
    float sum = 0.0F;
    for (std::uint32_t c = lane; c < n; c += 32U) sum += dev_f16_to_f32(xr[c]);
    const float mean = warp_sum(sum) / static_cast<float>(n);
    float var = 0.0F;
    for (std::uint32_t c = lane; c < n; c += 32U) {
        const float d = dev_f16_to_f32(xr[c]) - mean;
        var += d * d;
    }
    const float inv = rsqrtf(warp_sum(var) / static_cast<float>(n) + eps);
    for (std::uint32_t c = lane; c < n; c += 32U) {
        const float v = (dev_f16_to_f32(xr[c]) - mean) * inv * dev_f16_to_f32(w[c]) + dev_f16_to_f32(b[c]);
        yr[c] = dev_f32_to_f16_rne(v);
    }
}

__global__ void vae_rope_qkv_f16_kernel(
    std::uint16_t* __restrict__ qkv, std::uint32_t rows,
    const std::uint16_t* __restrict__ rc, const std::uint16_t* __restrict__ rs,
    std::uint32_t pairs) {
    // 2D RoPE on first `2*pairs` dims of Q and K inside interleaved QKV [rows][3*1024]
    const std::uint32_t r = blockIdx.x;
    const std::uint32_t h = blockIdx.y;  // 0..15
    const std::uint32_t qk = threadIdx.y;  // 0=Q, 1=K
    const std::uint32_t p = threadIdx.x;   // 0..pairs-1
    if (r >= rows || h >= kVaeHeads || p >= pairs) return;
    const std::uint32_t stride = 3U * kVaeDim;
    std::uint16_t* base = qkv + static_cast<std::uint64_t>(r) * stride + qk * kVaeDim + h * kVaeHeadDim;
    const float x0 = dev_f16_to_f32(base[2U * p]);
    const float x1 = dev_f16_to_f32(base[2U * p + 1U]);
    const float c = dev_f16_to_f32(rc[static_cast<std::uint64_t>(r) * pairs + p]);
    const float s = dev_f16_to_f32(rs[static_cast<std::uint64_t>(r) * pairs + p]);
    base[2U * p] = dev_f32_to_f16_rne(x0 * c - x1 * s);
    base[2U * p + 1U] = dev_f32_to_f16_rne(x0 * s + x1 * c);
}

__global__ void vae_swiglu_f16_kernel(
    const std::uint16_t* __restrict__ f1, std::uint32_t rows, std::uint32_t ffn,
    std::uint16_t* __restrict__ out) {
    const std::uint64_t idx = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::uint64_t total = static_cast<std::uint64_t>(rows) * ffn;
    if (idx >= total) return;
    const std::uint32_t r = static_cast<std::uint32_t>(idx / ffn);
    const std::uint32_t c = static_cast<std::uint32_t>(idx % ffn);
    const float g = dev_f16_to_f32(f1[static_cast<std::uint64_t>(r) * (2U * ffn) + c]);
    const float u = dev_f16_to_f32(f1[static_cast<std::uint64_t>(r) * (2U * ffn) + ffn + c]);
    const float sg = g / (1.0F + expf(-g));
    out[idx] = dev_f32_to_f16_rne(sg * u);
}

__global__ void vae_scaled_residual_f16_kernel(
    std::uint16_t* __restrict__ x, const std::uint16_t* __restrict__ o,
    const std::uint16_t* __restrict__ scale, std::uint32_t rows, std::uint32_t n) {
    const std::uint64_t idx = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::uint64_t total = static_cast<std::uint64_t>(rows) * n;
    if (idx >= total) return;
    const std::uint32_t c = static_cast<std::uint32_t>(idx % n);
    x[idx] = dev_f32_to_f16_rne(dev_f16_to_f32(x[idx]) + dev_f16_to_f32(o[idx]) * dev_f16_to_f32(scale[c]));
}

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
    DevBuf mask_token, register_tokens;
    DevBuf norm_out_w, norm_out_b;
    DevBuf proj_out_w, proj_out_b;
    std::vector<VaeLayerDev> layers;

    // Workspace
    std::uint32_t cap_rows = 0;
    DevBuf d_in, d_x, d_h, d_qkv, d_ao, d_o, d_f1, d_sw, d_proj, d_rc, d_rs;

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
        mask_token = up("decoder.mask_token");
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

    void ensure(std::uint32_t rows, std::uint32_t pairs) {
        if (rows > cap_rows) {
            cap_rows = rows;
            d_in.alloc(static_cast<std::size_t>(rows) * 24 * 2);
            d_x.alloc(static_cast<std::size_t>(rows) * kVaeDim * 2);
            d_h.alloc(static_cast<std::size_t>(rows) * kVaeDim * 2);
            d_qkv.alloc(static_cast<std::size_t>(rows) * 3U * kVaeDim * 2);
            d_ao.alloc(static_cast<std::size_t>(rows) * kVaeDim * 2);
            d_o.alloc(static_cast<std::size_t>(rows) * kVaeDim * 2);
            d_f1.alloc(static_cast<std::size_t>(rows) * 2U * kVaeFfn * 2);
            d_sw.alloc(static_cast<std::size_t>(rows) * kVaeFfn * 2);
            d_proj.alloc(static_cast<std::size_t>(rows) * kVaePatchOut * 2);
        }
        d_rc.alloc(static_cast<std::size_t>(rows) * pairs * 2);
        d_rs.alloc(static_cast<std::size_t>(rows) * pairs * 2);
    }
};

CudaVaeDecoder::CudaVaeDecoder(const std::string& path) : impl_(std::make_unique<Impl>(path)) {}
CudaVaeDecoder::~CudaVaeDecoder() = default;

std::uint64_t CudaVaeDecoder::resident_bytes() const { return impl_->resident; }

std::vector<float> CudaVaeDecoder::decode_tile(const std::vector<float>& patch_q, int h_px, int w_px) {
    auto& I = *impl_;
    const int ny = h_px / 16;
    const int nx = w_px / 16;
    const std::uint32_t np = static_cast<std::uint32_t>(ny * nx);
    const std::uint32_t L = np + kVaeSuffix;

    const auto rope = vae::image_rope_table(ny, nx, false, 2);
    I.ensure(L, static_cast<std::uint32_t>(rope.pairs));

    // Convert patch_q [np * 24] FP32 -> FP16 and upload
    std::vector<std::uint16_t> h_in(static_cast<std::size_t>(np) * 24);
    for (std::size_t i = 0; i < h_in.size(); ++i) h_in[i] = vae::f2h(patch_q[i]);
    std::vector<std::uint16_t> h_rc(rope.c.size()), h_rs(rope.s.size());
    for (std::size_t i = 0; i < rope.c.size(); ++i) {
        h_rc[i] = vae::f2h(rope.c[i]);
        h_rs[i] = vae::f2h(rope.s[i]);
    }
    cuda_check(cudaMemcpyAsync(I.d_in.p, h_in.data(), h_in.size() * 2, cudaMemcpyHostToDevice, I.stream), "vae in");
    cuda_check(cudaMemcpyAsync(I.d_rc.p, h_rc.data(), h_rc.size() * 2, cudaMemcpyHostToDevice, I.stream), "vae rc");
    cuda_check(cudaMemcpyAsync(I.d_rs.p, h_rs.data(), h_rs.size() * 2, cudaMemcpyHostToDevice, I.stream), "vae rs");

    // 1. x_embedder for patch rows
    launch_f16_mma_linear(I.d_in.as<std::uint16_t>(), np,
                          I.x_embed_w.as<std::uint16_t>(), I.x_embed_b.as<std::uint16_t>(),
                          kVaeDim, 24, I.d_x.as<std::uint16_t>(), I.stream);

    // Append 1 mask_token + 4 register_tokens
    auto* suffix_dst = I.d_x.as<std::uint16_t>() + static_cast<std::size_t>(np) * kVaeDim;
    cuda_check(cudaMemcpyAsync(suffix_dst, I.mask_token.p, kVaeDim * 2, cudaMemcpyDeviceToDevice, I.stream), "vae mask");
    cuda_check(cudaMemcpyAsync(suffix_dst + kVaeDim, I.register_tokens.p, 4U * kVaeDim * 2, cudaMemcpyDeviceToDevice, I.stream), "vae reg");

    const std::uint64_t total_elems = static_cast<std::uint64_t>(L) * kVaeDim;
    const std::uint64_t total_ffn = static_cast<std::uint64_t>(L) * kVaeFfn;

    // 2. Run 24 ViT blocks on FP16 Tensor Cores + fused D64 Flash Attention
    for (const auto& l : I.layers) {
        vae_rmsnorm_f16_kernel<<<div_up(L, 8), 256, 0, I.stream>>>(
            I.d_x.as<std::uint16_t>(), l.norm1.as<std::uint16_t>(), L, kVaeDim, kVaeEps, I.d_h.as<std::uint16_t>());
        launch_f16_mma_linear(I.d_h.as<std::uint16_t>(), L,
                              l.qkv_w.as<std::uint16_t>(), l.qkv_b.as<std::uint16_t>(),
                              3U * kVaeDim, kVaeDim, I.d_qkv.as<std::uint16_t>(), I.stream);
        vae_rope_qkv_f16_kernel<<<dim3(L, kVaeHeads), dim3(rope.pairs, 2), 0, I.stream>>>(
            I.d_qkv.as<std::uint16_t>(), L, I.d_rc.as<std::uint16_t>(), I.d_rs.as<std::uint16_t>(),
            static_cast<std::uint32_t>(rope.pairs));
        launch_flash_attn_f16_d64(I.d_qkv.as<std::uint16_t>(), L, kVaeHeads,
                                  I.d_ao.as<std::uint16_t>(), I.stream);
        launch_f16_mma_linear(I.d_ao.as<std::uint16_t>(), L,
                              l.out_w.as<std::uint16_t>(), l.out_b.as<std::uint16_t>(),
                              kVaeDim, kVaeDim, I.d_o.as<std::uint16_t>(), I.stream);
        vae_scaled_residual_f16_kernel<<<div_up(total_elems, 256), 256, 0, I.stream>>>(
            I.d_x.as<std::uint16_t>(), I.d_o.as<std::uint16_t>(), l.scale1.as<std::uint16_t>(), L, kVaeDim);

        vae_rmsnorm_f16_kernel<<<div_up(L, 8), 256, 0, I.stream>>>(
            I.d_x.as<std::uint16_t>(), l.norm2.as<std::uint16_t>(), L, kVaeDim, kVaeEps, I.d_h.as<std::uint16_t>());
        launch_f16_mma_linear(I.d_h.as<std::uint16_t>(), L,
                              l.w1_w.as<std::uint16_t>(), l.w1_b.as<std::uint16_t>(),
                              2U * kVaeFfn, kVaeDim, I.d_f1.as<std::uint16_t>(), I.stream);
        vae_swiglu_f16_kernel<<<div_up(total_ffn, 256), 256, 0, I.stream>>>(
            I.d_f1.as<std::uint16_t>(), L, kVaeFfn, I.d_sw.as<std::uint16_t>());
        launch_f16_mma_linear(I.d_sw.as<std::uint16_t>(), L,
                              l.w2_w.as<std::uint16_t>(), l.w2_b.as<std::uint16_t>(),
                              kVaeDim, kVaeFfn, I.d_o.as<std::uint16_t>(), I.stream);
        vae_scaled_residual_f16_kernel<<<div_up(total_elems, 256), 256, 0, I.stream>>>(
            I.d_x.as<std::uint16_t>(), I.d_o.as<std::uint16_t>(), l.scale2.as<std::uint16_t>(), L, kVaeDim);
    }

    // 3. Final norm + proj_out on patch tokens [0, np)
    vae_layernorm_f16_kernel<<<div_up(np, 8), 256, 0, I.stream>>>(
        I.d_x.as<std::uint16_t>(), I.norm_out_w.as<std::uint16_t>(), I.norm_out_b.as<std::uint16_t>(),
        np, kVaeDim, kVaeEps, I.d_h.as<std::uint16_t>());
    launch_f16_mma_linear(I.d_h.as<std::uint16_t>(), np,
                          I.proj_out_w.as<std::uint16_t>(), I.proj_out_b.as<std::uint16_t>(),
                          kVaePatchOut, kVaeDim, I.d_proj.as<std::uint16_t>(), I.stream);

    const auto h_proj = download_vec<std::uint16_t>(I.d_proj.p, static_cast<std::size_t>(np) * kVaePatchOut, I.stream);

    // 4. Unpatchify [ny*nx][3*16*16] -> RGB planar [3][h_px][w_px] in [0,1]
    std::vector<float> rgb(static_cast<std::size_t>(3) * h_px * w_px);
    const std::size_t plane = static_cast<std::size_t>(h_px) * w_px;
    for (int py = 0; py < ny; ++py) {
        for (int px = 0; px < nx; ++px) {
            const std::size_t tok = static_cast<std::size_t>(py * nx + px) * kVaePatchOut;
            for (int c = 0; c < 3; ++c) {
                for (int dy = 0; dy < 16; ++dy) {
                    for (int dx = 0; dx < 16; ++dx) {
                        const float v = vae::h2f(h_proj[tok + (static_cast<std::size_t>(c) * 16 + dy) * 16 + dx]);
                        rgb[static_cast<std::size_t>(c) * plane + static_cast<std::size_t>(py * 16 + dy) * w_px + (px * 16 + dx)] = v * 0.5F + 0.5F;
                    }
                }
            }
        }
    }
    return rgb;
}

}  // namespace strix::h3::cuda
