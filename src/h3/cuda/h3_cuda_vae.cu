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

#include <cmath>
#include <cstdint>
#include <cstring>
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
constexpr std::uint32_t kVaeRegisters = 4;
constexpr std::uint32_t kVaeSuffix = 5;  // 4 register_tokens + 1 zero row
constexpr std::uint32_t kVaePatchOut = 768;  // 3 * 16 * 16
constexpr float kVaeEps = 1e-5F;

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

// Per-head unit-weight Q/K RMSNorm (eps=1e-5) + split-half 2D RoPE on head-interleaved QKV [M][heads][3][64].
// Grid: (total_rows, heads), Block: (32, 2) -> warp 0 handles Q, warp 1 handles K (2 elems/lane for D=64).
__global__ void vae_norm_rope_qkv_f16_kernel(
    std::uint16_t* __restrict__ qkv, std::uint32_t total_rows, std::uint32_t tile_rows,
    const std::uint16_t* __restrict__ rc, const std::uint16_t* __restrict__ rs,
    std::uint32_t pairs) {
    const std::uint32_t r = blockIdx.x;
    const std::uint32_t h = blockIdx.y;
    const std::uint32_t qk = threadIdx.y;   // 0=Q, 1=K
    const unsigned lane = threadIdx.x;      // 0..31
    if (r >= total_rows || h >= kVaeHeads) return;

    const std::uint32_t stride = 3U * kVaeDim;
    std::uint16_t* base = qkv + static_cast<std::uint64_t>(r) * stride + h * (3U * kVaeHeadDim) + qk * kVaeHeadDim;

    // Load 64 dims (2 per lane) and compute unit-weight RMSNorm
    const float v0 = dev_f16_to_f32(base[lane]);
    const float v1 = dev_f16_to_f32(base[lane + 32U]);
    const float ss = warp_sum(v0 * v0 + v1 * v1);
    const float inv = rsqrtf(ss * (1.0F / 64.0F) + kVaeEps);

    __shared__ float buf[2][64];
    buf[qk][lane] = v0 * inv;
    buf[qk][lane + 32U] = v1 * inv;
    __syncwarp();

    const std::uint32_t r_local = r % tile_rows;
    const std::uint16_t* cr = rc + static_cast<std::uint64_t>(r_local) * pairs;
    const std::uint16_t* sr = rs + static_cast<std::uint64_t>(r_local) * pairs;

    // Split-half RoPE: (p, p + pairs) for p in [0, pairs); dims [2*pairs, 64) stay normalized.
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const std::uint32_t d = lane + static_cast<std::uint32_t>(half * 32);
        float out = buf[qk][d];
        if (d < pairs) {
            const float x0 = buf[qk][d];
            const float x1 = buf[qk][d + pairs];
            const float c = dev_f16_to_f32(cr[d]);
            const float s = dev_f16_to_f32(sr[d]);
            out = x0 * c - x1 * s;
        } else if (d < 2U * pairs) {
            const std::uint32_t p = d - pairs;
            const float x0 = buf[qk][p];
            const float x1 = buf[qk][d];
            const float c = dev_f16_to_f32(cr[p]);
            const float s = dev_f16_to_f32(sr[p]);
            out = x0 * s + x1 * c;
        }
        base[d] = dev_f32_to_f16_rne(out);
    }
}

// Scatter patch embeddings [B*np][1024] into [B][L][1024] and append [4x register_tokens, 1x zero_row] per tile.
__global__ void vae_scatter_suffix_f16_kernel(
    const std::uint16_t* __restrict__ emb,
    const std::uint16_t* __restrict__ regs,
    std::uint32_t batch, std::uint32_t np, std::uint32_t L,
    std::uint16_t* __restrict__ out) {
    const std::uint64_t idx = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::uint64_t total = static_cast<std::uint64_t>(batch) * L * kVaeDim;
    if (idx >= total) return;
    const std::uint32_t c = static_cast<std::uint32_t>(idx % kVaeDim);
    const std::uint64_t row_glob = idx / kVaeDim;
    const std::uint32_t b = static_cast<std::uint32_t>(row_glob / L);
    const std::uint32_t r = static_cast<std::uint32_t>(row_glob % L);
    if (r < np) {
        out[idx] = emb[(static_cast<std::uint64_t>(b) * np + r) * kVaeDim + c];
    } else if (r < np + kVaeRegisters) {
        out[idx] = regs[static_cast<std::uint64_t>(r - np) * kVaeDim + c];
    } else {
        out[idx] = 0;  // last row: zeros (matches precision.hpp:226)
    }
}

// Gather patch rows [0, np) from [B][L][1024] into contiguous [B*np][1024] for norm_out + proj_out.
__global__ void vae_gather_patch_f16_kernel(
    const std::uint16_t* __restrict__ x,
    std::uint32_t batch, std::uint32_t np, std::uint32_t L,
    std::uint16_t* __restrict__ out) {
    const std::uint64_t idx = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::uint64_t total = static_cast<std::uint64_t>(batch) * np * kVaeDim;
    if (idx >= total) return;
    const std::uint32_t c = static_cast<std::uint32_t>(idx % kVaeDim);
    const std::uint64_t p_glob = idx / kVaeDim;
    const std::uint32_t b = static_cast<std::uint32_t>(p_glob / np);
    const std::uint32_t p = static_cast<std::uint32_t>(p_glob % np);
    out[idx] = x[(static_cast<std::uint64_t>(b) * L + p) * kVaeDim + c];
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
    DevBuf register_tokens;
    DevBuf norm_out_w, norm_out_b;
    DevBuf proj_out_w, proj_out_b;
    std::vector<VaeLayerDev> layers;

    // Workspace (sized for max total_rows = B * L)
    std::uint32_t cap_rows = 0;
    std::uint32_t cap_patch_rows = 0;
    DevBuf d_in, d_emb, d_x, d_h, d_qkv, d_ao, d_o, d_f1, d_sw, d_patch, d_proj;

    // Cached RoPE table keyed by (ny, nx)
    int cached_ny = -1, cached_nx = -1;
    std::uint32_t cached_pairs = 0;
    DevBuf d_rc, d_rs;

    // Reusable host staging buffer for transposed FP16 input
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
            cap_rows = total_rows;
            d_x.alloc(static_cast<std::size_t>(total_rows) * kVaeDim * 2);
            d_h.alloc(static_cast<std::size_t>(total_rows) * kVaeDim * 2);
            d_qkv.alloc(static_cast<std::size_t>(total_rows) * 3U * kVaeDim * 2);
            d_ao.alloc(static_cast<std::size_t>(total_rows) * kVaeDim * 2);
            d_o.alloc(static_cast<std::size_t>(total_rows) * kVaeDim * 2);
            d_f1.alloc(static_cast<std::size_t>(total_rows) * 2U * kVaeFfn * 2);
            d_sw.alloc(static_cast<std::size_t>(total_rows) * kVaeFfn * 2);
        }
        if (total_patch_rows > cap_patch_rows) {
            cap_patch_rows = total_patch_rows;
            d_in.alloc(static_cast<std::size_t>(total_patch_rows) * 24 * 2);
            d_emb.alloc(static_cast<std::size_t>(total_patch_rows) * kVaeDim * 2);
            d_patch.alloc(static_cast<std::size_t>(total_patch_rows) * kVaeDim * 2);
            d_proj.alloc(static_cast<std::size_t>(total_patch_rows) * kVaePatchOut * 2);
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

    I.ensure_rope(ny, nx);
    I.ensure(total_rows, total_patch);

    // Transpose each tile's post_quant [24][np] -> [np][24] and convert FP32 -> FP16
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
        vae_scaled_residual_f16_kernel<<<div_up(total_elems, 256), 256, 0, I.stream>>>(
            I.d_x.as<std::uint16_t>(), I.d_o.as<std::uint16_t>(), l.scale1.as<std::uint16_t>(), total_rows, kVaeDim);

        vae_rmsnorm_f16_kernel<<<div_up(total_rows, 8), 256, 0, I.stream>>>(
            I.d_x.as<std::uint16_t>(), l.norm2.as<std::uint16_t>(), total_rows, kVaeDim, kVaeEps, I.d_h.as<std::uint16_t>());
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

    const auto h_proj = download_vec<std::uint16_t>(I.d_proj.p, static_cast<std::size_t>(total_patch) * kVaePatchOut, I.stream);

    // 4. Unpatchify [B][ny*nx][3*16*16] -> B x RGB planar [3][h_px][w_px] (raw, no 0.5*v+0.5 shift!)
    std::vector<std::vector<float>> out(B);
    const std::size_t plane = static_cast<std::size_t>(h_px) * w_px;
    for (std::uint32_t b = 0; b < B; ++b) {
        auto& rgb = out[b];
        rgb.resize(static_cast<std::size_t>(3) * plane);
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
    return out;
}

std::vector<float> CudaVaeDecoder::decode_tile(const std::vector<float>& patch_q, int h_px, int w_px) {
    std::vector<const float*> ptrs{patch_q.data()};
    auto res = decode_tiles_batch(ptrs, h_px, w_px);
    return std::move(res[0]);
}

}  // namespace strix::h3::cuda
