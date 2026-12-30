// HIP kernels of the H3 ViT3D video decoder (gfx1151, wave32, v_wmma_f32_16x16x16_f16).
// All kernels are deterministic and batch invariant: every output element's reduction order is fixed by its
// own index (row / column / head), never by the row count, the grid or the rank that runs it.
//
// FP16 rounding points follow the reference module (see vae_ref.hpp): one FP32 computation and one FP16
// rounding per tensor op; linears accumulate K16 tiles in ascending order into one FP32 accumulator.

#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "strix/env_flags.hpp"
#include "strix/hip_check.hpp"
#include "h3/vae/vae_kernels.hpp"
#include "core/f16_tile_gemm_rows.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace strix::h3::vae::gpu {

namespace {
using namespace strix::core::f16_tile_gemm::rows;
typedef _Float16 h8 __attribute__((ext_vector_type(8)));

void check(hipError_t e, const char* what) {
    ::strix::hip_check_prefixed("h3 vae hip: ", e, what);
}
void launched(const char* what) { check(hipGetLastError(), what); }

__device__ __forceinline__ void st16(_Float16* p, h16 v) {
    typedef unsigned u32x8 __attribute__((ext_vector_type(8)));
    const u32x8 u = __builtin_bit_cast(u32x8, v);
    *reinterpret_cast<u32x4*>(p) = u32x4{u[0], u[1], u[2], u[3]};
    *reinterpret_cast<u32x4*>(p + 8) = u32x4{u[4], u[5], u[6], u[7]};
}

// The reference sanitizes the FP16 attention output: NaN -> 0, +-Inf -> +-65504 (largest finite FP16).
__device__ __forceinline__ _Float16 nan_to_num16(const _Float16 v) {
    const unsigned short b = __builtin_bit_cast(unsigned short, v);
    if ((b & 0x7c00U) != 0x7c00U) return v;
    if (b & 0x03ffU) return r16(0.0F);
    return __builtin_bit_cast(_Float16, static_cast<unsigned short>((b & 0x8000U) | 0x7bffU));
}

// Block-wide FP32 sum, fixed tree: lane-strided partials, wave shuffles (xor 16..1), then the waves in order.
template <unsigned Threads> __device__ float block_sum(float v, float* red) {
    for (unsigned d = 16; d; d >>= 1U) v += __shfl_xor(v, int(d), 32);
    const unsigned w = threadIdx.x / 32U;
    if (threadIdx.x % 32U == 0U) red[w] = v;
    __syncthreads();
    float s = 0.0F;
#pragma unroll
    for (unsigned i = 0; i < Threads / 32U; ++i) s += red[i];
    __syncthreads();
    return s;
}

// ---------------------------------------------------------------------------------------------------------
// RMSNorm (weighted) and LayerNorm (weight + bias): one width/8-thread block per row.
// Eight consecutive features per thread; width 2048 retains its original reduction tree.
template <unsigned Width>
__global__ __launch_bounds__(Width / 8U) void rms_norm_kernel(const _Float16* __restrict__ x, const _Float16* __restrict__ w,
                                                       _Float16* __restrict__ y, unsigned width, float eps) {
    __shared__ float red[Width / 256U];
    const std::size_t row = blockIdx.x;
    const unsigned c0 = threadIdx.x * 8U;
    float v[8];
    float ss = 0.0F;
    const h8 xv = *reinterpret_cast<const h8*>(x + row * width + c0);
#pragma unroll
    for (unsigned k = 0; k < 8U; ++k) { v[k] = h(xv[k]); ss += v[k] * v[k]; }
    const float total = block_sum<Width / 8U>(ss, red);
    const float inv = 1.0F / sqrtf(total / float(width) + eps);
    const h8 wv = *reinterpret_cast<const h8*>(w + c0);
    h8 out;
#pragma unroll
    for (unsigned k = 0; k < 8U; ++k) out[k] = r16((v[k] * inv) * h(wv[k]));
    *reinterpret_cast<h8*>(y + row * width + c0) = out;
}

template <unsigned Width>
__global__ __launch_bounds__(Width / 8U) void layer_norm_kernel(const _Float16* __restrict__ x, const _Float16* __restrict__ w,
                                                         const _Float16* __restrict__ b, _Float16* __restrict__ y,
                                                         unsigned width, float eps,
                                                         unsigned x_stride_rows = 0U, unsigned y_stride_rows = 0U) {
    __shared__ float red[Width / 256U];
    const std::size_t tile = blockIdx.y;
    const std::size_t row = blockIdx.x;
    const std::size_t xrow = tile * x_stride_rows + row;
    const std::size_t yrow = tile * y_stride_rows + row;
    const unsigned c0 = threadIdx.x * 8U;
    float v[8];
    float s = 0.0F;
    const h8 xv = *reinterpret_cast<const h8*>(x + xrow * width + c0);
#pragma unroll
    for (unsigned k = 0; k < 8U; ++k) { v[k] = h(xv[k]); s += v[k]; }
    const float mu = block_sum<Width / 8U>(s, red) / float(width);
    float q = 0.0F;
#pragma unroll
    for (unsigned k = 0; k < 8U; ++k) { const float d = v[k] - mu; q += d * d; }
    const float var = block_sum<Width / 8U>(q, red) / float(width);
    const float inv = 1.0F / sqrtf(var + eps);
    const h8 wv = *reinterpret_cast<const h8*>(w + c0), bv = *reinterpret_cast<const h8*>(b + c0);
    h8 out;
#pragma unroll
    for (unsigned k = 0; k < 8U; ++k) out[k] = r16(((v[k] - mu) * inv) * h(wv[k]) + h(bv[k]));
    *reinterpret_cast<h8*>(y + yrow * width + c0) = out;
}

// ---------------------------------------------------------------------------------------------------------
// STRIX_H3_VAE_GEMM=0: the simple 128 x 128 kernel (same bits, slower).
int tiled_override = -1;
bool use_tiled() {
    static const bool on = strix::envcfg::flag("STRIX_H3_VAE_GEMM", true);
    return tiled_override < 0 ? on : tiled_override != 0;
}
// Block tile choice (routing only: every tile gives the same bits, each output's K16 order is fixed).
// 0: 128 x 256 (8 waves), 1: 256 x 256 (16 waves), 2: 256 x 128 (8 waves), 3: 128 x 128 (4 waves).
// STRIX_H3_VAE_TILE=<0..3> forces one for every GEMM; set_gemm_tile() for the bench.
int tile_override = -1;
// Defaults measured at M = 1797 (gfx1151): qkv (N 6144) 256 x 128 26.4 TF; w1 + swiglu (N 16384)
// 128 x 128 30.1 TF; w2 (K 8192) 256 x 256 21.2 TF; out (2048 x 2048) and the rest 128 x 256.
unsigned tile_for(unsigned M, unsigned N, unsigned K, unsigned mode) {
    if (tile_override >= 0) return unsigned(tile_override);
    static const int env = strix::envcfg::integer("STRIX_H3_VAE_TILE", -1);
    if (env >= 0 && env <= 3) return unsigned(env);
    (void)M;
    if (mode == 3U) return 3U;
    if (N == 6144U) return 2U;
    if (K >= 8192U) return 1U;
    return 0U;
}
template <unsigned BM, unsigned BN, unsigned Mode, bool Conv = false> void launch_bmbn(const _Float16* A, unsigned lda, const _Float16* W,
        const _Float16* bias, const _Float16* scale, _Float16* C, unsigned ldc, unsigned M, unsigned N, unsigned K, hipStream_t st,
        gpu::ConvGeom geo = {}) {
    static const bool group_rows = strix::envcfg::flag("STRIX_H3_VAE_GROUP_ROWS", false);
    const auto raster = GroupedRaster::grid((M + BM - 1U) / BM, N / BN, !Conv && M > 4096U && group_rows);
    STRIX_HIP_LAUNCH(Rdna3Layout, gemm_tiled_kernel<BM, BN, Mode, Conv, gpu::ConvGeom>
                     <<<dim3(raster.x, raster.y), (BM / 64U) * (BN / 64U) * 32U, 0, st>>>
                     (A, lda, W, bias, scale, C, ldc, M, N, K, geo));
}
template <unsigned Mode> void launch_tiled(const _Float16* A, unsigned lda, const _Float16* W, const _Float16* bias, const _Float16* scale,
                                           _Float16* C, unsigned ldc, unsigned M, unsigned N, unsigned K, hipStream_t st) {
    switch (tile_for(M, N, K, Mode)) {
        case 1U: launch_bmbn<256U, 256U, Mode>(A, lda, W, bias, scale, C, ldc, M, N, K, st); break;
        case 2U: launch_bmbn<256U, 128U, Mode>(A, lda, W, bias, scale, C, ldc, M, N, K, st); break;
        case 3U: launch_bmbn<128U, 128U, Mode>(A, lda, W, bias, scale, C, ldc, M, N, K, st); break;
        default: launch_bmbn<128U, 256U, Mode>(A, lda, W, bias, scale, C, ldc, M, N, K, st); break;
    }
}

// ---------------------------------------------------------------------------------------------------------
// gated SiLU: g[r][n] = fp16(fp16(silu(h[r][n])) * h[r][8192 + n])
template <unsigned Ff>
__global__ __launch_bounds__(256) void swiglu_kernel(const _Float16* __restrict__ hbuf, _Float16* __restrict__ g, unsigned rows) {
    const std::size_t i = std::size_t(blockIdx.x) * 256U + threadIdx.x;
    if (i >= std::size_t(rows) * Ff) return;
    const std::size_t r = i / Ff, n = i % Ff;
    const float gate = h(hbuf[r * (2U * Ff) + n]), up = h(hbuf[r * (2U * Ff) + Ff + n]);
    const float si = h(r16(gate / (1.0F + expf(-gate))));
    g[i] = r16(si * up);
}

// ---------------------------------------------------------------------------------------------------------
// Per-head RMSNorm (unit weight, eps 1e-5) + split-half RoPE on [0, 2*Pairs); v copied.
// qkv [L][Heads*192] (head h: q/k/v at 192h + 0/64/128) -> Q/K/V [Heads][Lp][64].
// RoPE [L][Pairs] FP16 cos/sin. One thread per (token, head, q|k|v).
template <unsigned Heads, unsigned Pairs>
__global__ __launch_bounds__(256) void rms_rope_kernel(const _Float16* __restrict__ qkv, const _Float16* __restrict__ rc,
                                                       const _Float16* __restrict__ rs, _Float16* __restrict__ Q,
                                                       _Float16* __restrict__ Kh, _Float16* __restrict__ V, unsigned L, unsigned Lp) {
    const std::size_t tile = blockIdx.y;
    const unsigned item = blockIdx.x * 256U + threadIdx.x;
    if (item >= Lp * Heads * 3U) return;
    const unsigned which = item % 3U, hd = (item / 3U) % Heads, tok = item / (Heads * 3U);
    _Float16* dst = (which == 0U ? Q : which == 1U ? Kh : V) + ((tile * Heads + std::size_t(hd)) * Lp + tok) * 64U;
    if (tok >= L) {  // padding rows [L, Lp): zeroed on every call (no stale values from an earlier, larger call)
#pragma unroll
        for (unsigned d = 0; d < 64U; d += 8U) *reinterpret_cast<h8*>(dst + d) = h8{};
        return;
    }
    const _Float16* src = qkv + (tile * L + std::size_t(tok)) * (Heads * 192U) + hd * 192U + which * 64U;
    if (which == 2U) {
#pragma unroll
        for (unsigned d = 0; d < 64U; d += 8U) *reinterpret_cast<h8*>(dst + d) = *reinterpret_cast<const h8*>(src + d);
        return;
    }
    float n[64];
    float ss = 0.0F;
#pragma unroll
    for (unsigned d = 0; d < 64U; ++d) { n[d] = h(src[d]); ss += n[d] * n[d]; }
    const float inv = 1.0F / sqrtf(ss / 64.0F + 1e-5F);
#pragma unroll
    for (unsigned d = 0; d < 64U; ++d) n[d] = h(r16(n[d] * inv));
#pragma unroll
    for (unsigned i = 0; i < Pairs; ++i) {
        const float c = h(rc[tok * Pairs + i]), s = h(rs[tok * Pairs + i]);
        const float x0 = n[i], x1 = n[i + Pairs];
        dst[i] = r16(h(r16(x0 * c)) + x1 * -s);
        dst[i + Pairs] = r16(h(r16(x1 * c)) + x0 * s);
    }
#pragma unroll
    for (unsigned d = (2U * Pairs); d < 64U; ++d) dst[d] = r16(n[d]);
}

// ---------------------------------------------------------------------------------------------------------
// Non-causal attention, head dim 64, one call's L tokens (keys masked past L). Block = 8 waves = 128 queries
// of one head; each wave owns 16 queries. Per 64-key step: S^T = K Q^T (keys on the WMMA rows, queries on
// the columns: each lane holds 8 scores of its own query, the other parity in lane ^ 16), online softmax in
// FP32 (exp2 of scaled scores), P rounded to FP16 for O^T += V^T P^T. Key order is ascending and fixed.
// Q, K, V: [32][Lp][64] (rows L..Lp zero); O: [L][2048], column 64 h + d.
constexpr unsigned kAQ = 128U, kAK = 64U, kAPitch = 72U;
template <unsigned Width>
__global__ __launch_bounds__(256) void attention_kernel(const _Float16* __restrict__ Q, const _Float16* __restrict__ Kh,
                                                        const _Float16* __restrict__ V, _Float16* __restrict__ O,
                                                        unsigned L, unsigned Lp) {
    __shared__ __align__(16) _Float16 ks[kAK * kAPitch];   // [key][d]
    __shared__ __align__(16) _Float16 vt[64U * kAPitch];   // [d][key]
    constexpr unsigned heads = Width / 64U;
    const unsigned t = threadIdx.x, lane = t % 32U, wave = t / 32U;
    const unsigned tile = blockIdx.y / heads, hd = blockIdx.y % heads;
    const unsigned q0 = blockIdx.x * kAQ + wave * 16U;
    const std::size_t kv_base = (std::size_t(tile) * heads + hd) * Lp * 64U;
    const _Float16* qh = Q + kv_base;
    const _Float16* kh = Kh + kv_base;
    const _Float16* vh = V + kv_base;
    const unsigned myq = min(q0 + lane % 16U, Lp - 1U);
    h16 qf[4];
#pragma unroll
    for (unsigned dt = 0; dt < 4U; ++dt) qf[dt] = ld16(qh + std::size_t(myq) * 64U + 16U * dt);
    f8 o[4];
#pragma unroll
    for (unsigned dt = 0; dt < 4U; ++dt) o[dt] = f8{};
    float mrow = -INFINITY, lrow = 0.0F;
    const float sl2 = 0.125F * 1.4426950408889634F;  // 1/sqrt(64) * log2(e)
    const bool upper = lane >= 16U;
    for (unsigned k0 = 0; k0 < L; k0 += kAK) {
        __syncthreads();
        {   // stage 64 keys: thread t loads key t / 4, halves 16 (t % 4) .. + 15 of K and V
            const unsigned kr = t / 4U, kc = 16U * (t % 4U);
            const std::size_t g = std::size_t(k0 + kr) * 64U + kc;  // k0 + kr < Lp
            // keys >= L are staged as zeros (not loaded): the WMMA result must not depend on padding contents, even
            // where P is exactly 0 (a V entry under P = 0 can still move the f32 result by an ulp on this target)
            const bool live = k0 + kr < L;
            const h16 kv = live ? ld16(kh + g) : h16{};
            const h16 vv = live ? ld16(vh + g) : h16{};
            st16(ks + kr * kAPitch + kc, kv);
#pragma unroll
            for (unsigned d = 0; d < 16U; ++d) vt[(kc + d) * kAPitch + kr] = vv[d];
        }
        __syncthreads();
        f8 s[4];
#pragma unroll
        for (unsigned j = 0; j < 4U; ++j) {
            s[j] = f8{};
#pragma unroll
            for (unsigned dt = 0; dt < 4U; ++dt) {
                const h16 kf = ld16(ks + (16U * j + lane % 16U) * kAPitch + 16U * dt);
                s[j] = STRIX_HIP_WMMA_F16(kf, qf[dt], s[j]);
            }
        }
        // s[j][e] = score(query lane % 16, key k0 + 16 j + 2 e + lane / 16)
        float mx = mrow;
#pragma unroll
        for (unsigned j = 0; j < 4U; ++j)
#pragma unroll
            for (unsigned e = 0; e < 8U; ++e) {
                const unsigned key = k0 + 16U * j + 2U * e + (upper ? 1U : 0U);
                s[j][e] = key < L ? s[j][e] * sl2 : -INFINITY;
                mx = fmaxf(mx, s[j][e]);
            }
        mx = fmaxf(mx, __shfl_xor(mx, 16, 32));
        const float alpha = exp2f(mrow - mx);  // mrow = -inf on the first step: alpha = 0
        float ps = 0.0F;
        h16 pf[4];
#pragma unroll
        for (unsigned j = 0; j < 4U; ++j) {
#pragma unroll
            for (unsigned e = 0; e < 8U; ++e) {
                const float p = exp2f(s[j][e] - mx);
                s[j][e] = p;
                ps += p;
            }
#pragma unroll
            for (unsigned e = 0; e < 8U; ++e) {
                const float other = __shfl_xor(s[j][e], 16, 32);
                pf[j][2U * e] = r16(upper ? other : s[j][e]);
                pf[j][2U * e + 1U] = r16(upper ? s[j][e] : other);
            }
        }
        ps += __shfl_xor(ps, 16, 32);
        lrow = lrow * alpha + ps;
        mrow = mx;
#pragma unroll
        for (unsigned dt = 0; dt < 4U; ++dt) {
            o[dt] *= alpha;
#pragma unroll
            for (unsigned j = 0; j < 4U; ++j) {
                const h16 vf = ld16(vt + (16U * dt + lane % 16U) * kAPitch + 16U * j);
                o[dt] = STRIX_HIP_WMMA_F16(vf, pf[j], o[dt]);
            }
        }
    }
    // o[dt][e] = O^T[d = 16 dt + 2 e + lane / 16][query lane % 16]
    const unsigned q = q0 + lane % 16U;
    if (q >= L) return;
    const float inv = 1.0F / lrow;
#pragma unroll
    for (unsigned dt = 0; dt < 4U; ++dt)
#pragma unroll
        for (unsigned e = 0; e < 8U; ++e) {
            const unsigned d = 16U * dt + 2U * e + (upper ? 1U : 0U);
            O[(std::size_t(tile) * L + q) * Width + hd * 64U + d] = nan_to_num16(r16(o[dt][e] * inv));
        }
}

// ---------------------------------------------------------------------------------------------------------
// x_embedder (24 -> 2048) on the decoder input [24][P] (channel-major), the reference's two roundings
// (matmul to FP16, then + bias); rows P..P+3 = register tokens, row P+4 = zeros.
template <unsigned Width>
__global__ __launch_bounds__(256) void embed_kernel(const _Float16* __restrict__ zin, const _Float16* __restrict__ w,
                                                    const _Float16* __restrict__ b, const _Float16* __restrict__ reg,
                                                    _Float16* __restrict__ x, unsigned P) {
    const std::size_t tile = blockIdx.y;
    const std::size_t i = std::size_t(blockIdx.x) * 256U + threadIdx.x;
    if (i >= std::size_t(P + 5U) * Width) return;
    const unsigned r = unsigned(i / Width), n = unsigned(i % Width);
    _Float16* x_tile = x + tile * std::size_t(P + 5U) * Width;
    const _Float16* zin_tile = zin + tile * std::size_t(24U) * P;
    if (r >= P) {
        x_tile[i] = r < P + 4U ? reg[(r - P) * Width + n] : r16(0.0F);
        return;
    }
    float acc[8] = {};
#pragma unroll
    for (unsigned c = 0; c < 24U; ++c) acc[c % 8U] += h(zin_tile[std::size_t(c) * P + r]) * h(w[n * 24U + c]);
    const float s = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    x_tile[i] = r16(h(r16(s)) + h(b[n]));
}
}  // namespace

void set_gemm_tiled(int on) { tiled_override = on; }
void set_gemm_tile(int tile) { tile_override = tile; }
void rms_norm(const _Float16* x, const _Float16* w, _Float16* y, unsigned rows, hipStream_t st, unsigned width) {
    if (width == 2048U) STRIX_HIP_LAUNCH(Rdna3Layout, rms_norm_kernel<2048U><<<rows, 256, 0, st>>>(x, w, y, width, 1e-5F));
    else if (width == 1024U) STRIX_HIP_LAUNCH(Rdna3Layout, rms_norm_kernel<1024U><<<rows, 128, 0, st>>>(x, w, y, width, 1e-5F));
    else throw std::invalid_argument("h3 vae norm: unsupported width");
    launched("rms_norm");
}
void layer_norm(const _Float16* x, const _Float16* w, const _Float16* b, _Float16* y, unsigned rows, hipStream_t st, unsigned width) {
    if (width == 2048U) STRIX_HIP_LAUNCH(Rdna3Layout, layer_norm_kernel<2048U><<<rows, 256, 0, st>>>(x, w, b, y, width, 1e-5F));
    else if (width == 1024U) STRIX_HIP_LAUNCH(Rdna3Layout, layer_norm_kernel<1024U><<<rows, 128, 0, st>>>(x, w, b, y, width, 1e-5F));
    else throw std::invalid_argument("h3 vae norm: unsupported width");
    launched("layer_norm");
}
void gemm(const _Float16* A, unsigned lda, const _Float16* W, const _Float16* bias, _Float16* C, unsigned ldc,
          unsigned M, unsigned N, unsigned K, hipStream_t st) {
    if (N % kGBN || K % kGBK || M == 0) throw std::invalid_argument("h3 vae gemm: N % 128, K % 32");
    if (use_tiled() && N % 256U == 0 && K % 64U == 0 && M > 0) { launch_tiled<0>(A, lda, W, bias, nullptr, C, ldc, M, N, K, st); launched("gemm"); return; }
    STRIX_HIP_LAUNCH(Rdna3Layout, gemm_kernel<0><<<dim3(N / kGBN, (M + kGBM - 1U) / kGBM), 256, 0, st>>>(A, lda, W, bias, nullptr, C, ldc, M, N, K));
    launched("gemm");
}
void gemm_residual(const _Float16* A, unsigned lda, const _Float16* W, const _Float16* bias, const _Float16* scale,
                   _Float16* X, unsigned ldx, unsigned M, unsigned N, unsigned K, hipStream_t st) {
    if (N % kGBN || K % kGBK || M == 0) throw std::invalid_argument("h3 vae gemm: N % 128, K % 32");
    if (use_tiled() && N % 256U == 0 && K % 64U == 0 && M > 0) { launch_tiled<1>(A, lda, W, bias, scale, X, ldx, M, N, K, st); launched("gemm_residual"); return; }
    STRIX_HIP_LAUNCH(Rdna3Layout, gemm_kernel<1><<<dim3(N / kGBN, (M + kGBM - 1U) / kGBM), 256, 0, st>>>(A, lda, W, bias, scale, X, ldx, M, N, K));
    launched("gemm_residual");
}
void gemm_add(const _Float16* A, unsigned lda, const _Float16* W, const _Float16* bias, const _Float16* R, _Float16* C, unsigned ldc,
              unsigned M, unsigned N, unsigned K, hipStream_t st) {
    if (use_tiled() && N % 256U == 0 && K % 64U == 0 && M > 0) { launch_tiled<2>(A, lda, W, bias, R, C, ldc, M, N, K, st); launched("gemm_add"); return; }
    if (N % kGBN || K % kGBK || M == 0) throw std::invalid_argument("h3 vae gemm: N % 128, K % 32");
    STRIX_HIP_LAUNCH(Rdna3Layout, gemm_kernel<2><<<dim3(N / kGBN, (M + kGBM - 1U) / kGBM), 256, 0, st>>>(A, lda, W, bias, R, C, ldc, M, N, K));
    launched("gemm_add");
}
void gemm_swiglu(const _Float16* A, unsigned lda, const _Float16* Wp, const _Float16* bp, _Float16* G, unsigned ldg,
                 unsigned M, unsigned N, unsigned K, hipStream_t st) {
    if (N % 256U || K % 64U || M == 0) throw std::invalid_argument("h3 vae gemm_swiglu: N % 256, K % 64");
    launch_tiled<3>(A, lda, Wp, bp, nullptr, G, ldg, M, N, K, st);
    launched("gemm_swiglu");
}
void conv_gemm(const _Float16* x, const ConvGeom& geo, const _Float16* W, const _Float16* bias, const _Float16* R, _Float16* C,
               unsigned ldc, unsigned M, unsigned N, unsigned Kp, hipStream_t st) {
    if (geo.C % 32 || Kp % 64U || N % 128U || M == 0) throw std::invalid_argument("h3 vae conv_gemm: C % 32, Kp % 64, N % 128");
    // same tile family as the explicit form; routing by N only (any tile gives the same bits)
    if (R) {
        if (N % 256U == 0U) launch_bmbn<128U, 256U, 2U, true>(x, 0U, W, bias, R, C, ldc, M, N, Kp, st, geo);
        else launch_bmbn<128U, 128U, 2U, true>(x, 0U, W, bias, R, C, ldc, M, N, Kp, st, geo);
    } else {
        if (N % 256U == 0U) launch_bmbn<128U, 256U, 0U, true>(x, 0U, W, bias, nullptr, C, ldc, M, N, Kp, st, geo);
        else launch_bmbn<128U, 128U, 0U, true>(x, 0U, W, bias, nullptr, C, ldc, M, N, Kp, st, geo);
    }
    launched("conv_gemm");
}
void swiglu(const _Float16* hbuf, _Float16* g, unsigned rows, hipStream_t st, unsigned ff) {
    const unsigned blocks = unsigned((std::size_t(rows) * ff + 255U) / 256U);
    if (ff == 8192U) STRIX_HIP_LAUNCH(Rdna3Layout, swiglu_kernel<8192U><<<blocks, 256, 0, st>>>(hbuf, g, rows));
    else if (ff == 4096U) STRIX_HIP_LAUNCH(Rdna3Layout, swiglu_kernel<4096U><<<blocks, 256, 0, st>>>(hbuf, g, rows));
    else throw std::invalid_argument("h3 vae swiglu: unsupported width");
    launched("swiglu");
}
void rms_rope(const _Float16* qkv, const _Float16* rc, const _Float16* rs, _Float16* Q, _Float16* K, _Float16* V,
              unsigned L, unsigned Lp, hipStream_t st, unsigned heads, unsigned pairs) {
    const unsigned blocks = (Lp * heads * 3U + 255U) / 256U;
    if (heads == 32U && pairs == 24U) STRIX_HIP_LAUNCH(Rdna3Layout, rms_rope_kernel<32U, 24U><<<blocks, 256, 0, st>>>(qkv, rc, rs, Q, K, V, L, Lp));
    else if (heads == 16U && pairs == 16U) STRIX_HIP_LAUNCH(Rdna3Layout, rms_rope_kernel<16U, 16U><<<blocks, 256, 0, st>>>(qkv, rc, rs, Q, K, V, L, Lp));
    else throw std::invalid_argument("h3 vae rope: unsupported head/pair geometry");
    launched("rms_rope");
}
void attention(const _Float16* Q, const _Float16* K, const _Float16* V, _Float16* O, unsigned L, unsigned Lp, hipStream_t st, unsigned width) {
    if (Lp % kAK) throw std::invalid_argument("h3 vae attention: Lp % 64");
    if (width == 2048U) STRIX_HIP_LAUNCH(Rdna3Layout, attention_kernel<2048U><<<dim3((L + kAQ - 1U) / kAQ, 32U), 256, 0, st>>>(Q, K, V, O, L, Lp));
    else if (width == 1024U) STRIX_HIP_LAUNCH(Rdna3Layout, attention_kernel<1024U><<<dim3((L + kAQ - 1U) / kAQ, 16U), 256, 0, st>>>(Q, K, V, O, L, Lp));
    else throw std::invalid_argument("h3 vae attention: unsupported width");
    launched("attention");
}
void embed(const _Float16* zin, const _Float16* w, const _Float16* b, const _Float16* reg, _Float16* x, unsigned P, hipStream_t st, unsigned width) {
    const unsigned blocks = unsigned((std::size_t(P + 5U) * width + 255U) / 256U);
    if (width == 2048U) STRIX_HIP_LAUNCH(Rdna3Layout, embed_kernel<2048U><<<blocks, 256, 0, st>>>(zin, w, b, reg, x, P));
    else if (width == 1024U) STRIX_HIP_LAUNCH(Rdna3Layout, embed_kernel<1024U><<<blocks, 256, 0, st>>>(zin, w, b, reg, x, P));
    else throw std::invalid_argument("h3 vae embed: unsupported width");
    launched("embed");
}
void layer_norm_batch(const _Float16* x, const _Float16* w, const _Float16* b, _Float16* y,
                      unsigned rows, unsigned x_stride_rows, unsigned y_stride_rows,
                      unsigned batch, hipStream_t st, unsigned width) {
    if (rows == 0U || batch == 0U || batch > 65535U)
        throw std::invalid_argument("h3 vae norm batch: invalid grid");
    const dim3 grid(rows, batch);
    if (width == 2048U) STRIX_HIP_LAUNCH(Rdna3Layout, layer_norm_kernel<2048U><<<grid, 256, 0, st>>>(x, w, b, y, width, 1e-5F, x_stride_rows, y_stride_rows));
    else if (width == 1024U) STRIX_HIP_LAUNCH(Rdna3Layout, layer_norm_kernel<1024U><<<grid, 128, 0, st>>>(x, w, b, y, width, 1e-5F, x_stride_rows, y_stride_rows));
    else throw std::invalid_argument("h3 vae norm batch: unsupported width");
    launched("layer_norm_batch");
}
void rms_rope_batch(const _Float16* qkv, const _Float16* rc, const _Float16* rs, _Float16* Q, _Float16* K, _Float16* V,
                    unsigned L, unsigned Lp, unsigned batch, hipStream_t st, unsigned heads, unsigned pairs) {
    if (batch == 0U || batch > 65535U)
        throw std::invalid_argument("h3 vae rope batch: invalid batch");
    const dim3 grid((Lp * heads * 3U + 255U) / 256U, batch);
    if (heads == 32U && pairs == 24U) STRIX_HIP_LAUNCH(Rdna3Layout, rms_rope_kernel<32U, 24U><<<grid, 256, 0, st>>>(qkv, rc, rs, Q, K, V, L, Lp));
    else if (heads == 16U && pairs == 16U) STRIX_HIP_LAUNCH(Rdna3Layout, rms_rope_kernel<16U, 16U><<<grid, 256, 0, st>>>(qkv, rc, rs, Q, K, V, L, Lp));
    else throw std::invalid_argument("h3 vae rope batch: unsupported head/pair geometry");
    launched("rms_rope_batch");
}
void attention_batch(const _Float16* Q, const _Float16* K, const _Float16* V, _Float16* O,
                     unsigned L, unsigned Lp, unsigned batch, hipStream_t st, unsigned width) {
    if (Lp % kAK) throw std::invalid_argument("h3 vae attention batch: Lp % 64");
    const unsigned heads = width == 2048U ? 32U : width == 1024U ? 16U : 0U;
    if (!heads) throw std::invalid_argument("h3 vae attention batch: unsupported width");
    if (batch == 0U || batch > 65535U / heads)
        throw std::invalid_argument("h3 vae attention batch: invalid batch");
    const dim3 grid((L + kAQ - 1U) / kAQ, batch * heads);
    if (width == 2048U) STRIX_HIP_LAUNCH(Rdna3Layout, attention_kernel<2048U><<<grid, 256, 0, st>>>(Q, K, V, O, L, Lp));
    else STRIX_HIP_LAUNCH(Rdna3Layout, attention_kernel<1024U><<<grid, 256, 0, st>>>(Q, K, V, O, L, Lp));
    launched("attention_batch");
}
void embed_batch(const _Float16* zin, const _Float16* w, const _Float16* b, const _Float16* reg, _Float16* x,
                 unsigned P, unsigned batch, hipStream_t st, unsigned width) {
    if (batch == 0U || batch > 65535U)
        throw std::invalid_argument("h3 vae embed batch: invalid batch");
    const dim3 grid(unsigned((std::size_t(P + 5U) * width + 255U) / 256U), batch);
    if (width == 2048U) STRIX_HIP_LAUNCH(Rdna3Layout, embed_kernel<2048U><<<grid, 256, 0, st>>>(zin, w, b, reg, x, P));
    else if (width == 1024U) STRIX_HIP_LAUNCH(Rdna3Layout, embed_kernel<1024U><<<grid, 256, 0, st>>>(zin, w, b, reg, x, P));
    else throw std::invalid_argument("h3 vae embed batch: unsupported width");
    launched("embed_batch");
}

}  // namespace strix::h3::vae::gpu
