// CPU fixtures for CUDA operator qualification. No device equivalence claim.
#include "cuda/core/flash_attn_sm120_layout.hpp"
#include "h3/attn/attn_ref.hpp"
#include "h3/vae/vae_ref.hpp"

#include <algorithm>
#include <cstdio>

namespace flash = strix::cuda::core::flash_attn_sm120;
namespace attn = strix::h3::attn;
namespace vae = strix::h3::vae;

static_assert(!flash::admits_d128(65535) && flash::admits_d128(65536));
static_assert(!flash::use_sparse_d128(255, 0) && !flash::use_sparse_d128(256, 256));
static_assert(flash::use_sparse_d128(256, 255));
static_assert(flash::kD128 == attn::kHeadDim && flash::kBN128 == attn::kKeyStep);

int main() {
    // Uniform attention across a partial last key tile.
    auto x = attn::make_qkv(1, 1, 65, 42, 0.0F);
    std::fill(x.v.begin(), x.v.end(), attn::bf16_from_float(1.0F));
    double out[flash::kD128]{};
    attn::reference_row_f64(x, 0, 0, out);
    for (double v : out) if (v != 1.0) return std::puts("dense D128"), 1;

    const auto one = vae::f2h(1.0F);
    const auto two = vae::f2h(2.0F);
    vae::LinearH w;
    w.in = w.out = 2;
    w.w = {one, two, 0, one};
    w.b = {one, 0};
    const vae::H16 input{two, one};
    if (vae::linear(input, 1, w) != vae::H16{vae::f2h(5.0F), one})
        return std::puts("FP16 GEMM"), 1;
    const vae::H16 weights{one, two};
    if (vae::rms_norm({two, two}, 1, 2, &weights, 1.e-5F) != weights)
        return std::puts("weighted RMSNorm"), 1;

    // Halfway tie on the residual store must round back to even before norm.
    vae::H16 residual{one, one};
    vae::linear_residual(residual, input, 1, w, {one, vae::f2h(0x1p-11F)});
    if (residual != vae::H16{vae::f2h(6.0F), one})
        return std::puts("VAE residual"), 1;
    return 0;
}
