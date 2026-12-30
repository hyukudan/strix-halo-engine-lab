#include "strix/models/model_descriptor_v2.hpp"

#include <cstdio>
#include <string_view>

namespace {

using namespace strix::models::v2;

constexpr bool contains(std::string_view haystack, std::string_view needle) noexcept {
    return haystack.find(needle) != std::string_view::npos;
}

// ---------------------------------------------------------------------------
// 1. Registry completeness & validation checks (compile-time)
// ---------------------------------------------------------------------------
static_assert(builtin_descriptors().size() == 5U);
static_assert(validate_descriptor(kNano95B).ok());
static_assert(validate_descriptor(kFlash422B).ok());
static_assert(validate_descriptor(kDeepSeekV41).ok());
static_assert(validate_descriptor(kQwen35_27B).ok());
static_assert(validate_descriptor(kKimi32FlashFixture).ok());

static_assert(find_builtin_descriptor("nemochonk_nano_95b") == &kBuiltinDescriptors[0]);
static_assert(find_builtin_descriptor("nano-95b") == &kBuiltinDescriptors[0]);
static_assert(find_builtin_descriptor("nemochonk_flash_422b") == &kBuiltinDescriptors[1]);
static_assert(find_builtin_descriptor("flash-422b") == &kBuiltinDescriptors[1]);
static_assert(find_builtin_descriptor("deepseek-v4.1-flash") == &kBuiltinDescriptors[2]);
static_assert(find_builtin_descriptor("ds4.1") == &kBuiltinDescriptors[2]);
static_assert(find_builtin_descriptor("qwen3.5-27b") == &kBuiltinDescriptors[3]);
static_assert(find_builtin_descriptor("qwen3.8-27b") == &kBuiltinDescriptors[3]);
static_assert(find_builtin_descriptor("kimi-3.2-flash-fixture") == &kBuiltinDescriptors[4]);
static_assert(find_builtin_descriptor("kimi-3.2-flash") == &kBuiltinDescriptors[4]);
static_assert(find_builtin_descriptor("nonexistent-model") == nullptr);

// ---------------------------------------------------------------------------
// 2. Built-in model capability matrices on HIP gfx1151 (Strix Halo)
// ---------------------------------------------------------------------------

// Nano-95B on HIP gfx1151: all 8 common optimizations opt in automatically.
constexpr auto nano_hip = resolve_common_caps(kNano95B, Backend::hip_gfx1151);
static_assert(nano_hip.iu4a4_dense);
static_assert(nano_hip.moe_regw_pf);
static_assert(nano_hip.dsa_selected_pf);
static_assert(nano_hip.gdp6);
static_assert(nano_hip.screen_head_rot);
static_assert(nano_hip.w2_pair_packed);
static_assert(nano_hip.hc_row_reduce);
static_assert(nano_hip.route_combine_512);
static_assert(nano_hip.route_top10_512);
static_assert(nano_hip.hc_deferred_rms);
static_assert(nano_hip.enabled_count() == 8U);
static_assert(nano_hip.mask() == 0xffU);
static_assert(nano_hip.screen_head_rot_prefix_bits == 2048U);
static_assert(nano_hip.w2_pair_width == 768U && nano_hip.w2_pair_mid == 4096U);
static_assert(nano_hip.gdp6_packed_stride == 24U * 704U);

// Flash-422B on HIP gfx1151: 7 of 8 opt in; route_combine_512 rejected because latent=1536 != 768
// (while route_top10_512 still opts in!), and hc_deferred_rms rejected because 5632 % 1024 != 0.
constexpr auto flash_hip = resolve_common_caps(kFlash422B, Backend::hip_gfx1151);
static_assert(flash_hip.iu4a4_dense);
static_assert(flash_hip.moe_regw_pf);
static_assert(flash_hip.dsa_selected_pf);
static_assert(flash_hip.gdp6);
static_assert(flash_hip.screen_head_rot);
static_assert(flash_hip.w2_pair_packed);
static_assert(flash_hip.hc_row_reduce);
static_assert(!flash_hip.route_combine_512);
static_assert(contains(flash_hip.route_combine_512.refusal, "768"));
static_assert(flash_hip.route_top10_512);
static_assert(!flash_hip.hc_deferred_rms);
static_assert(contains(flash_hip.hc_deferred_rms.refusal, "1024"));
static_assert(flash_hip.enabled_count() == 7U);
static_assert(flash_hip.screen_head_rot_prefix_bits == 3744U);
static_assert(flash_hip.w2_pair_width == 1536U && flash_hip.w2_pair_mid == 7168U);
static_assert(flash_hip.gdp6_packed_stride == 40U * 704U);

// DS4.1 on HIP gfx1151: hc_row_reduce opts in (4-stream HC, hidden=5120 % 256 == 0);
// SwiGLU rejects w2_pair_packed; Q8_0 rejects iu4a4_dense & screen_head_rot;
// IQ2_XXS rejects moe_regw_pf; head_dim=512 rejects dsa_selected_pf; no GDP; E=384 rejects route_combine_512.
constexpr auto ds41_hip = resolve_common_caps(kDeepSeekV41, Backend::hip_gfx1151);
static_assert(!ds41_hip.iu4a4_dense && contains(ds41_hip.iu4a4_dense.refusal, "IU4_G64_SOA"));
static_assert(!ds41_hip.moe_regw_pf && contains(ds41_hip.moe_regw_pf.refusal, "MXFP4 B17"));
static_assert(!ds41_hip.dsa_selected_pf && contains(ds41_hip.dsa_selected_pf.refusal, "head_dim == 256"));
static_assert(!ds41_hip.gdp6 && contains(ds41_hip.gdp6.refusal, "GDP"));
static_assert(!ds41_hip.screen_head_rot && contains(ds41_hip.screen_head_rot.refusal, "IU4_G64_SOA"));
static_assert(!ds41_hip.w2_pair_packed && contains(ds41_hip.w2_pair_packed.refusal, "SwiGLU"));
static_assert(ds41_hip.hc_row_reduce);
static_assert(!ds41_hip.hc_deferred_rms && contains(ds41_hip.hc_deferred_rms.refusal, "static FP32"));
static_assert(!ds41_hip.route_combine_512 && contains(ds41_hip.route_combine_512.refusal, "512"));
static_assert(ds41_hip.enabled_count() == 1U);

// Qwen3.5-27B on HIP gfx1151: iu4a4_dense opts in; dense SwiGLU GDN model cleanly rejects all MoE/DSA/GDP/HC/ROT opts.
constexpr auto qwen_hip = resolve_common_caps(kQwen35_27B, Backend::hip_gfx1151);
static_assert(qwen_hip.iu4a4_dense);
static_assert(!qwen_hip.moe_regw_pf && contains(qwen_hip.moe_regw_pf.refusal, "MoE"));
static_assert(!qwen_hip.dsa_selected_pf && contains(qwen_hip.dsa_selected_pf.refusal, "DSA"));
static_assert(!qwen_hip.gdp6 && contains(qwen_hip.gdp6.refusal, "GDP"));
static_assert(!qwen_hip.screen_head_rot && contains(qwen_hip.screen_head_rot.refusal, "IU4_G64_SOA"));
static_assert(!qwen_hip.w2_pair_packed && contains(qwen_hip.w2_pair_packed.refusal, "MoE"));
static_assert(!qwen_hip.hc_row_reduce && contains(qwen_hip.hc_row_reduce.refusal, "hyper-connection"));
static_assert(!qwen_hip.route_combine_512 && contains(qwen_hip.route_combine_512.refusal, "MoE"));
static_assert(qwen_hip.enabled_count() == 1U);

// Kimi-3.2-Flash-style MoE test fixture on HIP gfx1151: data-only onboarding automatically opts into
// iu4a4_dense, moe_regw_pf, dsa_selected_pf, and screen_head_rot; cleanly rejects gdp6, w2_pair_packed (SwiGLU!),
// hc_row_reduce, and route_combine_512.
constexpr auto kimi_hip = resolve_common_caps(kKimi32FlashFixture, Backend::hip_gfx1151);
static_assert(kimi_hip.iu4a4_dense);
static_assert(kimi_hip.moe_regw_pf);
static_assert(kimi_hip.dsa_selected_pf);
static_assert(!kimi_hip.gdp6 && contains(kimi_hip.gdp6.refusal, "GDP"));
static_assert(kimi_hip.screen_head_rot);
static_assert(kimi_hip.screen_head_rot_prefix_bits == 2720U);
static_assert(!kimi_hip.w2_pair_packed && contains(kimi_hip.w2_pair_packed.refusal, "SwiGLU"));
static_assert(!kimi_hip.hc_row_reduce && contains(kimi_hip.hc_row_reduce.refusal, "hyper-connection"));
static_assert(!kimi_hip.route_combine_512 && contains(kimi_hip.route_combine_512.refusal, "512"));
static_assert(kimi_hip.enabled_count() == 4U);

// ---------------------------------------------------------------------------
// 3. Backend differentiation (CUDA sm_120, HIP RDNA3/CDNA3, CPU)
// ---------------------------------------------------------------------------

// Nano-95B on CUDA sm_120: gdp6 (iu4_gdp6), screen_head_rot (CUDA sm_120a), and w2_pair_packed opt in;
// HIP-RDNA-only kernels are cleanly rejected.
constexpr auto nano_cuda = resolve_common_caps(kNano95B, Backend::cuda_sm120);
static_assert(!nano_cuda.iu4a4_dense && contains(nano_cuda.iu4a4_dense.refusal, "RDNA"));
static_assert(!nano_cuda.moe_regw_pf && contains(nano_cuda.moe_regw_pf.refusal, "HIP RDNA"));
static_assert(!nano_cuda.dsa_selected_pf && contains(nano_cuda.dsa_selected_pf.refusal, "gfx1151"));
static_assert(nano_cuda.gdp6);
static_assert(nano_cuda.screen_head_rot && nano_cuda.screen_head_rot_prefix_bits == 2048U);
static_assert(nano_cuda.w2_pair_packed);
static_assert(!nano_cuda.hc_row_reduce && contains(nano_cuda.hc_row_reduce.refusal, "HIP RDNA"));
static_assert(!nano_cuda.route_combine_512 && contains(nano_cuda.route_combine_512.refusal, "HIP RDNA"));
static_assert(nano_cuda.enabled_count() == 3U);

// Flash-422B on CUDA sm_120: gdp6, screen_head_rot, w2_pair_packed opt in.
constexpr auto flash_cuda = resolve_common_caps(kFlash422B, Backend::cuda_sm120);
static_assert(flash_cuda.gdp6 && flash_cuda.screen_head_rot && flash_cuda.w2_pair_packed);
static_assert(flash_cuda.enabled_count() == 3U);

// Kimi-3.2-Flash fixture on CUDA sm_120: screen_head_rot opts in; SwiGLU still rejects w2_pair_packed.
constexpr auto kimi_cuda = resolve_common_caps(kKimi32FlashFixture, Backend::cuda_sm120);
static_assert(kimi_cuda.screen_head_rot);
static_assert(!kimi_cuda.w2_pair_packed && contains(kimi_cuda.w2_pair_packed.refusal, "SwiGLU"));
static_assert(kimi_cuda.enabled_count() == 1U);

// Nano-95B on HIP RDNA3: dsa_selected_pf requires gfx1151 specifically; other 7 opt in.
constexpr auto nano_rdna3 = resolve_common_caps(kNano95B, Backend::hip_rdna3);
static_assert(!nano_rdna3.dsa_selected_pf && contains(nano_rdna3.dsa_selected_pf.refusal, "gfx1151"));
static_assert(nano_rdna3.iu4a4_dense && nano_rdna3.moe_regw_pf && nano_rdna3.gdp6 &&
              nano_rdna3.screen_head_rot && nano_rdna3.w2_pair_packed &&
              nano_rdna3.hc_row_reduce && nano_rdna3.route_combine_512);
static_assert(nano_rdna3.enabled_count() == 7U);

// CDNA3 (wave64) and CPU reject all wave32 / GPU-only optimizations.
constexpr auto nano_cdna3 = resolve_common_caps(kNano95B, Backend::hip_cdna3);
static_assert(nano_cdna3.enabled_count() == 0U && nano_cdna3.mask() == 0U);
constexpr auto nano_cpu = resolve_common_caps(kNano95B, Backend::cpu);
static_assert(nano_cpu.enabled_count() == 0U && nano_cpu.mask() == 0U);

// ---------------------------------------------------------------------------
// 4. Data-driven independence & targeted negative rejection tests
// ---------------------------------------------------------------------------

// Proof that name/family/gguf_architecture have ZERO effect on capability resolution.
constexpr ModelDescriptor make_renamed_kimi() {
    auto d = kKimi32FlashFixture;
    d.name = "future-model-2027-alpha";
    d.family = "brand_new_family";
    d.gguf_architecture = "unknown_arch";
    return d;
}
static_assert(resolve_common_caps(make_renamed_kimi(), Backend::hip_gfx1151) == kimi_hip);
static_assert(resolve_common_caps(make_renamed_kimi(), Backend::cuda_sm120) == kimi_cuda);

// Negative test: SwiGLU MUST reject w2_pair_packed even when MoE geometry & MXFP4 B17 match perfectly!
constexpr ModelDescriptor make_ds41_mxfp4_swiglu() {
    auto d = kDeepSeekV41;
    d.moe.expert_hidden_dim = 2048U;
    d.quant.expert_weights = QuantFormat::mxfp4_b17;
    return d;
}
constexpr auto ds41_mxfp4_hip = resolve_common_caps(make_ds41_mxfp4_swiglu(), Backend::hip_gfx1151);
static_assert(ds41_mxfp4_hip.moe_regw_pf);  // MXFP4 B17 + 2048/5120 % 256 == 0 -> moe_regw_pf opts in!
static_assert(!ds41_mxfp4_hip.w2_pair_packed);  // SwiGLU MUST reject W2 pair sparsity!
static_assert(contains(ds41_mxfp4_hip.w2_pair_packed.refusal, "SwiGLU"));

// Negative test: GeGLU also rejected by w2_pair_packed; switching Kimi fixture to squared_relu or relu enables it!
constexpr ModelDescriptor make_kimi_with_act(FfnActivation act) {
    auto d = kKimi32FlashFixture;
    d.dense.ffn_activation = act;
    return d;
}
static_assert(!resolve_common_caps(make_kimi_with_act(FfnActivation::swiglu), Backend::hip_gfx1151).w2_pair_packed);
static_assert(!resolve_common_caps(make_kimi_with_act(FfnActivation::geglu), Backend::hip_gfx1151).w2_pair_packed);
static_assert(resolve_common_caps(make_kimi_with_act(FfnActivation::squared_relu), Backend::hip_gfx1151).w2_pair_packed);
static_assert(resolve_common_caps(make_kimi_with_act(FfnActivation::relu), Backend::cuda_sm120).w2_pair_packed);

// Negative test: w2_pair_packed geometry limits (mid > 4096 && mid != 7168, mid % 32 != 0, width % 128 != 0).
constexpr ModelDescriptor make_nano_bad_w2_mid(std::uint32_t mid) {
    auto d = kNano95B;
    d.moe.expert_hidden_dim = mid;
    return d;
}
static_assert(!resolve_common_caps(make_nano_bad_w2_mid(5120U), Backend::hip_gfx1151).w2_pair_packed);
static_assert(!resolve_common_caps(make_nano_bad_w2_mid(4080U), Backend::hip_gfx1151).w2_pair_packed);
static_assert(resolve_common_caps(make_nano_bad_w2_mid(7168U), Backend::hip_gfx1151).w2_pair_packed);

constexpr ModelDescriptor make_nano_bad_w2_width(std::uint32_t latent) {
    auto d = kNano95B;
    d.moe.expert_latent_dim = latent;
    return d;
}
static_assert(!resolve_common_caps(make_nano_bad_w2_width(704U), Backend::hip_gfx1151).w2_pair_packed);
static_assert(!resolve_common_caps(make_nano_bad_w2_width(704U), Backend::hip_gfx1151).moe_regw_pf);

// Negative test: iu4a4_dense alignment & quant rejection.
constexpr ModelDescriptor make_qwen_q8_dense() {
    return with_quant(kQwen35_27B, {QuantFormat::q8_0, QuantFormat::none, QuantFormat::q8_0, QuantFormat::bf16});
}
static_assert(!resolve_common_caps(make_qwen_q8_dense(), Backend::hip_gfx1151).iu4a4_dense);

constexpr ModelDescriptor make_qwen_iu4_head() {
    return with_quant(kQwen35_27B, {QuantFormat::iu4_g64_soa, QuantFormat::none, QuantFormat::iu4_g64_soa, QuantFormat::bf16});
}
constexpr auto qwen_iu4_head_hip = resolve_common_caps(make_qwen_iu4_head(), Backend::hip_gfx1151);
static_assert(qwen_iu4_head_hip.iu4a4_dense && qwen_iu4_head_hip.screen_head_rot);
static_assert(qwen_iu4_head_hip.screen_head_rot_prefix_bits == 3392U);

constexpr ModelDescriptor make_bad_hidden_alignment() {
    auto d = kKimi32FlashFixture;
    d.dense.hidden_size = 3008U;  // not % 128, not % 256, but % 64 == 0
    return d;
}
constexpr auto bad_hidden_caps = resolve_common_caps(make_bad_hidden_alignment(), Backend::hip_gfx1151);
static_assert(!bad_hidden_caps.iu4a4_dense && contains(bad_hidden_caps.iu4a4_dense.refusal, "128"));
static_assert(!bad_hidden_caps.moe_regw_pf && contains(bad_hidden_caps.moe_regw_pf.refusal, "256"));
static_assert(bad_hidden_caps.screen_head_rot);  // 3008 % 64 == 0 && 3008 <= 8192 -> ROT still valid!

// Negative test: screen_head_rot hidden_size > 8192 rejected (words > tile=256).
constexpr ModelDescriptor make_oversized_rot_hidden() {
    auto d = kKimi32FlashFixture;
    d.dense.hidden_size = 8320U;  // 8320 / 32 = 260 > 256
    return d;
}
static_assert(!resolve_common_caps(make_oversized_rot_hidden(), Backend::hip_gfx1151).screen_head_rot);
static_assert(contains(resolve_common_caps(make_oversized_rot_hidden(), Backend::hip_gfx1151).screen_head_rot.refusal, "8192"));

// Negative test: dsa_selected_pf rejects GQA (kv_heads > 1), non-FP8 KV, or non-16-aligned heads.
constexpr ModelDescriptor make_kimi_gqa_dsa() {
    auto d = kKimi32FlashFixture;
    d.attention.num_kv_heads = 2U;
    return d;
}
static_assert(!resolve_common_caps(make_kimi_gqa_dsa(), Backend::hip_gfx1151).dsa_selected_pf);

constexpr ModelDescriptor make_kimi_bf16_kv_dsa() {
    auto d = kKimi32FlashFixture;
    d.attention.dsa_fp8_kv_cache = false;
    return d;
}
static_assert(!resolve_common_caps(make_kimi_bf16_kv_dsa(), Backend::hip_gfx1151).dsa_selected_pf);

constexpr ModelDescriptor make_kimi_24h_dsa() {
    auto d = kKimi32FlashFixture;
    d.attention.num_heads = 24U;  // 24 % 16 != 0
    return d;
}
static_assert(!resolve_common_caps(make_kimi_24h_dsa(), Backend::hip_gfx1151).dsa_selected_pf);

// Negative test: gdp6 rejects mismatched Householder count, conv kernel, head dims, or CUDA without IU4.
constexpr ModelDescriptor make_nano_gdp_h2() {
    auto d = kNano95B;
    d.gdp.num_householder = 2U;
    return d;
}
static_assert(!resolve_common_caps(make_nano_gdp_h2(), Backend::hip_gfx1151).gdp6);

constexpr ModelDescriptor make_nano_bf16_dense() {
    return with_quant(kNano95B, {QuantFormat::bf16, QuantFormat::mxfp4_b17, QuantFormat::iu4_g64_soa, QuantFormat::fp8_e4m3});
}
static_assert(resolve_common_caps(make_nano_bf16_dense(), Backend::hip_gfx1151).gdp6);
static_assert(!resolve_common_caps(make_nano_bf16_dense(), Backend::cuda_sm120).gdp6);

// Negative test: hc_row_reduce rejects hidden_size not divisible by 256.
constexpr ModelDescriptor make_nano_bad_hc_width() {
    auto d = kNano95B;
    d.dense.hidden_size = 3200U;  // 3200 % 256 = 128 != 0
    return d;
}
static_assert(!resolve_common_caps(make_nano_bad_hc_width(), Backend::hip_gfx1151).hc_row_reduce);

// Negative test: route_combine_512 rejects softmax scoring or missing load-balancing bias.
constexpr ModelDescriptor make_nano_softmax_router() {
    auto d = kNano95B;
    d.moe.router_scoring = RouterScoring::softmax;
    return d;
}
static_assert(!resolve_common_caps(make_nano_softmax_router(), Backend::hip_gfx1151).route_combine_512);

constexpr ModelDescriptor make_nano_no_router_bias() {
    auto d = kNano95B;
    d.moe.has_load_balancing_bias = false;
    return d;
}
static_assert(!resolve_common_caps(make_nano_no_router_bias(), Backend::hip_gfx1151).route_combine_512);

// Negative test: invalid descriptor and invalid backend fail closed across all 8 capabilities.
constexpr ModelDescriptor make_invalid_empty_name() {
    auto d = kNano95B;
    d.name = {};
    return d;
}
constexpr auto invalid_name_caps = resolve_common_caps(make_invalid_empty_name(), Backend::hip_gfx1151);
static_assert(invalid_name_caps.enabled_count() == 0U && !invalid_name_caps.iu4a4_dense);

constexpr ModelDescriptor make_invalid_topk() {
    auto d = kKimi32FlashFixture;
    d.moe.top_k = 512U;  // > num_experts (384)
    return d;
}
static_assert(!validate_descriptor(make_invalid_topk()).ok());
static_assert(resolve_common_caps(make_invalid_topk(), Backend::hip_gfx1151).enabled_count() == 0U);

constexpr auto invalid_backend_caps = resolve_common_caps(kNano95B, static_cast<Backend>(255));
static_assert(invalid_backend_caps.enabled_count() == 0U &&
              contains(invalid_backend_caps.iu4a4_dense.refusal, "unknown target backend"));

}  // namespace

int main() {
    // Runtime smoke verification mirroring the constexpr table for all built-in descriptors.
    for (const auto& desc : builtin_descriptors()) {
        if (!validate_descriptor(desc).ok()) {
            std::fprintf(stderr, "invalid built-in descriptor: %.*s\n",
                         static_cast<int>(desc.name.size()), desc.name.data());
            return 1;
        }
        const auto hip_caps = resolve_common_caps(desc, Backend::hip_gfx1151);
        const auto cuda_caps = resolve_common_caps(desc, Backend::cuda_sm120);
        const auto cpu_caps = resolve_common_caps(desc, Backend::cpu);
        if (cpu_caps.enabled_count() != 0U) {
            std::fprintf(stderr, "CPU backend unexpectedly enabled GPU caps for %.*s\n",
                         static_cast<int>(desc.name.size()), desc.name.data());
            return 1;
        }
        std::printf("%-24.*s | hip_gfx1151=%u/8 (0x%02x) | cuda_sm120=%u/8 (0x%02x)\n",
                    static_cast<int>(desc.name.size()), desc.name.data(),
                    hip_caps.enabled_count(), hip_caps.mask(),
                    cuda_caps.enabled_count(), cuda_caps.mask());
    }
    return 0;
}
