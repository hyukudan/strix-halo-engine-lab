#include "strix/model_data/nemochonk_flash_422b.hpp"
#include "strix/model_data/nemochonk_nano_95b.hpp"
#include "strix/models/model_descriptor_v2.hpp"
#include "strix/models/nemochonk/nano_screen_head_bind.hpp"
#include "strix/qwen35/screen_head_rot_bind.hpp"

#include <cstdio>
#include <string_view>

namespace {

using namespace strix::models::v2;

constexpr bool contains(std::string_view haystack, std::string_view needle) noexcept {
    return haystack.find(needle) != std::string_view::npos;
}

// ---------------------------------------------------------------------------
// Checkpoint ArtifactFormats (separated from ModelGeometry — D5)
// ---------------------------------------------------------------------------
inline constexpr ArtifactFormats kNanoIu4B17Formats{
    .dense_weights = QuantFormat::iu4_g64_soa,
    .expert_weights = QuantFormat::mxfp4_b17,
    .lm_head = QuantFormat::iu4_g64_soa,
    .kv_cache = QuantFormat::fp8_e4m3,
};

// Flash-422B experts are resident planar MXFP4+E8M0, NOT MXFP4 B17 (D2).
inline constexpr ArtifactFormats kFlashIu4PlanarFormats{
    .dense_weights = QuantFormat::iu4_g64_soa,
    .expert_weights = QuantFormat::mxfp4_e8m0_planar,
    .lm_head = QuantFormat::iu4_g64_soa,
    .kv_cache = QuantFormat::fp8_e4m3,
};

inline constexpr ArtifactFormats kDs41Q8Iq2Formats{
    .dense_weights = QuantFormat::q8_0,
    .expert_weights = QuantFormat::iq2_xxs,
    .lm_head = QuantFormat::q8_0,
    .kv_cache = QuantFormat::fp8_e4m3,
};

inline constexpr ArtifactFormats kQwenIu4Q8HeadFormats{
    .dense_weights = QuantFormat::iu4_g64_soa,
    .expert_weights = QuantFormat::none,
    .lm_head = QuantFormat::q8_0,
    .kv_cache = QuantFormat::bf16,
};

inline constexpr ArtifactFormats kQwenIu4Iu4HeadFormats{
    .dense_weights = QuantFormat::iu4_g64_soa,
    .expert_weights = QuantFormat::none,
    .lm_head = QuantFormat::iu4_g64_soa,
    .kv_cache = QuantFormat::bf16,
};

// Synthetic Kimi-3.2-Flash-style test fixture (moved OUT of production registry — D7).
inline constexpr ModelGeometry kKimi32FlashFixture{
    .name = "kimi-3.2-flash-fixture",
    .family = "kimi_fixture",
    .gguf_architecture = "kimi32",
    .dense = {
        .hidden_size = 4096U,
        .intermediate_size = 12288U,
        .num_layers = 61U,
        .vocab_size = 163840U,
        .max_position_embeddings = 262144U,
        .ffn_activation = FfnActivation::swiglu,
        .tied_embeddings = false,
        .mtp_layers = 1U,
    },
    .attention = {
        .kind = AttentionKind::dsa,
        .num_heads = 32U,
        .num_kv_heads = 1U,
        .head_dim = 256U,
        .full_attention_layers = 61U,
        .has_dsa = true,
        .dsa_topk = 2048U,
        .dsa_index_heads = 8U,
        .dsa_index_head_dim = 128U,
        .dsa_fp8_kv_cache = true,
        .dsa_fp8_indexer = true,
    },
    .gdp = {},
    .gdn = {},
    .moe = {
        .enabled = true,
        .moe_layers = 60U,
        .num_experts = 384U,
        .top_k = 8U,
        .expert_hidden_dim = 2048U,
        .expert_latent_dim = 0U,
        .num_shared_experts = 1U,
        .shortcut_moe = false,
        .has_load_balancing_bias = true,
        .router_scoring = RouterScoring::normalized_sigmoid,
    },
    .residual = {
        .has_hyper_connections = false,
        .num_streams = 1U,
        .static_fp32_mix = false,
    },
};

inline constexpr ArtifactFormats kKimiFixtureFormats{
    .dense_weights = QuantFormat::iu4_g64_soa,
    .expert_weights = QuantFormat::mxfp4_b17,
    .lm_head = QuantFormat::iu4_g64_soa,
    .kv_cache = QuantFormat::fp8_e4m3,
};

constexpr QualificationPolicy make_all_qualified_policy() noexcept {
    const auto q = CapReceipt::qualified_with("unit-test-receipt");
    return {q, q, q, q, q, q, q, q, q, q};
}

constexpr RuntimeShape rt_on(Backend backend, std::uint32_t world = 1U, ProfileTier tier = ProfileTier::exact) noexcept {
    return RuntimeShape{
        .backend = backend,
        .world_size = world,
        .tier = tier,
    };
}

// ---------------------------------------------------------------------------
// 1. Production registry checks (D7: no synthetic Kimi fixture in production!)
// ---------------------------------------------------------------------------
static_assert(builtin_geometries().size() == 4U);
static_assert(validate_geometry(kNano95B).ok);
static_assert(validate_geometry(kFlash422B).ok);
static_assert(validate_geometry(kDeepSeekV41).ok);
static_assert(validate_geometry(kQwen35_27B).ok);
static_assert(validate_geometry(kKimi32FlashFixture).ok);

static_assert(find_builtin_geometry("nemochonk_nano_95b") == &kBuiltinGeometries[0]);
static_assert(find_builtin_geometry("nano-95b") == &kBuiltinGeometries[0]);
static_assert(find_builtin_geometry("nemochonk_flash_422b") == &kBuiltinGeometries[1]);
static_assert(find_builtin_geometry("flash-422b") == &kBuiltinGeometries[1]);
static_assert(find_builtin_geometry("deepseek-v4.1-flash") == &kBuiltinGeometries[2]);
static_assert(find_builtin_geometry("ds4.1") == &kBuiltinGeometries[2]);
static_assert(find_builtin_geometry("qwen3.5-27b") == &kBuiltinGeometries[3]);
static_assert(find_builtin_geometry("qwen3.8-27b") == &kBuiltinGeometries[3]);
static_assert(find_builtin_geometry("kimi-3.2-flash") == nullptr);
static_assert(find_builtin_geometry("kimi-3.2-flash-fixture") == nullptr);
static_assert(find_builtin_geometry("nonexistent-model") == nullptr);

// Cross-check router_bias_space against generated model_data metadata (P1-4).
static_assert(kNano95B.moe.router_bias_space == RouterBiasSpace::score);
static_assert(kNano95B.moe.router_bias_space ==
              router_bias_space_from_string(strix::model_data::nemochonk_nano_95b::params::moe::router_bias_space));
static_assert(router_bias_space_name(kNano95B.moe.router_bias_space) ==
              strix::model_data::nemochonk_nano_95b::params::moe::router_bias_space);
static_assert(kFlash422B.moe.router_bias_space == RouterBiasSpace::logit);
static_assert(kFlash422B.moe.router_bias_space ==
              router_bias_space_from_string(strix::model_data::nemochonk_flash_422b::params::moe::router_bias_space));
static_assert(router_bias_space_name(kFlash422B.moe.router_bias_space) ==
              strix::model_data::nemochonk_flash_422b::params::moe::router_bias_space);
static_assert(kDeepSeekV41.moe.router_bias_space == RouterBiasSpace::none);

// Cross-check kernel header single-source admits(...) helpers (P1-4).
static_assert(strix::core::iu4a4_gdp6::admits(12U, 128U, 64U, 3U, 4U));
static_assert(strix::core::iu4a4_gdp6::admits(20U, 128U, 64U, 3U, 4U));
static_assert(strix::core::iu4a4_gdp6::admits(24U, 128U, 64U, 3U, 4U));
static_assert(strix::core::iu4a4_gdp6::admits(40U, 128U, 64U, 3U, 4U));
static_assert(!strix::core::iu4a4_gdp6::admits(16U, 128U, 64U, 3U, 4U));
static_assert(!strix::core::iu4a4_gdp6::admits(24U, 128U, 64U, 3U, 3U));
static_assert(strix::hip::core::selected_pf::admits(16U, 1U, 256U));
static_assert(!strix::hip::core::selected_pf::admits(8U, 1U, 256U));
static_assert(!strix::hip::core::selected_pf::admits(16U, 2U, 256U));
static_assert(!strix::hip::core::selected_pf::admits(16U, 1U, 512U));
static_assert(strix::hip::core::regw::admits(512U, 4096U, 768U, 1U));
static_assert(!strix::hip::core::regw::admits(512U, 4096U, 768U, 2U));
static_assert(!strix::hip::core::regw::admits(65536U, 4096U, 768U, 1U));
static_assert(!strix::hip::core::regw::admits(512U, 4000U, 768U, 1U));
static_assert(strix::moe::w2_pair_detail::admits_shape(4096U, 768U, 10U));
static_assert(strix::moe::w2_pair_detail::admits_shape(7168U, 1536U, 10U));
static_assert(!strix::moe::w2_pair_detail::admits_shape(4128U, 768U, 10U));
static_assert(!strix::moe::w2_pair_detail::admits_shape(4096U, 704U, 10U));
static_assert(!strix::moe::w2_pair_detail::admits_shape(4096U, 768U, 65536U));

// ---------------------------------------------------------------------------
// 2. Built-in models on HIP gfx1151 — D1, D2, D3, D4, D5, D6, D9
// ---------------------------------------------------------------------------

// Nano-95B on HIP gfx1151 (world=1): all 8 eligible; with empty QualificationPolicy,
// 0 qualified and 0 selected (D6: shape fit is never conflated with enabled!).
constexpr auto nano_hip_w1_unqual = resolve_common_caps(kNano95B, kNanoIu4B17Formats, rt_on(Backend::hip_gfx1151, 1U, ProfileTier::turbo));
static_assert(nano_hip_w1_unqual.eligible_count() == 8U);
static_assert(nano_hip_w1_unqual.eligible_mask() == 0xffU);
static_assert(nano_hip_w1_unqual.qualified_count() == 0U);
static_assert(nano_hip_w1_unqual.selected_count() == 0U);
static_assert(nano_hip_w1_unqual.screen_head_rot_prefix_bits == 2048U);
static_assert(nano_hip_w1_unqual.screen_head_rot_local_rows == 262144U);
static_assert(nano_hip_w1_unqual.dsa_selected_pf_local_heads == 16U);
static_assert(nano_hip_w1_unqual.w2_pair_width == 768U && nano_hip_w1_unqual.w2_pair_mid == 4096U);
static_assert(nano_hip_w1_unqual.gdp6_local_heads == 24U && nano_hip_w1_unqual.gdp6_packed_stride == 24U * 704U);

// Nano-95B on HIP gfx1151 (world=2):
// - D1: dsa_selected_pf REFUSED (16/2 = 8 local heads != 16)
// - D2: moe_regw_pf REFUSED (ep_world = 2 != 1)
// - D9: gdp6 ADMITTED (24/2 = 12 in {12, 20, 24, 40})
// - D4/D9: screen_head_rot ADMITTED (local_rows = 131072 % 16 == 0, prefix = 2048)
constexpr auto nano_hip_w2 = resolve_common_caps(kNano95B, kNanoIu4B17Formats, rt_on(Backend::hip_gfx1151, 2U, ProfileTier::turbo));
static_assert(!nano_hip_w2.dsa_selected_pf.eligible && contains(nano_hip_w2.dsa_selected_pf.eligible.reason, "local_heads == 16"));
static_assert(!nano_hip_w2.moe_regw_pf.eligible && contains(nano_hip_w2.moe_regw_pf.eligible.reason, "EP world_size == 1"));
static_assert(nano_hip_w2.gdp6.eligible && nano_hip_w2.gdp6_local_heads == 12U && nano_hip_w2.gdp6_packed_stride == 12U * 704U);
static_assert(nano_hip_w2.screen_head_rot.eligible && nano_hip_w2.screen_head_rot_local_rows == 131072U &&
              nano_hip_w2.screen_head_rot_prefix_bits == 2048U);
static_assert(nano_hip_w2.eligible_count() == 6U);

// Nano-95B with window_ring (world_size=2, ep_world_size=1): moe_regw_pf admits EP world=1, while dsa_selected_pf still refuses 8 local heads!
constexpr auto nano_hip_ring = resolve_common_caps(
    kNano95B, kNanoIu4B17Formats,
    RuntimeShape{.backend = Backend::hip_gfx1151, .world_size = 2U, .ep_world_size = 1U, .tier = ProfileTier::fast});
static_assert(nano_hip_ring.moe_regw_pf.eligible);
static_assert(!nano_hip_ring.dsa_selected_pf.eligible);

// Flash-422B on HIP gfx1151 at world=1:
// - D1: dsa_selected_pf REFUSED (32 local heads != 16!)
// - D2: moe_regw_pf REFUSED (mxfp4_e8m0_planar != mxfp4_b17!)
// - D4: screen_head_rot_prefix_bits == 2048 (matching flash_screen_head_bind.hpp, NOT 3744!)
// - D9: gdp6 ADMITTED (40 heads in {12, 20, 24, 40})
// - w2_pair_packed ADMITTED (planar MXFP4+E8M0 packs via flash_w2_pair_sparse::pack_planar)
// - route_combine_512 REFUSED (latent=1536 != 768), route_top10_512 ADMITTED
constexpr auto flash_hip_w1 = resolve_common_caps(kFlash422B, kFlashIu4PlanarFormats, rt_on(Backend::hip_gfx1151, 1U, ProfileTier::turbo));
static_assert(flash_hip_w1.iu4a4_dense.eligible);
static_assert(!flash_hip_w1.moe_regw_pf.eligible && contains(flash_hip_w1.moe_regw_pf.eligible.reason, "MXFP4 B17"));
static_assert(!flash_hip_w1.dsa_selected_pf.eligible && contains(flash_hip_w1.dsa_selected_pf.eligible.reason, "local_heads == 16"));
static_assert(flash_hip_w1.gdp6.eligible && flash_hip_w1.gdp6_local_heads == 40U && flash_hip_w1.gdp6_packed_stride == 40U * 704U);
static_assert(flash_hip_w1.screen_head_rot.eligible && flash_hip_w1.screen_head_rot_prefix_bits == 2048U);
static_assert(flash_hip_w1.w2_pair_packed.eligible && flash_hip_w1.w2_pair_width == 1536U && flash_hip_w1.w2_pair_mid == 7168U);
static_assert(flash_hip_w1.hc_row_reduce.eligible && !flash_hip_w1.hc_deferred_rms.eligible);
static_assert(!flash_hip_w1.route_combine_512.eligible && flash_hip_w1.route_top10_512.eligible);
static_assert(flash_hip_w1.eligible_count() == 5U);

// Flash-422B on HIP gfx1151 at world=2 (TP2/EP2):
// - D1: dsa_selected_pf ADMITTED (32/2 = 16 local heads!)
// - D2: moe_regw_pf still REFUSED (planar experts + EP world=2)
// - D9: gdp6 ADMITTED (40/2 = 20 local heads in {12, 20, 24, 40})
// - D4/D9: screen_head_rot ADMITTED (131072 local rows, prefix = 2048)
constexpr auto flash_hip_w2 = resolve_common_caps(kFlash422B, kFlashIu4PlanarFormats, rt_on(Backend::hip_gfx1151, 2U, ProfileTier::turbo));
static_assert(flash_hip_w2.dsa_selected_pf.eligible && flash_hip_w2.dsa_selected_pf_local_heads == 16U);
static_assert(!flash_hip_w2.moe_regw_pf.eligible);
static_assert(flash_hip_w2.gdp6.eligible && flash_hip_w2.gdp6_local_heads == 20U && flash_hip_w2.gdp6_packed_stride == 20U * 704U);
static_assert(flash_hip_w2.screen_head_rot.eligible && flash_hip_w2.screen_head_rot_prefix_bits == 2048U &&
              flash_hip_w2.screen_head_rot_local_rows == 131072U);
static_assert(flash_hip_w2.eligible_count() == 6U);

// Flash-422B at world=4: dsa_selected_pf refused (8 != 16) and gdp6 refused (10 not in {12, 20, 24, 40}).
constexpr auto flash_hip_w4 = resolve_common_caps(kFlash422B, kFlashIu4PlanarFormats, rt_on(Backend::hip_gfx1151, 4U, ProfileTier::turbo));
static_assert(!flash_hip_w4.dsa_selected_pf.eligible);
static_assert(!flash_hip_w4.gdp6.eligible && contains(flash_hip_w4.gdp6.eligible.reason, "{12, 20, 24, 40}"));

// DeepSeek-V4.1-Flash on HIP gfx1151: only hc_row_reduce eligible.
constexpr auto ds41_hip = resolve_common_caps(kDeepSeekV41, kDs41Q8Iq2Formats, rt_on(Backend::hip_gfx1151));
static_assert(!ds41_hip.iu4a4_dense.eligible && contains(ds41_hip.iu4a4_dense.eligible.reason, "IU4_G64_SOA"));
static_assert(!ds41_hip.moe_regw_pf.eligible && contains(ds41_hip.moe_regw_pf.eligible.reason, "MXFP4 B17"));
static_assert(!ds41_hip.dsa_selected_pf.eligible && contains(ds41_hip.dsa_selected_pf.eligible.reason, "head_dim == 256"));
static_assert(!ds41_hip.gdp6.eligible && contains(ds41_hip.gdp6.eligible.reason, "GDP"));
static_assert(!ds41_hip.screen_head_rot.eligible && contains(ds41_hip.screen_head_rot.eligible.reason, "IU4_G64_SOA"));
static_assert(!ds41_hip.w2_pair_packed.eligible && contains(ds41_hip.w2_pair_packed.eligible.reason, "SwiGLU"));
static_assert(ds41_hip.hc_row_reduce.eligible && !ds41_hip.hc_deferred_rms.eligible);
static_assert(!ds41_hip.route_combine_512.eligible && contains(ds41_hip.route_combine_512.eligible.reason, "512"));
static_assert(ds41_hip.eligible_count() == 1U);

// Qwen3.5-27B on HIP gfx1151 — D4, D5, D6:
// Same ModelGeometry with TWO different ArtifactFormats:
//   (a) Q8_0 head checkpoint -> ROT refused; iu4a4_dense eligible
//   (b) IU4 head checkpoint  -> BOTH iu4a4_dense and screen_head_rot (prefix=2048!) eligible
constexpr auto qwen_q8_head = resolve_common_caps(kQwen35_27B, kQwenIu4Q8HeadFormats, rt_on(Backend::hip_gfx1151));
static_assert(qwen_q8_head.iu4a4_dense.eligible);
static_assert(!qwen_q8_head.screen_head_rot.eligible && contains(qwen_q8_head.screen_head_rot.eligible.reason, "IU4_G64_SOA"));
static_assert(qwen_q8_head.eligible_count() == 1U);

constexpr QualificationPolicy kQwenHipPolicy{
    // Matches include/strix/profiles/qwen_dense_hip.hpp: a4w4_layers ready=false, runnable=false
    .iu4a4_dense = CapReceipt::unqualified_blocked("profiles/qwen_dense_hip.hpp: a4w4_layers ready=false, runnable=false"),
    // Matches include/strix/qwen35/screen_head_rot_bind.hpp: pending TURBO calibration, runnable under opt-in
    .screen_head_rot = CapReceipt::pending_runnable("qwen35/screen_head_rot_bind.hpp: pending sigma calibration"),
};

// Under FAST with allow_pending=true: iu4a4_dense is eligible, NOT qualified, NOT selected (runnable=false!).
// screen_head_rot is eligible, NOT qualified, NOT selected (forbidden outside TURBO!).
constexpr auto qwen_iu4_fast = resolve_common_caps(
    kQwen35_27B, kQwenIu4Iu4HeadFormats,
    RuntimeShape{.backend = Backend::hip_gfx1151, .world_size = 1U, .tier = ProfileTier::fast, .allow_pending = true},
    kQwenHipPolicy);
static_assert(qwen_iu4_fast.iu4a4_dense.eligible && !qwen_iu4_fast.iu4a4_dense.qualified && !qwen_iu4_fast.iu4a4_dense.selected);
static_assert(contains(qwen_iu4_fast.iu4a4_dense.selected.reason, "not runnable"));
static_assert(qwen_iu4_fast.screen_head_rot.eligible && !qwen_iu4_fast.screen_head_rot.qualified && !qwen_iu4_fast.screen_head_rot.selected);
static_assert(qwen_iu4_fast.screen_head_rot_prefix_bits == 2048U);
static_assert(contains(qwen_iu4_fast.screen_head_rot.selected.reason, "ProfileTier::turbo"));
static_assert(qwen_iu4_fast.eligible_count() == 2U && qwen_iu4_fast.qualified_count() == 0U && qwen_iu4_fast.selected_count() == 0U);

// Under TURBO with allow_pending=true, concurrency=1: screen_head_rot is eligible, NOT qualified, selected (pending override);
// iu4a4_dense remains NOT selected because runnable=false.
constexpr auto qwen_iu4_turbo_pending = resolve_common_caps(
    kQwen35_27B, kQwenIu4Iu4HeadFormats,
    RuntimeShape{.backend = Backend::hip_gfx1151, .world_size = 1U, .tier = ProfileTier::turbo, .allow_pending = true},
    kQwenHipPolicy);
static_assert(qwen_iu4_turbo_pending.screen_head_rot.eligible && !qwen_iu4_turbo_pending.screen_head_rot.qualified &&
              qwen_iu4_turbo_pending.screen_head_rot.selected);
static_assert(!qwen_iu4_turbo_pending.iu4a4_dense.selected);

// Under TURBO without allow_pending: screen_head_rot is eligible, NOT qualified, NOT selected.
constexpr auto qwen_iu4_turbo_strict = resolve_common_caps(
    kQwen35_27B, kQwenIu4Iu4HeadFormats,
    RuntimeShape{.backend = Backend::hip_gfx1151, .world_size = 1U, .tier = ProfileTier::turbo, .allow_pending = false},
    kQwenHipPolicy);
static_assert(qwen_iu4_turbo_strict.screen_head_rot.eligible && !qwen_iu4_turbo_strict.screen_head_rot.selected);

// ---------------------------------------------------------------------------
// 3. D6 Tier / concurrency / draft / opt-out separation checks
// ---------------------------------------------------------------------------
constexpr auto kAllQual = make_all_qualified_policy();

// Under EXACT: all 8 eligible & qualified on Nano gfx1151, but ONLY the 4 EXACT-class caps are selected!
// iu4a4_dense (FAST), moe_regw_pf (FAST), dsa_selected_pf (FAST), screen_head_rot (TURBO) are REFUSED under EXACT.
constexpr auto nano_exact = resolve_common_caps(
    kNano95B, kNanoIu4B17Formats, rt_on(Backend::hip_gfx1151, 1U, ProfileTier::exact), kAllQual);
static_assert(nano_exact.eligible_count() == 8U && nano_exact.qualified_count() == 8U);
static_assert(nano_exact.selected_count() == 4U);
static_assert(!nano_exact.iu4a4_dense.selected && contains(nano_exact.iu4a4_dense.selected.reason, "EXACT"));
static_assert(!nano_exact.moe_regw_pf.selected && contains(nano_exact.moe_regw_pf.selected.reason, "EXACT"));
static_assert(!nano_exact.dsa_selected_pf.selected && contains(nano_exact.dsa_selected_pf.selected.reason, "EXACT"));
static_assert(!nano_exact.screen_head_rot.selected && contains(nano_exact.screen_head_rot.selected.reason, "ProfileTier::turbo"));
static_assert(nano_exact.gdp6.selected && nano_exact.w2_pair_packed.selected &&
              nano_exact.hc_row_reduce.selected && nano_exact.route_combine_512.selected);

// Under FAST: 7 of 8 selected; ROT still refused because it is TURBO-only!
constexpr auto nano_fast = resolve_common_caps(
    kNano95B, kNanoIu4B17Formats, rt_on(Backend::hip_gfx1151, 1U, ProfileTier::fast), kAllQual);
static_assert(nano_fast.selected_count() == 7U);
static_assert(nano_fast.iu4a4_dense.selected && nano_fast.moe_regw_pf.selected && nano_fast.dsa_selected_pf.selected);
static_assert(!nano_fast.screen_head_rot.selected);

// Under TURBO (concurrency=1, drafts=0): all 8 selected!
constexpr auto nano_turbo = resolve_common_caps(
    kNano95B, kNanoIu4B17Formats, rt_on(Backend::hip_gfx1151, 1U, ProfileTier::turbo), kAllQual);
static_assert(nano_turbo.selected_count() == 8U && nano_turbo.selected_mask() == 0xffU);

// Under TURBO with concurrency=2: ROT and dsa_selected_pf stay eligible & qualified, but NOT selected!
constexpr auto nano_turbo_c2 = resolve_common_caps(
    kNano95B, kNanoIu4B17Formats,
    RuntimeShape{.backend = Backend::hip_gfx1151, .world_size = 1U, .concurrency = 2U, .tier = ProfileTier::turbo},
    kAllQual);
static_assert(nano_turbo_c2.screen_head_rot.eligible && nano_turbo_c2.screen_head_rot.qualified &&
              !nano_turbo_c2.screen_head_rot.selected && contains(nano_turbo_c2.screen_head_rot.selected.reason, "concurrency == 1"));
static_assert(nano_turbo_c2.dsa_selected_pf.eligible && nano_turbo_c2.dsa_selected_pf.qualified &&
              !nano_turbo_c2.dsa_selected_pf.selected && contains(nano_turbo_c2.dsa_selected_pf.selected.reason, "concurrency == 1"));

// Under TURBO with draft_rows=2 or 3: Nano ROT binding admits up to 3 drafts (max_batch - 1)!
// draft_rows=4 or external_head=true: ROT stays eligible & qualified, NOT selected!
constexpr auto nano_turbo_d2 = resolve_common_caps(
    kNano95B, kNanoIu4B17Formats,
    RuntimeShape{.backend = Backend::hip_gfx1151, .world_size = 1U, .draft_rows = 2U, .tier = ProfileTier::turbo},
    kAllQual);
static_assert(nano_turbo_d2.screen_head_rot.eligible && nano_turbo_d2.screen_head_rot.selected);
static_assert(bool(nano_turbo_d2.screen_head_rot.selected) ==
              strix::nemochonk::NanoScreenHead::admits_rotation("turbo", 1U, true, false, 2U));

constexpr auto nano_turbo_d3 = resolve_common_caps(
    kNano95B, kNanoIu4B17Formats,
    RuntimeShape{.backend = Backend::hip_gfx1151, .world_size = 1U, .draft_rows = 3U, .tier = ProfileTier::turbo},
    kAllQual);
static_assert(nano_turbo_d3.screen_head_rot.eligible && nano_turbo_d3.screen_head_rot.selected);
static_assert(bool(nano_turbo_d3.screen_head_rot.selected) ==
              strix::nemochonk::NanoScreenHead::admits_rotation("turbo", 1U, true, false, 3U));

constexpr auto nano_turbo_d4 = resolve_common_caps(
    kNano95B, kNanoIu4B17Formats,
    RuntimeShape{.backend = Backend::hip_gfx1151, .world_size = 1U, .draft_rows = 4U, .tier = ProfileTier::turbo},
    kAllQual);
static_assert(nano_turbo_d4.screen_head_rot.eligible && !nano_turbo_d4.screen_head_rot.selected &&
              contains(nano_turbo_d4.screen_head_rot.selected.reason, "draft_rows <= 3"));
static_assert(bool(nano_turbo_d4.screen_head_rot.selected) ==
              strix::nemochonk::NanoScreenHead::admits_rotation("turbo", 1U, true, false, 4U));

// Cross-check Qwen3.5 ROT resolver against Qwen35RotHead binding rules:
// - 2 packed slots (2-row pass): admitted (up to max_batch = 4).
// - 5 packed slots (5-row pass): refused.
// - TP2 (world_size=2): declined.
// - CUDA sm_120: declined.
constexpr auto qwen_turbo_s2 = resolve_common_caps(
    kQwen35_27B, kQwenIu4Iu4HeadFormats,
    RuntimeShape{.backend = Backend::hip_gfx1151, .world_size = 1U, .concurrency = 2U, .tier = ProfileTier::turbo},
    kAllQual);
static_assert(qwen_turbo_s2.screen_head_rot.eligible && qwen_turbo_s2.screen_head_rot.selected);
static_assert(bool(qwen_turbo_s2.screen_head_rot.selected) ==
              (strix::qwen35::Qwen35RotHead::admits_device(
                   true, strix::profile::Name::turbo, true, false,
                   strix::qwen35::Qwen35RotHead::iu4_fmt,
                   strix::qwen35::Qwen35RotHead::width,
                   strix::qwen35::Qwen35RotHead::vocab,
                   strix::qwen35::Qwen35RotHead::head_bytes, "gfx1151", 32) &&
               strix::qwen35::Qwen35RotHead::admits_rows(2U)));

constexpr auto qwen_turbo_s5 = resolve_common_caps(
    kQwen35_27B, kQwenIu4Iu4HeadFormats,
    RuntimeShape{.backend = Backend::hip_gfx1151, .world_size = 1U, .concurrency = 5U, .tier = ProfileTier::turbo},
    kAllQual);
static_assert(qwen_turbo_s5.screen_head_rot.eligible && !qwen_turbo_s5.screen_head_rot.selected &&
              contains(qwen_turbo_s5.screen_head_rot.selected.reason, "max_batch"));
static_assert(!strix::qwen35::Qwen35RotHead::admits_rows(5U));

constexpr auto qwen_turbo_tp2 = resolve_common_caps(
    kQwen35_27B, kQwenIu4Iu4HeadFormats,
    RuntimeShape{.backend = Backend::hip_gfx1151, .world_size = 2U, .concurrency = 1U, .tier = ProfileTier::turbo},
    kAllQual);
static_assert(!qwen_turbo_tp2.screen_head_rot.eligible && !qwen_turbo_tp2.screen_head_rot.selected &&
              contains(qwen_turbo_tp2.screen_head_rot.eligible.reason, "world_size == 1"));
static_assert(!strix::qwen35::Qwen35RotHead::admits_device(
    true, strix::profile::Name::turbo, true, true,
    strix::qwen35::Qwen35RotHead::iu4_fmt,
    strix::qwen35::Qwen35RotHead::width,
    strix::qwen35::Qwen35RotHead::vocab,
    strix::qwen35::Qwen35RotHead::head_bytes, "gfx1151", 32));

constexpr auto qwen_turbo_sm120 = resolve_common_caps(
    kQwen35_27B, kQwenIu4Iu4HeadFormats,
    RuntimeShape{.backend = Backend::cuda_sm120, .world_size = 1U, .concurrency = 1U, .tier = ProfileTier::turbo},
    kAllQual);
static_assert(!qwen_turbo_sm120.screen_head_rot.eligible && !qwen_turbo_sm120.screen_head_rot.selected &&
              contains(qwen_turbo_sm120.screen_head_rot.eligible.reason, "gfx1151"));
static_assert(!strix::qwen35::Qwen35RotHead::admits_arch("sm_120", 32));

constexpr auto nano_turbo_ext = resolve_common_caps(
    kNano95B, kNanoIu4B17Formats,
    RuntimeShape{.backend = Backend::hip_gfx1151, .world_size = 1U, .tier = ProfileTier::turbo, .external_head = true},
    kAllQual);
static_assert(nano_turbo_ext.screen_head_rot.eligible && !nano_turbo_ext.screen_head_rot.selected &&
              contains(nano_turbo_ext.screen_head_rot.selected.reason, "non-external"));

// Explicit opt-in on ROT under EXACT MUST still be refused (statistical exclusion forbidden under EXACT!).
constexpr QualificationPolicy kRotOptInPolicy{
    .screen_head_rot = {.qualified = false, .runnable = true, .explicit_opt_in = true, .evidence = "manual opt-in"},
};
constexpr auto nano_exact_rot_optin = resolve_common_caps(
    kNano95B, kNanoIu4B17Formats,
    RuntimeShape{.backend = Backend::hip_gfx1151, .world_size = 1U, .tier = ProfileTier::exact, .allow_pending = true},
    kRotOptInPolicy);
static_assert(nano_exact_rot_optin.screen_head_rot.eligible && !nano_exact_rot_optin.screen_head_rot.selected);

// ---------------------------------------------------------------------------
// 4. D3 Real backend/target predicates (gfx1151 vs rdna3/rdna4, sm_120 vs sm_89/sm_90)
// ---------------------------------------------------------------------------

// RDNA3 and RDNA4 MUST refuse moe_regw_pf, dsa_selected_pf, gdp6, and screen_head_rot!
constexpr auto nano_rdna3 = resolve_common_caps(kNano95B, kNanoIu4B17Formats, rt_on(Backend::hip_rdna3));
static_assert(!nano_rdna3.moe_regw_pf.eligible && contains(nano_rdna3.moe_regw_pf.eligible.reason, "gfx1151"));
static_assert(!nano_rdna3.dsa_selected_pf.eligible && contains(nano_rdna3.dsa_selected_pf.eligible.reason, "gfx1151"));
static_assert(!nano_rdna3.gdp6.eligible && contains(nano_rdna3.gdp6.eligible.reason, "gfx1151"));
static_assert(!nano_rdna3.screen_head_rot.eligible && contains(nano_rdna3.screen_head_rot.eligible.reason, "gfx1151"));
static_assert(nano_rdna3.iu4a4_dense.eligible && nano_rdna3.w2_pair_packed.eligible &&
              nano_rdna3.hc_row_reduce.eligible && nano_rdna3.route_combine_512.eligible);
static_assert(nano_rdna3.eligible_count() == 4U);

constexpr auto nano_rdna4 = resolve_common_caps(kNano95B, kNanoIu4B17Formats, rt_on(Backend::hip_rdna4));
static_assert(nano_rdna4.eligible_mask() == nano_rdna3.eligible_mask());
static_assert(nano_rdna4.eligible_count() == 4U);

// CUDA sm_120 admits gdp6, screen_head_rot, w2_pair_packed (3/8).
constexpr auto nano_sm120 = resolve_common_caps(kNano95B, kNanoIu4B17Formats, rt_on(Backend::cuda_sm120));
static_assert(nano_sm120.gdp6.eligible && nano_sm120.screen_head_rot.eligible && nano_sm120.w2_pair_packed.eligible);
static_assert(nano_sm120.screen_head_rot_prefix_bits == 2048U);
static_assert(nano_sm120.eligible_count() == 3U);

// CUDA sm_89 and sm_90 MUST refuse screen_head_rot (Nano allows only sm_120)!
constexpr auto nano_sm89 = resolve_common_caps(kNano95B, kNanoIu4B17Formats, rt_on(Backend::cuda_sm89));
static_assert(!nano_sm89.screen_head_rot.eligible && contains(nano_sm89.screen_head_rot.eligible.reason, "sm_120"));
static_assert(nano_sm89.gdp6.eligible && nano_sm89.w2_pair_packed.eligible);
static_assert(nano_sm89.eligible_count() == 2U);

constexpr auto nano_sm90 = resolve_common_caps(kNano95B, kNanoIu4B17Formats, rt_on(Backend::cuda_sm90));
static_assert(!nano_sm90.screen_head_rot.eligible && contains(nano_sm90.screen_head_rot.eligible.reason, "sm_120"));
static_assert(nano_sm90.eligible_count() == 2U);

// CDNA3 (wave64) and CPU reject all 8 optimizations.
static_assert(resolve_common_caps(kNano95B, kNanoIu4B17Formats, rt_on(Backend::hip_cdna3)).eligible_count() == 0U);
static_assert(resolve_common_caps(kNano95B, kNanoIu4B17Formats, rt_on(Backend::cpu)).eligible_count() == 0U);

// ---------------------------------------------------------------------------
// 5. Synthetic Kimi fixture (D1, D4, D7) & name-independence proof
// ---------------------------------------------------------------------------

// At world=1: Kimi fixture has 32 heads -> dsa_selected_pf REFUSED!
// moe_regw_pf ADMITTED (B17 + ep_world=1), iu4a4_dense ADMITTED, screen_head_rot ADMITTED (prefix=2048!).
constexpr auto kimi_w1 = resolve_common_caps(kKimi32FlashFixture, kKimiFixtureFormats, rt_on(Backend::hip_gfx1151, 1U));
static_assert(kimi_w1.iu4a4_dense.eligible);
static_assert(kimi_w1.moe_regw_pf.eligible);
static_assert(!kimi_w1.dsa_selected_pf.eligible && contains(kimi_w1.dsa_selected_pf.eligible.reason, "local_heads == 16"));
static_assert(kimi_w1.screen_head_rot.eligible && kimi_w1.screen_head_rot_prefix_bits == 2048U);
static_assert(!kimi_w1.w2_pair_packed.eligible && contains(kimi_w1.w2_pair_packed.eligible.reason, "SwiGLU"));
static_assert(kimi_w1.eligible_count() == 3U);

// At world=2: dsa_selected_pf ADMITTED (32/2 = 16 local heads), moe_regw_pf REFUSED (ep_world=2 != 1).
constexpr auto kimi_w2 = resolve_common_caps(kKimi32FlashFixture, kKimiFixtureFormats, rt_on(Backend::hip_gfx1151, 2U));
static_assert(kimi_w2.dsa_selected_pf.eligible && kimi_w2.dsa_selected_pf_local_heads == 16U);
static_assert(!kimi_w2.moe_regw_pf.eligible && contains(kimi_w2.moe_regw_pf.eligible.reason, "EP world_size == 1"));
static_assert(kimi_w2.screen_head_rot.eligible && kimi_w2.screen_head_rot_local_rows == 81920U);
static_assert(kimi_w2.eligible_count() == 3U);

// Proof that name/family/gguf_architecture have ZERO effect on resolution.
constexpr ModelGeometry make_renamed_kimi() {
    auto d = kKimi32FlashFixture;
    d.name = "future-model-2027-alpha";
    d.family = "brand_new_family";
    d.gguf_architecture = "unknown_arch";
    return d;
}
static_assert(resolve_common_caps(make_renamed_kimi(), kKimiFixtureFormats, rt_on(Backend::hip_gfx1151, 2U)) == kimi_w2);

// ---------------------------------------------------------------------------
// 6. D9 Real kernel shape limits (accepted & rejected neighbors)
// ---------------------------------------------------------------------------

// TiledIu4Head rows % 16 == 0 (Opus example: 163841-row vocab MUST be rejected!).
constexpr ModelGeometry make_kimi_vocab(std::uint32_t vocab) {
    auto d = kKimi32FlashFixture;
    d.dense.vocab_size = vocab;
    return d;
}
static_assert(resolve_common_caps(make_kimi_vocab(163840U), kKimiFixtureFormats, rt_on(Backend::hip_gfx1151, 1U)).screen_head_rot.eligible);
static_assert(!resolve_common_caps(make_kimi_vocab(163841U), kKimiFixtureFormats, rt_on(Backend::hip_gfx1151, 1U)).screen_head_rot.eligible);
static_assert(contains(resolve_common_caps(make_kimi_vocab(163841U), kKimiFixtureFormats, rt_on(Backend::hip_gfx1151, 1U)).screen_head_rot.eligible.reason, "divisible by 16"));
static_assert(!resolve_common_caps(make_kimi_vocab(163848U), kKimiFixtureFormats, rt_on(Backend::hip_gfx1151, 1U)).screen_head_rot.eligible);
static_assert(resolve_common_caps(make_kimi_vocab(163856U), kKimiFixtureFormats, rt_on(Backend::hip_gfx1151, 1U)).screen_head_rot.eligible);
// Sharded local rows must ALSO be divisible by 16: 163856 / 2 = 81928 (% 16 == 8) -> refused!
static_assert(!resolve_common_caps(make_kimi_vocab(163856U), kKimiFixtureFormats, rt_on(Backend::hip_gfx1151, 2U)).screen_head_rot.eligible);

// gdp6 Layout<Heads>::supported() allows ONLY local head counts in {12, 20, 24, 40}.
constexpr ModelGeometry make_nano_gdp_heads(std::uint32_t heads) {
    auto d = kNano95B;
    d.gdp.n_qk_heads = heads;
    d.gdp.n_v_heads = heads;
    return d;
}
static_assert(resolve_common_caps(make_nano_gdp_heads(12U), kNanoIu4B17Formats, rt_on(Backend::hip_gfx1151)).gdp6.eligible);
static_assert(resolve_common_caps(make_nano_gdp_heads(20U), kNanoIu4B17Formats, rt_on(Backend::hip_gfx1151)).gdp6.eligible);
static_assert(resolve_common_caps(make_nano_gdp_heads(24U), kNanoIu4B17Formats, rt_on(Backend::hip_gfx1151)).gdp6.eligible);
static_assert(resolve_common_caps(make_nano_gdp_heads(40U), kNanoIu4B17Formats, rt_on(Backend::hip_gfx1151)).gdp6.eligible);
static_assert(!resolve_common_caps(make_nano_gdp_heads(8U),  kNanoIu4B17Formats, rt_on(Backend::hip_gfx1151)).gdp6.eligible);
static_assert(!resolve_common_caps(make_nano_gdp_heads(11U), kNanoIu4B17Formats, rt_on(Backend::hip_gfx1151)).gdp6.eligible);
static_assert(!resolve_common_caps(make_nano_gdp_heads(16U), kNanoIu4B17Formats, rt_on(Backend::hip_gfx1151)).gdp6.eligible);
static_assert(!resolve_common_caps(make_nano_gdp_heads(23U), kNanoIu4B17Formats, rt_on(Backend::hip_gfx1151)).gdp6.eligible);
static_assert(!resolve_common_caps(make_nano_gdp_heads(32U), kNanoIu4B17Formats, rt_on(Backend::hip_gfx1151)).gdp6.eligible);
static_assert(!resolve_common_caps(make_nano_gdp_heads(48U), kNanoIu4B17Formats, rt_on(Backend::hip_gfx1151)).gdp6.eligible);

// dsa_selected_pf rejects non-16 local heads, GQA, non-FP8 KV format, or non-256 head_dim.
constexpr ModelGeometry make_kimi_heads(std::uint32_t heads) {
    auto d = kKimi32FlashFixture;
    d.attention.num_heads = heads;
    return d;
}
static_assert(resolve_common_caps(make_kimi_heads(16U), kKimiFixtureFormats, rt_on(Backend::hip_gfx1151, 1U)).dsa_selected_pf.eligible);
static_assert(!resolve_common_caps(make_kimi_heads(15U), kKimiFixtureFormats, rt_on(Backend::hip_gfx1151, 1U)).dsa_selected_pf.eligible);
static_assert(!resolve_common_caps(make_kimi_heads(17U), kKimiFixtureFormats, rt_on(Backend::hip_gfx1151, 1U)).dsa_selected_pf.eligible);
static_assert(!resolve_common_caps(make_kimi_heads(24U), kKimiFixtureFormats, rt_on(Backend::hip_gfx1151, 1U)).dsa_selected_pf.eligible);
static_assert(!resolve_common_caps(make_kimi_heads(48U), kKimiFixtureFormats, rt_on(Backend::hip_gfx1151, 2U)).dsa_selected_pf.eligible);
static_assert(resolve_common_caps(make_kimi_heads(48U), kKimiFixtureFormats, rt_on(Backend::hip_gfx1151, 3U)).dsa_selected_pf.eligible);

constexpr ArtifactFormats kKimiBf16KvFormats{
    .dense_weights = QuantFormat::iu4_g64_soa,
    .expert_weights = QuantFormat::mxfp4_b17,
    .lm_head = QuantFormat::iu4_g64_soa,
    .kv_cache = QuantFormat::bf16,
};
static_assert(!resolve_common_caps(make_kimi_heads(16U), kKimiBf16KvFormats, rt_on(Backend::hip_gfx1151, 1U)).dsa_selected_pf.eligible);

// w2_pair_packed activation & geometry limits.
constexpr ModelGeometry make_kimi_with_act(FfnActivation act) {
    auto d = kKimi32FlashFixture;
    d.dense.ffn_activation = act;
    return d;
}
static_assert(!resolve_common_caps(make_kimi_with_act(FfnActivation::swiglu), kKimiFixtureFormats, rt_on(Backend::hip_gfx1151)).w2_pair_packed.eligible);
static_assert(!resolve_common_caps(make_kimi_with_act(FfnActivation::geglu), kKimiFixtureFormats, rt_on(Backend::hip_gfx1151)).w2_pair_packed.eligible);
static_assert(resolve_common_caps(make_kimi_with_act(FfnActivation::squared_relu), kKimiFixtureFormats, rt_on(Backend::hip_gfx1151)).w2_pair_packed.eligible);
static_assert(resolve_common_caps(make_kimi_with_act(FfnActivation::relu), kKimiFixtureFormats, rt_on(Backend::cuda_sm120)).w2_pair_packed.eligible);

// Invalid geometry, format, or runtime inputs fail closed across all capabilities.
constexpr ModelGeometry make_invalid_empty_name() {
    auto d = kNano95B;
    d.name = {};
    return d;
}
static_assert(resolve_common_caps(make_invalid_empty_name(), kNanoIu4B17Formats, rt_on(Backend::hip_gfx1151)).eligible_count() == 0U);

constexpr auto bad_backend = resolve_common_caps(kNano95B, kNanoIu4B17Formats, rt_on(static_cast<Backend>(255)));
static_assert(bad_backend.eligible_count() == 0U && contains(bad_backend.iu4a4_dense.eligible.reason, "unknown target backend"));

constexpr auto zero_world = resolve_common_caps(kNano95B, kNanoIu4B17Formats, RuntimeShape{.backend = Backend::hip_gfx1151, .world_size = 0U});
static_assert(zero_world.eligible_count() == 0U && contains(zero_world.iu4a4_dense.eligible.reason, "world_size"));

constexpr auto zero_conc = resolve_common_caps(kNano95B, kNanoIu4B17Formats, RuntimeShape{.backend = Backend::hip_gfx1151, .concurrency = 0U});
static_assert(zero_conc.eligible_count() == 0U && contains(zero_conc.iu4a4_dense.eligible.reason, "concurrency"));

}  // namespace

int main() {
    const struct {
        const ModelGeometry* geom;
        ArtifactFormats formats;
        std::uint32_t world;
    } cases[] = {
        {&kNano95B,    kNanoIu4B17Formats,     1U},
        {&kFlash422B,  kFlashIu4PlanarFormats, 1U},
        {&kFlash422B,  kFlashIu4PlanarFormats, 2U},
        {&kDeepSeekV41, kDs41Q8Iq2Formats,     1U},
        {&kQwen35_27B, kQwenIu4Iu4HeadFormats, 1U},
    };

    for (const auto& c : cases) {
        if (!validate_geometry(*c.geom).ok) {
            std::fprintf(stderr, "invalid built-in geometry: %.*s\n",
                         static_cast<int>(c.geom->name.size()), c.geom->name.data());
            return 1;
        }
        const auto hip = resolve_common_caps(*c.geom, c.formats, rt_on(Backend::hip_gfx1151, c.world, ProfileTier::turbo), kAllQual);
        const auto sm120 = resolve_common_caps(*c.geom, c.formats, rt_on(Backend::cuda_sm120, c.world, ProfileTier::turbo), kAllQual);
        const auto cpu = resolve_common_caps(*c.geom, c.formats, rt_on(Backend::cpu, c.world, ProfileTier::turbo), kAllQual);
        if (cpu.eligible_count() != 0U || cpu.selected_count() != 0U) {
            std::fprintf(stderr, "CPU backend unexpectedly admitted GPU caps for %.*s\n",
                         static_cast<int>(c.geom->name.size()), c.geom->name.data());
            return 1;
        }
        std::printf("%-22.*s w=%u | gfx1151 elig=%u/8 sel=%u/8 (0x%02x) rot_prefix=%u | sm120 elig=%u/8\n",
                    static_cast<int>(c.geom->name.size()), c.geom->name.data(),
                    c.world,
                    hip.eligible_count(), hip.selected_count(), hip.selected_mask(),
                    hip.screen_head_rot_prefix_bits,
                    sm120.eligible_count());
    }
    return 0;
}
