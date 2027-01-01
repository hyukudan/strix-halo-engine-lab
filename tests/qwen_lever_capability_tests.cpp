// Capability-based qualification of the Qwen decode lever set (strix/qwen_lever_capability.hpp) and its resolver path
// (apps/hip_decode_options.hpp resolve_capability_profile): a lever is set iff its own startup admission accepts the
// file; the qualified Flash Next path is unchanged by the switch; CLI and HTTP resolve the same lever set; the A8
// routed identity is only taken by the explicit fast mode; slot-parallel Q5_1 admission follows the contract envelope.
#include "../apps/qwen_prompt_organization.hpp"
#include "strix/moe_slot_merge.hpp"

#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

using namespace strix;
using namespace strix::decode_cli;

namespace {
int failures = 0;
void expect(bool good, const std::string& message) {
    if (!good) { ++failures; std::cerr << "FAIL: " << message << '\n'; }
}
void set_mode(const char* value) {
#ifdef _WIN32
    _putenv_s("STRIX_QWEN_LEVER_CAPABILITY", value ? value : "");
#else
    if (value) setenv("STRIX_QWEN_LEVER_CAPABILITY", value, 1); else unsetenv("STRIX_QWEN_LEVER_CAPABILITY");
#endif
}
void set_splitk(const char* value) {
#ifdef _WIN32
    _putenv_s("STRIX_HC_SPLITK_DECODE", value ? value : "");
#else
    if (value) setenv("STRIX_HC_SPLITK_DECODE", value, 1); else unsetenv("STRIX_HC_SPLITK_DECODE");
#endif
}
Options parse(std::initializer_list<const char*> args) {
    std::vector<std::string> storage;
    for (const auto* arg : args) storage.emplace_back(arg);
    std::vector<char*> argv;
    for (auto& arg : storage) argv.push_back(arg.data());
    return parse_options(static_cast<int>(argv.size()), argv.data());
}

struct PackTypes {
    std::uint32_t head = 8U;        // Q8_0 (our q4_k pack); 14 = Q6_K (UD)
    std::uint32_t hc_down = 8U;
    std::uint32_t hc_inject = 0U;
    std::uint32_t gate_up = 12U;    // Q4_K
    std::uint32_t down = 7U;        // Q5_1 (our q4_k pack); 14 = Q6_K (UD)
};

std::uint64_t q_bytes(std::uint32_t type, std::uint64_t input, std::uint64_t rows) {
    switch (type) {
    case 8U: return input / 32U * 34U * rows;
    case strix::moe_core::h32::gguf_type: return input / 32U * 18U * rows;
    case 7U: return input / 32U * 24U * rows;
    case 12U: return input / 256U * 144U * rows;
    case 14U: return input / 256U * 210U * rows;
    case 0U: return input * 4U * rows;
    default: return input * rows;
    }
}

// The tensors the capability predicates read, laid out like the converter's output for this contract.
ModelManifest qwen_manifest(const ModelContract& m, const PackTypes& p) {
    ModelManifest manifest;
    manifest.architecture = "qwen4exp";
    std::uint64_t offset = 0;
    const auto add = [&](std::string name, std::vector<std::uint64_t> dims, std::uint32_t type, TensorRole role,
                         std::optional<std::uint32_t> layer, std::uint64_t bytes) {
        ManifestTensor t;
        t.name = std::move(name);
        t.dimensions = std::move(dims);
        t.ggml_type = type;
        t.byte_size = bytes;
        t.absolute_offset = offset;
        t.role = role;
        t.layer = layer;
        offset += (bytes + 255U) / 256U * 256U;
        manifest.tensors.push_back(std::move(t));
    };
    const auto width = m.hidden_size * m.hc_count;
    for (const auto& step : build_serial_decode_execution_plan(m).steps) {
        if (step.op != SerialOp::attn_hyper_mix && step.op != SerialOp::mlp_hyper_mix &&
            step.op != SerialOp::final_hyper_mix) continue;
        const bool final = step.op == SerialOp::final_hyper_mix;
        const std::string stem = final ? std::string("output_hc_") :
            "blk." + std::to_string(*step.layer) + (step.op == SerialOp::attn_hyper_mix ? ".hc_attn_" : ".hc_ffn_");
        const auto layer = final ? std::optional<std::uint32_t>{} : std::optional<std::uint32_t>{*step.layer};
        add(stem + "norm.weight", {width}, 0U, TensorRole::normalization, layer, width * 4U);
        add(stem + "up.weight", {m.hc_lowrank, width}, 8U, TensorRole::dense_projection, layer,
            q_bytes(8U, m.hc_lowrank, width));
        add(stem + "down.weight", {width, m.hc_lowrank}, p.hc_down, TensorRole::dense_projection, layer,
            q_bytes(p.hc_down, width, m.hc_lowrank));
        if (!final)
            add(stem + "inject.weight", {width, m.hc_count}, p.hc_inject, TensorRole::dense_projection, layer,
                q_bytes(p.hc_inject, width, m.hc_count));
    }
    add("output.weight", {m.hidden_size, m.vocab_size}, p.head, TensorRole::output_head, std::nullopt,
        q_bytes(p.head, m.hidden_size, m.vocab_size));
    for (std::uint32_t l = 0; l < m.hidden_layers; ++l) {
        const auto b = "blk." + std::to_string(l);
        const auto gu = q_bytes(p.gate_up, m.hidden_size, m.moe_intermediate_size * m.num_experts);
        add(b + ".ffn_gate_exps.weight", {m.hidden_size, m.moe_intermediate_size, m.num_experts}, p.gate_up,
            TensorRole::moe_expert, l, gu);
        add(b + ".ffn_up_exps.weight", {m.hidden_size, m.moe_intermediate_size, m.num_experts}, p.gate_up,
            TensorRole::moe_expert, l, gu);
        add(b + ".ffn_down_exps.weight", {m.moe_intermediate_size, m.hidden_size, m.num_experts}, p.down,
            TensorRole::moe_expert, l, q_bytes(p.down, m.moe_intermediate_size, m.hidden_size * m.num_experts));
    }
    manifest.layout_identity = model_manifest_layout_identity(manifest);
    return manifest;
}

void check_splitk_contract(const Options& options, const ModelContract& model, ModelManifest manifest) {
    CompiledSerialExecution compiled;
    compiled.execution = build_serial_decode_execution_plan(model);
    auto requirements = build_serial_execution_tensor_requirements(compiled.execution);
    std::erase_if(requirements, [](const auto& r) {
        return r.op != SerialOp::attn_hyper_mix && r.op != SerialOp::mlp_hyper_mix &&
            r.op != SerialOp::final_hyper_mix;
    });
    const auto access = compile_execution_tensor_access_plan(compiled.execution, manifest,
        build_model_tensor_index(manifest), requirements);
    const auto accepts = [&] {
        try { validate_prompt_tensor_contract(options, model, manifest, compiled, access); }
        catch (const std::invalid_argument&) { return false; }
        return true;
    };
    expect(accepts(), "canonical split-K tensors admitted");
    auto& inject = manifest.tensors.at(access.accesses.at(3).tensor_indices.at(0));
    const auto original = inject;
    inject.ggml_type = original.ggml_type == 8U ? 0U : 8U;
    inject.byte_size = q_bytes(inject.ggml_type, inject.dimensions.at(0), model.hc_count);
    expect(!accepts(), "other model's injection format refused even with matching extent");
    inject = original;
    --inject.byte_size;
    expect(!accepts(), "truncated injection refused");
    inject = original;
    auto& up = manifest.tensors.at(access.accesses.back().tensor_indices.at(0));
    std::swap(up.dimensions.at(0), up.dimensions.at(1));
    expect(!accepts(), "transposed final HC projection refused");
}

struct Levers {
    bool v[24];
    bool operator==(const Levers& o) const {
        for (int i = 0; i < 24; ++i) if (v[i] != o.v[i]) return false;
        return true;
    }
};
Levers lever_values(const Options& o) {
    return {{o.parallel_hyper_mix, o.staged_hyper_projections, o.fused_staged_hyper_mix, o.typed_hyper_projection,
        o.prefetch_typed_hyper_rows, o.prefetch_q8_hyper_output, o.lane_chain_hyper_output, o.parallel_moe_router,
        o.wave_moe_router_topk, o.deferred_moe_status, o.virtual_q8_lm_head, o.virtual_q8_gdn_input,
        o.prefetch_q8_gdn_input, o.virtual_q8_gdn_output, o.prefetch_q8_qsa_input, o.prefetch_q8_shared_expert,
        o.q4k_a8g32_gate_up, o.grouped_exact_q51_down, o.q51_slot_parallel_down, o.batched_moe_activation,
        o.wave8_q8_gdn_input, o.gdn_islands, o.prepared_eager, o.wave8_q8_lm_head}};
}
} // namespace

int main() try {
    {
        Options options{};
        HipLauncherCatalogConfig catalog{};
        const auto recompute = [&](profile::Name name) {
            options.product_profile.profile = name;
            bind_prompt_capability(catalog, options);
            return catalog.prefill_hc_recompute_default;
        };
        options.capability_prompt_f16 = kFastPrefillCapHc;
        expect(!recompute(profile::Name::fast), "FAST HC recompute requires inject+norm");
        options.capability_prompt_f16 |= kFastPrefillCapHcInjectNorm;
        expect(recompute(profile::Name::fast) && recompute(profile::Name::turbo),
               "FAST and TURBO default to recompute with HC inject+norm");
        expect(!recompute(profile::Name::standard) && !recompute(profile::Name::quality),
               "EXACT and quality retain the normalized image by default");
        options.baseline = true;
        expect(!recompute(profile::Name::fast), "baseline disables HC recompute default");
    }
    const auto q4 = ModelContract::qwen4_35b_a3b();
    const auto fn = ModelContract::qwen38_flash_next();
    expect(q4.validate().empty(), "qwen4 contract validates");
    const gguf::FileInfo info;
    const auto q4k = qwen_manifest(q4, PackTypes{});
    PackTypes ud_types; ud_types.head = 14U; ud_types.down = 14U;
    const auto ud = qwen_manifest(q4, ud_types);

    // 1. Capability = the levers' own admissions, at the Qwen4 geometry (hidden 2048, hc 4 x rank 256, E 256, K 8).
    {
        const auto c = qwen_lever::capability(q4, q4k, info, true);
        expect(c.hyper_parallel && c.hyper_typed && c.hyper_q8_output, "qwen4 q4_k: hyper chain admitted");
        expect(c.hyper_lane_chain, "qwen4 q4_k: lane chain admitted (LDS 4 x (34 x 256 + 128) = 35,328 B)");
        expect(lane_chain_hyper_output_lds(4, 256) == 35328U, "lane chain LDS arithmetic");
        expect(c.router_parallel && c.router_wave, "qwen4: parallel + wave router admitted (E 256, K 8)");
        expect(c.lm_head_q8 && c.lm_head_wave8, "qwen4 q4_k: Q8_0 head admitted");
        expect(c.a8_gate_up && c.a8_q51_down, "qwen4 q4_k: A8 routed set admitted (Q4_K gate/up, Q5_1 down)");
        // No GDN/QSA/shared tensors in this fixture: their admissions refuse, the capability says so.
        expect(!c.gdn_input_q8 && !c.gdn_output_q8 && !c.qsa_input_prefetch && !c.shared_expert_prefetch,
            "absent projections are not admitted");
        expect(!c.exact_complete() && !c.first_missing.empty(), "first missing lever is reported");
        const auto r = qwen_lever::receipt(qwen_lever::Mode::exact, c);
        expect(r.starts_with("qwen lever capability: exact digest ") && r.find(" missing ") != std::string::npos,
            "startup receipt form: " + r);
        expect(qwen_lever::capability(q4, q4k, info, true).digest() == c.digest(), "digest is deterministic");
        expect(!qwen_lever::capability(q4, q4k, info, false).a8_gate_up, "no A8 runtime -> no A8 set");
    }
    {
        const auto c = qwen_lever::capability(q4, ud, info, true);
        expect(c.hyper_lane_chain && c.router_wave, "qwen4 UD: hyper + router admitted");
        expect(!c.lm_head_q8 && !c.lm_head_wave8, "qwen4 UD: Q6_K head refused");
        expect(!c.a8_gate_up && !c.a8_q51_down, "qwen4 UD: Q6_K down refused by the A8 runtime");
        expect(qwen_lever::receipt(qwen_lever::Mode::fast, c).find(
            "12/12/13=0 12/12/14=40 13/13/14=0") != std::string::npos,
            "uniform Q6_K down inventory survives the earlier head miss");
    }
    {
        PackTypes bad; bad.hc_down = 14U;
        const auto c = qwen_lever::capability(q4, qwen_manifest(q4, bad), info, true);
        expect(c.hyper_parallel && !c.hyper_typed && !c.hyper_q8_output && !c.hyper_lane_chain,
            "non-Q8_0 hc down: typed chain refused, parallel kept");
        expect(c.first_missing.starts_with("hc-typed"), "first missing names hc-typed: " + c.first_missing);
        auto stale = q4k; stale.layout_identity ^= 1U;
        expect(!qwen_lever::capability(q4, stale, info, true).hyper_parallel, "stale layout identity refused");
    }
    // 1b. STRIX_QWEN_LEVER_EXT on the real q4_k pack types (cluster1 GGUF header: hc down/up/inject all Q8_0; the
    // measured receipt is "missing hc-typed: hc inject blk.0.hc_attn_inject.weight is not F32", digest 0001fff1).
    {
        PackTypes real; real.hc_inject = 8U;
        const auto m = qwen_manifest(q4, real);
        const auto off = qwen_lever::capability(q4, m, info, true);
        expect(off.hyper_parallel && !off.hyper_typed && !off.hyper_q8_output && !off.hyper_lane_chain,
            "Q8_0 inject without the extension: typed chain refused (the measured set)");
        expect(off.first_missing.starts_with("hc-typed: hc inject") && off.first_missing.ends_with("is not F32"),
            "unchanged refusal text without the extension: " + off.first_missing);
        expect(!off.hyper_lane_projection && !off.moe_wave_rows, "extensions are never admitted unrequested");
        expect((off.digest() >> 17U) == 0U, "no extension bit without the extension (digest unchanged)");
        const auto all = qwen_lever::capability(q4, m, info, true, qwen_lever::parse_extensions("all"));
        expect(all.hyper_typed && all.hyper_q8_output && all.hyper_lane_chain,
            "hc-q8-inject: typed + Q8 output + lane-chain output admitted on Q8_0 inject");
        expect(all.hyper_lane_projection && all.moe_wave_rows, "hc-lane-proj + moe-wave-rows admitted (Q4_K/Q5_1)");
        expect(all.digest() == (off.digest() | 0xeU | (1U << 17U) | (1U << 18U)),
            "digest bits: typed/q8-output/lane-chain + ext bits 17,18");
        const auto r = qwen_lever::receipt(qwen_lever::Mode::exact, all);
        expect(r.find("hc-lane-proj") != std::string::npos && r.find("moe-wave-rows") != std::string::npos &&
            r.find("hc-typed") != std::string::npos, "receipt names the extension levers: " + r);
        const auto proj_only = qwen_lever::capability(q4, m, info, true, qwen_lever::parse_extensions("hc-lane-proj"));
        expect(!proj_only.hyper_lane_projection, "hc-lane-proj needs the typed projection (Q8_0 inject needs hc-q8-inject)");
        const auto f32 = qwen_lever::capability(q4, q4k, info, true, qwen_lever::parse_extensions("hc-lane-proj"));
        expect(f32.hyper_lane_projection, "hc-lane-proj alone on an F32-inject pack");
        PackTypes q6 = real; q6.down = 14U;
        expect(qwen_lever::capability(q4, qwen_manifest(q4, q6), info, true,
            qwen_lever::parse_extensions("moe-wave-rows")).moe_wave_rows, "Q6_K down in the wave set");
        // Per-layer admission: one layer outside the set keeps its incumbent launches, the others run the wave chain;
        // no qualifying layer refuses the lever.
        const auto with_down = [&](std::uint32_t type, bool every) {
            auto mixed = qwen_manifest(q4, real);
            for (auto& t : mixed.tensors)
                if (t.layer && (every || *t.layer == 0U) && t.name.ends_with(".ffn_down_exps.weight")) t.ggml_type = type;
            mixed.layout_identity = model_manifest_layout_identity(mixed);
            return qwen_lever::capability(q4, mixed, info, true, qwen_lever::parse_extensions("moe-wave-rows"));
        };
        expect(with_down(2U, false).moe_wave_rows, "one Q4_0 down layer: the other layers admit the wave chain");
        expect(!with_down(2U, true).moe_wave_rows, "no layer in the wave set: refused");
        PackTypes q8 = real; q8.gate_up = 8U; q8.down = 8U;
        expect(qwen_lever::capability(q4, qwen_manifest(q4, q8), info, true,
            qwen_lever::parse_extensions("moe-wave-rows")).moe_wave_rows, "Q8_0 experts in the wave set");
        constexpr auto rotated = strix::moe_core::h32::gguf_type;
        PackTypes h32 = real; h32.gate_up = rotated; h32.down = rotated;
        const auto wave = qwen_lever::parse_extensions("moe-wave-rows");
        expect(qwen_lever::capability(q4, qwen_manifest(q4, h32), info, true, wave).moe_wave_rows,
            "H32 expert basis is admitted as one wave format");
        h32.down = 8U;
        expect(!qwen_lever::capability(q4, qwen_manifest(q4, h32), info, true, wave).moe_wave_rows,
            "mixed H32 and native expert bases are outside the wave format");
    }
    {
        const auto e = qwen_lever::parse_extensions("hc-q8-inject,moe-wave-rows");
        expect(e.hc_q8_inject && !e.hc_lane_projection && e.moe_wave_rows, "ext list parse");
        const auto unset = qwen_lever::parse_extensions(nullptr);
        expect(unset.hc_q8_inject && unset.hc_lane_projection && unset.moe_wave_rows, "ext unset = all (default)");
        expect(!qwen_lever::parse_extensions("").any() &&
            !qwen_lever::parse_extensions("0").any() && !qwen_lever::parse_extensions("off").any(), "ext off forms");
        for (const char* bad : {"hc-q8", "all,moe-wave-rows", "moe-wave-rows,", ",hc-lane-proj", "1"}) {
            bool threw = false;
            try { (void)qwen_lever::parse_extensions(bad); } catch (const std::invalid_argument&) { threw = true; }
            expect(threw, std::string("ext value refused: ") + bad);
        }
        expect(qwen_lever::moe_wave_rows_kinds(1U << 12U, 1U << 12U, 1U << 7U) &&
            qwen_lever::moe_wave_rows_kinds((1U << 12U) | (1U << 13U), (1U << 12U) | (1U << 13U), (1U << 7U) | (1U << 8U)) &&
            !qwen_lever::moe_wave_rows_kinds(1U << 12U, 1U << 13U, 1U << 7U) &&
            !qwen_lever::moe_wave_rows_kinds(1U << 14U, 1U << 14U, 1U << 7U) &&
            !qwen_lever::moe_wave_rows_kinds(1U << 12U, 1U << 12U, 0U) &&
            qwen_lever::moe_wave_rows_kinds(1U << 13U, 1U << 13U, 1U << 14U) &&
            !qwen_lever::moe_wave_rows_kinds(1U << 13U, 1U << 13U, 1U << 2U), "wave kind masks");
    }
    expect(!qwen_lever::parse_switch(nullptr) && !qwen_lever::parse_switch("") &&
        qwen_lever::parse_switch("0") == qwen_lever::Mode::off && qwen_lever::parse_switch("off") == qwen_lever::Mode::off &&
        qwen_lever::parse_switch("exact") == qwen_lever::Mode::exact && qwen_lever::parse_switch("fast") == qwen_lever::Mode::fast,
        "switch parse");
    {
        bool threw = false;
        try { (void)qwen_lever::parse_switch("turbo"); } catch (const std::invalid_argument&) { threw = true; }
        expect(threw, "unknown switch value refused");
        // One startup refusal: parse_options reads the switch once (the resolver never parses the environment).
        set_mode("bogus");
        threw = false;
        try { (void)parse({"decoder", "m", "1"}); } catch (const std::invalid_argument&) { threw = true; }
        expect(threw, "parse_options refuses a bad switch value at startup");
        set_mode(nullptr);
        // EXACT stays exact by construction: the explicit A8 set under --profile exact / quality is a startup refusal;
        // the same switch under FAST / TURBO and exact/off under every tier are admitted.
        const auto refused = [](std::initializer_list<const char*> args) {
            try { (void)parse(args); } catch (const std::invalid_argument&) { return true; }
            return false;
        };
        set_mode("fast");
        expect(refused({"decoder", "m", "1", "--profile", "exact"}), "fast under --profile exact refused");
        expect(refused({"decoder", "m", "1", "--profile", "quality"}), "fast under --profile quality refused");
        expect(!refused({"decoder", "m", "1"}) && !refused({"decoder", "m", "1", "--profile", "turbo"}),
            "fast under FAST / TURBO admitted");
        set_mode("exact");
        expect(!refused({"decoder", "m", "1", "--profile", "exact"}), "exact under --profile exact admitted");
        set_mode("0");
        expect(!refused({"decoder", "m", "1", "--profile", "quality"}), "off under --profile quality admitted");
        set_mode(nullptr);
        threw = false;
        try { qwen_lever::check_switch_tier(qwen_lever::Mode::fast, qwen_lever::Tier::exact); }
        catch (const std::invalid_argument&) { threw = true; }
        expect(threw, "check_switch_tier(fast, exact) throws");
        qwen_lever::check_switch_tier(qwen_lever::Mode::fast, qwen_lever::Tier::turbo);
        qwen_lever::check_switch_tier(std::nullopt, qwen_lever::Tier::exact);
    }
    using qwen_lever::Tier;
    expect(qwen_lever::tier_mode(Tier::exact, true) == qwen_lever::Mode::exact &&
        qwen_lever::tier_mode(Tier::quality, true) == qwen_lever::Mode::exact &&
        qwen_lever::tier_mode(Tier::fast, false) == qwen_lever::Mode::exact &&
        qwen_lever::tier_mode(Tier::fast, true) == qwen_lever::Mode::fast &&
        qwen_lever::tier_mode(Tier::turbo, false) == qwen_lever::Mode::fast, "tier -> lever set");
    expect(lever_tier(strix::profile::Name::standard) == Tier::exact && lever_tier(strix::profile::Name::fast) == Tier::fast &&
        lever_tier(strix::profile::Name::turbo) == Tier::turbo && lever_tier(strix::profile::Name::quality) == Tier::quality,
        "product tier -> lever tier");
    // The FAST gate v2 receipt is description data ([gates] fast_v2 -> ModelContract::fast_gate_v2).
    auto q4_ungated = q4;
    q4_ungated.fast_gate_v2 = {};
    q4_ungated.fast_gate_v2_prompt = {};
    expect(qwen_fast_gate_v2(q4) && !q4.fast_gate_v2.empty() && !qwen_fast_gate_v2(q4_ungated) &&
        !qwen_fast_gate_v2(ModelContract::qwen38_flash_next()),
        "qwen4 holds its FAST gate v2 receipt; a contract without one (and Flash Next) resolves the EXACT set");

    // 2. Off switch (=0): Qwen4 keeps the pre-capability reason and no lever.
    set_mode("0");
    {
        auto o = parse({"decoder", "m", "1"});
        const auto r = resolve_optimization_profile(o, q4, info, q4k, "qwen4-content", true);
        expect(!r.automatic_applied && r.reason == "checkpoint-content-not-qualified" && !o.parallel_hyper_mix &&
            !o.lever_capability_applied && r.capability_receipt.empty(), "off: qwen4 unchanged (" + r.reason + ")");
    }
    // 2b. FAST takes the gate v2 column on a file that admits it whole (allin58 decision, k-gatev2 receipt);
    // a file whose A8 admission fails keeps the EXACT set under FAST.
    set_mode(nullptr);
    for (const auto* tier : {"fast", "turbo"}) {
        const auto resolve = [&](Options o, const ModelManifest& pack, bool runtime) {
            o.tokens.assign(8, 1);
            o.generate_tokens = 16;
            auto r = resolve_optimization_profile(o, q4, info, pack, "qwen4-content", runtime);
            apply_numerical_profile(o, q4, pack, "qwen4-content", runtime, r);
            return o;
        };
        const auto base = resolve(parse({"decoder", "m", "1", "--profile", tier}), q4k, true);
        const auto request = parse({"decoder", "m", "1", "--profile", tier, "--allow-pending",
            "--numerical-profile", "hc-splitk-f32+q51-a8-down-v1"});
        PackTypes q8;
        q8.hc_inject = 8U;
        const auto pack_q8 = qwen_manifest(q4, q8);
        const auto arm = resolve(request, pack_q8, true);
        check_splitk_contract(arm, q4, pack_q8);
        check_splitk_contract(arm, fn, qwen_manifest(fn, PackTypes{}));
        expect(base.numerical_profile == DecodeNumericalProfile::exact_v5 && base.hc_splitk_capability &&
            arm.hc_splitk_capability && numerical_profile_q51_a8_down(arm.numerical_profile) &&
            !numerical_profile_q80_a8_down(arm.numerical_profile), "only Q5_1 down changes");
        const auto refuses = [&](Options o, const ModelManifest& pack, bool runtime) {
            try { (void)resolve(o, pack, runtime); } catch (const std::invalid_argument&) { return true; }
            return false;
        };
        auto denied = request;
        denied.product_profile_inputs.allow_pending = false;
        expect(refuses(denied, q4k, true) && refuses(request, ud, true) && refuses(request, q4k, false),
            "A8 down needs pending permission, Q5_1 and runtime");
        const auto layers = moe_q4k_a8::classify_runtime_manifest(q4, q4k).q4k_with_q51_down_layers.size();
        const auto tails = [&](const Options& o, bool fold) {
            moe_slot_merge::SerialGlueInputs in;
            in.integer_down = numerical_profile_q51_a8_down(o.numerical_profile);
            in.float_slot_rawdots = !in.integer_down && o.q51_slot_parallel_down;
            in.deferred_status = o.deferred_moe_status;
            const auto layout = moe_q4k_a8::build_runtime_workspace(q4.hidden_size, q4.moe_intermediate_size,
                q4.num_experts, q4.num_experts_per_token, o.q51_slot_parallel_down, in.integer_down);
            in.status_follows_accumulation = layout.status_offset == layout.accumulation_offset + layout.accumulation_bytes;
            in.accumulation_words = layout.accumulation_bytes % 4U == 0U;
            in.tickets_follow_status = layout.ticket_offset == layout.status_offset + 4U;
            in.ticket_bytes_match = layout.ticket_bytes ==
                4ULL * moe_slot_merge::ticket_words(static_cast<std::uint32_t>(q4.hidden_size));
            in.top_k = static_cast<std::uint32_t>(q4.num_experts_per_token);
            in.fold_enabled = fold;
            const auto plan = moe_slot_merge::serial_glue_plan(in);
            expect(plan.glue_fuse, "serial glue admitted");
            return plan.tail_fold ? 0U : layers;
        };
        expect(layers == q4.hidden_layers && tails(base, true) == layers && tails(arm, false) == layers &&
            tails(arm, true) == 0U, "fold removes one standalone tail per eligible layer");
    }
    {
        ModelContentIdentity file{};
        file.bytes[0] = 1U;
        const moe_q4k_a8::UniformQ51Binding binding{file, static_cast<std::uint32_t>(q4.hidden_layers)};
        binding.validate_layer(file, binding.layers - 1U);
        const auto rejected = [&](ModelContentIdentity content, std::uint32_t layer) {
            try { binding.validate_layer(content, layer); } catch (const std::invalid_argument&) { return true; }
            return false;
        };
        expect(rejected(file, binding.layers) && rejected({}, 0U), "uniform down pins content and layer range");
    }
    try {
        (void)parse({"decoder", "m", "1", "--profile", "exact", "--allow-pending",
            "--numerical-profile", "hc-splitk-f32+q51-a8-down-v1"});
        expect(false, "EXACT refuses Qwen4 A8 down even with pending permission");
    } catch (const std::invalid_argument&) {}
    {
        auto o = parse({"decoder", "m", "1", "--profile", "fast"});
        expect(!o.lever_capability, "unset switch: tier decides");
        o.tokens.assign(8, 1);
        o.generate_tokens = 16;
        const auto r = resolve_optimization_profile(o, q4, info, q4k, "qwen4-content", true);
        expect(r.automatic_applied && r.selected.starts_with("capability-fast-a8-v1") &&
            o.q4k_a8g32_gate_up && o.hc_splitk_capability && o.lever_capability_applied,
            "FAST takes the gated column where it is admitted whole (" + r.selected + ")");
        auto no_a8 = parse({"decoder", "m", "1", "--profile", "fast"});
        no_a8.tokens.assign(8, 1);
        no_a8.generate_tokens = 16;
        auto q4_no_prompt = q4;
        q4_no_prompt.fast_gate_v2_prompt = {};
        const auto r_no_a8 = resolve_optimization_profile(no_a8, q4_no_prompt, info, q4k, "qwen4-content", false);
        expect(!no_a8.q4k_a8g32_gate_up && !no_a8.hc_splitk_capability,
            "FAST without the A8 column admitted keeps the EXACT set (" + r_no_a8.selected + ")");
        expect(r_no_a8.capability_receipt.find("fast-prompt-column") == std::string::npos,
            "no prompt-column receipt: no prompt column");
        // FAST prompt column ([gates] fast_v2_prompt): the same file takes split-K HC (and the FP16 prompt forms) but
        // never the A8 routed set; EXACT, an explicit set and a file admitted whole are unchanged.
        auto q4_prompt = q4;
        q4_prompt.fast_gate_v2_prompt = "test-prompt-column-v1";
        auto pc = parse({"decoder", "m", "1", "--profile", "fast"});
        pc.tokens.assign(8, 1);
        pc.generate_tokens = 16;
        const auto r_pc = resolve_optimization_profile(pc, q4_prompt, info, q4k, "qwen4-content", false);
        expect(pc.hc_splitk_capability && !pc.q4k_a8g32_gate_up && !pc.grouped_exact_q51_down &&
            r_pc.selected.starts_with("capability-exact-v1") &&
            r_pc.capability_receipt.find(" fast-prompt-column=test-prompt-column-v1") != std::string::npos,
            "FAST prompt column: split-K HC without A8 (" + r_pc.selected + ")");
        auto pc_exact = parse({"decoder", "m", "1", "--profile", "exact"});
        const auto r_pc_exact = resolve_optimization_profile(pc_exact, q4_prompt, info, q4k, "qwen4-content", false);
        expect(!pc_exact.hc_splitk_capability && r_pc_exact.capability_receipt.find("fast-prompt-column") == std::string::npos,
            "EXACT never takes the FAST prompt column");
        auto pc_whole = parse({"decoder", "m", "1", "--profile", "fast"});
        pc_whole.tokens.assign(8, 1);
        pc_whole.generate_tokens = 16;
        const auto r_pc_whole = resolve_optimization_profile(pc_whole, q4_prompt, info, q4k, "qwen4-content", true);
        expect(pc_whole.q4k_a8g32_gate_up && pc_whole.hc_splitk_capability &&
            r_pc_whole.capability_receipt.find("fast-prompt-column") == std::string::npos,
            "a file admitted whole takes the whole column, not the prompt column");
        set_splitk("0");
        auto pc_off = parse({"decoder", "m", "1", "--profile", "fast"});
        (void)resolve_optimization_profile(pc_off, q4_prompt, info, q4k, "qwen4-content", false);
        expect(!pc_off.hc_splitk_capability, "STRIX_HC_SPLITK_DECODE=0 turns the prompt column's split-K HC off");
        set_splitk("1");
        auto sk = parse({"decoder", "m", "1", "--profile", "fast"});
        (void)resolve_optimization_profile(sk, q4, info, q4k, "qwen4-content", false);
        auto sk_exact = parse({"decoder", "m", "1", "--profile", "exact"});
        (void)resolve_optimization_profile(sk_exact, q4, info, q4k, "qwen4-content", false);
        expect(sk.hc_splitk_capability && !sk.q4k_a8g32_gate_up,
            "explicit STRIX_HC_SPLITK_DECODE=1 inside the qualified prompt column keeps split-K HC");
        // Off the prompt column (a contract without its receipts) the explicit arm is an unqualified candidate.
        auto sk_free = parse({"decoder", "m", "1", "--profile", "fast"});
        (void)resolve_optimization_profile(sk_free, q4_ungated, info, q4k, "qwen4-content", false);
        auto sk_pending = parse({"decoder", "m", "1", "--profile", "fast"});
        sk_pending.product_profile_inputs.allow_pending = true;
        const auto r_pending = resolve_optimization_profile(sk_pending, q4_ungated, info, q4k, "qwen4-content", false);
        expect(!sk_free.hc_splitk_capability, "explicit STRIX_HC_SPLITK_DECODE=1 off the prompt column needs the pending admission");
        expect(sk_pending.hc_splitk_capability && r_pending.capability_receipt.find("fast-prompt-column") == std::string::npos,
            "explicit STRIX_HC_SPLITK_DECODE=1 under --allow-pending: FAST exact set takes it");
        expect(!sk_exact.hc_splitk_capability, "explicit STRIX_HC_SPLITK_DECODE=1: EXACT never");
        set_splitk(nullptr);
        auto u = parse({"decoder", "m", "1", "--profile", "fast"});
        u.tokens.assign(8, 1);
        u.generate_tokens = 16;
        const auto ru = resolve_optimization_profile(u, q4_ungated, info, q4k, "qwen4-content", true);
        expect(ru.automatic_applied && ru.selected == "capability-exact-v1-output" && u.parallel_hyper_mix &&
            u.lane_chain_hyper_output && u.wave_moe_router_topk && u.lever_capability_applied,
            "FAST tier without a receipt: EXACT set on (" + ru.selected + ")");
        expect(!u.q4k_a8g32_gate_up && !u.grouped_exact_q51_down && !u.q51_slot_parallel_down && !u.batched_moe_activation,
            "FAST tier without a receipt: no A8");
        expect(!u.hc_splitk_capability, "FAST tier without a receipt: no split-K HC (EXACT lane chains)");
        auto e = parse({"decoder", "m", "1", "--profile", "exact"});
        auto f = parse({"decoder", "m", "1", "--profile", "fast"});
        const auto re = resolve_optimization_profile(e, q4, info, q4k, "qwen4-content", true);
        const auto rf = resolve_optimization_profile(f, q4_ungated, info, q4k, "qwen4-content", true);
        auto g = parse({"decoder", "m", "1", "--profile", "fast"});
        g.lever_capability = qwen_lever::Mode::fast;
        const auto rg = resolve_optimization_profile(g, q4, info, q4k, "qwen4-content", true);
        expect(lever_values(e) == lever_values(f) && re.selected == "capability-exact-v1" && re.selected == rf.selected,
            "EXACT tier == FAST tier without a receipt");
        expect(rg.selected == "capability-fast-a8-v1" && !e.q4k_a8g32_gate_up && !e.hc_splitk_capability,
            "EXACT keeps its set; explicit FAST takes the gated column (" + rg.selected + ")");
        auto t = parse({"decoder", "m", "1"});
        expect(t.product_profile.profile == strix::profile::Name::turbo, "omitted profile selects TURBO");
        t.tokens.assign(8, 1);
        t.generate_tokens = 16;
        const auto rt = resolve_optimization_profile(t, q4, info, q4k, "qwen4-content", true);
        expect(rt.selected == "capability-fast-a8-v1-output" && t.q4k_a8g32_gate_up && t.q51_slot_parallel_down,
            "TURBO tier: A8 routed set (" + rt.selected + ")");
        expect(t.hc_splitk_capability && strix::hc_split::admits(q4.hidden_size, q4.hc_count, q4.hc_lowrank) &&
            rt.capability_receipt.find(" hc-splitk=fast") != std::string::npos,
            "TURBO tier: split-K HC at the compiled qwen4 geometry");
        // A file the capability does not admit keeps the pre-capability reason (only the receipt is added).
        auto stale = q4k; stale.layout_identity ^= 1U;
        auto n = parse({"decoder", "m", "1"});
        const auto rn = resolve_optimization_profile(n, q4, info, stale, "qwen4-content", true);
        expect(!rn.automatic_applied && rn.reason == "checkpoint-content-not-qualified" && !n.parallel_hyper_mix &&
            !rn.capability_receipt.empty(), "not admitted: pre-capability reason + receipt (" + rn.reason + ")");
        // Planned PLE IO is checked before the capability branch.
        auto pl = parse({"decoder", "m", "1"});
        pl.planned_ple_io = true;
        const auto rp = resolve_optimization_profile(pl, q4, info, q4k, "qwen4-content", true);
        expect(!rp.automatic_applied && rp.reason == "planned-ple-io-explicit" && !pl.parallel_hyper_mix,
            "planned PLE IO refuses the capability set (" + rp.reason + ")");
        // Another Flash Next file (content not qualified) keeps its reasons by default.
        const ModelManifest fn_manifest = [] { ModelManifest m; m.architecture = "qwen3next";
            m.layout_identity = model_manifest_layout_identity(m); return m; }();
        auto x = parse({"decoder", "m", "1"});
        const auto rx = resolve_optimization_profile(x, fn, info, fn_manifest, "other-content", true);
        expect(!rx.automatic_applied && rx.reason == "checkpoint-content-not-qualified" && rx.capability_receipt.empty(),
            "flash next other content: unchanged by default (" + rx.reason + ")");
    }
    // 3. Flash Next qualified content: the switch changes nothing (options, name, reason, context).
    {
        const ModelManifest empty_manifest = [] { ModelManifest m; m.architecture = "qwen3next";
            m.layout_identity = model_manifest_layout_identity(m); return m; }();
        for (const bool generation : {false, true}) {
            set_mode(nullptr);
            auto a = parse({"decoder", "m", "1"});
            if (generation) { a.tokens.assign(8, 1); a.generate_tokens = 16; }
            auto b = a;
            const auto ra = resolve_optimization_profile(a, fn, info, empty_manifest, validated_model_content_identity, true);
            b.lever_capability = qwen_lever::Mode::fast;
            const auto rb = resolve_optimization_profile(b, fn, info, empty_manifest, validated_model_content_identity, true);
            expect(lever_values(a) == lever_values(b) && ra.selected == rb.selected && ra.reason == rb.reason &&
                a.context_tokens == b.context_tokens && rb.capability_receipt.empty(),
                "flash next qualified path identical under the switch (" + ra.selected + " / " + rb.selected + ")");
        }
    }
    // 4. exact: every admitted EXACT lever, no A8 set, context left as resolved.
    set_mode("exact");
    {
        auto o = parse({"decoder", "m", "1"});
        const auto context = o.context_tokens;
        const auto r = resolve_optimization_profile(o, q4, info, q4k, "qwen4-content", true);
        expect(r.automatic_applied && r.selected == "capability-exact-v1" && r.reason == "capability-exact",
            "exact: selected " + r.selected + " reason " + r.reason);
        expect(o.parallel_hyper_mix && o.staged_hyper_projections && o.fused_staged_hyper_mix &&
            o.typed_hyper_projection && o.prefetch_typed_hyper_rows && o.prefetch_q8_hyper_output &&
            o.lane_chain_hyper_output && o.parallel_moe_router && o.wave_moe_router_topk && o.deferred_moe_status &&
            o.virtual_q8_lm_head, "exact: admitted levers set");
        expect(!o.q4k_a8g32_gate_up && !o.grouped_exact_q51_down && !o.q51_slot_parallel_down && !o.batched_moe_activation,
            "exact: A8 routed identity never taken");
        expect(!o.virtual_q8_gdn_input && !o.virtual_q8_gdn_output && !o.prefetch_q8_qsa_input &&
            !o.prefetch_q8_shared_expert, "exact: refused levers stay off");
        expect(o.context_tokens == context, "exact: context not pinned to 8192");
        expect(!r.capability_receipt.empty(), "exact: receipt present");
        // The resolved organization passes the existing resolved-option validators.
        validate_resolved_gdn_islands(o);
    }
    // 5. CLI == HTTP: one resolver, same lever set and name (generation request and plain).
    for (const char* mode : {"exact", "fast"}) {
        set_mode(mode);
        for (const bool generation : {false, true}) {
            auto cli = parse({"decoder", "m", "1"});
            if (generation) { cli.tokens.assign(8, 1); cli.generate_tokens = 16; }
            auto http = cli;
            http.http_serve = true;
            const auto rc = resolve_optimization_profile(cli, q4, info, q4k, "qwen4-content", true);
            const auto rh = resolve_optimization_profile(http, q4, info, q4k, "qwen4-content", true);
            expect(lever_values(cli) == lever_values(http) && rc.selected == rh.selected && rc.capability_receipt == rh.capability_receipt,
                std::string("CLI == HTTP lever set (") + mode + ", " + rc.selected + " / " + rh.selected + ")");
        }
    }
    // 6. fast + ordinary generation: A8 routed set + output organization; islands only with the wave8 GDN pair.
    set_mode("fast");
    {
        auto o = parse({"decoder", "m", "1"});
        o.tokens.assign(8, 1);
        o.generate_tokens = 16;
        const auto r = resolve_optimization_profile(o, q4, info, q4k, "qwen4-content", true);
        expect(r.selected == "capability-fast-a8-v1-output", "fast generation name: " + r.selected);
        expect(o.q4k_a8g32_gate_up && o.grouped_exact_q51_down && o.q51_slot_parallel_down && o.batched_moe_activation,
            "fast: A8 routed set");
        expect(o.prepared_eager && o.moe_shared_overlap && o.prefetch_q8_lm_head && o.wave8_q8_lm_head,
            "fast generation: output organization");
        expect(!o.wave8_q8_gdn_input && !o.wave8_q8_gdn_output && !o.gdn_islands,
            "no GDN Q8 tensors: no wave8 GDN, no islands");
        validate_resolved_gdn_islands(o);
        auto u = parse({"decoder", "m", "1"});
        (void)resolve_optimization_profile(u, q4, info, ud, "qwen4-ud", true);
        expect(u.parallel_hyper_mix && !u.q4k_a8g32_gate_up && !u.virtual_q8_lm_head, "fast on UD: no A8, no Q8 head");
    }
    // 7. Ranked routing keeps its algorithm on the capability path too.
    {
        auto o = parse({"decoder", "m", "1"});
        o.ranked_moe_router_topk = true;
        (void)resolve_optimization_profile(o, q4, info, q4k, "qwen4-content", true);
        expect(!o.wave_moe_router_topk, "ranked router keeps ranked");
    }
    set_mode(nullptr);

    // 8. Slot-parallel Q5_1 admission: contract envelope for other contracts, Flash Next layer map unchanged.
    {
        moe_q4k_a8::RuntimeLayerClassification uniform;
        for (std::uint32_t l = 0; l < q4.hidden_layers; ++l) {
            uniform.quantized_layers.push_back(l);
            uniform.q4k_with_q51_down_layers.push_back(l);
        }
        bool ok = true;
        try { moe_q4k_a8::validate_slot_parallel_manifest(q4, uniform, true); } catch (const std::exception&) { ok = false; }
        expect(ok, "qwen4 uniform Q5_1 pack admitted for slot-parallel under the capability set");
        bool off_refused = false;
        try { moe_q4k_a8::validate_slot_parallel_manifest(q4, uniform); } catch (const std::invalid_argument&) { off_refused = true; }
        expect(off_refused, "capability set not applied: slot-parallel keeps the Flash Next layer map only");
        auto partial = uniform;
        partial.q4k_with_q51_down_layers.pop_back();
        bool threw = false;
        try { moe_q4k_a8::validate_slot_parallel_manifest(q4, partial, true); } catch (const std::invalid_argument&) { threw = true; }
        expect(threw, "qwen4 mixed down types refused");
        auto wide = q4;
        wide.num_experts_per_token = 12;
        threw = false;
        try { moe_q4k_a8::validate_slot_parallel_manifest(wide, uniform, true); } catch (const std::invalid_argument&) { threw = true; }
        expect(threw, "K > 10 refused");
        threw = false;
        try { moe_q4k_a8::validate_slot_parallel_manifest(fn, uniform, true); } catch (const std::invalid_argument&) { threw = true; }
        expect(threw, "flash next keeps its canonical layer map");
    }

    if (failures) { std::cerr << failures << " failure(s)\n"; return 1; }
    std::cout << "qwen lever capability tests PASS\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "exception: " << e.what() << '\n';
    return 1;
}
