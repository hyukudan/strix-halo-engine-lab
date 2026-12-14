// Capability-qualified tiled prompt route (STRIX_QWEN_PROMPT_CAPABILITY, default on, 0 = off):
// 1. KnownWindowGeometry of the Flash Next contract reproduces, byte for byte, every literal the window planner used
//    (kernel-id prefixes, operand shapes, byte counts), so the Flash Next window plan is unchanged; Qwen4 values follow
//    its contract (hidden 2048, GDN 16/32 x 128, 16 heads x 256, shared 512, 256 experts top-8).
// 2. qwen_lever::prompt_capability admits each rows family iff the operands match the contract geometry and types, and
//    the decode capability holds the organization the window needs; a Flash Next-shaped operand in a Qwen4 file refuses.
// 3. The switch parses once (0/1, else refusal); off keeps every predicate false.
// 4. resolve_prompt_route on the capability route keeps the decode arithmetic (exact_v5), leaves the A8 items and the
//    routed-expert union off and applies only the admitted EXACT organization; the qualified route is unchanged.
// 5. The served shared-expert cohort staging layout follows the contract (Flash Next = former literals, Qwen4 own).
// 6. STRIX_QWEN_CAPABILITY_PROMPT_F16 / --profile turbo: per-family FP16 admission at the contract geometry, its tier rule
//    and its numerical identity, end to end on the CLI, server and scorer routes.
// 7. Cold first prompt dispatch: the capability route keeps eager code loading and the startup first-block admission
//    by default on every tier, each OFF control keeps the arithmetic, and the admission runs once or falls back.
// 8. STRIX_PREFILL_TAIL_MASK32: the masked 32-row prompt tail (tail-mask32-v1), TURBO only, same on every entry point.
#include "../apps/qwen_prompt_organization.hpp"
#ifdef STRIX_TEST_QWEN_HIP_CATALOG
#include "../apps/qwen_prefill_plan.hpp"
#include "strix/session_executor_handoff.hpp"
#endif
#include "strix/decode_numerical_profile.hpp"
#include "strix/dist/lockstep_options.hpp"
#include "strix/env_arms.hpp"
#include "strix/known_prefix_prefill.hpp"
#include "strix/known_window_geometry.hpp"
#include "strix/moe_prompt_pass_plan.hpp"
#include "strix/q4k_a8_runtime.hpp"
#include "strix/q51_known_rows.hpp"
#include "strix/numeric/bf16_bits.hpp"
#include "strix/numeric/f16_bits.hpp"
#include "strix/shared_serving_geometry.hpp"
#include "hip_hc_geometries.hpp"
#include "core/hc_prefill_down.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

using namespace strix;
using namespace strix::decode_cli;

namespace {
int failures = 0;
void expect(bool good, const std::string& message) {
    if (!good) { ++failures; std::cerr << "FAIL: " << message << "\n"; }
}

void check_hc_down_i8() {
    using namespace strix::core::hc;
    for (const unsigned rows : {0U, 120U, 128U, 136U, 2040U, 2048U, 2056U, 8192U, 16384U}) {
        const auto plan = select_down_prefill(rows, true, true, true, true);
        if (rows < down_i8_min_rows) {
            expect(!plan, "short HC rows run the incumbent down");
            continue;
        }
        expect(plan.tile_rows == (rows < down_i8_wide_rows ? 16U : 32U) &&
            (plan.blocks - 1U) * plan.tile_rows + plan.last_rows == rows &&
            plan.last_rows > 0U && plan.last_rows <= plan.tile_rows, "HC INT8 tile and tail coverage");
    }
    expect(!select_down_prefill(2049U, true, true, true, true) &&
        !select_down_prefill(strix::known_prefill_max_rows + 16U, true, true, true, true) &&
        !select_down_prefill(2048U, false, true, true, true) &&
        !select_down_prefill(2048U, true, false, true, true) &&
        !select_down_prefill(2048U, true, true, false, true) &&
        !select_down_prefill(2048U, true, true, true, false), "HC INT8 falls back on missing operands or mismatched shapes");
    const auto layout = []<class G>() {
        using L = DownI8Layout<G>;
        expect(L::block(0U, 0U) == 0U && L::block(1U, 0U) == G::rank &&
            L::block(G::stages - 1U, G::rank - 1U) + 1U == L::blocks &&
            L::bank_bytes == std::uint64_t{G::rank} * G::stages * 36U &&
            L::activation_bytes(136U) == 136ULL * (G::width + G::stages * sizeof(float)),
            "HC INT8 activation and resident bank layouts follow the descriptor");
    };
    layout.template operator()<strix::hc_geometries::Qwen4>();
    layout.template operator()<strix::hc_geometries::FlashNext>();

    expect(down_i8_scale(0.0F) == 1.0F && down_i8_scale(0x1p-130F) == 1.0F &&
        down_i8_scale(15.875F) == 0.125F, "HC INT8 zero, tiny and normal activation scales");
    const float da = down_i8_scale(15.875F);
    expect(down_i8_code(std::nearbyint(0.0625F / da)) == 0 &&
        down_i8_code(std::nearbyint(-0.1875F / da)) == -2 &&
        down_i8_code(130.0F) == 127 && down_i8_code(-130.0F) == -127, "HC INT8 RNE and symmetric clamp");
    for (const float dw : {0.5F, -0.25F, 0x1p-24F, 0.0F}) {
        int dot = 0;
        float dequantized = 0.0F;
        for (int k = 0; k < 32; ++k) {
            const float activation = static_cast<float>(8 * k - 127) * da;
            const int a = down_i8_code(std::nearbyint(activation / da));
            const int w = k == 0 ? -128 : 127 - k;
            dot += a * w;
            dequantized += activation * (static_cast<float>(w) * dw);
        }
        const float result = std::fma(da * dw, static_cast<float>(dot), 0.0F);
        expect(result == dequantized && (dw == 0.0F || result != da * static_cast<float>(dot)),
            "HC INT8 applies both K32 scales, including signed Q8 code -128 and negative or subnormal Q8 scales");
    }
}

// Host oracle uses ascending scalar FMA chains as a precision comparison. WMMA's
// internal FP32 addition order is verified separately on the device.
void check_q8_operand_error() {
    using namespace strix::numeric;
    const auto f16 = [](float x) { return f16_bits::f16_bits_to_f32(f16_bits::f32_to_f16_bits(x)); };
    struct Error {
        double sum = 0, max = 0;
        void add(float base, float test) {
            const double error = std::fabs(static_cast<double>(base) - test);
            sum += error;
            max = std::max(max, error);
        }
    };
    for (int c = -128; c <= 127; ++c)
        expect(bf16_bits::round_bf16(static_cast<float>(c)) == static_cast<float>(c), "all Q8 codes fit in BF16");
    constexpr unsigned samples = 4096U;
    for (const bool bf16_input : {true, false}) {
        Error f16_error, bf16_error, residual_error;
        std::uint32_t rng = 0xc3b32a90U;
        const auto next = [&] { rng = 1664525U * rng + 1013904223U; return rng >> 8U; };
        for (unsigned sample = 0; sample < samples; ++sample) {
            float exact = 0.0F, rounded = 0.0F, code = 0.0F, two_plane = 0.0F;
            for (unsigned block = 0; block < 16U; ++block) {
                const unsigned fraction = next() & 1023U, exponent = 3U + next() % 9U, sign = next() & 1U;
                const auto bits = static_cast<std::uint16_t>(fraction | (exponent << 10U) | (sign << 15U));
                const float scale = f16_bits::f16_bits_to_f32(bits);
                float hi_dot = 0.0F, res_dot = 0.0F;
                for (unsigned k = 0; k < 32U; ++k) {
                    const float q = static_cast<float>(static_cast<int>(next() % 256U) - 128);
                    const float raw = static_cast<float>(next()) * 0x1p-22F - 2.0F;
                    const float x = bf16_input ? bf16_bits::round_bf16(raw) : raw;
                    const float high = bf16_bits::round_bf16(x);
                    exact = std::fma(x, scale * q, exact);
                    rounded = std::fma(f16(x), f16(scale * q), rounded);
                    hi_dot = std::fma(high, q, hi_dot);
                    res_dot = std::fma(bf16_bits::round_bf16(x - high), q, res_dot);
                }
                code = std::fma(scale, hi_dot, code);
                two_plane = std::fma(scale, hi_dot + res_dot, two_plane);
            }
            f16_error.add(exact, rounded);
            bf16_error.add(exact, code);
            residual_error.add(exact, two_plane);
        }
        const auto report = [&](const char* name, Error e) {
            std::cout << (bf16_input ? "BF16" : "FP32") << " x, " << name << " max_abs=" << e.max
                << " mean_abs=" << e.sum / samples << '\n';
        };
        report("F16Product", f16_error);
        report("Bf16CodeScaleK32", bf16_error);
        report("Bf16CodeScaleK32 residual", residual_error);
        expect(f16_error.sum > 0 && residual_error.sum < f16_error.sum, "two-plane BF16 retains Q8 accuracy");
        if (bf16_input) expect(bf16_error.sum < f16_error.sum, "exact BF16 inputs and codes retain Q8 accuracy");
    }
}

std::uint64_t q8(std::uint64_t width, std::uint64_t rows) { return width / 32U * 34U * rows; }

struct Builder {
    ModelManifest m;
    std::uint64_t offset = 0;
    void add(std::string name, std::vector<std::uint64_t> dims, std::uint32_t type, std::uint64_t bytes) {
        ManifestTensor t;
        t.name = std::move(name); t.dimensions = std::move(dims); t.ggml_type = type; t.byte_size = bytes;
        t.absolute_offset = offset; offset += (bytes + 255U) / 256U * 256U;
        m.tensors.push_back(std::move(t));
    }
    void q8m(const std::string& name, std::uint64_t width, std::uint64_t rows) { add(name, {width, rows}, 8U, q8(width, rows)); }
};

#ifdef STRIX_TEST_QWEN_HIP_CATALOG
// Complete the capability fixture with the embedding, state and norm operands
// required by the real tensor-access planner. No payloads or device calls.
void check_lockstep_plans(Builder file, const ModelContract& model, const Options& single,
    const Options& paired, const Options& graph) {
    file.m.architecture = model.gguf_architecture;
    for (auto& t : file.m.tensors) {
        if (t.name.find("shexp") != std::string::npos) {
            t.layer = static_cast<std::uint32_t>(std::stoul(t.name.substr(4)));
            t.role = TensorRole::dense_projection;
        }
        if (t.name.find("indexer.") != std::string::npos) t.role = TensorRole::sparse_index;
    }
    const auto add = [&](std::optional<std::uint32_t> layer, const std::string& name, TensorRole role,
                         std::vector<std::uint64_t> shape, std::uint32_t type = 0U) {
        std::uint64_t n = 1;
        for (auto dim : shape) n *= dim;
        file.add((layer ? "blk." + std::to_string(*layer) + "." : "") + name + ".weight", std::move(shape),
            type, type == 8U ? n / 32U * 34U : type == 2U ? n / 32U * 18U : n * 4U);
        file.m.tensors.back().layer = layer;
        file.m.tensors.back().role = role;
    };
    const auto h = model.hidden_size, width = h * model.hc_count;
    const auto hash = build_ple_history_hash_contract(model);
    add({}, "token_embd", TensorRole::embedding, {h, model.vocab_size}, 8U);
    add({}, "per_layer_token_embd", TensorRole::ngram_table, {hash.head_dim, hash.minimum_table_rows}, 2U);
    for (std::uint32_t l = 0; l < model.hidden_layers; ++l) {
        if (l + 1U == model.ple_layer_1based) {
            add(l, "ple_key", TensorRole::ple_parameter, {h, width}, 8U);
            add(l, "ple_value", TensorRole::ple_parameter, {h, h}, 8U);
            for (const auto* n : {"ple_norm_key", "ple_norm_query", "ple_norm_conv"})
                add(l, n, TensorRole::ple_parameter, {width});
            add(l, "ple_conv1d", TensorRole::ple_parameter, {model.ple_conv_kernel_size, width});
        }
        for (const auto* n : {"hc_attn_norm", "hc_ffn_norm"}) add(l, n, TensorRole::normalization, {width});
        if ((l + 1U) % model.full_attention_interval == 0U) {
            add(l, "attn_q_norm", TensorRole::normalization, {model.head_dim});
            add(l, "attn_k_norm", TensorRole::normalization, {model.head_dim});
        }
    }
    add({}, "output_hc_norm", TensorRole::normalization, {width});
    for (const auto& t : file.m.tensors) file.m.total_tensor_bytes += t.byte_size;
    file.m.layout_identity = model_manifest_layout_identity(file.m);
    const auto solo = compile_prompt_requirements(single, model, file.m, file.offset);
    const auto prompt = compile_prompt_requirements(paired, model, file.m, file.offset);
    for (const auto* field : {"serial_execution_identity", "serial_kernel_plan_identity", "prefill_execution_identity",
             "prefill_kernel_plan_identity", "prefill_arena_bytes", "prefill_metadata_bytes"})
        expect(solo.organization.at(field) == prompt.organization.at(field), std::string("lockstep matches solo ") + field);

    const auto compile = [&](const Options& o) {
        const auto cfg = prompt_compiler_requests(o, model, file.m);
        kernels::KernelRegistry registry;
        register_complete_hip_kernel_catalog(model, cfg.binding, cfg.catalog, registry);
        return compile_serial_execution(model, registry, cfg.binding, cfg.buffers, 256);
    };
    const auto producer = compile(paired), consumer = compile(graph);
    const ExecutionMemoryBinding scratch{producer.execution_identity, 0x1000000U, producer.arena.total_bytes, 42U};
    const auto rebound = graph_scratch_after_prompt(producer, consumer, scratch);
    expect(rebound.execution_identity == consumer.execution_identity, "graph reuses the admitted prompt scratch");
}
#endif

// Prompt-route operands of a contract laid out like the converter's output (beta/alpha F32 like the q4_k pack).
// hc: also the typed Q8 hyper-connection chain (Q8_0 up/down, F32 inject; tests/qwen_lever_capability_tests.cpp layout),
// so the capability prompt route admits the HC family.
ModelManifest prompt_manifest(const ModelContract& c, std::uint64_t beta_rows_override = 0, bool hc = false) {
    const auto g = KnownWindowGeometry::of(c);
    Builder b;
    const auto hc_width = c.hidden_size * c.hc_count;
    const auto add_hc = [&](const std::string& stem, bool inject) {
        b.q8m(stem + "up.weight", c.hc_lowrank, hc_width);
        b.q8m(stem + "down.weight", hc_width, c.hc_lowrank);
        if (inject) b.add(stem + "inject.weight", {hc_width, c.hc_count}, 0U, 4U * hc_width * c.hc_count);
    };
    for (std::uint32_t l = 0; l < c.hidden_layers; ++l) {
        const auto p = "blk." + std::to_string(l) + ".";
        if (hc) {
            const auto hc_first = b.m.tensors.size();
            add_hc(p + "hc_attn_", true);
            add_hc(p + "hc_ffn_", true);
            for (auto i = hc_first; i < b.m.tensors.size(); ++i) {
                b.m.tensors[i].layer = l;
                b.m.tensors[i].role = TensorRole::dense_projection;
            }
        }
        const auto first = b.m.tensors.size();
        if ((l + 1U) % c.full_attention_interval != 0U) {
            b.q8m(p + "attn_qkv.weight", g.hidden, g.gdn_qkv_rows());
            b.q8m(p + "attn_gate.weight", g.hidden, g.gdn_value_width());
            b.q8m(p + "ssm_out.weight", g.gdn_value_width(), g.hidden);
            const auto vh = beta_rows_override ? beta_rows_override : g.gdn_value_heads;
            b.add(p + "ssm_beta.weight", {g.hidden, vh}, 0U, g.hidden * vh * 4U);
            b.add(p + "ssm_alpha.weight", {g.hidden, vh}, 0U, g.hidden * vh * 4U);
        } else {
            b.q8m(p + "attn_q.weight", g.hidden, g.qsa_q_rows());
            b.q8m(p + "attn_k.weight", g.hidden, g.qsa_kv_rows());
            b.q8m(p + "attn_v.weight", g.hidden, g.qsa_kv_rows());
            b.q8m(p + "attn_output.weight", g.qsa_out_width(), g.hidden);
            b.add(p + "indexer.q_proj.weight", {g.hidden, g.index_q_rows()}, 30U, g.hidden * g.index_q_rows() * 2U);
            b.add(p + "indexer.k_proj.weight", {g.hidden, g.index_k_rows()}, 30U, g.hidden * g.index_k_rows() * 2U);
        }
        for (auto i = first; i < b.m.tensors.size(); ++i) {
            b.m.tensors[i].layer = l;
            b.m.tensors[i].role = b.m.tensors[i].name.starts_with(p + "ssm_")
                ? TensorRole::recurrent_state : TensorRole::attention_projection;
        }
        b.q8m(p + "ffn_gate_shexp.weight", g.hidden, g.shared_intermediate);
        b.q8m(p + "ffn_up_shexp.weight", g.hidden, g.shared_intermediate);
        b.q8m(p + "ffn_down_shexp.weight", g.shared_intermediate, g.hidden);
        b.add(p + "ffn_gate_inp_shexp.weight", {g.hidden}, 0U, 4U * g.hidden);
    }
    if (hc) {
        add_hc("output_hc_", false);
        b.m.tensors[b.m.tensors.size() - 2U].role = b.m.tensors.back().role = TensorRole::dense_projection;
    }
    b.q8m("output.weight", g.hidden, c.vocab_size);
    b.m.tensors.back().role = TensorRole::output_head;
    b.m.layout_identity = model_manifest_layout_identity(b.m);
    return b.m;
}

// prompt_manifest plus the typed HC chain (Q8_0 up/down, F32 inject per mixer, output_hc up/down): the HC prompt
// family is admitted only on a file whose decode HC chain is typed (qwen_lever::capability hc-typed / hc-q8-output).
ModelManifest prompt_manifest_hc(const ModelContract& c) {
    Builder b;
    b.m = prompt_manifest(c);
    for (const auto& t : b.m.tensors) b.offset = std::max(b.offset, t.absolute_offset + (t.byte_size + 255U) / 256U * 256U);
    const auto width = c.hidden_size * c.hc_count;
    const auto mixer = [&](const std::string& stem, bool inject) {
        b.q8m(stem + "up.weight", c.hc_lowrank, width);
        b.q8m(stem + "down.weight", width, c.hc_lowrank);
        if (inject) b.add(stem + "inject.weight", {width, c.hc_count}, 0U, width * c.hc_count * 4U);
    };
    for (std::uint32_t l = 0; l < c.hidden_layers; ++l) {
        const auto first = b.m.tensors.size();
        mixer("blk." + std::to_string(l) + ".hc_attn_", true);
        mixer("blk." + std::to_string(l) + ".hc_ffn_", true);
        for (auto i = first; i < b.m.tensors.size(); ++i) {
            b.m.tensors[i].layer = l;
            b.m.tensors[i].role = TensorRole::dense_projection;
        }
    }
    mixer("output_hc_", false);
    for (auto i = b.m.tensors.size() - 2U; i < b.m.tensors.size(); ++i) b.m.tensors[i].role = TensorRole::dense_projection;
    b.m.layout_identity = model_manifest_layout_identity(b.m);
    return b.m;
}

// Feed the production Qwen4 bundle to the same parser as discovery, without
// reading a model or loading a device. Exercise both admission passes.
void check_expanded_mtp(const ModelContract& model, const ModelManifest& file,
    const PrefillCapabilities& caps, PrefillMemory memory) {
    const gguf::FileInfo info;
    memory.serving = [](const Options& candidate) {
        expect(candidate.product_profile.moe_expansion.executed_k() == 12U, "HTTP slot estimate keeps the target width");
        constexpr auto gib = 1ULL << 30U;
        return HttpServingMemory{gib, gib, gib, gib};
    };
    const auto parse = [](std::vector<std::string> args, std::string bundle_path = {}) {
        std::vector<char*> argv;
        for (auto& arg : args) argv.push_back(arg.data());
        return parse_options(static_cast<int>(argv.size()), argv.data(), true, std::move(bundle_path), DecodeAssets::defer,
                             "gfx1151");
    };
    for (const std::string_view tier : {"default", "exact", "fast", "turbo", "quality"}) {
        std::vector<std::string> base{"decode", "target.gguf"};
        const auto tokens = tier == "default" ? 4096U : 33U;
        for (unsigned i = 1; i <= tokens; ++i) base.push_back(std::to_string(i));
        if (tier != "default") base.insert(base.end(), {"--profile", std::string(tier)});
        base.insert(base.end(), {"--generate", "32", "--context", "8192", "--moe-topk", "12", "--moe-norm-scale=eq4"});
        auto serial_args = base;
        serial_args.emplace_back("--no-mtp");
        const auto reference = resolve_effective_config({parse(serial_args), {}}, model, info, file, "qwen4", caps, memory);
        const auto& serial = reference.options;
        validate_effective_startup(reference);
        validate_effective_options(serial, model);
        expect(reference.error.empty() && !serial.mtp.enabled && !serial.known_prefix_window &&
            serial.product_profile.moe_expansion.mtp == false, "serial expanded reference");
        if (tier == "exact") {
            auto args = serial_args;
            args.insert(args.end(), {"--known-prefix-window", "--known-prefix-rows", "4", "--known-prefix-full-rows",
                "--known-prefix-expert-union", "--wave8-q8-gdn-input", "--wave8-q8-gdn-output"});
            const auto window = resolve_effective_config({parse(args), {}}, model, info, file, "qwen4", caps, memory);
            validate_effective_startup(window);
            validate_effective_options(window.options, model);
            expect(window.options.known_prefix_expert_union && window.options.moe_wave_rows &&
                window.options.known_prefix_rows == 4U && !window.options.known_prefix_prefill_rows &&
                window.options.product_profile.moe_expansion.plan == serial.product_profile.moe_expansion.plan,
                "small explicit window admits the same expanded union without MTP");
            auto incompatible = window.options;
            incompatible.moe_wave_rows = false;
            bool refused = false;
            try { validate_resolved_known_prefix_window(incompatible); }
            catch (const std::invalid_argument& e) {
                refused = std::string_view(e.what()).find("--moe-topk") != std::string_view::npos;
            }
            expect(refused, "expanded small window requires its exact wave rows");
        }
        for (const std::string_view route : {"cli", "auto", "0", "4"}) {
            auto args = base;
            if (route != "cli") {
                args.emplace_back("--http-serve");
                if (route != "auto") args.insert(args.end(), {"--http-batch", std::string(route)});
            }
            const auto& draft = mtp_qwen4_draft_profile;
            const bool batch = route == "auto" || route == "4";
            const auto bundle = profile_mtp_bundle_arguments(draft,
                {draft.logical_name, std::string(64, '1'), std::string(64, '2'), {}, batch});
            args.insert(args.end(), bundle.argv.begin(), bundle.argv.end());
            args.insert(args.end(), {"--mtp-calibration-rows", "16"});
            const auto resolve = [&](std::vector<std::string> input) {
                auto requested = parse(std::move(input), "profile.bundle");
                requested.mtp_bundle_synthesized = "qwen4";
                resolve_mtp_decode_policies(requested, model);
                return resolve_effective_config({requested, {}}, model, info, file, "qwen4", caps, memory);
            };
            const auto resolved = resolve(args);
            const auto& o = resolved.options;
            const auto label = std::string(tier) + "/" + std::string(route) + " expanded MTP";
            // HTTP owns a separate prefill admission after the CLI auto-route decision.
            const bool admitted = o.http_serve ? o.automatic_prefill && resolved.serve_prefill_refusal.empty() : resolved.admitted;
            expect(admitted && resolved.error.empty() && mtp_tiled_prompt(o), label + " tiled prompt " +
                resolved.error + " " + resolved.reason + " " + resolved.serve_prefill_notice);
            validate_effective_startup(resolved);
            validate_effective_options(o, model);
            const auto prompt = resolve_http_prefill_policy(o, 4096U);
            expect(o.prefill_exact_fp16 && !resolved.prefill_option_mask && !prompt.option_mask &&
                !prompt.qsa_budget && !prompt.moe_route_bf16 && !resolved.environment.contains("STRIX_QPF2K_QSA_BUDGET") &&
                !resolved.environment.contains("STRIX_QPF2K_GDN_FP16_CHUNK"),
                label + " tiled prompt retains serial attention budget and recurrence");
            if (tier == "fast" && route == "cli") {
                for (const auto& [flag, value] : {std::pair{"--qsa-budget", "1536"}, std::pair{"--gdn-fp16-chunk", "1"}}) {
                    auto conflict = args;
                    conflict.insert(conflict.end(), {flag, value});
                    bool refused = false;
                    try { (void)resolve(conflict); }
                    catch (const std::invalid_argument& e) {
                        refused = std::string_view(e.what()).find("--moe-topk") != std::string_view::npos;
                    }
                    expect(refused, label + " refuses explicit " + flag);
                    conflict.back() = "0";
                    expect(resolve(conflict).error.empty(), label + " admits explicit off for " + flag);
                }
            }
            const auto& width = o.product_profile.moe_expansion;
            expect(width.mtp == true && width.plan == moe::resolve_expansion(8, 12, 256, moe::NormScale::eq4) &&
                o.mtp.window_expert_union && o.mtp.window_prefix && o.mtp.draft_chain &&
                o.mtp.window_rows_set == std::vector<std::uint32_t>{2, 4, 8} && mtp_builds_target_windows(o) &&
                o.parallel_moe_router && o.moe_wave_rows && o.deferred_moe_status && o.prompt_grouped_moe &&
                o.known_prefix_expert_union && o.known_window_router_rows && !o.q4k_a8g32_gate_up &&
                !o.prefix_cache && !o.session_cache && numerical_profile_pair(o).fast_components == 0U,
                label + " exact target windows, native drafter and no cache reuse");
            expect(serial.product_profile.moe_expansion.plan == width.plan &&
                serial.product_profile.moe_expansion.workspace.selector == width.workspace.selector &&
                serial.moe_wave_rows == o.moe_wave_rows && serial.hc_splitk_capability == o.hc_splitk_capability &&
                serial.numerical_profile == o.numerical_profile && !numerical_profile_pair(o).split(),
                label + " keeps the --no-mtp target arithmetic");
            const auto compiler = prompt_compiler_requests(o, model, file);
            const auto buffers = build_serial_execution_buffer_plan(model, compiler.buffers);
            expect(!compiler.catalog.product_tier_fast && !compiler.catalog.fast_prefill_components &&
                compiler.catalog.moe_expansion == width.plan && compiler.binding.moe_expansion == width.plan &&
                compiler.buffers.moe_expansion == width.plan && compiler.buffers.moe_route_validation &&
                // 12 slots and the shared router gate slot the runtime arena carries (serial_route_buffers).
                compiler.buffers.shared_router_gate &&
                buffers.route_index_bytes == 52U && buffers.route_weight_bytes == 52U &&
                buffers.mlp_intermediate_bytes == width.workspace.intermediate,
                label + " prompt and serving estimation retain every slot and the status word");
            const auto receipt = serve::parse_json(effective_config_json(resolved));
            auto capabilities = serve::Json::object();
            width.report(capabilities);
            const auto* reported = capabilities.find("moe_expansion");
            expect(reported && receipt.find("moe_expansion") && reported->dump() == receipt.find("moe_expansion")->dump() &&
                reported->find("draft")->as_bool() &&
                reported->find("draft_top_k")->dump() == "8" && reported->find("executed_k")->dump() == "12" &&
                (o.http_batch != 0U) == batch && (route != "4" || o.http_batch_cap == 4U) &&
                receipt.find("http_slots")->find("route")->as_string() == (batch ? "batch" : "single"),
                label + " inspection reports the startup policy");
            const auto key = mtp_bundle_golden_identity(o, model);
            for (const auto plan : {moe::Expansion{}, moe::Expansion{8, 12, moe::NormScale::none},
                                    moe::Expansion{8, 16, moe::NormScale::eq4}}) {
                auto other = o;
                other.product_profile.moe_expansion.plan = plan;
                expect(mtp_bundle_golden_identity(other, model) != key &&
                    mtp_target_profile_identity(o.numerical_profile, width.plan) != mtp_target_profile_identity(o.numerical_profile, plan),
                    label + " calibration cannot cross target policies");
            }
        }
    }
}

qwen_lever::Capability full_decode() {
    qwen_lever::Capability c;
    c.hyper_parallel = c.hyper_typed = c.hyper_q8_output = c.hyper_lane_chain = true;
    c.router_parallel = c.router_wave = true;
    c.lm_head_q8 = c.lm_head_wave8 = true;
    c.gdn_input_q8 = c.gdn_input_wave8 = c.gdn_output_q8 = c.gdn_output_wave8 = true;
    c.qsa_input_prefetch = c.qsa_output_wave8 = c.shared_expert_prefetch = true;
    return c;
}

// The planner and the runtime take the serial route buffers from one resolver. Before, the decode plan resolved them
// in the entry point, the planner kept an older rule and the prefill sibling cleared both: the sibling arenas differed
// ("sibling serial executions differ in arena layout", issue 758) and the planner sized and identified another arena.
void check_serial_route_buffers(const ModelContract& model, const ModelManifest& file) {
    Options o;
    o.parallel_moe_router = true;
    const auto on = serial_route_buffers(o, file, false);
    expect(qwen_shared_router_gate_present(file) && on.moe_route_validation && on.shared_router_gate,
        "route buffers: fused status and the shared gate slot are the default of a gated manifest");
    auto base = o;
    base.baseline = true;
    const auto off = serial_route_buffers(base, file, false);
    expect(!off.moe_route_validation && !off.shared_router_gate, "route buffers: the baseline keeps both off");
    expect(serial_route_buffers(base, file, true).moe_route_validation,
        "route buffers: an expanded route keeps its status word under the baseline");
    auto serial_router = o;
    serial_router.parallel_moe_router = false;
    expect(!serial_route_buffers(serial_router, file, false).shared_router_gate,
        "route buffers: the gate slot needs the parallel router");
    auto no_gate = file;
    std::erase_if(no_gate.tensors, [](const ManifestTensor& t) { return t.name.ends_with("ffn_gate_inp_shexp.weight"); });
    expect(!qwen_shared_router_gate_present(no_gate) && !serial_route_buffers(o, no_gate, false).shared_router_gate &&
        serial_route_buffers(o, no_gate, false).moe_route_validation,
        "route buffers: a manifest without the scalar gate row keeps the separate gate launch");

    ExecutionBufferRequest decode;
    decode.logical_rows = 1;
    decode.parallel_moe_router = true;
    decode.activation_element_bytes = 2;
    decode.control_element_bytes = decode.index_element_bytes = decode.logit_element_bytes =
        decode.mlp_intermediate_element_bytes = 4;
    decode.moe_route_validation = on.moe_route_validation;
    decode.shared_router_gate = on.shared_router_gate;
    auto cleared = decode;  // the prefill sibling of issue 758
    cleared.moe_route_validation = cleared.shared_router_gate = false;
    const auto a = build_serial_execution_buffer_plan(model, decode);
    const auto b = build_serial_execution_buffer_plan(model, cleared);
    expect(a.route_weight_bytes == b.route_weight_bytes + sizeof(float) && a.route_index_bytes > b.route_index_bytes,
        "route buffers: a sibling that clears either flag has another arena");
    const auto same = build_serial_execution_buffer_plan(model, decode);
    expect(same.route_weight_bytes == a.route_weight_bytes && same.route_index_bytes == a.route_index_bytes,
        "route buffers: a sibling that inherits the request shares the arena");
}

void check_lockstep_schedule() {
    Options window;
    window.mtp.enabled = window.mtp.window_expert_union = window.mtp.window_prefix = true;
    window.known_prefix_prefill_rows = 1024U;
    window.mtp.window_rows = 8U;
    window.mtp.window_rows_set = {2U, 4U, 8U};
    window.mtp.spec_min_p = 0.7;
    const auto fingerprint = [](const Options& o) { return lockstep_schedule(o, 10U, 20U, 30U); };
    const auto plan = fingerprint(window);
    auto other = window;
    other.mtp.window_rows_set = {8U};
    expect(plan != fingerprint(other), "equal maximum widths can have different verify owners");
    other = window;
    other.mtp.spec_min_p = 0.5;
    expect(plan != fingerprint(other), "different confidence cuts can select different widths");
    other = window;
    other.known_prefix_tail_rows.push_back(16U);
    expect(plan != fingerprint(other) && plan != lockstep_schedule(window, 10U, 20U, 31U) &&
        plan != lockstep_schedule(window, 10U, 21U, 30U) && plan == fingerprint(window),
        "the agreement covers prompt tails, arithmetic and schedule");
    other = window;
    other.known_prefix_prefill_rows = 0;
    expect(plan != fingerprint(other), "independent prompt fallback cannot silently change one rank");
}
} // namespace

int main() try {
    check_lockstep_schedule();
    const auto fn = ModelContract::qwen38_flash_next();
    // The shipped Qwen4 receipt governs the prompt members of the explicit FAST column.
    const auto q4_gated = ModelContract::qwen4_35b_a3b();
    const auto q4 = [&q4_gated] {
        auto m = q4_gated;
        m.fast_gate_v2 = {};
        m.fast_gate_v2_prompt = {};
        return m;
    }();
    expect(qsa_shape::prefill_eight_heads(q4.attention_heads, q4.kv_heads, q4.head_dim) &&
        !qsa_shape::prefill_eight_heads(fn.attention_heads, fn.kv_heads, fn.head_dim) &&
        !qsa_shape::prefill_eight_heads(17U, 2U, q4.head_dim) &&
        !qsa_shape::prefill_eight_heads(16U, 0U, q4.head_dim), "eight-head QSA geometry admission");
    expect(qsa_shape::prefill_eight_heads_kv_admitted(false, false) && qsa_shape::prefill_eight_heads_kv_admitted(false, true) &&
        !qsa_shape::prefill_eight_heads_kv_admitted(true, false) && qsa_shape::prefill_eight_heads_kv_admitted(true, true),
        "eight-head QSA over int8 KV only with its own lever");
    expect(q4.validate().empty(), "qwen4 contract validates");

    {
        const auto arms = env_arms::parse(
            "off:STRIX_MTP_DECODE_POLICY=0+STRIX_MTP_FLASH_POLICY=0;"
            "on:STRIX_MTP_DECODE_POLICY=1+STRIX_MTP_FLASH_POLICY=0+STRIX_MTP_DECODE_CONFIDENCE=1+STRIX_MTP_DECODE_VOCAB=1");
        Options cli;
        cli.mtp.enabled = cli.mtp.draft_chain = cli.mtp.window_prefix = true;
        cli.profile_device_class = "gfx1151";
        cli.product_profile_requested = profile::Name::fast;
        env_arms::apply(arms, arms.arms[0]);
        resolve_mtp_decode_policies(cli, q4);
        expect(!cli.mtp.decode_policy.confidence_cut && cli.mtp.decode_policy.proposal_vocabulary_rows == 0U,
            "per-model draft decode policy is opt-in");
        env_arms::apply(arms, arms.arms[1]);
        resolve_mtp_decode_policies(cli, q4);
        auto server = cli;
        server.http_serve = true;
        resolve_mtp_decode_policies(server, q4);
        expect(cli.mtp.decode_policy.confidence_cut == .75F && cli.mtp.decode_policy.proposal_q4_0 && cli.mtp.decode_policy.group_by_depth &&
            cli.mtp.decode_policy.confidence_cut == server.mtp.decode_policy.confidence_cut &&
            cli.mtp.decode_policy.proposal_vocabulary_rows == server.mtp.decode_policy.proposal_vocabulary_rows &&
            cli.mtp.decode_policy.require_width_identity && server.mtp.decode_policy.require_width_identity,
            "Qwen4 CLI and single-slot HTTP resolve the same candidate draft policy");
        server.http_batch = 4;
        resolve_mtp_decode_policies(server, q4);
        expect(server.mtp.decode_policy.group_by_depth && server.mtp.decode_policy.confidence_cut == .8F &&
            server.mtp.decode_policy.proposal_q4_0,
            "batched HTTP resolves Qwen4's shared row");
        cli.product_profile_requested = profile::Name::standard;
        resolve_mtp_decode_policies(cli, q4);
        expect(!cli.mtp.decode_policy.require_width_identity && cli.mtp.decode_policy.proposal_vocabulary_rows == 0U,
            "the generic switch keeps EXACT's incumbent drafter policy");
        env_arms::restore(arms);
    }

    // 1. Geometry: Flash Next == the planner's former literals.
    {
        const auto g = KnownWindowGeometry::of(fn);
        expect(g == KnownWindowGeometry{}, "Flash Next geometry is the default (former canonical) geometry");
        expect(g.shared_base() == "hip.shared_expert.bf16.h2560.m640.r1.c1", "FN shared id");
        expect(g.gdn_wave8_head() ==
            "hip.gdn.bf16.h2560.kh16.vh48.d128.r1.c1.scalar.wave8-input-v1.wave8-q8-output-v1", "FN GDN id");
        expect(g.qsa_base() == "hip.indexed_attention.bf16.h2560.q24x256.kv2.idx4x128.b2048.r1.c1.scalar", "FN QSA id");
        expect(g.hyper_rows_base() == "hip.hyper_mix.bf16.h2560.hc4.lr320.r1.c1.parallel.staged.fused-injection-v5"
            ".typed-q8-f32-v1.prefetch-rows8-v2.prefetch-q8-output-v1", "FN hyper id");
        expect(g.moe_experts_base() == "hip.moe_experts.bf16.h2560.m640.e512.k10.r1.c1", "FN MoE id");
        expect(g.head_base(248320U) == "hip.lm_head.bf16.h2560.v248320.r1.c1", "FN head id");
        expect(g.gdn_qkv_rows() == 10240U && g.gdn_value_width() == 6144U && g.gdn_f32_gate_bytes() == 491520U &&
            g.gdn_bf16_gate_bytes() == 245760U, "FN GDN shapes");
        expect(g.qsa_q_rows() == 12288U && g.qsa_kv_rows() == 512U && g.qsa_out_width() == 6144U &&
            g.index_q_rows() == 512U && g.index_k_rows() == 128U, "FN QSA shapes");
        expect(g.shared_projection_bytes() == 3ULL * (2560ULL / 32ULL * 34ULL * 640ULL), "FN shared bytes");
        expect(g.gdn_projection_bytes() == 2560ULL / 32ULL * 34ULL * (10240ULL + 6144ULL + 48ULL + 48ULL) +
            6144ULL / 32ULL * 34ULL * 2560ULL, "FN GDN bytes");
        expect(g.gdn_q8_large_projection_bytes() == 2560ULL / 32ULL * 34ULL * (10240ULL + 6144ULL) +
            6144ULL / 32ULL * 34ULL * 2560ULL, "FN GDN large bytes");
        const auto indexed_key_attention = 2560ULL / 32ULL * 34ULL * (12288ULL + 512ULL + 512ULL) + 6144ULL / 32ULL * 34ULL * 2560ULL;
        expect(g.qsa_projection_bytes() == indexed_key_attention + 2560ULL / 32ULL * 34ULL * (512ULL + 128ULL), "FN QSA bytes");
        expect(g.qsa_bf16_indexer_projection_bytes() == indexed_key_attention + 2560ULL * (512ULL + 128ULL) * 2ULL, "FN QSA bf16 bytes");
        expect(g.hyper_projection_bytes(false) == 2ULL * (10240ULL / 32ULL * 34ULL * 320ULL) + 10240ULL * 4ULL * 4ULL &&
            g.hyper_projection_bytes(true) == 2ULL * (10240ULL / 32ULL * 34ULL * 320ULL), "FN hyper bytes");
        expect(g.head_bytes(248320U) == 2560ULL / 32ULL * 34ULL * 248320ULL, "FN head bytes");
    }
    {
        const auto g = KnownWindowGeometry::of(q4);
        expect(g.hidden == 2048U && g.gdn_value_heads == 32U && g.heads == 16U && g.hc_rank == 256U &&
            g.experts == 256U && g.top_k == 8U && g.moe_intermediate == 512U && g.shared_intermediate == 512U,
            "Qwen4 geometry from its contract");
        expect(g.gdn_qkv_rows() == 8192U && g.gdn_value_width() == 4096U && g.gdn_f32_gate_bytes() == 262144U,
            "Qwen4 GDN shapes");
        expect(g.gdn_wave8_head() == "hip.gdn.bf16.h2048.kh16.vh32.d128.r1.c1.scalar.wave8-input-v1.wave8-q8-output-v1",
            "Qwen4 GDN id");
        expect(g.moe_experts_base() == "hip.moe_experts.bf16.h2048.m512.e256.k8.r1.c1", "Qwen4 MoE id");
        expect(g.qsa_base() == "hip.indexed_attention.bf16.h2048.q16x256.kv2.idx4x128.b2048.r1.c1.scalar", "Qwen4 QSA id");
        expect(g.hc_width() * g.hc == 2048U * 4U * 4U, "Qwen4 hyper width");
        expect(!(g == KnownWindowGeometry{}), "Qwen4 geometry differs from Flash Next");
    }

    // 2. Prompt capability rules.
    {
        const auto file = prompt_manifest(q4);
        const auto p = qwen_lever::prompt_capability(q4, file, full_decode());
        expect(p.gdn_rows && p.qsa_rows && p.shared_rows && p.hyper_rows && p.head_rows && p.admitted(),
            "Qwen4 full file: every rows family admitted: " + p.first_missing);
        expect(p.digest() == 31U, "Qwen4 digest");
        const auto receipt = qwen_lever::prompt_receipt(true, p);
        expect(receipt.find("gdn_rows=1") != std::string::npos && receipt.find("moe=serial-row-loop") != std::string::npos,
            "receipt names the rows set and the MoE row loop: " + receipt);
        const auto grouped = qwen_lever::prompt_receipt(true, p, true);
        expect(grouped.find("moe=grouped-exact") != std::string::npos && grouped.find("serial-row-loop") == std::string::npos,
            "receipt names the grouped exact MoE when engaged: " + grouped);
        expect(!qwen_lever::parse_grouped_moe_switch(nullptr).has_value() &&
            !qwen_lever::parse_grouped_moe_switch("").has_value() &&
            qwen_lever::parse_grouped_moe_switch("1") == true && qwen_lever::parse_grouped_moe_switch("0") == false,
            "STRIX_QWEN_PROMPT_GROUPED_MOE: explicit on/off and absent override");
        bool refused = false;
        try { (void)qwen_lever::parse_grouped_moe_switch("yes"); } catch (const std::invalid_argument&) { refused = true; }
        expect(refused, "STRIX_QWEN_PROMPT_GROUPED_MOE refuses other values");
        using qwen_lever::Tier;
        expect(qwen_lever::prompt_moe_wmma(true, true, Tier::fast) && qwen_lever::prompt_moe_wmma(true, true, Tier::turbo) &&
            !qwen_lever::prompt_moe_wmma(true, true, Tier::exact) && !qwen_lever::prompt_moe_wmma(true, true, Tier::quality) &&
            !qwen_lever::prompt_moe_wmma(false, true, Tier::fast) && !qwen_lever::prompt_moe_wmma(true, false, Tier::turbo),
            "STRIX_QWEN_PROMPT_MOE_WMMA: FAST/TURBO with the grouped MoE only, never EXACT/quality");
        expect((strix::kFastPrefillPromptMoe & strix::kFastPrefillKnown) == 0U,
            "the prompt MoE WMMA component has no --prefill-fast-components spelling");
        // Tri-state switch and the regime auto-select (FAST/TURBO, >= 1,024 prompt tokens, K-quant experts only).
        expect(!qwen_lever::parse_prompt_moe_wmma_switch(nullptr).has_value() &&
            !qwen_lever::parse_prompt_moe_wmma_switch("").has_value() &&
            qwen_lever::parse_prompt_moe_wmma_switch("1") == true && qwen_lever::parse_prompt_moe_wmma_switch("0") == false,
            "STRIX_QWEN_PROMPT_MOE_WMMA: explicit on/off, absent selects by regime");
        refused = false;
        try { (void)qwen_lever::parse_prompt_moe_wmma_switch("on"); } catch (const std::invalid_argument&) { refused = true; }
        expect(refused, "STRIX_QWEN_PROMPT_MOE_WMMA refuses other values");
        expect(qwen_lever::kPromptMoeWmmaAutoMinTokens == 1024U, "prompt MoE WMMA auto bound");
        for (const std::uint64_t n : {1ULL, 16ULL, 512ULL, 1023ULL, 1024ULL, 1031ULL, 2048ULL, 4096ULL, 8191ULL, 8192ULL, 32768ULL}) {
            const bool in_regime = n >= 1024U;
            expect(qwen_lever::prompt_moe_wmma_auto(Tier::fast, n, true) == in_regime &&
                qwen_lever::prompt_moe_wmma_auto(Tier::turbo, n, true) == in_regime &&
                !qwen_lever::prompt_moe_wmma_auto(Tier::exact, n, true) &&
                !qwen_lever::prompt_moe_wmma_auto(Tier::quality, n, true) &&
                !qwen_lever::prompt_moe_wmma_auto(Tier::fast, n, false) &&
                !qwen_lever::prompt_moe_wmma_auto(Tier::turbo, n, false),
                "prompt MoE WMMA auto: FAST/TURBO from 1,024 tokens on K-quant experts, never EXACT/quality, GSQ or H32 (" +
                std::to_string(n) + " tokens)");
            expect(qwen_lever::prompt_moe_wmma_request_withdrawn(true, n) == !in_regime &&
                !qwen_lever::prompt_moe_wmma_request_withdrawn(false, n),
                "a served request keeps the auto-selected envelope exactly where the CLI rule selects it");
            // The bound's passes run the 64-row tile at the Qwen4 routing (256 experts, top-8); the 128-row tile starts
            // at 3,072 rows.
            if (n >= 16U)
                expect(moe_prompt_pass::tile_rows(static_cast<unsigned>(n), 8U, 256U) == (n >= 3072U ? 128U : 64U),
                    "envelope tile of a " + std::to_string(n) + "-row pass");
        }
        expect(!qwen_lever::parse_prompt_qsa_eight_heads_switch(nullptr).has_value() &&
            !qwen_lever::parse_prompt_qsa_eight_heads_switch("").has_value() &&
            qwen_lever::parse_prompt_qsa_eight_heads_switch("1") == true &&
            qwen_lever::parse_prompt_qsa_eight_heads_switch("0") == false &&
            qwen_lever::prompt_qsa_eight_heads_auto(Tier::turbo, false) &&
            !qwen_lever::prompt_qsa_eight_heads_auto(Tier::fast, false) &&
            !qwen_lever::prompt_qsa_eight_heads_auto(Tier::exact, false) &&
            !qwen_lever::prompt_qsa_eight_heads_auto(Tier::quality, false),
            "STRIX_PREFILL_QSA_EIGHT_HEADS: explicit on/off, absent = TURBO default only without a FAST gate v2 receipt");
        expect(qwen_lever::prompt_qsa_eight_heads_auto(Tier::turbo, true) &&
            qwen_lever::prompt_qsa_eight_heads_auto(Tier::fast, true) &&
            !qwen_lever::prompt_qsa_eight_heads_auto(Tier::exact, true) &&
            !qwen_lever::prompt_qsa_eight_heads_auto(Tier::quality, true),
            "STRIX_PREFILL_QSA_EIGHT_HEADS: a FAST gate v2 receipt adds the FAST default, never EXACT / quality");
        refused = false;
        try { (void)qwen_lever::parse_prompt_qsa_eight_heads_switch("yes"); } catch (const std::invalid_argument&) { refused = true; }
        expect(refused, "STRIX_PREFILL_QSA_EIGHT_HEADS refuses other values");
        // K-quant BF16 slot image: rides either operand in the K-quant envelope and has its own identity.
        {
            const auto profile = strix::DecodeNumericalProfile::exact_v5;
            const strix::NumericalProfilePair kq{profile, profile, strix::kFastPrefillMoeKQuant};
            const strix::NumericalProfilePair kq16{profile, profile,
                strix::kFastPrefillMoeKQuant | strix::kFastPrefillMoeKQuantRoute16};
            const strix::NumericalProfilePair alone{profile, profile, strix::kFastPrefillMoeKQuantRoute16};
            const strix::NumericalProfilePair code{profile, profile, strix::kFastPrefillMoeKQuant |
                strix::kFastPrefillMoeKQuantRoute16 | strix::kFastPrefillMoeBf16Code};
            expect(strix::numerical_profile_pair_admitted(kq16) && !strix::numerical_profile_pair_admitted(alone) &&
                strix::numerical_profile_pair_admitted(code),
                "K-quant BF16 slot image requires the envelope and accepts the BF16 code operand");
            auto code_f32 = code;
            code_f32.fast_components &= ~strix::kFastPrefillMoeKQuantRoute16;
            expect(strix::numerical_profile_pair_identity(kq16) != strix::numerical_profile_pair_identity(kq) &&
                strix::numerical_profile_pair_identity(code) != strix::numerical_profile_pair_identity(code_f32) &&
                strix::numerical_profile_pair_identity(code) != strix::numerical_profile_pair_identity(kq16),
                "K-quant BF16 slot storage and code operands compose distinct prefill identities");
            expect((strix::kFastPrefillMoeKQuantRoute16 & strix::kFastPrefillKnown) == 0U &&
                (strix::kFastPrefillMoeKQuantRoute16 & strix::kFastPrefillCapabilityMoe) != 0U,
                "K-quant BF16 slot image is a capability-route component");
        }
        // STRIX_QWEN_CAPABILITY_PROMPT_F16: FAST/TURBO explicit opt-in, never EXACT/quality.
        expect(!qwen_lever::parse_prompt_f16_switch(nullptr).has_value() && !qwen_lever::parse_prompt_f16_switch("").has_value() &&
            qwen_lever::parse_prompt_f16_switch("1") == true && qwen_lever::parse_prompt_f16_switch("0") == false,
            "STRIX_QWEN_CAPABILITY_PROMPT_F16: explicit on/off and absent incumbent");
        refused = false;
        try { (void)qwen_lever::parse_prompt_f16_switch("on"); } catch (const std::invalid_argument&) { refused = true; }
        expect(refused, "STRIX_QWEN_CAPABILITY_PROMPT_F16 refuses other values");
        for (const bool gate : {false, true})
            expect(qwen_lever::prompt_f16(std::nullopt, Tier::turbo, gate) &&
                qwen_lever::prompt_f16(std::nullopt, Tier::fast, gate) == gate &&
                !qwen_lever::prompt_f16(std::nullopt, Tier::exact, gate) &&
                !qwen_lever::prompt_f16(std::nullopt, Tier::quality, gate) &&
                qwen_lever::prompt_f16(true, Tier::fast, gate) && qwen_lever::prompt_f16(true, Tier::turbo, gate) &&
                !qwen_lever::prompt_f16(true, Tier::exact, gate) && !qwen_lever::prompt_f16(true, Tier::quality, gate) &&
                !qwen_lever::prompt_f16(false, Tier::turbo, gate) && !qwen_lever::prompt_f16(false, Tier::fast, gate),
                std::string("prompt FP16 tier rule (FAST gate v2 receipt ") + (gate ? "held)" : "absent)"));
        expect((strix::kFastPrefillCapF16 & (strix::kFastPrefillKnown | strix::kFastPrefillMoeKQuant)) == 0U,
            "the capability FP16 families have no --prefill-fast-components spelling");
        // Qwen4 geometry: every dense width (2048, 4096, 512) is one the FP16 forms take; HC goes to its launcher.
        const auto f16 = qwen_lever::prompt_f16_families(q4, p, full_decode());
        expect(f16.families == strix::kFastPrefillCapF16, "Qwen4: GDN, QSA, shared and HC families handed over");
        for (const char* site : {" gdn_in=engaged", " gdn_out=engaged", " qsa_qkv=engaged", " qsa_out=engaged",
                 " shared_expert_gate_and_up=engaged", " shared_down=engaged",
                 " hc=launcher-gated:prompt-wmma-geometry+q8-packs+out16-or-output2"})
            expect(f16.receipt.find(site) != std::string::npos, std::string("receipt names") + site + ": " + f16.receipt);
        expect(qwen_lever::prompt_f16_width(64U) && qwen_lever::prompt_f16_width(8192U) && !qwen_lever::prompt_f16_width(0U) &&
            !qwen_lever::prompt_f16_width(96U) && !qwen_lever::prompt_f16_width(8256U), "FP16 form width rule");
        auto narrow = p; narrow.qsa_rows = false;
        const auto nf = qwen_lever::prompt_f16_families(q4, narrow, full_decode());
        expect(!(nf.families & strix::kFastPrefillCapQsa) && (nf.families & strix::kFastPrefillCapGdn) &&
            nf.receipt.find(" qsa_qkv=declined:qsa-rows-not-admitted") != std::string::npos,
            "a rows family off the route is declined with its reason: " + nf.receipt);
        auto odd = q4; odd.shared_expert_intermediate_size = 544U;
        const auto of = qwen_lever::prompt_f16_families(odd, p, full_decode());
        expect(!(of.families & strix::kFastPrefillCapShared) && (of.families & strix::kFastPrefillCapGdn) &&
            of.receipt.find(" shared_down=declined:width-544") != std::string::npos &&
            of.receipt.find(" shared_expert_gate_and_up=declined:family-width") != std::string::npos,
            "a width the FP16 forms refuse declines the whole launcher family: " + of.receipt);
        // The QSA output reaches launch_dense_f16 on this route only through the decode wave8 Q8_0 output organization
        // (no dense A8): without it the QSA family is declined, so neither receipt nor identity claims FP16 rows.
        auto no_qsa_wave8 = full_decode(); no_qsa_wave8.qsa_output_wave8 = false;
        const auto qf = qwen_lever::prompt_f16_families(q4, p, no_qsa_wave8);
        expect(qf.families == (strix::kFastPrefillCapF16 & ~strix::kFastPrefillCapQsa) &&
            qf.receipt.find(" qsa_out=declined:qsa-out-wave8-not-admitted") != std::string::npos &&
            qf.receipt.find(" qsa_qkv=declined:family-site") != std::string::npos,
            "QSA output without the wave8 organization declines the QSA family: " + qf.receipt);
        // HC: admitted only where the launcher compiles WMMA forms (the two lists agree), with the gate it applies.
        using qwen_lever::HcPromptForm;
        const auto form = [](const ModelContract& m) { return qwen_lever::hc_prompt_form(m.hidden_size, m.hc_count, m.hc_lowrank); };
        expect(form(q4) == HcPromptForm::prompt_wmma && form(fn) == HcPromptForm::fast_path, "HC prompt form per geometry");
        for (const auto& m : {fn, q4}) {
            const auto x = form(m);
            expect((x == HcPromptForm::fast_path) == strix::hc_geometries::fixed_layout(m.hidden_size, m.hc_count, m.hc_lowrank) &&
                (x != HcPromptForm::none) == strix::hc_geometries::prompt_wmma(m.hidden_size, m.hc_count, m.hc_lowrank),
                "HC prompt form agrees with the launcher's compiled geometry lists");
        }
        auto other_hc = q4; other_hc.hc_lowrank = 128U;
        expect(form(other_hc) == HcPromptForm::none &&
            !strix::hc_geometries::prompt_wmma(other_hc.hidden_size, other_hc.hc_count, other_hc.hc_lowrank),
            "an uncompiled HC geometry has no prompt form");
        const auto hf = qwen_lever::prompt_f16_families(other_hc, p, full_decode());
        expect(!(hf.families & strix::kFastPrefillCapHc) && hf.receipt.find(" hc=declined:no-wmma-geometry") != std::string::npos,
            "HC declined without a compiled WMMA geometry: " + hf.receipt);
        const auto ff = qwen_lever::prompt_f16_families(fn, p, full_decode());
        expect((ff.families & strix::kFastPrefillCapHc) &&
            ff.receipt.find(" hc=launcher-gated:fast-path-geometry+split-k+lane-chain") != std::string::npos,
            "fast-path HC geometry names its split-K lane-chain gate: " + ff.receipt);
        // HC alone selects the FP16 route arithmetic too (no exact-prompt fallback named while HC is admitted).
        {
            Options hc_only;
            hc_only.lever_capability_applied = true;
            hc_only.capability_prompt_f16 = strix::kFastPrefillCapHc;
            const auto route = resolve_prompt_route(hc_only, {}, PrefillCapabilities{true, true, true}, {8192U});
            expect(route.arithmetic_fallback.empty(), "HC-only FP16 family: no capability-exact-prompt fallback");
            hc_only.capability_prompt_f16 = 0U;
            expect(resolve_prompt_route(hc_only, {}, PrefillCapabilities{true, true, true}, {8192U}).arithmetic_fallback == "capability-exact-prompt",
                "no FP16 family: capability-exact-prompt fallback");
        }
        // The families ride the unsplit decode profile with their own identity; without them nothing changes.
        const strix::NumericalProfilePair plain{}, kq{DecodeNumericalProfile::exact_v5, DecodeNumericalProfile::exact_v5,
            strix::kFastPrefillMoeKQuant};
        const strix::NumericalProfilePair cf{DecodeNumericalProfile::exact_v5, DecodeNumericalProfile::exact_v5,
            strix::kFastPrefillCapF16}, cg{DecodeNumericalProfile::exact_v5, DecodeNumericalProfile::exact_v5,
            strix::kFastPrefillCapGdn | strix::kFastPrefillMoeKQuant};
        expect(strix::numerical_profile_pair_admitted(cf) && strix::numerical_profile_pair_admitted(cg) && !cf.split(),
            "capability FP16 pairs are admitted on the decode profile");
        const auto id = [](strix::NumericalProfilePair x) { return strix::numerical_profile_pair_identity(x); };
        expect(id(plain) == strix::numerical_profile_identity(DecodeNumericalProfile::exact_v5) && id(cf) != id(plain) &&
            id(cf) != id(kq) && id(cg) != id(kq) && id(cg) != id(cf),
            "capability FP16 identity distinct per family set, plain and moekquant identities unchanged");
        NumericalProfilePair pair;
        pair.fast_components = kFastPrefillMoeKQuantBF16;
        expect(!numerical_profile_pair_admitted(pair), "BF16 slot dots need the K-quant prompt route");
        // Flash Next-shaped beta/alpha (48 heads) inside a Qwen4 file: GDN rows refused with the reason.
        const auto wrong = prompt_manifest(q4, 48U);
        const auto w = qwen_lever::prompt_capability(q4, wrong, full_decode());
        expect(!w.gdn_rows && !w.admitted() && w.first_missing.starts_with("gdn-rows: layer 0"),
            "foreign beta/alpha shape refuses GDN rows: " + w.first_missing);
        auto no_wave8 = full_decode(); no_wave8.gdn_output_wave8 = false;
        const auto n = qwen_lever::prompt_capability(q4, file, no_wave8);
        expect(!n.gdn_rows && n.qsa_rows && n.first_missing.find("wave8 GDN") != std::string::npos,
            "decode without the wave8 GDN pair refuses the route: " + n.first_missing);
        // A Q8_0 HC injection (hc-q8-inject packs): the batched HC rows take it as a trait (Q8_0 injection role).
        Builder q8_inject;
        q8_inject.m = file;
        q8_inject.q8m("blk.0.hc_attn_inject.weight", q4.hidden_size * q4.hc_count, q4.hc_count);
        const auto qi = qwen_lever::prompt_capability(q4, q8_inject.m, full_decode());
        expect(qi.hyper_rows && qi.gdn_rows && qi.admitted(), "Q8_0 HC injection admits the HC rows: " + qi.first_missing);
        // hc-q8-inject off: capability() refuses hc-typed on a Q8_0 injection (qwen_lever_capability_tests 1b), so the
        // window plan never admits HC rows for that pack (refused at admission, before any launcher prepare).
        auto lever_off = full_decode(); lever_off.hyper_typed = false; lever_off.hyper_q8_output = false;
        const auto qo = qwen_lever::prompt_capability(q4, q8_inject.m, lever_off);
        expect(!qo.hyper_rows && qo.admitted() && qo.first_missing.find("hyper-connection") != std::string::npos,
            "Q8_0 HC injection with hc-q8-inject off: no HC rows: " + qo.first_missing);
        auto no_head = full_decode(); no_head.lm_head_q8 = false;
        expect(!qwen_lever::prompt_capability(q4, file, no_head).head_rows, "head rows need the virtual Q8 head");
        // Flash Next file at its own geometry is admitted by the same rules (no geometry special case).
        expect(qwen_lever::prompt_capability(fn, prompt_manifest(fn), full_decode()).admitted(), "FN file admitted by rules");
    }

    // 3. Switch.
    {
        expect(qwen_lever::parse_prompt_switch(nullptr) && qwen_lever::parse_prompt_switch("") &&
            !qwen_lever::parse_prompt_switch("0") && qwen_lever::parse_prompt_switch("1"), "switch values (default on)");
        bool refused = false;
        try { (void)qwen_lever::parse_prompt_switch("yes"); } catch (const std::invalid_argument&) { refused = true; }
        expect(refused, "switch refuses other values");
        Options o;
        const gguf::FileInfo info;
        const auto file = prompt_manifest(q4);
        expect(!capability_prompt_candidate(o, q4, info, file, "other-content", true), "switch off: no candidate");
        o.prompt_capability = true;
        expect(!capability_prompt_candidate(o, fn, info, prompt_manifest(fn), "other-content", true),
            "Flash Next contract never takes the capability prompt route");
        expect(!capability_prompt_resolved(o), "not resolved before the capability profile applied");
        o.lever_capability_applied = true; o.prompt_rows_admitted = true;
        expect(capability_prompt_resolved(o), "resolved after the capability profile admitted the rows");
        o.prompt_capability = false;
        expect(!capability_prompt_resolved(o), "switch off wins after resolution");
    }

    // 4. Prompt route: capability vs qualified.
    {
        const PrefillCapabilities caps{true, true, true};
        Options cap;
        cap.lever_capability_applied = true;
        cap.generate_tokens = 16;
        cap.deferred_moe_status = true;
        cap.virtual_q8_gdn_input = cap.prefetch_q8_gdn_input = cap.virtual_q8_gdn_output = true;
        cap.virtual_q8_lm_head = true; cap.capability_wave8_lm_head = true; cap.capability_wave8_qsa_output = false;
        const auto route = resolve_prompt_route(cap, {}, caps, {8192U});
        expect(route.primary_rows == 8192U && cap.known_prefix_prefill_rows == 8192U, "capability primary tile 8192");
        expect(cap.known_prefix_window && cap.known_prefix_full_rows && cap.known_window_router_rows &&
            !cap.known_prefix_expert_union, "capability route: window + full rows + router rows, no A8 union");
        expect(cap.wave8_q8_gdn_input && cap.wave8_q8_gdn_output && cap.prefetch_q8_lm_head && cap.wave8_q8_lm_head &&
            !cap.wave8_q8_qsa_output, "capability route: only the admitted EXACT organization items");
        expect(!cap.q51_slot_parallel_down && !cap.batched_moe_activation && !cap.q4k_a8g32_gate_up,
            "capability route: A8 items stay off in EXACT");
        expect(cap.numerical_profile == DecodeNumericalProfile::exact_v5 && !cap.prefill_numerical_profile &&
            route.arithmetic_fallback == "capability-exact-prompt", "capability route keeps exact_v5, no FP16 prompt");
        // Budgets as the automatic admission sizes them (qwen_effective_config.hpp, after the route).
        cap.known_prefill_workspace_budget = cap.known_prefill_metadata_budget = 1ULL << 30U;
        cap.known_prefill_uma_budget = 8ULL << 30U; cap.known_prefill_host_headroom = 1ULL << 30U;
        bool validated = true;
        try { validate_resolved_known_prefix_window(cap); } catch (const std::exception& e) {
            validated = false; std::cerr << "  validate: " << e.what() << "\n";
        }
        expect(validated, "capability route passes the known-prefix window validation");

        Options qualified;
        const auto q = resolve_prompt_route(qualified, {}, caps, {8192U});
        expect(qualified.known_prefix_expert_union && qualified.q51_slot_parallel_down && qualified.batched_moe_activation &&
            qualified.numerical_profile == dense_a8_profile, "qualified route unchanged (union, A8 items, dense A8)");
        expect(q.arithmetic_fallback != "capability-exact-prompt", "qualified route has no capability fallback");
    }

    // 5. Served shared-expert cohort staging from the contract: Flash Next keeps the former literals (15360 bytes per
    //    row, workspace at capacity x 5120, output at capacity x 10240, serial id h2560.m640); Qwen4 (2048, 512) gets its
    //    own layout; a geometry outside Q8 blocks refuses.
    {
        const auto geometry_of = [](const ModelContract& m) {
            return SharedServingGeometry{static_cast<std::uint32_t>(m.hidden_size),
                static_cast<std::uint32_t>(m.shared_expert_intermediate_size)};
        };
        const auto fng = geometry_of(fn);
        expect(fng == SharedServingGeometry{} && fng.admitted(), "Flash Next serving geometry is the default");
        expect(fng.input_stride() == 5120U && fng.workspace_stride() == 5120U && fng.output_stride() == 5120U,
            "Flash Next serving strides");
        expect(fng.staging_bytes(2U) == 15360U * 2U && fng.staging_bytes(4U) == 15360U * 4U, "Flash Next staging bytes");
        expect(fng.workspace_offset(4U) == 4U * 5120U && fng.output_offset(4U) == 4U * 10240U, "Flash Next staging offsets");
        expect((fng.hidden + 255U) / 256U == 10U && (std::max(fng.output_bytes(), fng.workspace_bytes()) + 255U) / 256U == 20U,
            "Flash Next gather/scatter grids");
        KnownWindowGeometry fk; fk.hidden = fng.hidden; fk.shared_intermediate = fng.intermediate;
        expect(fk.shared_base() == "hip.shared_expert.bf16.h2560.m640.r1.c1", "Flash Next serial shared id");

        const auto qg = geometry_of(q4);
        expect(qg.hidden == 2048U && qg.intermediate == 512U && qg.admitted(), "Qwen4 serving geometry from its contract");
        expect(qg.input_stride() == 4096U && qg.workspace_stride() == 4096U && qg.output_stride() == 4096U &&
            qg.staging_bytes(4U) == 12288U * 4U && qg.output_offset(2U) == 2U * 8192U, "Qwen4 staging layout");
        KnownWindowGeometry qk; qk.hidden = qg.hidden; qk.shared_intermediate = qg.intermediate;
        expect(qk.shared_base() == "hip.shared_expert.bf16.h2048.m512.r1.c1", "Qwen4 serial shared id");
        expect(SharedServingGeometry{2560U, 600U}.workspace_stride() == 4864U, "workspace stride is 256-aligned");

        bool refused_shape = false, refused_rows = false;
        try { (void)SharedServingGeometry{2050U, 640U}.staging_bytes(2U); } catch (const std::invalid_argument&) { refused_shape = true; }
        try { (void)qg.staging_bytes(3U); } catch (const std::invalid_argument&) { refused_rows = true; }
        expect(refused_shape && !SharedServingGeometry{2050U, 640U}.admitted(), "non-Q8 geometry refuses");
        expect(refused_rows, "cohort rows other than 2/4 refuse");
    }

    {
        constexpr std::uint64_t gib = 1ULL << 30U;
        PrefillMemory memory;
        memory.total = memory.available = memory.gtt_limit = 120U * gib;
        memory.gtt_used = 0;
        memory.estimate = [](const Options&) {
            PrefillRequirements r;
            r.workspace = r.metadata = 1U << 20U;
            return r;
        };
        const gguf::FileInfo info;
        const auto file = prompt_manifest(q4);
        const PrefillCapabilities caps{true, true, true};
        Builder route_file;
        route_file.add("blk.0.ffn_gate_exps.weight", {2048U, 512U, 256U}, 13U, 184549376U);
        route_file.add("blk.0.ffn_up_exps.weight", {2048U, 512U, 256U}, 13U, 184549376U);
        route_file.add("blk.0.ffn_down_exps.weight", {512U, 2048U, 256U}, 14U, 220200960U);
        for (const std::string_view tier : {"exact", "fast", "turbo"}) {
            for (const bool wmma : {false, true})
            for (const bool moe_code : {false, true})
            for (const bool eight : {false, true}) {
                Options prompt;
                prompt.tokens.resize(1024, 1U);
                prompt.generate_tokens = 1;
                prompt.context_tokens = 4096;
                prompt.context_explicit = true;
                prompt.prompt_capability = true;
                prompt.prompt_grouped_moe_request = true;
                prompt.prompt_moe_wmma_request = wmma;
                prompt.prompt_moe_bf16_code_request = moe_code;
                prompt.prompt_qsa_eight_heads_request = eight;
                prompt.product_profile_requested = qwen::profile::parse(tier);
                prompt.product_profile = resolve_request_product_profile(prompt, prompt.tokens.size());
                Options score = prompt;
                score.teacher_forced_score = score.teacher_prompt_route = true;
                Options server = prompt;
                server.tokens.clear();
                server.http_serve = true;
                const auto scored = resolve_effective_config({score, {}, false}, q4, info, file, "other-content", caps, memory);
                const auto served = resolve_effective_config({server, {}, false}, q4, info, file, "other-content", caps, memory);
                const auto cli = resolve_effective_config({prompt, {}, false}, q4, info, file, "other-content", caps, memory);
                prompt.prompt_moe_wmma_bf16_request = server.prompt_moe_wmma_bf16_request = true;
                const auto bf16_cli = resolve_effective_config({prompt, {}, false}, q4, info, file, "other-content", caps, memory);
                const auto bf16_served = resolve_effective_config({server, {}, false}, q4, info, file, "other-content", caps, memory);
                const auto bf16_pair = numerical_profile_pair(bf16_cli.options);
                const auto base_pair = numerical_profile_pair(cli.options);
                const bool compact = wmma && tier != "exact";
                expect(!cli.options.prompt_moe_wmma_bf16 && bf16_cli.options.prompt_moe_wmma_bf16 == compact &&
                    bf16_served.options.prompt_moe_wmma_bf16 == compact &&
                    numerical_profile_pair_admitted(bf16_pair) &&
                    numerical_profile_pair_identity(bf16_pair) == numerical_profile_pair_identity(numerical_profile_pair(bf16_served.options)) &&
                    (numerical_profile_pair_identity(bf16_pair) != numerical_profile_pair_identity(base_pair)) == compact,
                    "BF16 raw dots are opt-in, tier-gated and have a shared CLI/server identity for " + std::string(tier));
                if (compact) {
                    prompt.prefill_exact_fp16 = true;
                    const auto master_off = resolve_effective_config({prompt, {}, false}, q4, info, file, "other-content", caps, memory);
                    expect(!master_off.options.prompt_moe_wmma_bf16, "exact FP16 master switch disables BF16 raw dots");
                }
                expect(scored.admitted && scored.error.empty() && teacher_forced_tiled(scored.options),
                    "teacher scorer admits the capability prompt: " + scored.reason + " " + scored.error);
                expect(served.options.automatic_prefill && cli.options.automatic_prefill &&
                    scored.options.known_prefix_prefill_rows == served.options.known_prefix_prefill_rows &&
                    scored.options.known_prefix_output_policy == KnownWindowOutputPolicy::all_rows &&
                    served.options.known_prefix_output_policy == KnownWindowOutputPolicy::terminal_row,
                    "server and scorer use the same context tile with their respective output policies: " + served.serve_prefill_notice);
                expect(scored.options.known_window_router_rows && scored.options.known_prefix_expert_union &&
                    served.options.known_window_router_rows && served.options.known_prefix_expert_union &&
                    cli.options.known_prefix_expert_union &&
                    scored.options.prompt_moe_wmma == (wmma && tier != "exact") &&
                    served.options.prompt_moe_wmma == scored.options.prompt_moe_wmma &&
                    cli.options.prompt_moe_wmma == scored.options.prompt_moe_wmma &&
                    scored.options.prompt_qsa_eight_heads == (eight && tier != "exact") &&
                    served.options.prompt_qsa_eight_heads == scored.options.prompt_qsa_eight_heads &&
                    cli.options.prompt_qsa_eight_heads == scored.options.prompt_qsa_eight_heads &&
                    numerical_profile_pair_identity(numerical_profile_pair(scored.options)) ==
                        numerical_profile_pair_identity(numerical_profile_pair(served.options)) &&
                    numerical_profile_pair_identity(numerical_profile_pair(scored.options)) ==
                        numerical_profile_pair_identity(numerical_profile_pair(cli.options)),
                    "CLI/server/scorer agree on grouped routing and numerical identity for " + std::string(tier));
                const auto pair = numerical_profile_pair(cli.options);
                auto f16_moe = pair;
                f16_moe.fast_components &= ~kFastPrefillMoeBf16Code;
                const bool on = wmma && tier != "exact" && moe_code;
                expect(numerical_profile_pair_admitted(pair) &&
                    ((pair.fast_components & kFastPrefillMoeBf16Code) != 0U) == on &&
                    (numerical_profile_pair_identity(pair) != numerical_profile_pair_identity(f16_moe)) == on,
                    "MoE code requires the grouped envelope and has its own identity");
                auto route16 = cli.options;
                route16.prefill_moe_route_bf16 = false;
                route16.prefill_moe_route_bf16_requested = true;
                expect(resolve_moe_kquant_route16(route16, cli.environment, route_file.m) == compact &&
                    ((route16.prompt_moe_components & kFastPrefillMoeKQuantRoute16) != 0U) == compact,
                    "K-quant route BF16 storage composes with the code operand and remains tier-gated");
                auto master = prompt;
                master.prefill_exact_fp16 = true;
                const auto off = resolve_effective_config({master, {}, false}, q4, info, file, "other-content", caps, memory);
                auto master_pair = f16_moe;
                master_pair.fast_components &= ~(kFastPrefillQsaEightHeads | kFastPrefillCapWmma);
                expect(numerical_profile_pair(off.options) == master_pair, "master off restores the incumbent MoE operand");
                score.prompt_grouped_moe_request.reset();
                const auto incumbent = resolve_effective_config({score, {}, false}, q4, info, file, "other-content", caps, memory);
                expect(incumbent.admitted &&
                    incumbent.options.known_prefix_expert_union &&
                    incumbent.options.prompt_moe_wmma == (wmma && tier != "exact"),
                    "with no override the capability route groups experts (default on); WMMA stays an explicit FAST/TURBO request");
                score.prompt_grouped_moe_request = false;
                const auto forced_off = resolve_effective_config({score, {}, false}, q4, info, file, "other-content", caps, memory);
                expect(forced_off.admitted && !forced_off.options.known_prefix_expert_union && !forced_off.options.prompt_moe_wmma,
                    "an explicit grouped MoE off switch suppresses the WMMA request");
                if (eight && tier != "exact") {
                    auto plain_attend = numerical_profile_pair(cli.options);
                    plain_attend.fast_components &= ~kFastPrefillQsaEightHeads;
                    expect((numerical_profile_pair(cli.options).fast_components & kFastPrefillQsaEightHeads) != 0U &&
                        numerical_profile_pair_identity(plain_attend) !=
                        numerical_profile_pair_identity(numerical_profile_pair(cli.options)), "eight-head QSA has its own identity");
                    auto master_eight = prompt;
                    master_eight.prefill_exact_fp16 = true;
                    const auto bypass = resolve_effective_config({master_eight, {}, false}, q4, info, file, "other-content", caps, memory);
                    expect(!bypass.options.prompt_moe_wmma_bf16 && !bypass.options.prompt_qsa_eight_heads,
                        "master prefill switch suppresses compact slots and eight-head QSA");
                }
                if (!eight && !wmma && !moe_code) {
                    // Unset switch: the tier default (TURBO on; EXACT and FAST off until FAST gate v2), the same on the
                    // CLI and server routes with one identity; an explicit 0 and the master FP16 switch turn it off.
                    auto unset_cli = prompt, unset_server = server;
                    unset_cli.prompt_qsa_eight_heads_request.reset();
                    unset_server.prompt_qsa_eight_heads_request.reset();
                    const auto d_cli = resolve_effective_config({unset_cli, {}, false}, q4, info, file, "other-content", caps, memory);
                    const auto d_srv = resolve_effective_config({unset_server, {}, false}, q4, info, file, "other-content", caps, memory);
                    const bool want = tier == "turbo";
                    expect(d_cli.options.prompt_qsa_eight_heads == want && d_srv.options.prompt_qsa_eight_heads == want &&
                        ((numerical_profile_pair(d_cli.options).fast_components & kFastPrefillQsaEightHeads) != 0U) == want &&
                        numerical_profile_pair_identity(numerical_profile_pair(d_cli.options)) ==
                            numerical_profile_pair_identity(numerical_profile_pair(d_srv.options)),
                        "eight-head QSA tier default (TURBO only), CLI and server agree, for " + std::string(tier));
                    auto master_unset = unset_cli;
                    master_unset.prefill_exact_fp16 = true;
                    const auto d_master = resolve_effective_config({master_unset, {}, false}, q4, info, file, "other-content", caps, memory);
                    expect(!d_master.options.prompt_qsa_eight_heads, "master FP16 switch suppresses the eight-head default");
                    unset_cli.prompt_qsa_eight_heads_request = false;
                    const auto d_off = resolve_effective_config({unset_cli, {}, false}, q4, info, file, "other-content", caps, memory);
                    expect(!d_off.options.prompt_qsa_eight_heads, "STRIX_PREFILL_QSA_EIGHT_HEADS=0 turns the TURBO default off");
                }
                score.prompt_capability = false;
                const auto declined = resolve_effective_config({score, {}, false}, q4, info, file, "other-content", caps, memory);
                expect(!declined.admitted && declined.error.starts_with("teacher prompt route not admitted:"),
                    "an unavailable prompt route fails the scorer instead of silently scoring serial");
            }
        }

        for (const std::string_view tier : {"exact", "fast", "turbo"}) {
            Options prompt;
            prompt.tokens.resize(8192U, 1U);
            prompt.context_tokens = 12288U;
            prompt.context_explicit = true;
            prompt.generate_tokens = 1U;
            prompt.prompt_capability = true;
            prompt.product_profile_requested = qwen::profile::parse(tier);
            prompt.product_profile_inputs.max_prompt_tokens = prompt.tokens.size();
            prompt.product_profile = resolve_request_product_profile(prompt, prompt.tokens.size());
            Options server = prompt;
            server.tokens.clear();
            server.http_serve = true;
            server.product_profile_inputs.max_prompt_tokens = server.context_tokens;
            const auto resolve = [&](const Options& options) {
                return resolve_effective_config({options, {}, false}, q4, info, file, "other-content", caps, memory);
            };
            const auto cli = resolve(prompt);
            const auto served = resolve(server);
            const auto pair = numerical_profile_pair(cli.options);
            const bool turbo = tier == "turbo";
            expect(cli.admitted && served.options.automatic_prefill &&
                ((pair.fast_components & kFastPrefillQsaEightHeads) != 0U) == turbo &&
                numerical_profile_pair(served.options) == pair, "8K BF16 QSA provisional TURBO default has CLI/server parity: " +
                std::string(tier) + " CLI=" + cli.reason + " " + cli.error + " server=" + served.reason + " " + served.error);
            // 6b. The shipped Qwen4 receipts: this file does not admit the whole A8 column, so FAST keeps the exact set
            // unless the contract holds the prompt-column receipt ([gates] fast_v2_prompt), which selects the FP16
            // prompt program and the eight-head attention without A8; the explicit FAST column stays qualified.
            const auto gated = [&](const Options& options) {
                return resolve_effective_config({options, {}, false}, q4_gated, info, file, "other-content", caps, memory);
            };
            const auto gcli = gated(prompt);
            const auto gsrv = gated(server);
            const bool lossy_default = turbo || (tier == "fast" && !q4_gated.fast_gate_v2_prompt.empty());
            expect(gcli.admitted && gcli.options.prompt_qsa_eight_heads == lossy_default &&
                gsrv.options.prompt_qsa_eight_heads == lossy_default &&
                (gcli.options.capability_prompt_f16 != 0U) == lossy_default &&
                gsrv.options.capability_prompt_f16 == gcli.options.capability_prompt_f16 &&
                numerical_profile_pair(gsrv.options) == numerical_profile_pair(gcli.options),
                "gated contract: incumbent prompt defaults have CLI/server parity: " + std::string(tier) +
                " CLI=" + gcli.reason + " " + gcli.error);
            if (tier == "fast") {
                auto explicit_cli = prompt;
                auto explicit_server = server;
                explicit_cli.lever_capability = qwen_lever::Mode::fast;
                explicit_server.lever_capability = qwen_lever::Mode::fast;
                const auto xcli = gated(explicit_cli);
                const auto xsrv = gated(explicit_server);
                // The served form never takes the automatic CLI prompt route (decline "explicit-route", as the
                // incumbent check above); parity is of the resolved options.
                expect(xcli.admitted && xcli.options.prompt_qsa_eight_heads &&
                    xsrv.options.prompt_qsa_eight_heads && xcli.options.capability_prompt_f16 != 0U &&
                    numerical_profile_pair(xsrv.options) == numerical_profile_pair(xcli.options),
                    "explicit gated FAST column has CLI/server parity");
            }
            auto off = prompt;
            off.prompt_qsa_eight_heads_request = false;
            auto baseline = pair;
            baseline.fast_components &= ~kFastPrefillQsaEightHeads;
            expect(numerical_profile_pair(resolve(off).options) == baseline, "QSA off restores baseline identity");
            auto master = prompt;
            master.prefill_exact_fp16 = true;
            expect(!resolve(master).options.prompt_qsa_eight_heads, "QSA TURBO default honors the master switch");
            auto int8 = prompt;
            int8.attention_kv_storage = AttentionKvStorage::int8_token;
            expect(!resolve(int8).options.prompt_qsa_eight_heads, "QSA TURBO default excludes int8 KV");

            prompt.capability_prompt_q8_bf16_epoch_request = true;
            expect(((numerical_profile_pair(resolve(prompt).options).fast_components & kFastPrefillCapQ8Bf16) != 0U)
                == turbo, "TURBO epoch request selects the BF16 Q8 operand");
            prompt.capability_prompt_q8_bf16_request = false;
            expect((numerical_profile_pair(resolve(prompt).options).fast_components & kFastPrefillCapQ8Bf16) == 0U,
                "explicit Q8 operand off overrides the epoch request");
        }
        using qwen_lever::Tier;
        expect(qwen_lever::prompt_moe_bf16_code_requested({}, Tier::turbo, true) &&
            !qwen_lever::prompt_moe_bf16_code_requested(false, Tier::turbo, true) &&
            !qwen_lever::prompt_moe_bf16_code_requested({}, Tier::fast, true), "TURBO MoE child requests respect explicit parent off");
        expect(qwen_lever::prompt_moe_wmma_requested({}, Tier::turbo, 1024U, true, true) &&
            !qwen_lever::prompt_moe_wmma_requested(false, Tier::turbo, 8192U, true, true) &&
            !qwen_lever::prompt_moe_wmma_requested({}, Tier::turbo, 8192U, false, true),
            "MoE operand requests require supported expert types and preserve envelope off");
        const auto next = qwen_lever::prompt_hc_requests({}, {}, Tier::turbo, true);
        const auto no_down = qwen_lever::prompt_hc_requests(false, {}, Tier::turbo, true);
        const auto no_norm = qwen_lever::prompt_hc_requests({}, false, Tier::turbo, true);
        const auto fast = qwen_lever::prompt_hc_requests({}, {}, Tier::fast, true);
        const auto plain = qwen_lever::prompt_hc_requests({}, {}, Tier::turbo, false);
        const auto plain_off = qwen_lever::prompt_hc_requests({}, false, Tier::turbo, false);
        const auto exact = qwen_lever::prompt_hc_requests({}, {}, Tier::exact, false);
        expect(next.down_i8 && next.inject_norm && !no_down.down_i8 && no_down.inject_norm &&
            !no_norm.down_i8 && !no_norm.inject_norm && !fast.down_i8 && !fast.inject_norm,
            "TURBO HC next injection selects both prerequisites and preserves explicit parent off");
        expect(plain.inject_norm && !plain.down_i8 && !plain_off.inject_norm && !exact.inject_norm && !exact.down_i8,
            "HC inject+norm is the TURBO default on its own (=0 off); the Q8 down fold stays with the next injection");
    }

    // 5b. The decode lever moe-wave-rows (STRIX_QWEN_LEVER_EXT unset = all, the shipped default) keeps the grouped
    // prompt MoE: K-quant expert files group in every tier (EXACT: grouped exact chain; FAST/TURBO from 1,024 tokens: the WMMA
    // envelope auto-select) while decode keeps the wave-rows step. H32 still needs WMMA + wave rows.
    {
        expect(qwen_lever::prompt_grouped_moe_kind(false, false, true) && qwen_lever::prompt_grouped_moe_kind(false, true, true) &&
            qwen_lever::prompt_grouped_moe_kind(false, false, false) && qwen_lever::prompt_grouped_moe_kind(true, true, true) &&
            !qwen_lever::prompt_grouped_moe_kind(true, false, true) && !qwen_lever::prompt_grouped_moe_kind(true, true, false),
            "grouped prompt MoE kind: wave rows never declines K-quant; H32 needs WMMA and wave rows");
        // k-a8env: A8 decode vetoes the grouped prompt unless the FP16 envelope owns it (A8 union config with the
        // grouped Q5_1 down, envelope weight set, WMMA tier, not H32); without A8 nothing changes.
        for (const bool q51 : {false, true}) for (const bool wmma : {false, true})
            for (const bool envelope : {false, true}) for (const bool h32 : {false, true}) {
                for (const bool pending : {false, true}) {
                    expect(qwen_lever::prompt_grouped_moe_a8_admitted(false, q51, wmma, envelope, h32, pending),
                        "no A8 set: the grouped prompt admission is unchanged");
                    expect(qwen_lever::prompt_grouped_moe_a8_admitted(true, q51, wmma, envelope, h32, pending) ==
                        (pending && q51 && wmma && envelope && !h32),
                        "A8 set: only the envelope-owned union admits the grouped prompt, and only under the pending "
                        "admission (gate v2 not run): the default keeps the incumbent per-row route");
                }
            }
        // The contract's gate v2 receipt admits the union in FAST and TURBO only (EXACT / quality have no A8 set).
        for (const bool receipt : {false, true})
            expect(qwen_lever::prompt_a8_envelope_gated(qwen_lever::Tier::fast, receipt) == receipt &&
                qwen_lever::prompt_a8_envelope_gated(qwen_lever::Tier::turbo, receipt) == receipt &&
                !qwen_lever::prompt_a8_envelope_gated(qwen_lever::Tier::exact, receipt) &&
                !qwen_lever::prompt_a8_envelope_gated(qwen_lever::Tier::quality, receipt),
                "A8 envelope gate receipt: FAST and TURBO, never EXACT or quality");
        // Step scope of the gated union (STRIX_PROMPT_A8_ENVELOPE_MIN_ROWS): off keeps every step, the scoped value keeps
        // steps of more than 64 rows, and smaller steps run the per-row A8 launcher.
        for (const std::uint32_t rows : {8U, 16U, 64U, 72U, 2048U}) {
            expect(q51_known_rows::a8_envelope_step_in_scope(rows, q51_known_rows::a8_envelope_min_rows(0)) &&
                q51_known_rows::a8_envelope_step_in_scope(rows, q51_known_rows::a8_envelope_min_rows(-3)),
                "A8 envelope scope off: every prompt step keeps the envelope");
            expect(q51_known_rows::a8_envelope_step_in_scope(rows, q51_known_rows::a8_envelope_min_rows(1)) == (rows > 64U),
                "A8 envelope scoped: only steps of more than 64 rows keep the envelope");
            expect(q51_known_rows::a8_envelope_step_in_scope(rows, q51_known_rows::a8_envelope_min_rows(16)) == (rows >= 16U) &&
                !q51_known_rows::a8_envelope_step_in_scope(rows, q51_known_rows::a8_envelope_min_rows(1 << 30)),
                "A8 envelope scope: an explicit row count, bounded by the largest prompt step");
        }
        // The A8 envelope union auto-selects the envelope at every prompt length; other files keep the 1,024-token regime.
        for (const std::uint64_t n : {1ULL, 512ULL, 1023ULL, 1024ULL, 2048ULL, 8191ULL, 8192ULL, 32768ULL}) {
            const auto judged = qwen_lever::prompt_moe_wmma_auto_tokens(n, true);
            expect(qwen_lever::prompt_moe_wmma_auto(qwen_lever::Tier::turbo, judged, true) &&
                qwen_lever::prompt_moe_wmma_auto(qwen_lever::Tier::fast, judged, true) &&
                !qwen_lever::prompt_moe_wmma_auto(qwen_lever::Tier::exact, judged, true) &&
                (n < qwen_lever::kPromptMoeWmmaAutoMinTokens || judged == n),
                "A8 envelope union: FAST/TURBO auto-select at every length, EXACT never");
            expect(qwen_lever::prompt_moe_wmma_auto_tokens(n, false) == n, "other files keep their prompt length");
        }
        constexpr std::uint64_t gib = 1ULL << 30U;
        PrefillMemory memory;
        memory.total = memory.available = memory.gtt_limit = 120U * gib;
        memory.gtt_used = 0;
        memory.estimate = [](const Options&) {
            PrefillRequirements r;
            r.workspace = r.metadata = 1U << 20U;
            return r;
        };
        const gguf::FileInfo info;
        auto file = prompt_manifest(q4);
        {
            // Qwen4 UD-like routed experts: Q4_K gate/up (type 12), Q6_K down (type 14), one triplet per layer.
            Builder b;
            b.m = file;
            for (const auto& t : file.tensors) b.offset = std::max(b.offset, (t.absolute_offset + t.byte_size + 255U) / 256U * 256U);
            const std::uint64_t H = q4.hidden_size, I = q4.moe_intermediate_size, E = q4.num_experts;
            for (std::uint32_t l = 0; l < q4.hidden_layers; ++l) {
                const auto p = "blk." + std::to_string(l) + ".";
                const auto first = b.m.tensors.size();
                b.add(p + "ffn_gate_inp.weight", {H, E}, 0U, 4U * H * E);
                b.add(p + "ffn_gate_exps.weight", {H, I, E}, 12U, H / 256U * 144U * I * E);
                b.add(p + "ffn_up_exps.weight", {H, I, E}, 12U, H / 256U * 144U * I * E);
                b.add(p + "ffn_down_exps.weight", {I, H, E}, 14U, I / 256U * 210U * H * E);
                for (auto i = first; i < b.m.tensors.size(); ++i) {
                    b.m.tensors[i].layer = l;
                    b.m.tensors[i].role = i == first ? TensorRole::moe_router : TensorRole::moe_expert;
                }
            }
            b.m.layout_identity = model_manifest_layout_identity(b.m);
            file = b.m;
        }
        const PrefillCapabilities caps{true, true, true};
        // A K-quant pack without the A8 union (Q4_K gate/up, Q6_K down) takes the envelope by regime from 1,024 prompt
        // tokens in FAST and TURBO; below it, and in EXACT at every length, the prompt MoE is the grouped exact chain.
        // The command line and the server resolve one prompt alike.
        for (const std::string_view tier : {"exact", "fast", "turbo"})
        for (const std::size_t tokens : {512U, 1023U, 1024U, 1031U, 2048U, 4096U, 8192U})
        for (const bool ext_all : {true, false}) {
            Options prompt;
            prompt.tokens.resize(tokens, 1U);
            prompt.generate_tokens = 1;
            prompt.context_tokens = 16384;
            prompt.context_explicit = true;
            prompt.prompt_capability = true;
            prompt.lever_ext = qwen_lever::parse_extensions(ext_all ? nullptr : "0");
            prompt.product_profile_inputs.max_prompt_tokens = prompt.tokens.size();  // the CLI parser's prompt regime
            prompt.product_profile_requested = qwen::profile::parse(tier);
            prompt.product_profile = resolve_request_product_profile(prompt, prompt.tokens.size());
            const auto cli = resolve_effective_config({prompt, {}, false}, q4, info, file, "other-content", caps, memory);
            const auto& o = cli.options;
            const auto& receipt = cli.organization.prompt_capability_receipt;
            const auto what = std::string(tier) + " at " + std::to_string(tokens) + " tokens" +
                (ext_all ? " (ext all)" : " (ext off)") + ": '" + receipt + "'";
            const bool envelope = tier != "exact" && tokens >= 1024U;
            expect(o.lever_capability_applied && o.moe_wave_rows == ext_all,
                "default extensions keep the decode wave-rows lever for " + std::string(tier) + ": " + cli.reason + " " + cli.error);
            expect(o.prompt_grouped_moe && o.known_prefix_expert_union &&
                receipt.find("moe=grouped-exact") != std::string::npos && receipt.find("serial-row-loop") == std::string::npos,
                "wave rows no longer sends the K-quant prompt to the serial row loop for " + what);
            expect(o.prompt_moe_wmma == envelope && o.prompt_moe_wmma_auto_selected == envelope &&
                ((o.prompt_moe_components & kFastPrefillMoeKQuant) != 0U) == envelope &&
                (receipt.find("moe_wmma=kquant-f16-fast-auto-8k") != std::string::npos) == envelope &&
                receipt.find("moe_union=a8-envelope") == std::string::npos,
                "FAST/TURBO from 1,024 tokens take the K-quant WMMA envelope, shorter prompts and EXACT the grouped exact "
                "chain, for " + what);
            if (!ext_all) continue;
            // Served at the same context bound: the load selects the envelope (FAST/TURBO) and each request keeps it
            // exactly where the command line selects it for that prompt length.
            auto server = prompt;
            server.tokens.clear();
            server.http_serve = true;
            const auto served = resolve_effective_config({server, {}, false}, q4, info, file, "other-content", caps, memory);
            expect(served.options.prompt_moe_wmma == (tier != "exact") &&
                served.options.prompt_moe_wmma_auto_selected == (tier != "exact") &&
                (served.options.prompt_moe_wmma &&
                    !qwen_lever::prompt_moe_wmma_request_withdrawn(served.options.prompt_moe_wmma_auto_selected, tokens)) == envelope,
                "the served request resolves the command line's prompt MoE for " + what);
            // Off switch: the grouped exact chain at every length.
            prompt.prompt_moe_wmma_request = false;
            const auto off = resolve_effective_config({prompt, {}, false}, q4, info, file, "other-content", caps, memory);
            expect(off.options.prompt_grouped_moe && !off.options.prompt_moe_wmma && !off.options.prompt_moe_wmma_auto_selected,
                "STRIX_QWEN_PROMPT_MOE_WMMA=0 restores the grouped exact chain for " + what);
        }
        // The A8 envelope union (Q4_K gate/up + Q5_1 down: the A8 routed set in FAST and TURBO) follows the contract's
        // gate v2 receipt ([gates] fast_v2_a8_envelope) in FAST and TURBO; without the receipt only the shared pending
        // admission runs it; EXACT has no A8 set. Off, the A8 column keeps its per-row prompt route and names the
        // pending union. The command line and the server resolve the same union (one resolver).
        {
            // The q4_k pack: typed Q8 HC chain (the FAST column's split-K HC), Q4_K gate/up, Q5_1 down per layer.
            Builder b;
            b.m = prompt_manifest(q4, 0, true);
            for (const auto& t : b.m.tensors) b.offset = std::max(b.offset, (t.absolute_offset + t.byte_size + 255U) / 256U * 256U);
            const std::uint64_t H = q4.hidden_size, I = q4.moe_intermediate_size, E = q4.num_experts;
            for (std::uint32_t l = 0; l < q4.hidden_layers; ++l) {
                const auto p = "blk." + std::to_string(l) + ".";
                const auto first = b.m.tensors.size();
                b.add(p + "ffn_gate_inp.weight", {H, E}, 0U, 4U * H * E);
                b.add(p + "ffn_gate_exps.weight", {H, I, E}, 12U, H / 256U * 144U * I * E);
                b.add(p + "ffn_up_exps.weight", {H, I, E}, 12U, H / 256U * 144U * I * E);
                b.add(p + "ffn_down_exps.weight", {I, H, E}, 7U, I / 32U * 24U * H * E);
                for (auto i = first; i < b.m.tensors.size(); ++i) {
                    b.m.tensors[i].layer = l;
                    b.m.tensors[i].role = i == first ? TensorRole::moe_router : TensorRole::moe_expert;
                }
            }
            b.m.layout_identity = model_manifest_layout_identity(b.m);
            const auto a8_file = b.m;
            check_serial_route_buffers(q4_gated, a8_file);
            check_expanded_mtp(q4_gated, a8_file, caps, memory);
            check_expanded_mtp(q4_gated, a8_file, {false, true, false}, memory);
            for (const std::string_view tier : {"exact", "fast", "turbo"}) {
                const auto parse_run = [&](bool graph, std::size_t rows = 1031U, std::size_t generate = 32U) {
                    std::vector<std::string> args{"decoder", "MODEL.gguf"};
                    args.insert(args.end(), rows, "1");
                    args.insert(args.end(), {"--profile", std::string(tier), "--generate", std::to_string(generate), "--no-mtp"});
                    if (graph) args.insert(args.end(), {"--lockstep-rank", "0", "--execution-mode", "graph",
                        "--residency", "copy", "--graph-workspace-bytes", "1073741824",
                        "--graph-executable-bytes", "1073741824", "--graph-capture-peak-bytes", "1073741824",
                        "--graph-budget-bytes", "3221225472"});
                    std::vector<char*> argv;
                    for (auto& arg : args) argv.push_back(arg.data());
                    int argc = static_cast<int>(argv.size());
                    argv.push_back(nullptr);
                    const auto lockstep = dist::lockstep::Options::take(argc, argv.data());
                    expect(lockstep.paired() == graph, "lockstep controls are removed before prompt parsing");
                    return parse_options(argc, argv.data(), true, {}, DecodeAssets::defer, "gfx1151");
                };
                auto observed = memory;
                observed.estimate = [&](const Options& candidate) {
                    auto required = memory.estimate(candidate);
                    required.serial_scratch = required.device_base = 1U << 20U;
                    return required;
                };
                const auto resolve = [&](const Options& o, bool lockstep, const Environment& env = {}) {
                    return resolve_effective_config({o, env, true, false, lockstep}, q4_gated, info, a8_file,
                        "qwen4-content", caps, observed);
                };
                const auto single = resolve(parse_run(false), false);
                auto cli = parse_run(true);
                const auto graph_only = resolve(cli, false);
                expect(!graph_only.admitted && !graph_only.graph_decode && graph_only.reason == "explicit-route",
                    "ordinary graph commands keep their explicit route");
                const auto paired = resolve(cli, true);
                const auto what = std::string(tier) + " " + paired.reason + " " + paired.tile_fallback + " " + paired.error;
                expect(single.admitted && paired.admitted && paired.graph_decode && paired.error.empty() &&
                    paired.options.known_prefix_prefill_rows == single.options.known_prefix_prefill_rows &&
                    paired.options.known_prefix_tail_rows == single.options.known_prefix_tail_rows &&
                    paired.options.known_prefix_ladder_tail_rows == single.options.known_prefix_ladder_tail_rows &&
                    paired.options.known_prefix_output_policy == single.options.known_prefix_output_policy &&
                    paired.options.q4k_a8g32_gate_up == single.options.q4k_a8g32_gate_up &&
                    numerical_profile_pair(paired.options).fast_components == numerical_profile_pair(single.options).fast_components,
                    "lockstep graph shares the 1031-row prompt route and arithmetic with one device: " + what);
                if (!paired.graph_decode) continue;
                const auto& decode = *paired.graph_decode;
                validate_lockstep_decode(decode, true, false);
#ifdef STRIX_TEST_QWEN_HIP_CATALOG
                check_lockstep_plans(b, q4_gated, single.options, paired.options, decode);
#endif
                const auto eager_plan = prompt_compiler_requests(paired.options, q4_gated, a8_file);
                const auto graph_plan = prompt_compiler_requests(decode, q4_gated, a8_file);
                expect(!eager_plan.binding.device_graph_inputs && eager_plan.binding.deferred_moe_status &&
                    graph_plan.binding.require_graph_safe && graph_plan.binding.device_graph_inputs &&
                    !graph_plan.binding.deferred_moe_status && !graph_plan.binding.q4k_a8g32_gate_up &&
                    decode.product_profile.profile == cli.product_profile.profile &&
                    paired.host_compilation.at("lockstep_graph_peak_bytes") == 3U * gib &&
                    paired.host_compilation.at("lockstep_graph_growth_bytes") == 3U * gib - (1U << 20U) &&
                    decode.execution.graph_budget_bytes == cli.execution.graph_budget_bytes,
                    "separate eager and graph plans preserve safety and declared memory: " + what);
                auto window = paired.options;
                window.mtp.enabled = window.mtp.window_expert_union = window.mtp.window_prefix = true;
                validate_lockstep_decode(window, true, false);
                const auto refused = [&](const Options& o, bool replay, bool split_down) {
                    try { validate_lockstep_decode(o, replay, split_down); }
                    catch (const std::invalid_argument&) { return true; }
                    return false;
                };
                expect(refused(decode, false, false) && refused(paired.options, true, false) &&
                    refused(window, true, true) == window.q4k_a8g32_gate_up, "lockstep retains graph and down guards");
                for (const auto profile : {DecodeNumericalProfile::q51_a8_down_v1,
                         DecodeNumericalProfile::q51_q80_a8_down_v1,
                         DecodeNumericalProfile::hc_splitk_f32_q51_q80_a8_down_q5k_a8_gateup_v1}) {
                    auto unsupported = window;
                    unsupported.numerical_profile = profile;
                    expect(refused(unsupported, true, false), "both MTP union forms require float down: " + what);
                }
                window.mtp.window_prefix = false;
                expect(refused(window, true, false), "partial MTP window is never admitted");
                auto bad = decode;
                bad.execution.graph_budget_bytes = gib;
                expect(refused(bad, true, false), "insufficient graph memory cannot pass admission");
                bad = decode;
                bad.attention_kv_storage = AttentionKvStorage::int8_token;
                expect(refused(bad, true, false), "unsupported graph KV precision is refused");
                const auto short_solo = resolve(parse_run(false, 43U, 512U), false);
                const auto short_graph = resolve(parse_run(true, 43U, 512U), true);
                expect(short_solo.admitted && short_graph.admitted && short_graph.graph_decode &&
                    short_graph.options.known_prefix_prefill_rows == short_solo.options.known_prefix_prefill_rows &&
                    short_graph.options.known_prefix_tail_rows == short_solo.options.known_prefix_tail_rows,
                    "short prompt and long continuation use the one-device schedule: " + what);
                const auto tiny = resolve(parse_run(true, 8U, 512U), true);
                expect(!tiny.graph_decode && tiny.reason == "prompt-not-eligible" && !tiny.options.known_prefix_window,
                    "sub-tile prompts retain the serial graph: " + what);
                validate_lockstep_decode(tiny.options, true, false);
                const auto off = resolve(cli, true, {{"STRIX_KNOWN_PREFIX_WINDOW", "0"}});
                expect(!off.graph_decode && !off.options.known_prefix_window && off.reason == "feature-disabled",
                    "explicit tiled off keeps the graph-only route");
                observed.gtt_limit = 3U * gib;
                const auto constrained = resolve(cli, true);
                expect(!constrained.graph_decode && !constrained.options.known_prefix_window &&
                    constrained.options.execution.mode == DecodeExecutionMode::graph &&
                    !constrained.tile_fallback.empty(), "graph and prompt must fit together before admitting a tile");
                validate_lockstep_decode(constrained.options, true, false);
                cli.graph_budget_only = false;
                expect(resolve(cli, true).reason == "explicit-route", "other graph controls still own their route");
            }
            const Environment pending_env{{"STRIX_QWEN_PROFILE_ALLOW_PENDING", "1"}};
            for (const std::string_view tier : {"exact", "fast", "turbo"})
            for (const bool gate_receipt : {false, true})
            for (const bool pending : {false, true}) {
                // The shipped FAST column receipt (q4_gated); the A8 envelope receipt is judged on both values.
                auto contract = q4_gated;
                contract.fast_gate_v2_a8_envelope = gate_receipt ? std::string_view("test-a8-envelope-receipt") :
                    std::string_view{};
                Options cli;
                cli.tokens.resize(8192, 1U);
                cli.generate_tokens = 1;
                cli.context_tokens = 16384;
                cli.context_explicit = true;
                cli.prompt_capability = true;
                cli.product_profile_inputs.max_prompt_tokens = cli.tokens.size();
                cli.product_profile_inputs.allow_pending = pending;
                cli.product_profile_requested = qwen::profile::parse(tier);
                cli.product_profile = resolve_request_product_profile(cli, cli.tokens.size());
                auto server = cli;
                server.tokens.clear();
                server.http_serve = true;
                const Environment env = pending ? pending_env : Environment{};
                const auto command = resolve_effective_config({cli, env, false}, contract, info, a8_file, "qwen4-content",
                    caps, memory);
                const auto served = resolve_effective_config({server, env, false}, contract, info, a8_file,
                    "qwen4-content", caps, memory);
                const bool a8_set = tier != "exact";
                const bool on = a8_set && (gate_receipt || pending);
                const auto words = command.organization.prompt_capability_receipt + " ";
                const auto what = std::string(tier) + (gate_receipt ? " receipt" : "") + (pending ? " pending" : "") +
                    ": " + command.reason + " " + command.error + " '" + words + "'";
                expect(command.options.q4k_a8g32_gate_up == a8_set && served.options.q4k_a8g32_gate_up == a8_set,
                    "A8 routed set in FAST and TURBO only: " + what);
                if (!a8_set) continue;
                expect(command.options.prompt_grouped_moe == on && served.options.prompt_grouped_moe == on &&
                    (words.find(" moe_union=a8-envelope ") != std::string::npos) == on,
                    "A8 envelope union: gate receipt or pending admission, same on CLI and server: " + what);
                expect((words.find(" a8_envelope_gate=test-a8-envelope-receipt ") !=
                        std::string::npos) == gate_receipt &&
                    (words.find(" moe_union=a8-envelope-gate-v2-pending ") != std::string::npos) == !on,
                    "A8 envelope receipt names the gate, or the pending union when off: " + what);
                if (!gate_receipt || pending) continue;
                {
                    // Compact BF16 slots (STRIX_PREFILL_MOE_KQUANT_BF16) on this Q4_K + Q5_1 down file: the envelope keeps
                    // the request (the mi DA16 down writes the plain BF16 slot image, strix/moe_q51_prompt_plan.hpp), with
                    // its own identity and receipt word, alike on the CLI and the server. The resolver used to clear it on
                    // every Q5_1 down file (receipt "declined-no-wmma" while the envelope ran), so it never engaged.
                    auto bf16_cli = cli;
                    auto bf16_server = server;
                    bf16_cli.prompt_moe_wmma_bf16_request = bf16_server.prompt_moe_wmma_bf16_request = true;
                    const auto slots = resolve_effective_config({bf16_cli, env, false}, contract, info, a8_file,
                        "qwen4-content", caps, memory);
                    const auto slots_served = resolve_effective_config({bf16_server, env, false}, contract, info, a8_file,
                        "qwen4-content", caps, memory);
                    const auto slot_words = slots.organization.prompt_capability_receipt + " ";
                    const auto slot_id = numerical_profile_pair_identity(numerical_profile_pair(slots.options));
                    expect(command.options.prompt_moe_wmma && !command.options.prompt_moe_wmma_bf16 &&
                        slots.options.prompt_moe_wmma && slots.options.prompt_moe_wmma_bf16 &&
                        (prompt_moe_components(slots.options) & kFastPrefillMoeKQuantBF16) != 0U &&
                        (prompt_moe_components(command.options) & kFastPrefillMoeKQuantBF16) == 0U &&
                        slot_id != numerical_profile_pair_identity(numerical_profile_pair(command.options)) &&
                        slot_words.find(" moe_wmma_rawdots=bf16-q51-da16-unqualified ") != std::string::npos &&
                        slot_words.find("declined-no-wmma") == std::string::npos,
                        "Q5_1 down file keeps the compact BF16 slot request with its own identity: " + what + " '" +
                            slot_words + "'");
                    expect(slots_served.options.prompt_moe_wmma_bf16 == slots_served.options.prompt_moe_wmma &&
                        (!slots_served.options.prompt_moe_wmma ||
                         numerical_profile_pair_identity(numerical_profile_pair(slots_served.options)) == slot_id),
                        "the server resolves the same compact BF16 slots on the Q5_1 down file: " + what);
                    bf16_cli.prefill_exact_fp16 = true;
                    const auto master = resolve_effective_config({bf16_cli, env, false}, contract, info, a8_file,
                        "qwen4-content", caps, memory);
                    expect(!master.options.prompt_moe_wmma_bf16 &&
                        (prompt_moe_components(master.options) & kFastPrefillMoeKQuantBF16) == 0U,
                        "the exact FP16 master switch still clears compact BF16 slots on the Q5_1 down file: " + what);
                }
                // Off switch (STRIX_QWEN_PROMPT_MOE_WMMA=0): the A8 column restores its per-row prompt route.
                cli.prompt_moe_wmma_request = false;
                const auto off = resolve_effective_config({cli, env, false}, contract, info, a8_file, "qwen4-content",
                    caps, memory);
                expect(off.options.q4k_a8g32_gate_up && !off.options.prompt_grouped_moe && !off.options.prompt_moe_wmma &&
                    (off.organization.prompt_capability_receipt + " ").find(" moe_union=a8-envelope ") == std::string::npos,
                    "STRIX_QWEN_PROMPT_MOE_WMMA=0 restores the per-row A8 prompt route: " + what);
            }
        }

        auto mismatched_gate_up = file;
        mismatched_gate_up.tensors[mismatched_gate_up.tensors.size() - 2U].ggml_type = 13U;
        expect(qwen_lever::kquant_prompt_triplets(q4, file) && !qwen_lever::kquant_prompt_triplets(q4, mismatched_gate_up),
            "compact activation requires a complete matching K-quant triplet at each layer");
        for (const std::string_view tier : {"exact", "fast", "turbo"}) {
            Options cli;
            cli.tokens.resize(1024, 1U);
            cli.generate_tokens = 1;
            cli.context_tokens = 4096;
            cli.context_explicit = true;
            cli.prompt_capability = true;
            cli.product_profile_inputs.max_prompt_tokens = cli.tokens.size();  // the CLI parser's prompt regime
            cli.product_profile_requested = qwen::profile::parse(tier);
            cli.product_profile = resolve_request_product_profile(cli, cli.tokens.size());
            const auto without =resolve_effective_config({cli, {}, false}, q4, info, file, "other-content", caps, memory);
            cli.product_profile_inputs.cli.emplace_back("moe_kquant_bf16_activation", "1");
            // gate v2 pending: the shared explicit admission refuses the candidate without --allow-pending (and under
            // EXACT at all) before the route reads it.
            bool refused = false;
            try { (void)resolve_request_product_profile(cli, cli.tokens.size()); }
            catch (const std::invalid_argument&) { refused = true; }
            expect(refused, "compact activation is refused without --allow-pending while its gate is pending");
            if (tier == "exact") continue;
            cli.product_profile_inputs.allow_pending = true;
            cli.product_profile = resolve_request_product_profile(cli, cli.tokens.size());
            auto server = cli;
            server.tokens.clear();
            server.http_serve = true;
            const Environment pending{{"STRIX_QWEN_PROFILE_ALLOW_PENDING", "1"}};
            const auto command = resolve_effective_config({cli, pending, false}, q4, info, file, "other-content", caps, memory);
            const auto served = resolve_effective_config({server, pending, false}, q4, info, file, "other-content", caps, memory);
            const auto base = numerical_profile_pair(without.options);
            const auto pair = numerical_profile_pair(command.options);
            constexpr auto activation = kFastPrefillMoeKQuantBf16Activation;
            const bool enabled = tier == "turbo";
            expect(!(base.fast_components & activation) && ((pair.fast_components & activation) != 0U) == enabled &&
                numerical_profile_pair_admitted(pair) && pair == numerical_profile_pair(served.options) &&
                (numerical_profile_pair_identity(pair) != numerical_profile_pair_identity(base)) == enabled &&
                !qwen_lever::prompt_moe_wmma_request_withdrawn(served.options.prompt_moe_wmma_auto_selected, cli.tokens.size()),
                "compact activation is explicit TURBO with a common CLI/server prompt identity");
            {   // Value 2: the DA16 form rides the activation bit and carries its own prompt identity.
                auto da16 = cli;
                da16.product_profile_inputs.cli.pop_back();
                da16.product_profile_inputs.cli.emplace_back("moe_kquant_bf16_activation", "2");
                da16.product_profile = resolve_request_product_profile(da16, da16.tokens.size());
                const auto resolved = resolve_effective_config({da16, pending, false}, q4, info, file, "other-content", caps, memory);
                const auto pair2 = numerical_profile_pair(resolved.options);
                constexpr auto both = activation | kFastPrefillMoeKQuantBf16ActivationDa16;
                expect(((pair2.fast_components & both) == both) == enabled && (enabled || !(pair2.fast_components & both)) &&
                    numerical_profile_pair_admitted(pair2) &&
                    (numerical_profile_pair_identity(pair2) != numerical_profile_pair_identity(pair)) == enabled &&
                    (numerical_profile_pair_identity(pair2) != numerical_profile_pair_identity(base)) == enabled,
                    "compact activation value 2 selects the DA16 form with its own prompt identity");
            }
            cli.prompt_moe_wmma_request = false;
            const auto disabled = resolve_effective_config({cli, pending, false}, q4, info, file, "other-content", caps, memory);
            expect(!(numerical_profile_pair(disabled.options).fast_components & activation),
                "an explicit envelope off suppresses compact activation");
        }

        gguf::FileInfo h32_info;
        auto h32_file = file;
        for (auto& tensor : h32_file.tensors) {
            if (tensor.role != TensorRole::moe_expert) continue;
            tensor.ggml_type = moe_core::h32::gguf_type;
            tensor.byte_size = tensor.dimensions[0] / 32U * 18U * tensor.dimensions[1] * tensor.dimensions[2];
            h32_info.tensors.push_back({tensor.name, tensor.dimensions, tensor.ggml_type});
        }
        h32_file.layout_identity = model_manifest_layout_identity(h32_file);

        // The compiler marks a native H32 union but does not allocate the block-GEMV scratch.
        CompiledKnownPrefixPrefill plan;
        plan.logical_rows = 1024U;
        plan.tile8.routed_expert_union_steps = static_cast<std::uint32_t>(q4.hidden_layers);
        plan.tile8.h32_routed_union = true;
        const auto dispatch = [&](const Options& options) {
            return known_prefill_moe_rows(plan, true, false, false,
                (capability_prompt_components(options) & kFastPrefillMoeKQuant) != 0U);
        };
        for (const std::string_view tier : {"exact", "fast", "turbo"}) {
            Options prompt;
            prompt.tokens.resize(plan.logical_rows, 1U);
            prompt.generate_tokens = 1U;
            prompt.context_tokens = 4096U;
            prompt.context_explicit = true;
            prompt.prompt_capability = true;
            prompt.lever_ext = qwen_lever::parse_extensions(nullptr);
            prompt.product_profile_inputs.max_prompt_tokens = prompt.tokens.size();
            prompt.product_profile_requested = qwen::profile::parse(tier);
            prompt.product_profile = resolve_request_product_profile(prompt, prompt.tokens.size());
            auto server = prompt;
            server.tokens.clear();
            server.http_serve = true;
            const auto resolve = [&](const Options& options) {
                return resolve_effective_config({options, {}, false}, q4, h32_info, h32_file, "other-content", caps, memory);
            };
            const auto cli = resolve(prompt);
            const auto served = resolve(server);
            // Default: TURBO only (H32 WMMA is ungated in FAST); FAST takes the envelope on the explicit request.
            const auto expected = tier == "turbo" ? KnownPrefillMoeRows::grouped : KnownPrefillMoeRows::tiled;
            expect(dispatch(cli.options) == expected && dispatch(served.options) == expected &&
                cli.options.known_prefix_expert_union == (tier == "turbo") &&
                served.options.known_prefix_expert_union == (tier == "turbo"),
                "native H32 CLI/HTTP selects the full prefill entry without block-GEMV scratch by default only in " +
                std::string(tier) + " == turbo");
            if (tier == "fast") {
                auto asked = prompt;
                asked.prompt_moe_wmma_request = true;
                auto asked_served = server;
                asked_served.prompt_moe_wmma_request = true;
                const auto asked_cli = resolve(asked), asked_http = resolve(asked_served);
                expect(dispatch(asked_cli.options) == KnownPrefillMoeRows::grouped &&
                    dispatch(asked_http.options) == KnownPrefillMoeRows::grouped &&
                    asked_cli.options.known_prefix_expert_union && asked_http.options.known_prefix_expert_union,
                    "FAST native H32 takes the WMMA envelope on the explicit request");
            }
            {
                // Explicit request: EXACT keeps the serial rows; FAST/TURBO take the same entry with the A8 runtime off.
                auto asked = prompt;
                asked.prompt_moe_wmma_request = true;
                auto asked_served = server;
                asked_served.prompt_moe_wmma_request = true;
                const auto explicit_expected = tier == "exact" ? KnownPrefillMoeRows::tiled : KnownPrefillMoeRows::grouped;
                expect(dispatch(resolve(asked).options) == explicit_expected &&
                    dispatch(resolve(asked_served).options) == explicit_expected,
                    "native H32 explicit WMMA request follows the tier admission for " + std::string(tier));
                auto no_a8 = caps;
                no_a8.a8_runtime = false;
                const auto without_a8 = [&](const Options& options) {
                    return resolve_effective_config({options, {}, false}, q4, h32_info, h32_file, "other-content", no_a8, memory);
                };
                if (tier != "exact")
                    expect(dispatch(without_a8(asked).options) == explicit_expected &&
                        dispatch(without_a8(asked_served).options) == explicit_expected,
                        "native H32 selects the same CLI/HTTP prefill entry when the A8 runtime is off");
            }

            prompt.prompt_moe_wmma_request = false;
            server.prefill_exact_fp16 = true;
            expect(dispatch(resolve(prompt).options) == KnownPrefillMoeRows::tiled &&
                dispatch(resolve(server).options) == KnownPrefillMoeRows::tiled,
                "explicit WMMA off and prefill master off keep native H32 on the serial rows");
        }
        expect(known_prefill_moe_rows(plan, false, false, false, true) == KnownPrefillMoeRows::tiled &&
            kquant_prompt_runtime_admitted(true, false) && !kquant_prompt_runtime_admitted(false, false),
            "native H32 needs the full entry and admits the FP16 envelope with the A8 switch off");
        plan.tile8.h32_routed_union = false;
        expect(known_prefill_moe_rows(plan, true, false, false, true) == KnownPrefillMoeRows::tiled,
            "other packs cannot use the full grouped entry without its scratch");
        plan.exact_grouped_moe.chunk_rows = 8U;
        expect(known_prefill_moe_rows(plan, true, false, false, false) == KnownPrefillMoeRows::grouped &&
            known_prefill_moe_rows(plan, true, true, false, false) == KnownPrefillMoeRows::a8_csr,
            "incumbent block-GEMV and A8 CSR retain their full entries");
        // k-a8env: the A8 envelope union takes the full-T grouped entry without the block-GEMV scratch, whatever the
        // step's WMMA admission (declined rows run the A8 row launcher there); the explicit 8-row switch and the A8
        // CSR profile keep their routes, and a plan without routed-union steps stays tiled.
        plan.exact_grouped_moe.chunk_rows = 0U;
        plan.a8_envelope_union = true;
        expect(known_prefill_moe_rows(plan, true, false, false, true) == KnownPrefillMoeRows::grouped &&
            known_prefill_moe_rows(plan, true, false, false, false) == KnownPrefillMoeRows::grouped,
            "A8 envelope union takes the full-T grouped entry");
        // Step scope (STRIX_PROMPT_A8_ENVELOPE_MIN_ROWS): a plan whose T is below the scope keeps the full-T grouped
        // entry (its steps run the A8 row launcher) but never runs the envelope, so its identity does not name it.
        const auto saved_rows = plan.logical_rows;
        plan.a8_envelope_min_rows = q51_known_rows::a8_envelope_min_rows(1);
        plan.logical_rows = 64U;
        expect(!known_prefill_a8_envelope_runs(plan) &&
            known_prefill_moe_rows(plan, true, false, false, true) == KnownPrefillMoeRows::grouped,
            "A8 envelope scope: a 64-row plan keeps the grouped entry and runs the A8 row launcher only");
        plan.logical_rows = 72U;
        expect(known_prefill_a8_envelope_runs(plan), "A8 envelope scope: a 72-row plan runs the envelope");
        plan.a8_envelope_min_rows = 0U;
        plan.logical_rows = 16U;
        expect(known_prefill_a8_envelope_runs(plan), "A8 envelope scope off: every plan runs the envelope");
        plan.a8_envelope_union = false;
        expect(!known_prefill_a8_envelope_runs(plan), "no A8 envelope union, no envelope");
        plan.a8_envelope_union = true;
        plan.logical_rows = saved_rows;
        expect(known_prefill_moe_rows(plan, false, false, false, true) == KnownPrefillMoeRows::tiled &&
            known_prefill_moe_rows(plan, true, true, false, true) == KnownPrefillMoeRows::a8_csr,
            "STRIX_PREFILL_FULL_MOE=0 and the A8 CSR profile keep their routes");
        plan.tile8.routed_expert_union_steps = 0U;
        expect(known_prefill_moe_rows(plan, true, false, false, true) == KnownPrefillMoeRows::tiled,
            "no routed-union step, no grouped entry");
    }

    // 6. CLI, server and scorer admit FP16 by default in TURBO and on the explicit switch in FAST; the HC fold only on its switch.
    {
        constexpr std::uint64_t gib = 1ULL << 30U;
        PrefillMemory memory;
        memory.total = memory.available = memory.gtt_limit = 120U * gib;
        memory.gtt_used = 0;
        memory.estimate = [](const Options&) {
            PrefillRequirements r;
            r.workspace = r.metadata = 1U << 20U;
            return r;
        };
        const gguf::FileInfo info;
        const auto file = prompt_manifest_hc(q4);  // HC fold / HC INT8 need the typed HC chain
        const PrefillCapabilities caps{true, true, true};
        constexpr std::uint32_t dense = strix::kFastPrefillCapGdn | strix::kFastPrefillCapQsa | strix::kFastPrefillCapShared;
        for (const std::string_view tier : {"exact", "fast", "turbo"}) {
            for (const std::optional<bool> request : {std::optional<bool>{}, std::optional<bool>{true}, std::optional<bool>{false}})
            for (const bool bf16 : {false, true})
            for (const bool hc_down_i8 : {false, true}) for (const bool fold : {false, true}) {
                Options prompt;
                prompt.tokens.resize(1024, 1U);
                prompt.generate_tokens = 1;
                prompt.context_tokens = 4096;
                prompt.context_explicit = true;
                prompt.prompt_capability = true;
                prompt.capability_prompt_f16_request = request;
                prompt.capability_prompt_q8_bf16_request = bf16;
                prompt.capability_prompt_hc_down_i8_request = hc_down_i8;
                prompt.capability_prompt_hc_inject_norm_request = fold;
                prompt.product_profile_requested = qwen::profile::parse(tier);
                prompt.product_profile = resolve_request_product_profile(prompt, prompt.tokens.size());
                // This file has no FAST gate v2 prompt receipt: an explicit FP16 prompt on FAST is an unqualified
                // candidate, refused without the shared pending admission and run under it (k-mrbuild7 class b).
                if (tier == "fast" && request == true) {
                    bool refused = false;
                    try { (void)resolve_effective_config({prompt, {}, false}, q4, info, file, "other-content", caps, memory); }
                    catch (const std::invalid_argument&) { refused = true; }
                    expect(refused, "explicit FP16 prompt on FAST without its gate receipt needs pending admission");
                }
                prompt.product_profile_inputs.allow_pending = true;
                Options server = prompt;
                server.tokens.clear();
                server.http_serve = true;
                Options score = prompt;
                score.teacher_forced_score = score.teacher_prompt_route = true;
                const auto cli = resolve_effective_config({prompt, {}, false}, q4, info, file, "other-content", caps, memory);
                const auto served = resolve_effective_config({server, {}, false}, q4, info, file, "other-content", caps, memory);
                const auto scored = resolve_effective_config({score, {}, false}, q4, info, file, "other-content", caps, memory);
                const bool bf16_on = tier != "exact" && bf16 && request.value_or(true);
                const bool on = tier != "exact" && (request.value_or(tier == "turbo") || bf16_on);
                const bool hc_family = on || (tier != "exact" && request.value_or(true) && (hc_down_i8 || fold));
                const bool fold_on = hc_family && fold;
                const auto what = std::string(tier) + " request " + (request ? (*request ? "1" : "0") : "unset");
                expect(cli.admitted && cli.options.automatic_prefill, "capability prompt admitted: " + what + " " + cli.reason);
                expect((cli.options.capability_prompt_f16 & dense) == (on ? dense : 0U) &&
                    ((cli.options.capability_prompt_f16 & kFastPrefillCapHc) != 0U) == hc_family &&
                    served.options.capability_prompt_f16 == cli.options.capability_prompt_f16 &&
                    scored.options.capability_prompt_f16 == cli.options.capability_prompt_f16,
                    "FP16 families follow the tier rule on every entry point: " + what);
                const auto pair = numerical_profile_pair(cli.options);
                auto f16_pair = pair;
                f16_pair.fast_components &= ~kFastPrefillCapQ8Bf16;
                auto no_fold = pair;
                no_fold.fast_components &= ~kFastPrefillCapHcInjectNorm;
                auto no_hc = pair;
                no_hc.fast_components &= ~kFastPrefillCapHc;
                expect(((pair.fast_components & kFastPrefillCapHcInjectNorm) != 0U) == fold_on &&
                    (numerical_profile_pair_identity(pair) != numerical_profile_pair_identity(no_fold)) == fold_on &&
                    (!fold_on || !numerical_profile_pair_admitted(no_hc)),
                    "HC fold requires admitted HC and has its own identity: " + what + " (" + cli.options.capability_prompt_f16_receipt + ")");
                if (fold) {
                    const auto& receipt = cli.options.capability_prompt_f16_receipt;
                    expect(receipt.find(fold_on ? "hc_inject_norm=launcher-gated" : "hc_inject_norm=declined") != std::string::npos,
                        "HC fold receipt reports admission or decline: " + what);
                }
                if (fold_on) {
                    auto master = prompt;
                    master.prefill_exact_fp16 = true;
                    const auto off = resolve_effective_config({master, {}, false}, q4, info, file, "other-content", caps, memory);
                    expect(off.options.capability_prompt_f16 == 0U &&
                        off.options.capability_prompt_f16_receipt.find("hc_inject_norm=declined:master-off") != std::string::npos,
                        "master off declines the capability WMMA settings and HC schedule: " + what);
                }
                expect(numerical_profile_pair_admitted(pair) &&
                    ((pair.fast_components & kFastPrefillCapQ8Bf16) != 0U) == bf16_on &&
                    (numerical_profile_pair_identity(pair) != numerical_profile_pair_identity(f16_pair)) == bf16_on,
                    "Q8 operand admission and cache identity: " + what);
                const bool hc_on = hc_down_i8 && hc_family;
                auto hc_incumbent = pair;
                hc_incumbent.fast_components &= ~kFastPrefillCapHcDownI8;
                expect(((pair.fast_components & kFastPrefillCapHcDownI8) != 0U) == hc_on &&
                    numerical_profile_pair_identity(pair) == numerical_profile_pair_identity(numerical_profile_pair(served.options)) &&
                    numerical_profile_pair_identity(pair) == numerical_profile_pair_identity(numerical_profile_pair(scored.options)) &&
                    (numerical_profile_pair_identity(pair) != numerical_profile_pair_identity(hc_incumbent)) == hc_on,
                    "HC INT8 tier, incumbent identity and CLI/server/teacher parity: " + what + " (" + cli.options.capability_prompt_f16_receipt + ")");
                if (hc_down_i8) {
                    auto master = prompt;
                    master.prefill_exact_fp16 = true;
                    const auto off = resolve_effective_config({master, {}, false}, q4, info, file, "other-content", caps, memory);
                    expect((off.options.capability_prompt_f16 & kFastPrefillCapHcDownI8) == 0U,
                        "master off restores incumbent HC down: " + what);
                    auto orphan = pair;
                    orphan.fast_components = kFastPrefillCapHcDownI8;
                    expect(!numerical_profile_pair_admitted(orphan), "HC INT8 requires HC WMMA family");
                }
                if (bf16_on) {
                    expect(cli.options.capability_prompt_f16_receipt.find("q8_operand=bf16-code-k32-v1") != std::string::npos,
                        "candidate identity in the route receipt: " + what);
                    auto master = prompt;
                    master.prefill_exact_fp16 = true;
                    const auto off = resolve_effective_config({master, {}, false}, q4, info, file, "other-content", caps, memory);
                    expect((off.options.capability_prompt_f16 & kFastPrefillCapQ8Bf16) == 0U,
                        "master off restores the incumbent operand: " + what);
                }
                // An HC lever request admits the HC family alone: prompt arithmetic with its own identity.
                // TURBO also selects the FP16 eight-head attend by default (prompt_qsa_eight_heads_auto): prompt arithmetic.
                const bool eight_default = tier == "turbo";
                expect(cli.options.prompt_qsa_eight_heads == eight_default && served.options.prompt_qsa_eight_heads == eight_default,
                    "eight-head QSA follows the tier default on CLI and server: " + what);
                const bool arith = on || hc_family || eight_default;
                expect(cli.arithmetic_fallback == (arith ? "" : "capability-exact-prompt") &&
                    cli.options.numerical_profile == DecodeNumericalProfile::exact_v5 && !cli.options.prefill_numerical_profile,
                    "route arithmetic receipt and unsplit decode profile: " + what + " fallback '" + cli.arithmetic_fallback + "'");
                expect(numerical_profile_pair_identity(numerical_profile_pair(cli.options)) ==
                        numerical_profile_pair_identity(numerical_profile_pair(served.options)) &&
                    (numerical_profile_pair_identity(numerical_profile_pair(cli.options)) ==
                        strix::numerical_profile_identity(DecodeNumericalProfile::exact_v5)) == !arith,
                    "numerical identity: unchanged when off, own identity when on: " + what);
                expect(on ? cli.options.capability_prompt_f16_receipt.starts_with("prompt_f16=") &&
                        cli.organization.prompt_capability_receipt.find("gdn_in=engaged") != std::string::npos :
                    cli.options.capability_prompt_f16_receipt.find("engaged") == std::string::npos,
                    "receipt names the engaged families: " + what + " '" + cli.organization.prompt_capability_receipt + "'");
            }
        }
        // 7. STRIX_PREFILL_TAIL_MASK32 (tail-mask32-v1): TURBO only, the same on the CLI, server and scorer routes, its
        // own identity; FAST / EXACT decline by tier, the FP16 master declines it, and without the request nothing moves.
        // Its qualification is pending: it needs the shared pending admission (--allow-pending) as well.
        for (const std::string_view tier : {"exact", "fast", "turbo"})
            for (const bool master : {false, true})
            for (const bool pending : {true, false}) {
                Options prompt;
                prompt.product_profile_inputs.allow_pending = pending;
                prompt.tokens.resize(1024, 1U);
                prompt.generate_tokens = 1;
                prompt.context_tokens = 4096;
                prompt.context_explicit = true;
                prompt.prompt_capability = true;
                prompt.prefill_exact_fp16 = master;
                prompt.product_profile_requested = qwen::profile::parse(tier);
                prompt.product_profile = resolve_request_product_profile(prompt, prompt.tokens.size());
                Options requested = prompt;
                requested.capability_prompt_tail_mask32_request = true;
                Options server = requested;
                server.tokens.clear();
                server.http_serve = true;
                Options score = requested;
                score.teacher_forced_score = score.teacher_prompt_route = true;
                const auto base = resolve_effective_config({prompt, {}, false}, q4, info, file, "other-content", caps, memory);
                const auto cli = resolve_effective_config({requested, {}, false}, q4, info, file, "other-content", caps, memory);
                const auto served = resolve_effective_config({server, {}, false}, q4, info, file, "other-content", caps, memory);
                const auto scored = resolve_effective_config({score, {}, false}, q4, info, file, "other-content", caps, memory);
                const bool on = tier == "turbo" && !master && pending && (base.options.capability_prompt_f16 & dense) != 0U;
                const auto what = std::string(tier) + (master ? " master" : "") + (pending ? "" : " no-pending");
                expect(((cli.options.capability_prompt_f16 & kFastPrefillCapTailMask32) != 0U) == on &&
                        served.options.capability_prompt_f16 == cli.options.capability_prompt_f16 &&
                        scored.options.capability_prompt_f16 == cli.options.capability_prompt_f16,
                    "masked tail admission is the same on every entry point: " + what);
                expect((cli.options.capability_prompt_f16 & ~kFastPrefillCapTailMask32) == base.options.capability_prompt_f16 &&
                        (base.options.capability_prompt_f16 & kFastPrefillCapTailMask32) == 0U,
                    "the tail request changes only its own bit; unrequested it stays off: " + what);
                const auto receipt = cli.options.capability_prompt_f16_receipt;
                expect(receipt.find(on ? "prompt_tail=tail-mask32-v1" : "prompt_tail=declined") != std::string::npos,
                    "tail receipt: " + what + " '" + receipt + "'");
                const auto pair = numerical_profile_pair(cli.options);
                expect(numerical_profile_pair_admitted(pair) &&
                        (numerical_profile_pair_identity(pair) != numerical_profile_pair_identity(numerical_profile_pair(base.options))) == on &&
                        numerical_profile_pair_identity(pair) == numerical_profile_pair_identity(numerical_profile_pair(served.options)),
                    "masked tail cache identity: " + what);
            }
    }

    check_hc_down_i8();
    check_q8_operand_error();
    // 7. Cold first prompt dispatch on the capability route: eager code loading and the startup first-block admission
    // are the incumbent defaults on every tier (no explicit switch needed), each OFF control declines only its own item
    // and keeps the route arithmetic, and the CLI startup admission rule (qpf2k::startup_first_block_decline) takes the
    // capability owner once, before the request, or names why the admission stays in the first block.
    {
        constexpr std::uint64_t gib = 1ULL << 30U;
        PrefillMemory memory;
        memory.total = memory.available = memory.gtt_limit = 120U * gib;
        memory.gtt_used = 0;
        memory.estimate = [](const Options&) {
            PrefillRequirements r;
            r.workspace = r.metadata = 1U << 20U;
            return r;
        };
        const gguf::FileInfo info;
        const auto file = prompt_manifest(q4);
        const PrefillCapabilities caps{true, true, true};
        for (const std::string_view tier : {"exact", "fast", "turbo"}) {
            Options prompt;
            prompt.tokens.resize(1024, 1U);
            prompt.generate_tokens = 1;
            prompt.context_tokens = 4096;
            prompt.context_explicit = true;
            prompt.prompt_capability = true;
            prompt.product_profile_requested = qwen::profile::parse(tier);
            prompt.product_profile = resolve_request_product_profile(prompt, prompt.tokens.size());
            const auto resolve = [&](Environment env) {
                return resolve_effective_config({prompt, std::move(env), false}, q4, info, file, "other-content", caps, memory);
            };
            const auto on = resolve({});
            const auto what = std::string(tier);
            expect(on.admitted && on.options.automatic_prefill && on.options.known_prefix_prefill_rows != 0U,
                "cold start: capability prompt admitted: " + what + " " + on.reason);
            const auto deferred = on.environment.find("HIP_ENABLE_DEFERRED_LOADING");
            expect(on.options.eager_code_load && on.options.early_setup &&
                deferred != on.environment.end() && deferred->second == "0",
                "cold start: eager code loading and startup admission are the capability route defaults: " + what);
            for (const char* name : {"STRIX_EAGER_CODE_LOAD", "STRIX_QPF2K_EARLY_SETUP"}) {
                const auto off = resolve({{name, "0"}});
                const bool code = std::string_view(name) == "STRIX_EAGER_CODE_LOAD";
                expect(off.admitted && off.options.eager_code_load == !code && off.options.early_setup == code &&
                    off.environment.contains("HIP_ENABLE_DEFERRED_LOADING") == !code,
                    "cold start: " + std::string(name) + "=0 declines only its own item: " + what);
                expect(off.options.capability_prompt_f16 == on.options.capability_prompt_f16 &&
                    off.prefill_option_mask == on.prefill_option_mask &&
                    numerical_profile_pair_identity(numerical_profile_pair(off.options)) ==
                        numerical_profile_pair_identity(numerical_profile_pair(on.options)) &&
                    off.arithmetic_fallback == on.arithmetic_fallback,
                    "cold start: " + std::string(name) + "=0 keeps the route arithmetic: " + what);
            }
            // The CLI startup admission rule on this owner (tile = the resolved primary tile).
            const std::uint64_t tile = on.options.known_prefix_prefill_rows;
            qpf2k::StartupFirstBlockRequest cli{.early_setup = on.options.early_setup, .tiled_owner = true,
                .request_timing = true, .prompt_rows = tile, .tile_rows = tile};
            expect(qpf2k::startup_first_block_decline(cli).empty(), "cold start: CLI capability owner admitted at startup: " + what);
            const auto declined = [&](auto change, std::string_view reason) {
                auto r = cli;
                change(r);
                expect(qpf2k::startup_first_block_decline(r) == reason,
                    "cold start: decline '" + std::string(reason) + "': " + what);
            };
            declined([](auto& r) { r.early_setup = false; }, "early-setup-off");
            declined([](auto& r) { r.tiled_owner = false; }, "no-tiled-owner");
            declined([](auto& r) { r.mtp = true; }, "mtp");
            declined([](auto& r) { r.http_serve = true; }, "http-serve");
            declined([](auto& r) { r.session_cache = true; }, "session-cache");
            declined([](auto& r) { r.prefix_state = true; }, "prefix-state");
            declined([](auto& r) { r.rtx_state = true; }, "rtx-state");
            declined([&](auto& r) { r.prompt_rows = tile - 1U; }, "prompt-shorter-than-tile");
            declined([](auto& r) { r.next_position = 1U; }, "session-not-at-start");
            declined([](auto& r) { r.request_timing = false; }, "untimed-request");
        }
        // Prepared once per owner: a startup construction admits one full tile and leaves the live session untouched;
        // request-time construction, a started session or the OFF control fall back to the in-block admission.
        struct Session { std::uint64_t next_position = 0; bool copy = false; };
        struct Owner {
            int prepared = 0;
            bool prepare_prefill_geometry(const Session& s) { ++prepared; expect(s.copy, "cold start: admission runs on the copy"); return true; }
        };
        Owner owner;
        Session live;
        const auto handoff = [](Session& s) { s.copy = true; };
        expect(qpf2k::prepare_first_block_admission(true, qpf2k::PrefillConstruction::startup, owner, live, handoff) &&
            owner.prepared == 1 && !live.copy && live.next_position == 0U, "cold start: startup admission once, live session intact");
        expect(!qpf2k::prepare_first_block_admission(false, qpf2k::PrefillConstruction::startup, owner, live, handoff) &&
            !qpf2k::prepare_first_block_admission(true, qpf2k::PrefillConstruction::on_demand, owner, live, handoff) &&
            owner.prepared == 1, "cold start: OFF control and request-time construction fall back");
        live.next_position = 8U;
        expect(!qpf2k::prepare_first_block_admission(true, qpf2k::PrefillConstruction::startup, owner, live, handoff) &&
            owner.prepared == 1, "cold start: a started session falls back");
    }

    if (failures) { std::cerr << failures << " failure(s)\n"; return 1; }
    std::cout << "qwen prompt capability tests passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "FAIL: exception " << e.what() << "\n";
    return 1;
}
