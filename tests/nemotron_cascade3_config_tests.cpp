// Host contract tests for the nemotron_cascade3 family:
//   - Bound defaults from models/nemotron-labs-cascade-3-30b-a3b.toml
//   - hybrid_override_pattern parser (23 Mamba-2 + 23 MoE + 6 Attention) and negative cases
//   - strix::state::Decl state plan (23x FP32 2 MiB SSM + 23x conv1d ring + 6x NoPE GQA KV, Rollback::replay)
//   - Synthetic GGUF validation & family registration
//   - Canonical HF <-> GGUF tensor-name adapter and weight admission (src/weight/adapters/nemotron_h.cpp)
//   - Serve policy constants

#include "strix/model_family_registry.hpp"
#include "strix/nemotron_cascade3/config.hpp"
#include "strix/nemotron_cascade3/serve_policy.hpp"
#include "strix/nemotron_cascade3/state_plan.hpp"
#include "strix/weight/admission.hpp"
#include "strix/weight/nemotron_h_adapter.hpp"

#include <cstdint>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int checks = 0;
int failures = 0;

void expect(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        ++failures;
        std::cerr << "FAIL: " << what << '\n';
    }
}

template <class F>
bool throws_invalid(F&& f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

using namespace strix;
using namespace strix::nemotron_cascade3;

struct GgufWriter {
    std::string bytes;
    template <class T>
    void put(T v) {
        bytes.append(reinterpret_cast<const char*>(&v), sizeof(T));
    }
    void str(const std::string& s) {
        put<std::uint64_t>(s.size());
        bytes += s;
    }
};

struct TinyGgufOpts {
    std::string arch = "nemotron_h_moe";
    std::string pattern = "ME*M";
    std::uint32_t kv_heads = 2;
    std::string drop_tensor;
    bool bad_shape = false;
    bool bad_type = false;
};

std::string build_tiny_gguf(const TinyGgufOpts& opts) {
    Config c;
    c.layers = 4;
    c.hidden = 32;
    c.vocab = 64;
    c.context = 2048;
    c.rms_eps = 1e-5f;
    c.hybrid_override_pattern = "ME*M";
    c.mamba_num_heads = 4;
    c.mamba_head_dim = 8;
    c.ssm_state_size = 8;
    c.n_groups = 2;
    c.conv_kernel = 4;
    c.conv_bias = true;
    c.norm_before_gate = false;
    c.chunk_size = 4;
    c.n_routed_experts = 8;
    c.num_experts_per_tok = 2;
    c.n_shared_experts = 1;
    c.moe_intermediate_size = 16;
    c.shared_intermediate_size = 32;
    c.n_group = 1;
    c.topk_group = 1;
    c.norm_topk_prob = true;
    c.routed_scaling_factor = 2.5f;
    c.num_attention_heads = 4;
    c.num_key_value_heads = 2;
    c.head_dim = 16;
    c.rotary_dim = 0;

    auto plan = expected_tensors(c);
    std::vector<TensorSpec> tensors;
    for (auto& t : plan) {
        if (t.name == opts.drop_tensor) continue;
        if (opts.bad_shape && t.name == "blk.0.ssm_in.weight") t.dimensions[1] += 1;
        tensors.push_back(t);
    }

    const std::string p = opts.arch + ".";
    const std::vector<std::pair<std::string, std::uint32_t>> u32s = {
        {p + "block_count", c.layers},
        {p + "context_length", c.context},
        {p + "embedding_length", c.hidden},
        {p + "ssm.conv_kernel", c.conv_kernel},
        {p + "ssm.state_size", c.ssm_state_size},
        {p + "ssm.group_count", c.n_groups},
        {p + "ssm.time_step_rank", c.mamba_num_heads},
        {p + "ssm.inner_size", c.mamba_d_inner()},
        {p + "ssm.chunk_size", c.chunk_size},
        {p + "expert_count", c.n_routed_experts},
        {p + "expert_used_count", c.num_experts_per_tok},
        {p + "expert_feed_forward_length", c.moe_intermediate_size},
        {p + "expert_shared_count", c.n_shared_experts},
        {p + "expert_shared_feed_forward_length", c.shared_intermediate_size},
        {p + "attention.head_count", c.num_attention_heads},
        {p + "attention.head_count_kv", opts.kv_heads},
        {p + "attention.key_length", c.head_dim},
        {p + "attention.value_length", c.head_dim},
    };

    GgufWriter w;
    w.bytes = "GGUF";
    w.put<std::uint32_t>(3);
    w.put<std::uint64_t>(tensors.size());
    w.put<std::uint64_t>(u32s.size() + 4);

    w.str("general.architecture");
    w.put<std::uint32_t>(8);
    w.str(opts.arch);

    w.str(p + "hybrid_override_pattern");
    w.put<std::uint32_t>(8);
    w.str(opts.pattern);

    for (const auto& [k, v] : u32s) {
        w.str(k);
        w.put<std::uint32_t>(4);
        w.put<std::uint32_t>(v);
    }

    w.str(p + "attention.layer_norm_rms_epsilon");
    w.put<std::uint32_t>(6);
    w.put<float>(c.rms_eps);

    w.str(p + "expert_weights_scale");
    w.put<std::uint32_t>(6);
    w.put<float>(c.routed_scaling_factor);

    std::uint64_t offset = 0;
    for (const auto& t : tensors) {
        std::uint64_t elems = 1;
        for (const auto d : t.dimensions) elems *= d;
        const bool is_aux = !t.matrix;
        const std::uint32_t ggml_type = (opts.bad_type && t.name == "blk.0.ssm_a") ? 1U : (is_aux ? 0U : 30U);
        const std::uint64_t nbytes = elems * (ggml_type == 0U ? 4ULL : 2ULL);
        w.str(t.name);
        w.put<std::uint32_t>(static_cast<std::uint32_t>(t.dimensions.size()));
        for (const auto d : t.dimensions) w.put<std::uint64_t>(d);
        w.put<std::uint32_t>(ggml_type);
        w.put<std::uint64_t>(offset);
        offset += (nbytes + 31ULL) / 32ULL * 32ULL;
    }
    w.bytes.append((32 - w.bytes.size() % 32) % 32, '\0');
    w.bytes.append(offset, '\0');
    return w.bytes;
}

gguf::FileInfo parse_gguf(const std::string& bytes) {
    std::istringstream in(bytes);
    return gguf::read(in, bytes.size());
}

void test_defaults_and_pattern() {
    const Config c{};
    validate_config(c);

    // Exact Cascade-3 30B-A3B geometry checks
    expect(c.hidden == 2688U && c.layers == 52U && c.vocab == 131072U && c.context == 1048576U, "backbone dims");
    expect(c.rms_eps == 1e-5f && !c.tie_word_embeddings, "norm eps and untied embeddings");
    expect(c.mamba_num_heads == 64U && c.mamba_head_dim == 64U && c.mamba_d_inner() == 4096U, "mamba heads/inner");
    expect(c.ssm_state_size == 128U && c.n_groups == 8U && c.mamba_group_size() == 512U, "mamba state/groups");
    expect(c.conv_kernel == 4U && c.conv_bias && !c.norm_before_gate && c.chunk_size == 128U && c.mamba_ssm_cache_f32,
           "mamba conv/norm/chunk/dtype");
    expect(c.mamba_conv_channels() == 6144U && c.mamba_in_proj_width() == 10304U, "mamba conv/in_proj widths");
    expect(c.mamba_ssm_state_bytes() == 2ULL * 1024ULL * 1024ULL, "mamba SSM state is exact 2.0 MiB/layer");
    expect(c.n_routed_experts == 128U && c.num_experts_per_tok == 6U && c.n_shared_experts == 1U, "moe expert counts");
    expect(c.moe_intermediate_size == 1856U && c.shared_intermediate_size == 3712U, "moe intermediates");
    expect(c.norm_topk_prob && c.routed_scaling_factor == 2.5f && c.n_group == 1U && c.topk_group == 1U, "moe router");
    expect(c.num_attention_heads == 32U && c.num_key_value_heads == 2U && c.head_dim == 128U &&
               c.attn_gqa_group() == 16U && c.rotary_dim == 0U && !c.qk_norm && !c.attention_output_gate,
           "nope gqa attention");

    const auto pat = c.pattern();
    expect(pat.layer_count() == 52U, "pattern has 52 layers");
    expect(pat.mamba_count() == 23U, "23 Mamba-2 layers");
    expect(pat.moe_count() == 23U, "23 MoE layers");
    expect(pat.attention_count() == 6U, "6 Attention layers");
    const std::vector<std::uint32_t> expected_attn = {5U, 12U, 19U, 26U, 33U, 42U};
    expect(pat.attention_layers == expected_attn, "attention layer indices match pattern");
    expect(c.kind(0) == LayerKind::mamba2 && c.kind(1) == LayerKind::moe && c.kind(5) == LayerKind::attention &&
               c.kind(51) == LayerKind::moe,
           "spot-checked layer kinds");

    // Negative pattern cases
    expect(throws_invalid([] { (void)parse_hybrid_pattern(""); }), "empty pattern rejected");
    expect(throws_invalid([] { (void)parse_hybrid_pattern("MEM", 4); }), "wrong length rejected");
    expect(throws_invalid([] { (void)parse_hybrid_pattern("MEM-"); }), "unsupported '-' char rejected");
    expect(throws_invalid([] { (void)parse_hybrid_pattern("MEX"); }), "unsupported 'X' char rejected");
}

void test_state_plan() {
    const Config c{};
    const StatePlanOptions opts{.kv_dtype = state::Dtype::bf16, .max_pending = 6U, .ssm_checkpoint_interval = 0U};
    const auto plan = build_state_layout(c, 4096U, 2U, opts);
    const auto summary = summarize_state_layout(plan);

    expect(summary.mamba_ssm_instances == 23U, "23 mamba_ssm state instances");
    expect(summary.mamba_conv_instances == 23U, "23 mamba_conv state instances");
    expect(summary.attn_kv_instances == 6U, "6 attn_kv state instances");
    expect(plan.instances.size() == 52U, "52 total state instances (0 for 23 MoE layers)");
    expect(summary.mamba_ssm_bytes_per_layer == 2ULL * 1024ULL * 1024ULL, "SSM master bytes == 2.0 MiB/layer");
    expect(summary.total_committed_mamba_ssm_bytes == 23ULL * 2ULL * 1024ULL * 1024ULL,
           "committed SSM total == 46.0 MiB");
    expect(summary.mamba_conv_bytes_per_layer == 6144ULL * 4ULL * 4ULL, "conv1d ring bytes == 96 KiB/layer");
    expect(summary.kv_bytes_per_token_all_layers == 6ULL * 2ULL * 2ULL * 128ULL * 2ULL,
           "6x NoPE GQA BF16 KV == 6144 B/token");

    for (const auto& inst : plan.instances) {
        if (inst.declaration == 0U) {
            expect(inst.rollback == state::Rollback::replay && inst.rows == 3U &&
                       inst.replay_input_bytes == c.mamba_ssm_replay_input_bytes(),
                   "mamba_ssm replay workspace");
        } else if (inst.declaration == 1U) {
            expect(inst.rollback == state::Rollback::replay && inst.rows == 3U &&
                       inst.replay_input_bytes == c.mamba_conv_replay_input_bytes(),
                   "mamba_conv replay workspace");
        } else if (inst.declaration == 2U) {
            expect(inst.rollback == state::Rollback::rewind && inst.rows == 4096U, "attn_kv rewind workspace");
        }
    }

    // Periodic checkpointing variant (every 2 pending rows with max_pending=6 -> 3 + 3 = 6 working images).
    const auto ckpt_plan = build_state_layout(
        c, 4096U, 1U, {.kv_dtype = state::Dtype::bf16, .max_pending = 6U, .ssm_checkpoint_interval = 2U});
    expect(ckpt_plan.instances[0].rows == 6U && ckpt_plan.instances[0].checkpoint_interval == 2U,
           "periodic replay checkpoints allocate 3 + max_pending/interval rows");
}

void test_gguf_and_family_registry() {
    const auto good = parse_gguf(build_tiny_gguf({}));
    const auto c = config_from_gguf(good);
    expect(c.layers == 4U && c.hidden == 32U && c.vocab == 64U && c.hybrid_override_pattern == "ME*M",
           "parsed tiny GGUF config");
    expect(required_tensor_names(c).size() == good.tensors.size(), "expected tensors cover GGUF exactly");

    register_family();
    register_family();  // idempotent
    const auto* fam_hf = find_model_family("nemotron_h");
    const auto* fam_gguf = find_model_family("nemotron_h_moe");
    expect(fam_hf != nullptr && fam_hf == fam_gguf && fam_hf->name == kFamilyName,
           "family registered under both nemotron_h and nemotron_h_moe");
    if (fam_gguf) {
        fam_gguf->validate(good);
        expect(fam_gguf->describe(good).find("nemotron_cascade3") != std::string::npos, "describe text");
    }

    // Also accept general.architecture = "nemotron_h".
    TinyGgufOpts hf_arch;
    hf_arch.arch = "nemotron_h";
    if (fam_hf) fam_hf->validate(parse_gguf(build_tiny_gguf(hf_arch)));

    // Negative cases
    TinyGgufOpts bad;
    bad.drop_tensor = "blk.0.ssm_a";
    expect(throws_invalid([&] { (void)validate(parse_gguf(build_tiny_gguf(bad))); }), "missing tensor rejected");
    bad = {};
    bad.bad_shape = true;
    expect(throws_invalid([&] { (void)validate(parse_gguf(build_tiny_gguf(bad))); }), "wrong shape rejected");
    bad = {};
    bad.bad_type = true;
    expect(throws_invalid([&] { (void)validate(parse_gguf(build_tiny_gguf(bad))); }), "wrong aux type rejected");
    bad = {};
    bad.kv_heads = 3U;
    expect(throws_invalid([&] { (void)config_from_gguf(parse_gguf(build_tiny_gguf(bad))); }),
           "kv_heads not dividing attention heads rejected");
    bad = {};
    bad.arch = "llama";
    expect(throws_invalid([&] { (void)config_from_gguf(parse_gguf(build_tiny_gguf(bad))); }),
           "wrong architecture rejected");
    bad = {};
    bad.pattern = "ME-M";
    expect(throws_invalid([&] { (void)config_from_gguf(parse_gguf(build_tiny_gguf(bad))); }),
           "invalid pattern in GGUF rejected");

    // Backend validation passes on native Cascade-3 config and rejects non-NoPE.
    Config native;
    validate_backend(native, 1024U);
    native.rotary_dim = 64U;
    expect(throws_invalid([&] { validate_backend(native, 1024U); }), "non-NoPE rotary_dim rejected by backend");
}

void test_nemotron_h_tensor_adapter() {
    using weight::NemotronHComponent;
    using weight::Role;
    using weight::canonicalize_nemotron_h_tensor;
    using weight::hf_nemotron_h_tensor_name;

    struct Case {
        const char* hf;
        const char* gguf;
        NemotronHComponent comp;
        Role role;
        std::int32_t layer;
        std::int32_t expert;
    };
    const Case cases[] = {
        {"backbone.embeddings.weight", "token_embd.weight", NemotronHComponent::embedding, Role::embedding, -1, -1},
        {"backbone.norm_f.weight", "output_norm.weight", NemotronHComponent::output_norm, Role::norm, -1, -1},
        {"lm_head.weight", "output.weight", NemotronHComponent::lm_head, Role::head, -1, -1},
        {"backbone.layers.0.norm.weight", "blk.0.attn_norm.weight", NemotronHComponent::layer_norm, Role::norm, 0, -1},
        {"backbone.layers.0.mixer.in_proj.weight", "blk.0.ssm_in.weight", NemotronHComponent::ssm_in, Role::dense_up, 0,
         -1},
        {"backbone.layers.0.mixer.conv1d.weight", "blk.0.ssm_conv1d.weight", NemotronHComponent::ssm_conv1d_weight,
         Role::auxiliary, 0, -1},
        {"backbone.layers.0.mixer.conv1d.bias", "blk.0.ssm_conv1d.bias", NemotronHComponent::ssm_conv1d_bias,
         Role::bias, 0, -1},
        {"backbone.layers.0.mixer.dt_bias", "blk.0.ssm_dt.bias", NemotronHComponent::ssm_dt_bias, Role::bias, 0, -1},
        {"backbone.layers.0.mixer.A_log", "blk.0.ssm_a", NemotronHComponent::ssm_a, Role::auxiliary, 0, -1},
        {"backbone.layers.0.mixer.D", "blk.0.ssm_d", NemotronHComponent::ssm_d, Role::auxiliary, 0, -1},
        {"backbone.layers.0.mixer.norm.weight", "blk.0.ssm_norm.weight", NemotronHComponent::ssm_norm, Role::norm, 0,
         -1},
        {"backbone.layers.0.mixer.out_proj.weight", "blk.0.ssm_out.weight", NemotronHComponent::ssm_out,
         Role::dense_down, 0, -1},
        {"backbone.layers.1.mixer.gate.weight", "blk.1.ffn_gate_inp.weight", NemotronHComponent::moe_router,
         Role::router, 1, -1},
        {"backbone.layers.1.mixer.gate.e_score_correction_bias", "blk.1.exp_probs_b.bias",
         NemotronHComponent::moe_router_bias, Role::bias, 1, -1},
        {"backbone.layers.1.mixer.shared_experts.up_proj.weight", "blk.1.ffn_up_shexp.weight",
         NemotronHComponent::moe_shared_up, Role::dense_up, 1, -1},
        {"backbone.layers.1.mixer.shared_experts.down_proj.weight", "blk.1.ffn_down_shexp.weight",
         NemotronHComponent::moe_shared_down, Role::dense_down, 1, -1},
        {"backbone.layers.5.mixer.q_proj.weight", "blk.5.attn_q.weight", NemotronHComponent::attn_q, Role::attention_q,
         5, -1},
        {"backbone.layers.5.mixer.k_proj.weight", "blk.5.attn_k.weight", NemotronHComponent::attn_k, Role::attention_k,
         5, -1},
        {"backbone.layers.5.mixer.v_proj.weight", "blk.5.attn_v.weight", NemotronHComponent::attn_v, Role::attention_v,
         5, -1},
        {"backbone.layers.5.mixer.o_proj.weight", "blk.5.attn_output.weight", NemotronHComponent::attn_o,
         Role::attention_o, 5, -1},
    };

    for (const auto& tc : cases) {
        const auto from_hf = canonicalize_nemotron_h_tensor(tc.hf);
        const auto from_gguf = canonicalize_nemotron_h_tensor(tc.gguf);
        expect(from_hf.has_value() && from_gguf.has_value(), std::string("canonicalize ") + tc.hf);
        if (from_hf && from_gguf) {
            expect(from_hf->canonical == tc.gguf && from_gguf->canonical == tc.gguf,
                   std::string("canonical match ") + tc.gguf);
            expect(from_hf->component == tc.comp && from_gguf->component == tc.comp,
                   std::string("component match ") + tc.gguf);
            expect(from_hf->role == tc.role && from_gguf->role == tc.role, std::string("role match ") + tc.gguf);
            expect(from_hf->layer == tc.layer && from_gguf->layer == tc.layer, std::string("layer match ") + tc.gguf);
            const auto rt = hf_nemotron_h_tensor_name(*from_gguf);
            expect(rt.has_value() && *rt == tc.hf, std::string("round-trip HF ") + tc.hf);
        }
    }

    // Per-expert HF names <-> stacked GGUF expert names
    const auto hf_up = canonicalize_nemotron_h_tensor("backbone.layers.51.mixer.experts.127.up_proj.weight");
    const auto hf_dn = canonicalize_nemotron_h_tensor("backbone.layers.51.mixer.experts.0.down_proj.weight");
    const auto gg_up = canonicalize_nemotron_h_tensor("blk.51.ffn_up_exps.weight");
    const auto gg_dn = canonicalize_nemotron_h_tensor("blk.51.ffn_down_exps.weight");
    expect(hf_up && hf_up->canonical == "blk.51.ffn_up_exps.weight" && hf_up->layer == 51 && hf_up->expert == 127 &&
               !hf_up->stacked_experts && hf_up->role == Role::expert_up,
           "HF expert up_proj parsed");
    expect(hf_dn && hf_dn->canonical == "blk.51.ffn_down_exps.weight" && hf_dn->layer == 51 && hf_dn->expert == 0 &&
               !hf_dn->stacked_experts && hf_dn->role == Role::expert_down,
           "HF expert down_proj parsed");
    expect(gg_up && gg_up->stacked_experts && gg_up->expert == -1 && gg_dn && gg_dn->stacked_experts,
           "GGUF stacked experts parsed");
    expect(hf_nemotron_h_tensor_name(*hf_up) == "backbone.layers.51.mixer.experts.127.up_proj.weight",
           "HF expert up round-trip");
    expect(hf_nemotron_h_tensor_name(*gg_dn, 42) == "backbone.layers.51.mixer.experts.42.down_proj.weight",
           "GGUF stacked expert override to HF name");

    // Alias blk.{L}.ffn_norm.weight maps to layer_norm
    const auto ffn_norm = canonicalize_nemotron_h_tensor("blk.1.ffn_norm.weight");
    expect(ffn_norm && ffn_norm->canonical == "blk.1.attn_norm.weight" &&
               ffn_norm->component == NemotronHComponent::layer_norm,
           "blk.1.ffn_norm.weight alias");

    // Unknown / malformed names rejected
    expect(!canonicalize_nemotron_h_tensor("backbone.layers.abc.norm.weight").has_value(), "non-numeric HF layer");
    expect(!canonicalize_nemotron_h_tensor("blk.-1.attn_q.weight").has_value(), "negative GGUF layer");
    expect(!canonicalize_nemotron_h_tensor("backbone.layers.1.mixer.experts.foo.up_proj.weight").has_value(),
           "non-numeric expert id");
    expect(!canonicalize_nemotron_h_tensor("model.layers.0.self_attn.q_proj.weight").has_value(),
           "non-NemotronHF prefix rejected");

    // Weight admission via bind_nemotron_h on synthetic HF safetensors index
    std::vector<weight::Byte> backing(4096U, weight::Byte{0});
    auto mem_src = weight::memory_source(backing, "cascade3-test");
    weight::TensorIndex idx;
    idx.container = weight::Container::safetensors;
    idx.owner = mem_src;
    auto add_raw = [&](std::uint64_t id, std::string name, std::string dtype, weight::Shape shape, std::uint64_t b) {
        weight::RawTensor rt{};
        rt.id = id;
        rt.name = std::move(name);
        rt.wire_dtype = std::move(dtype);
        rt.shape = shape;
        rt.payload = {mem_src, {0, b}};
        idx.tensors.push_back(std::move(rt));
    };
    add_raw(1, "backbone.embeddings.weight", "BF16", {{{16, 8, 0, 0}}, 2}, 16 * 8 * 2);
    add_raw(2, "backbone.layers.0.mixer.A_log", "F32", {{{4, 0, 0, 0}}, 1}, 4 * 4);
    add_raw(3, "backbone.layers.0.mixer.D", "F32", {{{4, 0, 0, 0}}, 1}, 4 * 4);
    add_raw(4, "backbone.layers.0.mixer.dt_bias", "F32", {{{4, 0, 0, 0}}, 1}, 4 * 4);
    add_raw(5, "backbone.layers.0.mixer.conv1d.bias", "F32", {{{8, 0, 0, 0}}, 1}, 8 * 4);
    add_raw(6, "backbone.layers.1.mixer.gate.weight", "F32", {{{4, 8, 0, 0}}, 2}, 4 * 8 * 4);
    add_raw(7, "backbone.layers.1.mixer.gate.e_score_correction_bias", "F32", {{{4, 0, 0, 0}}, 1}, 4 * 4);
    add_raw(8, "backbone.layers.1.mixer.experts.0.up_proj.weight", "BF16", {{{16, 8, 0, 0}}, 2}, 16 * 8 * 2);
    add_raw(9, "backbone.layers.5.mixer.q_proj.weight", "BF16", {{{16, 8, 0, 0}}, 2}, 16 * 8 * 2);
    weight::WeightMap map;
    const auto st = weight::bind_nemotron_h(idx, map);
    expect(static_cast<bool>(st), "bind_nemotron_h admitted all HF tensors: " + st.detail);
    expect(map.size() == idx.tensors.size(), "all 9 synthetic HF tensors bound");
    if (map.size() == idx.tensors.size()) {
        expect(map[0].binding.role == Role::embedding, "bound embedding role");
        expect(map[1].binding.role == Role::auxiliary, "bound A_log auxiliary role");
        expect(map[2].binding.role == Role::auxiliary, "bound D auxiliary role");
        expect(map[3].binding.role == Role::bias, "bound dt_bias role");
        expect(map[5].binding.role == Role::router, "bound mixer.gate.weight router role");
        expect(map[6].binding.role == Role::bias, "bound e_score_correction_bias role");
        expect(map[7].binding.role == Role::expert_up, "bound expert up_proj role");
        expect(map[8].binding.role == Role::attention_q, "bound attention q_proj role");
    }
}

void test_serve_policy() {
    expect(kPadTokenId == 0U && kBosTokenId == 1U && kEosTokenIds[0] == 2U && kEosTokenIds[1] == 11U,
           "Cascade-3 special token ids");
    expect(cpu_reference.turn_end == serve::TurnEnd::chatml && cuda_packed.minimum_prompt == 1U, "serve policies");
}

}  // namespace

int main() try {
    test_defaults_and_pattern();
    test_state_plan();
    test_gguf_and_family_registry();
    test_nemotron_h_tensor_adapter();
    test_serve_policy();
    std::cout << "nemotron_cascade3_config_tests: " << checks << " checks, " << failures << " failures\n";
    return failures == 0 ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr << "FAIL: unexpected exception: " << e.what() << '\n';
    return 1;
}
