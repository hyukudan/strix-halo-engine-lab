#include "strix/moe_q4k_a8_runtime.hpp"
#include "strix/q6p_registry.hpp"
#include "strix/moe_q4k_a8_contract.hpp"
#include "strix/gsq_a8_groups.hpp"
#include "strix/moe_slot_merge.hpp"
#include <array>
#include <limits>
#include <stdexcept>

namespace strix::moe_q4k_a8 {
namespace {
std::uint64_t mul(std::uint64_t a, std::uint64_t b) {
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a)
        throw std::overflow_error("Q4K A8 workspace multiplication overflow");
    return a * b;
}
std::uint64_t align256(std::uint64_t a) {
    if (a > std::numeric_limits<std::uint64_t>::max() - 255)
        throw std::overflow_error("Q4K A8 workspace alignment overflow");
    return (a + 255) & ~std::uint64_t{255};
}
std::uint64_t weight_bytes(std::uint32_t type, std::uint64_t input,
    std::uint64_t output, std::uint64_t experts) {
    std::uint64_t block = 1, bytes = 0;
    switch (type) {
    case 0: bytes = 4; break;
    case 1: case 30: bytes = 2; break;
    case 7: block = 32; bytes = 24; break;
    case 8: block = 32; bytes = 34; break;
    case 12: block = 256; bytes = 144; break;
    case 13: block = 256; bytes = 176; break;
    case 14: block = 256; bytes = 210; break;  // Q6_K
    case 20: block = 32; bytes = 18; break;
    case 23: block = 256; bytes = 136; break;
    case 18: block = 256; bytes = 98; break;    // GSQ-RCO IQ3_XXS
    case 21: block = 256; bytes = 110; break;   // GSQ-RCO IQ3_S
    case 22: block = 256; bytes = 82; break;    // GSQ-RCO IQ2_S
    case 42: block = 64; bytes = 18; break;     // GSQ-RCO Q2_0
    default: throw std::invalid_argument("Q4K A8 runtime unsupported down type");
    }
    if (input % block != 0) throw std::invalid_argument("Q4K A8 weight block width mismatch");
    return mul(mul(mul(input / block, bytes), output), experts);
}
void check_tensor(const ManifestTensor& t, std::uint64_t input,
    std::uint64_t output, std::uint64_t experts) {
    if (t.dimensions != std::vector<std::uint64_t>{input, output, experts} ||
        t.byte_size != weight_bytes(t.ggml_type, input, output, experts) ||
        t.absolute_offset % 16 != 0 ||
        t.byte_size > std::numeric_limits<std::uint64_t>::max() - t.absolute_offset)
        throw std::invalid_argument("Q4K A8 runtime tensor shape, bytes or alignment mismatch");
}
}  // namespace
RuntimeWorkspace build_runtime_workspace(std::uint64_t hidden, std::uint64_t rows,
    std::uint64_t experts, std::uint64_t top_k) {
    return build_runtime_workspace(hidden, rows, experts, top_k, false);
}
RuntimeWorkspace build_runtime_workspace(std::uint64_t hidden, std::uint64_t rows,
    std::uint64_t experts, std::uint64_t top_k, bool q51_slot_rawdots) {
    return build_runtime_workspace(hidden, rows, experts, top_k, q51_slot_rawdots, false);
}
RuntimeWorkspace build_runtime_workspace(std::uint64_t hidden, std::uint64_t rows,
    std::uint64_t experts, std::uint64_t top_k, bool q51_slot_rawdots, bool a8_down) {
    // C1 envelope (moe_q4k_a8_contract.hpp geometry presets); the multi-row forms keep max_rows / max_top_k themselves.
    if (hidden < 256 || hidden > max_hidden || hidden % 256 != 0 ||
        rows < 32 || rows > c1_max_rows || rows % 32 != 0 ||
        experts == 0 || experts > max_experts || top_k == 0 || top_k > c1_max_top_k || top_k > experts)
        throw std::invalid_argument("Q4K A8 runtime unsupported H/I/E/K geometry");
    if (a8_down && (rows % 128U != 0 || hidden % 64U != 0))
        throw std::invalid_argument("A8 down runtime requires I divisible by 128 and H divisible by 64");
    RuntimeWorkspace l;
    l.gate_up_bytes = mul(mul(mul(top_k, 2), rows), 4);
    l.accumulation_offset = align256(l.gate_up_bytes);
    l.accumulation_bytes = mul(hidden, 4);
    l.status_offset = l.accumulation_offset + l.accumulation_bytes;
    l.codes_offset = align256(l.status_offset + 4);
    l.codes_bytes = hidden;
    l.deltas_offset = align256(l.codes_offset + l.codes_bytes);
    l.deltas_bytes = mul(hidden / 32, 4);
    l.sums_offset = align256(l.deltas_offset + l.deltas_bytes);
    l.sums_bytes = mul(hidden / 32, 4);
    l.total_bytes = align256(l.sums_offset + l.sums_bytes);
    if (q51_slot_rawdots || a8_down) {
        l.rawdots_offset = l.total_bytes;
        l.rawdots_bytes = mul(mul(top_k, hidden), 4U);
        if (l.rawdots_bytes > std::numeric_limits<std::uint64_t>::max() - l.rawdots_offset)
            throw std::overflow_error("Q5_1 raw-dot workspace addition overflow");
        l.total_bytes = align256(l.rawdots_offset + l.rawdots_bytes);
    }
    if (a8_down) {
        l.down_codes_offset = l.total_bytes;
        l.down_codes_bytes = mul(top_k, rows);
        l.down_deltas_offset = align256(l.down_codes_offset + l.down_codes_bytes);
        l.down_deltas_bytes = mul(mul(top_k, rows / 32U), 4U);
        l.down_sums_offset = align256(l.down_deltas_offset + l.down_deltas_bytes);
        l.down_sums_bytes = l.down_deltas_bytes;
        l.total_bytes = align256(l.down_sums_offset + l.down_sums_bytes);
        // Slot-merge tickets in the pad between status and codes: one ordered clear covers accumulation, status
        // and tickets (H <= 2560 -> 42 words <= the 63-word pad).
        l.ticket_offset = l.status_offset + 4U;
        l.ticket_bytes = 4ULL * moe_slot_merge::ticket_words(static_cast<std::uint32_t>(hidden));
        if (l.ticket_offset + l.ticket_bytes > l.codes_offset)
            throw std::invalid_argument("Q4K A8 runtime slot-merge tickets exceed the status pad");
    }
    return l;
}
RuntimeLayerClassification classify_runtime_manifest(
    const ModelContract& model, const ModelManifest& manifest) {
    if (const auto error = model.validate(); !error.empty()) throw std::invalid_argument(error);
    (void)build_runtime_workspace(model.hidden_size, model.moe_intermediate_size,
        model.num_experts, model.num_experts_per_token);
    std::vector<std::array<const ManifestTensor*, 3>> layers(model.hidden_layers);
    for (const auto& tensor : manifest.tensors) {
        if (tensor.role != TensorRole::moe_expert) continue;
        if (!tensor.layer || *tensor.layer >= model.hidden_layers)
            throw std::invalid_argument("Q4K A8 routed tensor has invalid layer");
        const auto& name = tensor.name;
        unsigned slot = 3;
        if (name.find("gate_up") != std::string::npos)
            throw std::invalid_argument("Q4K A8 runtime rejects fused gate/up");
        if (name.find("gate") != std::string::npos) slot = 0;
        else if (name.find("up") != std::string::npos) slot = 1;
        else if (name.find("down") != std::string::npos) slot = 2;
        if (slot == 3 || layers[*tensor.layer][slot] != nullptr)
            throw std::invalid_argument("Q4K A8 routed tensor family is ambiguous");
        layers[*tensor.layer][slot] = &tensor;
    }
    RuntimeLayerClassification result;
    for (std::uint32_t layer = 0; layer < model.hidden_layers; ++layer) {
        const auto& ts = layers[layer];
        if (!ts[0] || !ts[1] || !ts[2])
            throw std::invalid_argument("Q4K A8 routed tensor family is missing");
        if (gsq_a8::gate_type(ts[0]->ggml_type) && ts[1]->ggml_type == ts[0]->ggml_type && q20_a8_enabled()) {
            check_tensor(*ts[0], model.hidden_size, model.moe_intermediate_size, model.num_experts);
            check_tensor(*ts[1], model.hidden_size, model.moe_intermediate_size, model.num_experts);
            check_tensor(*ts[2], model.moe_intermediate_size, model.hidden_size, model.num_experts);
            if (!gsq_a8::down_type(ts[2]->ggml_type) && ts[2]->ggml_type != 7 && ts[2]->ggml_type != 8)
                throw std::invalid_argument("GSQ A8 gate/up requires a Q2_0, IQ4_NL, Q5_1 or Q8_0 down");
            result.q20_layers.push_back(layer);
            continue;
        }
        if (ts[0]->ggml_type != ts[1]->ggml_type ||
            (ts[0]->ggml_type != 12 && ts[0]->ggml_type != 13))
            throw std::invalid_argument("Q4K A8 requires paired Q4K or Q5K gate/up");
        check_tensor(*ts[0], model.hidden_size, model.moe_intermediate_size, model.num_experts);
        check_tensor(*ts[1], model.hidden_size, model.moe_intermediate_size, model.num_experts);
        check_tensor(*ts[2], model.moe_intermediate_size, model.hidden_size, model.num_experts);
        (ts[0]->ggml_type == 12 ? result.quantized_layers : result.legacy_q5k_layers).push_back(layer);
        if(ts[0]->ggml_type==12 && ts[2]->ggml_type==7)
            result.q4k_with_q51_down_layers.push_back(layer);
        if(ts[0]->ggml_type==12 && ts[2]->ggml_type==8)
            result.q4k_with_q80_down_layers.push_back(layer);
        if(ts[0]->ggml_type==13 && ts[2]->ggml_type==8)
            result.q5k_with_q80_down_layers.push_back(layer);
        if (ts[0]->ggml_type == 12 && ts[2]->ggml_type == 13)
            result.q4k_with_q5k_down_layers.push_back(layer);
        if (ts[2]->ggml_type == 14)
            (ts[0]->ggml_type == 12 ? result.q4k_with_q6k_down_layers :
                result.q5k_with_q6k_down_layers).push_back(layer);
    }
    if (result.quantized_layers.empty() && result.q20_layers.size() != model.hidden_layers)
        throw std::invalid_argument("Q4K A8 requires a Q4K routed layer");
    return result;
}
GsqPrefillRows& gsq_prefill_rows() {
    static GsqPrefillRows rows;
    return rows;
}
bool q20_manifest(const RuntimeLayerClassification& c) {
    return q20_a8_enabled() && !c.q20_layers.empty() && c.quantized_layers.empty() && c.legacy_q5k_layers.empty();
}
void validate_slot_parallel_manifest(const ModelContract& model, const RuntimeLayerClassification& classification,
    bool capability_contracts) {
    // Another described Qwen contract, only under the capability lever set (fast / turbo tier, or the switch): the kernels take runtime H/I/E/K and pick
    // slot-parallel per layer by its down type (hip_moe_experts_launcher prepare: down Q5_1 only), so admission is the
    // Q5_1 grouped/slot-parallel contract envelope (q51_*_contract: H <= 2560, I <= 640, I % 32, E <= 512, K <= 10)
    // over a uniform pack: every Q4_K layer carries a Q5_1 down. The Flash Next contract keeps its exact layer map below.
    if (capability_contracts && model.validate().empty() && !model.is_qwen38_flash_next()) {
        if (model.hidden_size == 0U || model.hidden_size > 2560U || model.moe_intermediate_size == 0U ||
            model.moe_intermediate_size > 640U || model.moe_intermediate_size % 32U != 0U ||
            model.num_experts == 0U || model.num_experts > 512U || model.num_experts_per_token == 0U ||
            model.num_experts_per_token > 10U || model.bytes_fp32 != 4U)
            throw std::invalid_argument("Q5_1 slot-parallel down requires H <= 2560, I <= 640 (I % 32), E <= 512, K <= 10");
        if (q20_manifest(classification)) return;
        if (classification.q4k_with_q51_down_layers.empty() ||
            classification.q4k_with_q51_down_layers != classification.quantized_layers)
            throw std::invalid_argument("Q5_1 slot-parallel down requires every Q4_K layer to carry a Q5_1 down");
        return;
    }
    if (!model.validate().empty() || model.hidden_layers != 48U || model.hidden_size != 2560U ||
        model.moe_intermediate_size != 640U || model.num_experts != 512U ||
        model.num_experts_per_token != 10U || model.bytes_fp32 != 4U)
        throw std::invalid_argument("Q5_1 slot-parallel down requires canonical 48-layer geometry");
    if (q20_manifest(classification)) return;  // no Q5_1 slot-parallel layer; every layer runs the A8 down
    std::vector<std::uint32_t> expected;
    for (std::uint32_t layer = 0; layer < 48U; ++layer)
        if (layer != 2U && layer != 4U && layer != 30U && layer != 46U && layer != 47U)
            expected.push_back(layer);
    if (classification.q4k_with_q51_down_layers != expected)
        throw std::invalid_argument("Q5_1 slot-parallel down requires the complete canonical eligible layer set");
}
void validate_a8_down_manifest(const ModelContract& model,
    const RuntimeLayerClassification& classification, bool q51, bool q80) {
    if (!q51 && !q80)
        throw std::invalid_argument("A8 down manifest admission requires an explicit candidate");
    if (q80 && !q51)
        throw std::invalid_argument("Q8_0 A8 down phase b requires the Q5_1 A8 down profile");
    validate_slot_parallel_manifest(model, classification);
    if (q20_manifest(classification)) {
        if (classification.q20_layers.size() != 48U) throw std::invalid_argument("Q2_0 A8 requires every routed layer");
        return;
    }
    std::vector<std::uint32_t> q4k;
    for (std::uint32_t layer = 0; layer < 48U; ++layer)
        if (layer != 2U) q4k.push_back(layer);
    if (classification.quantized_layers != q4k ||
        classification.legacy_q5k_layers != std::vector<std::uint32_t>{2U} ||
        classification.q4k_with_q80_down_layers != std::vector<std::uint32_t>{4U,30U,46U,47U} ||
        classification.q5k_with_q80_down_layers != std::vector<std::uint32_t>{2U})
        throw std::invalid_argument("A8 down requires canonical 43 Q5_1, four Q8_0 and one Q5_K fallback layers");
}
void validate_q5k_a8_manifest(const ModelContract& model,
    const RuntimeLayerClassification& classification) {
    validate_a8_down_manifest(model, classification, true, true);
    if (q20_manifest(classification)) return;  // no Q5_K layer: the Q5_K recipe flag has nothing to select
    if (classification.legacy_q5k_layers != std::vector<std::uint32_t>{2U} ||
        classification.q5k_with_q80_down_layers != std::vector<std::uint32_t>{2U})
        throw std::invalid_argument("Q5_K A8 requires only canonical layer 2 paired with Q8_0 down");
}
void validate_a8_down_content(const ModelContentIdentity& content) {
    // Loader-framed content identity of the admitted original GGUF, not a
    // layout-only or filename claim and not a numerical qualification flag.
    constexpr std::array<std::uint8_t,32> expected{
        0x37,0x26,0xd6,0xf0,0xd9,0xba,0x30,0xb9,0xd6,0x55,0xba,0x30,0x35,0x95,0x11,0x89,
        0x41,0xba,0xec,0xa5,0xe6,0x94,0x5f,0xc8,0x78,0x5f,0x93,0x8e,0x0f,0x54,0x55,0xe4};
    // STRIX_GSQ_Q20_A8=1 is the explicit opt-in that admits a GSQ-RCO file (or hybrid) for the A8 path;
    // its kernels carry their own numerical identity and CPU oracle (moe_q4k_a8_contract).
    if (content.bytes != expected && !q6p::derived_content_admitted(content.bytes.data()) && !q20_a8_enabled())
        throw std::invalid_argument("A8 down requires the admitted model content identity");
}
}  // namespace strix::moe_q4k_a8
