#include "deployment.hpp"
#include "strix/gguf_reader.hpp"
#include "strix/weight/gguf_metadata.hpp"
#include "strix/env_flags.hpp"
#include <algorithm>
#include <cstdlib>
#include <string_view>

namespace strix::gemma4::engine {
DeploymentModel deployment_model(const std::filesystem::path& path) {
    const auto info = gguf::read_file(path);
    const auto number = [&](const std::string& key) {
        const auto value = weight::gguf_u32(info.find_metadata(key));
        if (!value)
            throw std::invalid_argument("Gemma deployment missing/invalid metadata: " + key);
        return *value;
    };
    if (!weight::GgufMetadata{info}.architecture_is("gemma4") || number("general.file_type") != 15)
        throw std::invalid_argument("Gemma deployment requires gemma4 Q4_K_M GGUF");
    DeploymentModel m;
    m.hidden = number("gemma4.embedding_length"); m.layers = number("gemma4.block_count");
    m.inter = number("gemma4.feed_forward_length"); m.kv_heads = number("gemma4.attention.head_count_kv");
    m.window = number("gemma4.attention.sliding_window"); m.max_context = number("gemma4.context_length");
    if (m.hidden != 2560 || m.layers != 42 || m.inter != 10240 || m.kv_heads != 2 || m.window != 512 || m.max_context != 65536)
        throw std::invalid_argument("Gemma deployment unsupported native model dimensions");
    for (const auto& t : info.tensors) {
        m.weights = deploy::checked_add(m.weights,t.byte_size);
        m.largest_tensor = std::max(m.largest_tensor,t.byte_size);
        if (t.dimensions.size() >= 2) {
            std::uint64_t elements = 1;
            for (const auto dim : t.dimensions)
                elements = deploy::checked_mul(elements,deploy::checked_mul(deploy::checked_add(dim,127)/128,128));
            // Two FP16 panels bound both FP16 and hilo prepared routes.
            m.prefill_weights_upper_bound = deploy::checked_add(m.prefill_weights_upper_bound,deploy::checked_mul(elements,4));
        }
    }
    if (!m.weights) throw std::invalid_argument("Gemma deployment missing tensor headers");
    return m;
}
namespace { bool pair_selected = false; }
bool deploy_pins_pair(int argc, char** argv) {
    for (int i = 1; i + 1 < argc; ++i)
        if (std::string_view(argv[i]) == "--deploy")
            return deploy::staged_topology(deploy::load_spec(argv[i+1]).topology);
    return false;
}
void select_pair_route() noexcept { pair_selected = true; }
bool pair_route_selected() { return pair_selected || strix::env_flag_default_off("STRIX_G4_PAIR"); }
std::uint32_t pair_cut(std::uint32_t layers, std::uint32_t live) {
    if (!live || live > layers) throw std::invalid_argument("Gemma pair cut: live layers outside the model");
    const char* value = strix::envcfg::lookup_unrecorded("STRIX_G4_PAIR_CUT");
    if (!value || !*value) return std::max<std::uint32_t>(1U, live / 2U);
    char* end = nullptr;
    const auto cut = std::strtoul(value,&end,10);
    if (*end || cut == 0 || cut >= layers) throw std::invalid_argument("STRIX_G4_PAIR_CUT must be in [1, layers)");
    return std::uint32_t(cut);
}
std::uint64_t pair_seam_bytes(const DeploymentModel& m, std::uint32_t cut, std::uint32_t rows) {
    using deploy::checked_add; using deploy::checked_mul;
    std::uint64_t floats = checked_mul(checked_mul(rows,m.hidden),2+5);
    const auto producers = m.sliding_producers + m.global_producers;
    for (std::uint32_t l = 0; l < cut && l < producers && l < m.layers; ++l) {
        const auto dim = l % m.global_every == m.global_every-1 ? m.global_head_dim : m.sliding_head_dim;
        floats = checked_add(floats,checked_mul(checked_mul(2ULL*rows,m.kv_heads),dim));
    }
    return checked_mul(floats,sizeof(float));
}
std::vector<std::string> FootprintProvider::topologies() const {
    std::vector<std::string> t{replicas_ ? "replica" : "single"};
    if (pair_.cut) { t.emplace_back("disaggregated"); t.emplace_back("pipeline"); }
    return t;
}
deploy::Footprint FootprintProvider::footprint(const deploy::Spec&, const deploy::Candidate& c, std::uint32_t rank) const {
    if (!deploy::staged_topology(c.topology)) return single(c.context,c.slots,prefix_bytes_);
    if (!pair_.cut || !pair_.chunk_rows || pair_.cut >= m_.layers) throw std::invalid_argument("Gemma pair route not built");
    if (c.ranks != 2 || rank > 1) throw std::invalid_argument("Gemma pair route requires exactly two ranks");
    if (c.slots != 1) throw std::invalid_argument("Gemma pair route serves one slot (the seam carries one prompt at a time)");
    auto f = rank == 0 ? single(c.context,1,0) : single(c.context,c.slots,prefix_bytes_);
    // pair::Pipe double-buffers the seam (two slots of one chunk each).
    f.extra.emplace_back("pair_seam_staging",deploy::checked_mul(2,pair_seam_bytes(m_,pair_.cut,pair_.chunk_rows)));
    return f;
}
deploy::Footprint FootprintProvider::single(std::uint32_t context, std::uint32_t slots, std::uint64_t prefix_bytes) const {
    using deploy::checked_add; using deploy::checked_mul;
    const struct { std::uint32_t context, slots; } c{context,slots};
    if (!c.context || c.context > m_.max_context) throw std::invalid_argument("Gemma context exceeds native limit");
    deploy::Footprint f; f.weights = m_.weights;
    // Only producer layers own rings; shared-KV consumers alias them. FP32 K/V
    // plus uint64 position tags, exactly as the API's state byte accounting.
    f.kv_per_token = checked_mul(m_.global_producers, checked_add(checked_mul(8,checked_mul(m_.kv_heads,512)),8));
    const auto sliding = checked_mul(checked_mul(m_.sliding_producers,m_.window),checked_add(checked_mul(8,checked_mul(m_.kv_heads,256)),8));
    const auto state = checked_add(sliding,checked_mul(c.context,f.kv_per_token));
    // Committed state plus unpublished transaction, spare state and prefix LRU.
    f.kv_total = checked_mul(checked_mul(c.slots+1ULL,2),state);
    f.extra.emplace_back("prefix_cache_cap",prefix_bytes);
    f.extra.emplace_back("decode_prepared_weights_upper_bound",m_.weights);
    if (prepared_) f.extra.emplace_back("prefill_prepared_weights_upper_bound",m_.prefill_weights_upper_bound);
    f.extra.emplace_back("rope_tables",checked_mul(m_.max_context,3072));
    f.workspace = checked_add(2ULL<<30,checked_mul(512,checked_mul(checked_add(m_.inter,m_.hidden),64)));
    f.staging = m_.largest_tensor;
    return f;
}
} // namespace strix::gemma4::engine
