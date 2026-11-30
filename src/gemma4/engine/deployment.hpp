#pragma once
#include "strix/deploy/binding.hpp"
#include <filesystem>

namespace strix::gemma4::engine {
struct DeploymentModel {
    std::uint64_t weights = 0, largest_tensor = 0, prefill_weights_upper_bound = 0;
    std::uint32_t hidden = 2560, inter = 10240, vocab = 262144;
    std::uint32_t layers = 42, kv_heads = 2, window = 512, max_context = 65536;
    std::uint32_t sliding_producers = 20, global_producers = 4;
    // KV-producing layer layout of the accepted geometry: layers [0, sliding + global) own rings, every
    // global_every-th one (index % global_every == global_every - 1) is global, the others sliding.
    std::uint32_t global_every = 6, sliding_head_dim = 256, global_head_dim = 512;
};
DeploymentModel deployment_model(const std::filesystem::path& gguf);
// The two-node route (engine/pair.hpp) when this binary carries it: cut 0 = absent. Both staged topologies
// (deploy::staged_topology: pipeline, disaggregated) name it: the prompt runs on two ranks, rank 1 decodes alone.
struct PairRoute { std::uint32_t cut = 0, chunk_rows = 0; };
// Largest prompt chunk the pair route runs (prefill::chunk_rows: the route never takes the 1024-row lever).
inline constexpr std::uint32_t pair_max_chunk_rows = 512;
// Route selection, host side (the device route in pair.cpp reads it): STRIX_G4_PAIR=1, or select_pair_route() after
// deploy_pins_pair saw `--deploy FILE` whose topology is staged. Never implied: `auto` keeps the one-node route.
[[nodiscard]] bool deploy_pins_pair(int argc, char** argv);
void select_pair_route() noexcept;
[[nodiscard]] bool pair_route_selected();
// The route's cut: STRIX_G4_PAIR_CUT in [1, layers), default pair_default_cut (chosen by measurement).
inline constexpr std::uint32_t pair_default_cut = 21;
[[nodiscard]] std::uint32_t pair_cut(std::uint32_t layers);
// Seam bytes of one chunk of `rows` prompt rows at `cut`, the count of prefill::pair_seam_bytes over the accepted
// geometry: residual + next input norm + five tap rows, plus the K/V rows of every producer below the cut.
[[nodiscard]] std::uint64_t pair_seam_bytes(const DeploymentModel& m, std::uint32_t cut, std::uint32_t rows);
class FootprintProvider final : public deploy::FootprintProvider {
public:
    explicit FootprintProvider(DeploymentModel m, bool replicas = false,
        std::uint64_t prefix_bytes = 4ULL<<30, bool prepared = false, PairRoute pair = {})
        : m_(m), replicas_(replicas), prefix_bytes_(prefix_bytes), prepared_(prepared), pair_(pair) {}
    std::string model() const override { return "nemotron-bolt-e4b"; }
    std::vector<std::string> topologies() const override;
    std::vector<deploy::Format> formats(const std::string&) const override { return {{"q4_k_m","q4_k_m"}}; }
    std::uint32_t max_slots() const override { return 8; }
    // Staged topologies: rank 0 holds the model and one prompt stream (no prefix cache), rank 1 the serving state;
    // both add the two-slot seam staging. More than one slot refuses (the seam carries one prompt at a time).
    deploy::Footprint footprint(const deploy::Spec&, const deploy::Candidate&, std::uint32_t rank) const override;
private:
    deploy::Footprint single(std::uint32_t context, std::uint32_t slots, std::uint64_t prefix_bytes) const;
    DeploymentModel m_; bool replicas_; std::uint64_t prefix_bytes_; bool prepared_; PairRoute pair_;
};
} // namespace strix::gemma4::engine
