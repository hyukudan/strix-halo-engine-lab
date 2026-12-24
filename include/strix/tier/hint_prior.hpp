#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace strix::tier {

// Atomically write bytes to `path` via a sibling temporary file and replace.
// Leaves no partial target file on failure.
void atomic_write_file(const std::string& path, std::span<const std::uint8_t> bytes);
void atomic_write_file(const std::string& path, std::string_view text);

// Descriptor geometry for TierStream's frozen `tierstream/hint-prior-v1`
// (`TSHPRIO1`) binary format. Must match `ts::hint_prior_identity` in
// TierStream's `dg_prior.cpp`.
struct HintPriorPart {
    std::uint64_t offset = 0;
    std::uint64_t stride = 0;
    std::uint64_t bytes = 0;
};

struct HintPriorLayer {
    std::uint32_t index = 0;
    std::uint32_t n_units = 0;
    std::uint64_t unit_bytes = 0;  // 0 => sum of parts[i].bytes
    std::vector<HintPriorPart> parts;
    std::vector<std::uint64_t> hash;  // optional per-unit xxh64 list
};

struct HintPriorDescriptor {
    std::vector<HintPriorLayer> gated_layers;
};

// Compute the 32-byte raw SHA-256 identity digest matching TierStream's
// `ts::hint_prior_identity(desc, gated)`.
[[nodiscard]] std::array<std::uint8_t, 32> hint_prior_identity(const HintPriorDescriptor& desc);

// Records `(token_id, gated_layer, experts)` observations and encodes a frozen
// `TSHPRIO1` (`tierstream/hint-prior-v1`) binary payload.
class HintPriorRecorder {
public:
    HintPriorRecorder(std::uint32_t prior_layers, std::vector<std::uint32_t> layer_units);

    [[nodiscard]] std::uint32_t prior_layers() const noexcept { return prior_layers_; }
    [[nodiscard]] const std::vector<std::uint32_t>& layer_units() const noexcept { return layer_units_; }
    [[nodiscard]] std::size_t symbol_count() const noexcept { return symbols_.size(); }
    [[nodiscard]] std::size_t observation_count() const noexcept { return observations_; }

    void clear();

    // Record one token's routed expert IDs for `gated_layer`.
    // Duplicate expert IDs within the same observation are deduplicated so
    // P(used) stays in [0, 1]. Out-of-range layers (>= prior_layers) are ignored.
    void record(std::int32_t token_id, std::uint32_t gated_layer, std::span<const std::uint32_t> experts);

    // Encode recorded statistics into the frozen `TSHPRIO1` binary format.
    // `k` must be in [1, 64] and `provenance.size() <= 4096`.
    [[nodiscard]] std::vector<std::uint8_t> encode(const HintPriorDescriptor& desc, std::uint32_t k,
                                                   std::string_view provenance = "strix/hint-prior-v1") const;

    // Encode and atomically write the `TSHPRIO1` file to `path`.
    void write_atomic(const std::string& path, const HintPriorDescriptor& desc, std::uint32_t k,
                      std::string_view provenance = "strix/hint-prior-v1") const;

private:
    struct LayerStats {
        std::uint64_t observations = 0;
        std::unordered_map<std::uint32_t, std::uint64_t> expert_hits;
    };

    std::uint32_t prior_layers_ = 0;
    std::vector<std::uint32_t> layer_units_;
    std::unordered_map<std::int32_t, std::vector<LayerStats>> symbols_;
    std::size_t observations_ = 0;
};

// Host-side structural, identity, and SHA-256 validation of a `TSHPRIO1` blob.
// Throws std::invalid_argument on any mismatch.
struct HintPriorSummary {
    std::uint32_t n_gated = 0;
    std::uint32_t layers = 0;
    std::uint32_t k = 0;
    std::uint32_t symbols = 0;
    std::string provenance;
};

[[nodiscard]] HintPriorSummary validate_hint_prior(std::span<const std::uint8_t> bytes,
                                                   const HintPriorDescriptor& desc);

}  // namespace strix::tier
