#pragma once

#include "inkling2_mini_checkpoint.hpp"
#include "strix/weight/pack_source.hpp"

namespace strix::inkling2 {

// A list of disjoint single physical layers and inclusive ranges.
std::vector<unsigned> parse_mini_layer_list(std::string_view text);
std::string mini_expert_pack_name(unsigned layer, unsigned expert, std::string_view role);

// The CPU study records gate and up separately. Both consume the same expert input.
struct MiniFusedExpertNames {
    std::string gate_up, up;
};
MiniFusedExpertNames mini_fused_expert_names(std::string_view gate);

// Bind a named study matrix to the exact reference's admitted source bytes.
weight::Status mini_pack_source(const weight::PackCheckpoint&, const MiniTextWeights&,
                               std::string_view name, weight::PackMatrixSource&);

}  // namespace strix::inkling2
