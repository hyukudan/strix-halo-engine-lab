#pragma once
#include "plan.hpp"
#include "strix/weight/tensor_access.hpp"

namespace strix::models::muse_glimmer {
struct Checkpoint {
    std::filesystem::path directory;
    std::map<std::string,std::string> files;
    std::vector<weight::TensorSpec> specs;
    // Open only shards containing selected roles. Validate all before any upload.
    weight::TensorLookup open() const;
};

Checkpoint target_checkpoint(const std::filesystem::path&, const Plan&);
Checkpoint draft_checkpoint(const std::filesystem::path&, bool nvfp4);
} // namespace strix::models::muse_glimmer
