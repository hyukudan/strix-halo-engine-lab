#pragma once

#include "strix/cuda_core/nvfp4.hpp"
#include <unordered_map>

namespace strix::cuda::qwen_dense {

// The same stream dependencies that protect codes/deltas protect this staging area.
struct DecodeTiles {
    static constexpr unsigned chunk = 8;
    std::unordered_map<const void*, ::strix::cuda_core::DenseWeight> weights;
    float* scratch = nullptr;
};

class TileScope {
    const DecodeTiles* previous_;
public:
    explicit TileScope(const DecodeTiles* tiles);
    ~TileScope();
    TileScope(const TileScope&) = delete;
    TileScope& operator=(const TileScope&) = delete;
};

}  // namespace strix::cuda::qwen_dense
