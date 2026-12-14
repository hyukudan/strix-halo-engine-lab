#pragma once

#include "strix/dist/lockstep_hybrid.hpp"
#include "strix/dist/lockstep_link_hip.hpp"

namespace strix::dist::lockstep {

// One stream, one fixed arena across layers. Producers write local() directly.
// The optional callback enqueues independent work after publication and before
// the peer read. A join and an expert exchange share the same ordered ring.
class HybridJoin final : public Bf16Columns {
public:
    HybridJoin(LockstepLink& link, std::size_t bytes, ColumnPolicy policy = {});
    ~HybridJoin() override;
    [[nodiscard]] unsigned rank() const noexcept override;
    [[nodiscard]] float* local(std::size_t bytes) const;
    void gather(const ColumnGroup& group, const std::function<void()>& independent = {},
                LockstepGraph* draft_replay = nullptr);
    // Each segment contains consecutive pairs of exactly BF16-rounded
    // FP32 values. Each word names two such values on the wire.
    void gather_rounded(const ColumnGroup& group, Payload payload = Payload::join,
                        const std::function<void()>& independent = {});
    void sum(float* output, unsigned elements, unsigned* failure, const std::function<void()>& independent = {});
    void project_sum(const OutputProjection& projection);
    void project_columns(const OutputProjection& projection);
    [[nodiscard]] unsigned failures() const;
    void project(unsigned width, unsigned rows, std::span<const ColumnProjection> members,
                 bool keep_local = false) override;
    void join_heads(unsigned width, unsigned rows, float* gated, const ColumnProjection& output) override;

private:
    struct State;
    std::unique_ptr<State> state_;
};
} // namespace strix::dist::lockstep
