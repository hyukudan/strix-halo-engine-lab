#pragma once
#include <hip/hip_runtime.h>
#include "strix/dist/lockstep_ep.hpp"
#include "strix/dist/lockstep_link_hip.hpp"
#include "strix/hip_generation_output.hpp"
#include "strix/spec/block/parallel_drafter.hpp"
#include "strix/spec/mtp/selector_exchange.hpp"

namespace strix::dist::lockstep {
class LockstepHead {
public:
    using Greedy = std::function<void(coop::Slice, const void*, unsigned, ExecutionBufferAddress, hipStream_t)>;
    LockstepHead(LockstepLink& link, unsigned vocabulary, unsigned row_bytes, Greedy greedy);
    ~LockstepHead();
    // Optional resident plane over just the local vocab slice. The fused
    // greedy projection remains the fallback for an inadmissible screen.
    bool bind_bf16_screen(const std::uint16_t* matrix, unsigned width, float cap, hipStream_t stream);
    void enqueue(const void* hidden, unsigned rows, std::uint64_t step, std::size_t next_hint,
                 HipGreedyRowsReply* replies, hipStream_t stream);
    [[nodiscard]] unsigned divergence_traps() const;
private:
    struct State;
    std::unique_ptr<State> state_;
};

// A chain's next input depends on its preceding proposal. Exchange one
// ordered array of softmax partials per depth, without a host token hop.
class LockstepSelector final : public spec::MtpSelectorExchange {
public:
    LockstepSelector(LockstepLink& link, unsigned vocabulary, spec::DraftTrunk trunk = spec::DraftTrunk::replicated);
    ~LockstepSelector() override;
    [[nodiscard]] unsigned rank() const noexcept override;
    [[nodiscard]] spec::DraftTrunk trunk() const noexcept override;
    void agree(std::span<const std::byte> contract) override;
    void gather(std::initializer_list<spec::DraftPlane> planes, void* stream) override;
    [[nodiscard]] Views views(std::size_t bytes) override;
    void exchange(const std::uint16_t* hidden, unsigned width, unsigned count, unsigned step,
                  unsigned id_hash, void* stream) override;
    // Steps whose packets disagreed on rows, depth, exchange or vocabulary (each failed its chain read).
    [[nodiscard]] unsigned divergence_traps() const;
    // Steps whose ranks' replicated draft trunks produced different head input rows. Both ranks still selected the
    // same token from the same exchanged partials; this only measures trunk agreement.
    [[nodiscard]] unsigned hidden_drifts() const;
    [[nodiscard]] std::uint64_t launches() const noexcept;
private:
    struct State;
    std::unique_ptr<State> state_;
};

// Split projection with a selector. One exchange returns the union's ordered
// top-k to each replica. K=1 has the same wire size as a greedy head.
class LockstepDraft final : public spec::ParallelDrafter {
public:
    LockstepDraft(LockstepLink& link, bool replay, spec::DraftTrunk trunk = spec::DraftTrunk::replicated);
    ~LockstepDraft() override;
    [[nodiscard]] unsigned rank() const noexcept override;
    [[nodiscard]] bool graphs() const noexcept override;
    [[nodiscard]] spec::DraftTrunk trunk() const noexcept override;
    void prepare(const spec::DraftTrunkShape& shape) override;
    void gather(unsigned rows, std::span<const spec::DraftColumns> columns) override;
    void run(const exec::DraftGraphShape& shape, bool shortlist, bool fused_tail,
             const exec::DraftGraphInput& input, const Work& work) override;
    void merge(const spec::DraftCandidates& rows) override;
    [[nodiscard]] unsigned divergence_traps() const;
    [[nodiscard]] unsigned captures() const noexcept;
    [[nodiscard]] std::uint64_t launches() const noexcept;
private:
    struct State;
    std::unique_ptr<State> state_;
};
} // namespace strix::dist::lockstep
