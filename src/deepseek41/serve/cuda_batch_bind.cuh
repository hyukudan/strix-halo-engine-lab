#pragma once
#include "strix/cuda/ds41_dspark.hpp"
#include "strix/cuda/ds41_prefill.hpp"
#include "strix/deepseek41/serve/cuda_batch_forward.hpp"
#include "strix/deepseek41_attention_state.hpp"
#include "strix/serve/prefix_directory.hpp"
#include <list>

namespace strix::deepseek41::serve {
// Bind the loaded TierSite worker for the lifetime of the listener. The two
// launchers close over the same prompt and verify paths as GPU qualification.
template<class Prefill, class Verify, class Listen, class CommitSpec = std::nullptr_t>
void serve_cuda(ds41::cuda::CudaPrefill& p, ds41::cuda::CudaDrafter* drafter, ds41::cuda::CudaStepIo& io,
                unsigned user_slots, unsigned context, unsigned batch_rows, unsigned chunk, unsigned prefix_mb,
                float* hidden_cap, unsigned hidden, bool mapped, Prefill prefill, Verify verify, Listen listen,
                CommitSpec commit_spec = nullptr, bool no_spec = false) {
    using namespace ::strix::ds41::cuda;
    using Bridge = CudaBatchForward;
    Bridge bridge;
    bridge.slots = user_slots;
    bridge.context = context;
    bridge.rows = batch_rows;
    bridge.chunk = chunk;
    bridge.no_spec = no_spec;
    using Ids = Bridge::Ids;
    std::vector<DecodeSlice> layout;
    std::vector<unsigned> target;
    if (drafter && !no_spec) bridge.draft_batch = [drafter](std::span<const Bridge::DraftRequest> requests) {
        return drafter->draft_batch(requests);
    };
    if (drafter && !no_spec) bridge.draft = [&](unsigned lane, unsigned anchor, unsigned room,
                                   std::vector<unsigned>& tokens, std::vector<double>& probability) {
        drafter->load_slot(lane);
        const auto draft = drafter->draft(anchor, false, nullptr, room);
        Bridge::unpack(draft, room, tokens, probability);
    };
    bool fresh_group = false;
    bridge.reset = [&](unsigned lane) {
        fresh_group = true;
        p.select_sequence(lane + 1);
        p.reset_sequence();
        p.select_sequence(0);
        if (drafter) {
            drafter->reset(0);
            drafter->set_vocabulary(strix::ds41::dspark::Vocab{});
            drafter->save_slot(lane);
        }
    };
    bridge.forward = [&](std::span<const Bridge::Group> groups, Ids tokens, std::span<unsigned> top) {
        layout.clear();
        for (const auto& g : groups) layout.push_back({g.lane + 1, g.rows});
        io.logits = false;
        io.fresh_slices = std::exchange(fresh_group, false);
        auto result = verify(layout, tokens);
        io.fresh_slices = false;
        target = std::move(result.tokens);
        if (target.size() != top.size()) throw std::logic_error("CUDA verify output count");
        std::copy(target.begin(), target.end(), top.begin());
    };
    bridge.keep = [&](Ids accepted) {
        if constexpr (!std::is_same_v<CommitSpec, std::nullptr_t>) {
            commit_spec(std::span<const DecodeSlice>(layout), accepted);
        }
        unsigned base = 0;
        for (unsigned i = 0; i < layout.size(); ++i) {
            const auto slice = layout[i];
            const auto kept = accepted[i];
            p.commit_slice(slice, base, kept, target[base + kept - 1]);
            if (drafter) {
                drafter->load_slot(slice.slot - 1);
                drafter->append_hidden_device(hidden_cap + std::size_t{base} * 3U * hidden, kept,
                                              mapped ? nullptr : p.step_stream());
                drafter->save_slot(slice.slot - 1);
            }
            base += slice.rows;
        }
    };
    // Each sealed frontier includes its matching DSpark rings. The directory
    // checks the actual token prefix and leaves a suffix to produce first top.
    strix::serve::PrefixDirectory directory(chunk, chunk);
    struct Image {
        std::uint64_t entry;
        std::size_t cost;
        std::vector<std::uint8_t> snapshot;
        CudaDrafterState draft;
    };
    std::list<Image> cache;
    const auto budget = std::uint64_t{prefix_mb} << 20;
    std::uint64_t used = 0;
    if (prefix_mb) bridge.lookup = [&](unsigned lane, Ids tokens) -> unsigned {
        const auto hit = directory.lookup({}, tokens);
        if (!hit.entry) return 0;
        auto image = std::find_if(cache.begin(), cache.end(), [&](const Image& item) { return item.entry == hit.entry; });
        if (image == cache.end()) throw std::logic_error("CUDA prefix directory out of sync");
        cache.splice(cache.begin(), cache, image);
        p.import_state(strix::deepseek41::deserialize_attention_state(image->snapshot));
        p.seed_slot(lane + 1);
        if (drafter) {
            drafter->import_state(image->draft);
            drafter->save_slot(lane);
        }
        return static_cast<unsigned>(hit.tokens);
    };
    bridge.ingest = [&](unsigned lane, Ids piece, bool first, Ids prompt, bool store) {
        io.logits = false;
        io.draft_hidden = drafter ? hidden_cap : nullptr;
        // Only sequence zero has a ring large enough for a native prompt tile.
        if (first) {
            p.reset_sequence();
            if (drafter) {
                drafter->reset(0);
                drafter->set_vocabulary(strix::ds41::dspark::Vocab{});
            }
        } else {
            p.resume_prompt(lane + 1);
            if (drafter) drafter->load_slot(lane);
        }
        const auto next = prefill(piece);
        if (drafter) drafter->save_slot(lane);
        const auto at = p.position();
        if (prefix_mb && store && at < prompt.size() && at % chunk == 0 &&
            prompt.size() - at <= chunk) {
            auto bytes = strix::deepseek41::serialize_attention_state(p.export_state());
            auto draft = drafter ? drafter->export_state() : CudaDrafterState{};
            std::size_t cost = bytes.size() + at * sizeof(unsigned);
            for (const auto& ring : draft.rings) cost += ring.size();
            if (cost <= budget) {
                while (used + cost > budget) {
                    directory.withdraw(cache.back().entry);
                    used -= cache.back().cost;
                    cache.pop_back();
                }
                const auto entry = directory.seal({}, prompt.first(at));
                if (entry) {
                    cache.push_front({entry, cost, std::move(bytes), std::move(draft)});
                    used += cost;
                }
            }
        }
        p.seed_slot(lane + 1);
        return next;
    };
    listen(bridge);
}
}  // namespace strix::deepseek41::serve
