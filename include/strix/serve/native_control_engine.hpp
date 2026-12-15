#pragma once

#include "strix/serve/session_runtime.hpp"

namespace strix::serve {

// Native execution owns its physical state. The shared owner tracks only
// request generations, so a logical lease cannot execute or restore state.
class NativeControlEngine final : public session::Engine {
public:
    // batch: rows the native loop steps together (1 = one request per step).
    // embed_rows: the native turns read GenerationJob::embeds themselves, so jobs with virtual ids are admitted.
    NativeControlEngine(std::uint64_t context, std::uint32_t slots, std::string error, bool sampling = false,
                        std::uint32_t batch = 1, bool embed_rows = false, bool logit_transforms = false,
                        bool thinking_budget = false)
        : error_(std::move(error)) {
        caps_.embed_rows = embed_rows;
        caps_.max_context = context;
        caps_.max_slots = slots;
        caps_.max_batch = batch;
        caps_.owner_control = true;
        caps_.temperature = caps_.top_k = caps_.top_p = caps_.min_p = caps_.seed = sampling;
        caps_.logit_transforms = logit_transforms;
        caps_.thinking_budget = thinking_budget;
    }

    void prefill(std::span<const std::uint32_t>, session::KvHandle&) override { unsupported(); }
    session::StepResult decode(session::KvHandle&, const session::SamplerState&) override { unsupported(); }
    session::Capabilities caps() const override { return caps_; }
    // The lane only records the table; the native turns resolve each piece.
    void bind_embeds(session::KvHandle&, std::shared_ptr<const session::EmbedTable> table) override {
        if (table && !caps_.embed_rows) throw std::invalid_argument("engine does not support embedding rows");
    }
    profile::ExecutionReceipt receipt() const override { return {}; }

    [[nodiscard]] session::Hooks logical_hooks() const {
        session::Hooks h;
        h.initialize = [](session::KvHandle) {};
        h.release = [](session::KvHandle) {};
        h.reset = [error = error_](session::KvHandle) { throw std::invalid_argument(error); };
        h.view = [error = error_](session::KvHandle, std::uint32_t) -> session::RankState {
            throw std::invalid_argument(error);
        };
        h.capture = h.view;
        h.restore = [error = error_](session::KvHandle, std::uint32_t, const session::RankState&) {
            throw std::invalid_argument(error);
        };
        h.truncate = [error = error_](session::KvHandle, std::uint32_t, std::uint64_t) {
            throw std::invalid_argument(error);
        };
        return h;
    }

    [[nodiscard]] static session::Policy retention_disabled() {
        session::Policy p;
        p.enabled = false;
        p.store = false;
        p.completed_turns = false;
        return p;
    }

private:
    [[noreturn]] void unsupported() const { throw std::invalid_argument(error_); }

    session::Capabilities caps_;
    std::string error_;
};

}  // namespace strix::serve
