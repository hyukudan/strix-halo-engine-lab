#pragma once
#include <cstdint>

namespace strix::tier {
struct MatrixLayout {
    uint64_t gate_offset, gate_bytes, up_offset, up_bytes, down_offset, down_bytes;

    // Optional second plane, in the same matrix order as the first.
    uint64_t scale_bytes = 0;
    constexpr uint64_t codes() const { return gate_bytes + up_bytes + down_bytes; }
    constexpr uint64_t cut() const { return gate_bytes + up_bytes + 2 * scale_bytes; }
    constexpr uint64_t total() const { return codes() + 3 * scale_bytes; }

    constexpr bool gate_up_contiguous_prefix() const {
        return !scale_bytes && gate_bytes && up_bytes <= UINT64_MAX - gate_bytes &&
               ((!gate_offset && (!up_bytes || up_offset == gate_bytes)) ||
                (!up_offset && gate_offset == up_bytes));
    }
    constexpr bool valid() const {
        if (!down_bytes || up_bytes > UINT64_MAX - gate_bytes ||
            down_bytes > UINT64_MAX - gate_bytes - up_bytes) return false;
        if (scale_bytes > (UINT64_MAX - codes()) / 3) return false;
        if (gate_up_contiguous_prefix()) return down_offset == gate_bytes + up_bytes;
        return gate_bytes && up_bytes && !gate_offset && down_offset == gate_bytes &&
               up_offset == gate_bytes + down_bytes;
    }
};
} // namespace strix::tier

#if __has_include(<tierstream/dg_matrix.h>)
#include <tierstream/dg_matrix.h>
#include <functional>
#include <mutex>
#include <vector>
#include <memory>
#include "strix/env_flags.hpp"

// Older installations lack both the declaration and a version macro.
struct ts_dg_matrix_span;
namespace strix::tier {
inline bool early_gate_up_enabled() {
    return envcfg::flag("STRIX_EARLY_GATE_UP", false, EnvFlagMatch::exact);
}

// One dispatcher per context. Own it through ts_close. One active input
// epoch at a time. begin after input publication, finish before reusing
// input or output storage, even if a prediction outlives the token.
template<class Backend>
class EarlyGateUpDispatcher {
    struct Slot {
        Backend gpu;
        EarlyGateUpDispatcher* owner;
        uint64_t generation{};
        int unit{};
        bool active{}, verified{}, pending{};
        Slot(EarlyGateUpDispatcher* d, size_t weights, size_t scratch)
            : gpu(weights, scratch), owner(d) {}
    };
    std::vector<std::unique_ptr<Slot>> pool;
    MatrixLayout layout;
    std::mutex lock;
    int layer = -1;
    std::function<bool(Backend&, int)> launch;

    static void wait(void* data) noexcept {
        auto& s = *static_cast<Slot*>(data);
        s.gpu.wait();
        std::lock_guard<std::mutex> guard(s.owner->lock);
        s.pending = false;
        if (!s.verified) s.active = false;
    }

    ts_dg_fence notify(int l, int u, uint64_t gen, unsigned mask, const void* p, uint64_t bytes) {
        std::lock_guard<std::mutex> guard(lock);
        if (!launch || l != layer || !p || u < 0) return {};
        const auto cut = layout.cut();
        if (mask == DG_READY_FULL && bytes == layout.total()) {
            for (auto& s : pool)
                if (s->active && s->unit == u && s->generation == gen) s->verified = true;
            return {};
        }
        if (mask != DG_READY_GATE_UP || bytes != cut) return {};
        for (auto& s : pool) {
            if (s->pending || s->active) continue;
            auto& gpu = s->gpu;
            try {
                gpu.stage(p, layout);
                if (!launch(gpu, u)) {
                    gpu.drain();
                    return {};
                }
                gpu.record();
            } catch (...) {
                gpu.drain(); // covers partial copies and failed event recording
                return {};
            }
            s->generation = gen;
            s->unit = u;
            s->active = s->pending = true;
            s->verified = false;
            return {wait, s.get()};
        }
        return {}; // pool pressure: retain incumbent path
    }

public:
    EarlyGateUpDispatcher(MatrixLayout m, unsigned count, size_t scratch) : layout(m) {
        if (!m.valid()) throw std::invalid_argument("invalid expert spans");
        const size_t bytes = m.gate_up_contiguous_prefix() ? m.cut() : m.total();
        while (count--) pool.emplace_back(std::make_unique<Slot>(this, bytes, scratch));
    }
    static ts_dg_fence callback(void* user, int l, int u, uint64_t gen, unsigned mask,
                                const void* p, uint64_t bytes) noexcept {
        try {
            return static_cast<EarlyGateUpDispatcher*>(user)->notify(l, u, gen, mask, p, bytes);
        } catch (...) { return {}; }
    }
    template<class Context, class Span = ts_dg_matrix_span>
    bool attach(Context* ctx) {
        if (layout.gate_up_contiguous_prefix())
            return ts_dg_set_matrix_callback(ctx, layout.gate_bytes + layout.up_bytes, callback, this) == SS_OK;
        if constexpr (requires(Span* a) { ts_dg_set_matrix_spans(ctx, a, 2u, a, 1u, callback, this); }) {
            if (const auto k = layout.scale_bytes) {
                const auto base = layout.codes();
                const Span first[] = {{layout.gate_offset, layout.gate_bytes}, {layout.up_offset, layout.up_bytes},
                                      {base, k}, {base + 2*k, k}};
                const Span last[] = {{layout.down_offset, layout.down_bytes}, {base + k, k}};
                return ts_dg_set_matrix_spans(ctx, first, 4, last, 2, callback, this) == SS_OK;
            }
            const Span early[] = {{layout.gate_offset, layout.gate_bytes}, {layout.up_offset, layout.up_bytes}};
            const Span late{layout.down_offset, layout.down_bytes};
            return ts_dg_set_matrix_spans(ctx, early, 2, &late, 1, callback, this) == SS_OK;
        }
        return false;
    }
    static std::unique_ptr<EarlyGateUpDispatcher> open(ss_ctx* ctx, MatrixLayout m,
                                                       unsigned count, size_t scratch) {
        if (!early_gate_up_enabled()) return {};
        if constexpr (!requires(ss_ctx* c, ts_dg_matrix_span* a, Backend* b) {
            ts_dg_set_matrix_spans(c, a, 2u, a, 1u, callback, b);
        }) {
            if (!m.gate_up_contiguous_prefix()) return {};
        }
        auto d = std::make_unique<EarlyGateUpDispatcher>(m, count, scratch);
        if (!d->attach(ctx)) return {};
        return d;
    }
    void begin(int l, std::function<bool(Backend&, int)> fn) {
        std::lock_guard<std::mutex> guard(lock);
        if (launch) throw std::logic_error("overlapping input epochs");
        layer = l;
        launch = std::move(fn);
    }
    // Call only after the normal DG publication barrier for this input.
    // Immutable expert bytes make any verified generation in this epoch valid.
    Backend* verified(int u) {
        std::lock_guard<std::mutex> guard(lock);
        for (auto& s : pool)
            if (s->active && s->verified && s->unit == u) {
                s->gpu.wait();
                return &s->gpu;
            }
        return nullptr;
    }
    void finish() {
        std::lock_guard<std::mutex> guard(lock);
        launch = {};
        for (auto& s : pool) {
            if (s->active) s->gpu.wait();
            s->active = false;
        }
    }
};
} // namespace strix::tier
#endif
