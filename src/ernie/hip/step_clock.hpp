#pragma once
// Per-step prefill clock of the ERNIE rank (opt-in probe; a null clock pointer is the unchanged path). begin()/end() record
// a hipEvent pair on the stream around one step (no host synchronisation); drain() synchronises once and adds each pair's
// elapsed ms to the step's sum. Steps are sequential on one stream and never nest. The event pool is created on demand and
// reused. The attention layers mark their own sub-steps (projections, index, attend, output); the site and FFN steps
// are marked by the rank and the FFN.
#include "ernie/hip/device_weights.hpp"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <vector>

namespace strix::ernie::device {

enum class Step : unsigned {
    attn_collapse, hca_qkv, hca_attend, hca_out, mla_qkv, mla_index, mla_attend, mla_out, attn_expand, ffn_collapse,
    ffn_pre, experts, ffn_post, ffn_expand, count
};
class StepClock {
public:
    static constexpr unsigned kSteps = static_cast<unsigned>(Step::count);
    StepClock() = default;
    StepClock(const StepClock&) = delete;
    StepClock& operator=(const StepClock&) = delete;
    ~StepClock() {
        for (auto& e : pool_) {
            (void)hipEventDestroy(e.a);
            (void)hipEventDestroy(e.b);
        }
    }
    static const char* name(Step s) {
        constexpr const char* names[kSteps] = {"attn_collapse", "hca_qkv",   "hca_attend", "hca_out", "mla_qkv",
                                               "mla_index",     "mla_attend", "mla_out",   "attn_expand", "ffn_collapse",
                                               "ffn_pre",       "experts",    "ffn_post",  "ffn_expand"};
        return names[static_cast<unsigned>(s)];
    }
    void begin(Step step, hipStream_t s) {
        if (used_ == pool_.size()) {
            Pair e{};
            check(hipEventCreate(&e.a), "step event");
            check(hipEventCreate(&e.b), "step event");
            pool_.push_back(e);
        }
        Pair& e = pool_[used_++];
        e.step = step;
        e.closed = false;
        check(hipEventRecord(e.a, s), "step event record");
    }
    void end(hipStream_t s) {  // closes the step opened by the last begin()
        if (used_ == 0U) return;
        Pair& e = pool_[used_ - 1U];
        check(hipEventRecord(e.b, s), "step event record");
        e.closed = true;
    }
    // One synchronisation: adds the elapsed time of every closed pair and empties the pool for reuse.
    void drain(hipStream_t s) {
        check(hipStreamSynchronize(s), "step clock sync");
        for (std::size_t i = 0; i < used_; ++i) {
            if (!pool_[i].closed) continue;
            float elapsed = 0.0F;
            check(hipEventElapsedTime(&elapsed, pool_[i].a, pool_[i].b), "step event elapsed");
            ms_[static_cast<unsigned>(pool_[i].step)] += static_cast<double>(elapsed);
        }
        used_ = 0;
    }
    void clear() { for (auto& m : ms_) m = 0.0; }
    [[nodiscard]] double ms(Step s) const { return ms_[static_cast<unsigned>(s)]; }
    // Sum of the attention sub-steps of one kind (HCA or MLA layers).
    [[nodiscard]] double hca_ms() const { return ms(Step::hca_qkv) + ms(Step::hca_attend) + ms(Step::hca_out); }
    [[nodiscard]] double mla_ms() const {
        return ms(Step::mla_qkv) + ms(Step::mla_index) + ms(Step::mla_attend) + ms(Step::mla_out);
    }

private:
    struct Pair {
        hipEvent_t a{}, b{};
        Step step = Step::count;
        bool closed = false;
    };
    std::vector<Pair> pool_;
    std::size_t used_ = 0;
    double ms_[kSteps]{};
};

inline void step_begin(StepClock* c, Step step, hipStream_t s) { if (c) c->begin(step, s); }
inline void step_end(StepClock* c, hipStream_t s) { if (c) c->end(s); }
// Closes the open step and opens the next one (consecutive sub-steps of one layer).
inline void step_next(StepClock* c, Step step, hipStream_t s) {
    if (!c) return;
    c->end(s);
    c->begin(step, s);
}

}  // namespace strix::ernie::device
