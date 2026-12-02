#pragma once

#include "strix/dist/run_ahead.hpp"
#include "strix/env_flags.hpp"

#include <cstddef>
#include <functional>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace strix::serve {

// One reading of STRIX_SERVE_DECODE_ADVANCE, three states. Unset keeps the linear single-pass advance on and the
// extended paged / split-cohort routes (resident_async_decode.hpp) off; exactly "1" asks for both; exactly "0"
// disables every advance.
[[nodiscard]] inline const char* decode_advance_setting() {
    static const char* const raw = envcfg::text("STRIX_SERVE_DECODE_ADVANCE");
    return raw;
}

[[nodiscard]] inline bool decode_advance_enabled() {
    static const bool enabled = envcfg::parse_flag(decode_advance_setting(), true, EnvFlagMatch::exact);
    return enabled;
}

[[nodiscard]] inline bool extended_decode_advance_enabled() {
    static const bool enabled = envcfg::parse_flag(decode_advance_setting(), false, EnvFlagMatch::exact);
    return enabled;
}

// Local HIP decode uses the shared device successor. Keep the existing
// advance default and let the HIP switch opt out without disabling replay.
[[nodiscard]] inline bool hip_resident_decode_advance_enabled() {
    static const bool enabled = envcfg::parse_flag(dist::hip_run_ahead_setting(), true);
    return enabled && decode_advance_enabled();
}

// The scheduler lends one allocation-free host continuation to a synchronous
// verify. A backend may invoke it once after submitting work, just before it
// needs the result. Neither the continuation nor its binding escapes verify.
class DecodeOverlap {
public:
    using Forward = std::function<void()>;

    template <class Prepare>
    explicit DecodeOverlap(Prepare& prepare, bool advance_greedy = false) noexcept
        : advance_greedy_(advance_greedy), context_(std::addressof(prepare)), prepare_([](void* context) noexcept {
              (*static_cast<Prepare*>(context))();
          }) {
        static_assert(std::is_nothrow_invocable_v<Prepare&>);
    }

    DecodeOverlap(const DecodeOverlap&) = delete;
    DecodeOverlap& operator=(const DecodeOverlap&) = delete;

    void prepare_next() noexcept {
        if (const auto prepare = std::exchange(prepare_, nullptr)) prepare(context_);
    }

    [[nodiscard]] bool prepared() const noexcept { return prepare_ == nullptr; }
    [[nodiscard]] bool advances_greedy() const noexcept { return advance_greedy_; }

    void bind(DecodeOverlap*& active, const Forward& forward) {
        if (active) throw std::logic_error("decode overlap: an invocation is already active");
        struct Reset {
            DecodeOverlap*& active;
            ~Reset() { active = nullptr; }
        } reset{active};
        active = this;
        forward();
    }

    // Bind a continuation across a synchronous public forward API for a
    // submission point on the calling thread and the same explicit stream.
    void bind_stream(const void* stream, const Forward& forward) {
        if (stream == nullptr) throw std::invalid_argument("decode overlap: an explicit stream is required");
        if (stream_binding_) throw std::logic_error("decode overlap: a stream invocation is already active");
        const StreamBinding binding{stream, *this};
        struct Reset {
            ~Reset() { stream_binding_ = nullptr; }
        } reset;
        stream_binding_ = &binding;
        forward();
    }

    static void prepare_stream(const void* stream) noexcept {
        if (const auto* binding = stream_binding_; binding && binding->stream == stream)
            binding->overlap.prepare_next();
    }

private:
    struct StreamBinding {
        const void* stream;
        DecodeOverlap& overlap;
    };
    static inline thread_local const StreamBinding* stream_binding_ = nullptr;

    bool advance_greedy_;
    void* context_;
    void (*prepare_)(void*) noexcept;
};

// Invoke the host continuation after graph replay or eager submission returns.
template <class Graphs>
class DecodeOverlapAfterSubmit : public Graphs {
public:
    template <class Work>
    void run(typename Graphs::Programs* programs, std::size_t stage, typename Graphs::Stream stream, Work&& work) {
        Graphs::run(programs, stage, stream, std::forward<Work>(work));
        DecodeOverlap::prepare_stream(stream);
    }
};

}  // namespace strix::serve
