#pragma once

#include "strix/env_flags.hpp"
#include "strix/spec/mtp/mtp_deferred_default.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string_view>

namespace strix::spec {

inline constexpr char mtp_resident_window_env[] = "STRIX_MTP_RESIDENT_WINDOW";

// The run's baseline resolution (--baseline or STRIX_BASELINE=1), published by the option validation before the
// process-once resident-window reader runs (the last published value wins; a reader that ran earlier keeps its value).
class MtpBaselineInput {
public:
    static void publish(bool baseline) noexcept { state().store(baseline); }
    [[nodiscard]] static bool baseline() noexcept { return state().load(); }

private:
    static std::atomic<bool>& state() noexcept { static std::atomic<bool> value{false}; return value; }
};

// Default of STRIX_MTP_RESIDENT_WINDOW: ON (bitwise EXACT, the same target tokens and logits as host-staged verify
// windows). OFF under YaRN (not audited; apps/qwen_yarn_admission.inc refuses an explicit 1) and under the baseline
// resolution. An explicit 0 turns it off everywhere; an explicit 1 is honoured here.
[[nodiscard]] constexpr bool mtp_resident_window_default_on(bool rotary_yarn, bool baseline) noexcept {
    return mtp_deferred_default_on(rotary_yarn) && !baseline;
}

[[nodiscard]] inline bool mtp_resident_window_enabled() {
    static const bool enabled = [] {
        const char* const raw = envcfg::lookup_unrecorded("STRIX_BASELINE");
        const bool baseline = MtpBaselineInput::baseline() || (raw && std::string_view(raw) == "1");
        return envcfg::flag(mtp_resident_window_env,
            mtp_resident_window_default_on(MtpRotaryInput::yarn(), baseline), EnvFlagMatch::exact);
    }();
    return enabled;
}

inline constexpr char mtp_window_graph_env[] = "STRIX_MTP_WINDOW_GRAPH";

[[nodiscard]] inline bool mtp_window_graph_enabled() {
    static const bool enabled = envcfg::flag(mtp_window_graph_env, false, EnvFlagMatch::exact);
    return enabled;
}

struct MtpResidentWindowLimits {
    std::uint32_t drafts = 0;
    std::uint32_t budget = 0;
    std::uint64_t position = 0;
    std::uint64_t capacity = 0;
    bool history_available = false;
};

// Only full, admitted owners. Tails and missing owners keep the eager verifier.
[[nodiscard]] constexpr bool mtp_resident_window_fits(
    std::uint32_t rows, const MtpResidentWindowLimits& limits) noexcept {
    return (rows == 2U || rows == 4U || rows == 8U) && limits.history_available &&
        limits.position < limits.capacity && rows <= limits.capacity - limits.position &&
        rows <= limits.budget && rows - 1U <= limits.drafts;
}

// Host collection of a resident window's draft words. The drafter stream publishes them to mapped host
// memory and records its readiness; the target window joins that readiness on the device only. A host
// consumer can run while the window is still being enqueued (the PLE n-gram lookup), before the target
// fence, so every collection first waits for the drafter's readiness: reading earlier returns the previous
// chain's words. Single-shot per window: the mid-window consumer and the completion hook (the captured batch
// inputs) read the same words, whose count must be the submitted chain depth.
class MtpResidentDraftCollection {
public:
    void open() noexcept {
        collected_ = false;
        words_ = {};
    }
    template <class WaitReady, class Collect>
    [[nodiscard]] std::span<const std::uint32_t> take(std::uint32_t count, WaitReady&& wait_ready, Collect&& collect) {
        if (!collected_) {
            wait_ready();
            words_ = collect();
            if (words_.size() != count) throw std::logic_error("MTP resident draft count changed");
            collected_ = true;
        }
        return words_;
    }
    [[nodiscard]] bool collected() const noexcept { return collected_; }

private:
    std::span<const std::uint32_t> words_;
    bool collected_ = false;
};

// Values that advance every round. They never belong to the replay key.
// pending is the row-0 input token; continuation_epoch names the device
// continuation packet generation the window was seeded from.
struct MtpWindowFrontier {
    std::uint64_t position = 0;
    std::uint32_t pending = 0;
    std::uint64_t continuation_epoch = 0;
    friend bool operator==(const MtpWindowFrontier&, const MtpWindowFrontier&) = default;
};

// How the captured launchers consume the frontier.
// host_scalars: kernels take the frontier as scalar arguments, so a program
// replays only at the frontier it was captured at.
// continuation_packet: every launcher reads the frontier from the shared
// device MtpContinuationPacket (spec/verify/device_window_accept.hpp), whose
// address and allocation generation the key holds; its epoch is checked on
// the device (mtp_continuation_matches). A program then replays across
// advancing frontiers without recapture.
// device_frontier: every launcher reads its advancing positions (and row-0
// token when host-fed) from an owner-managed device-visible frontier buffer
// whose address and allocation generation the key holds. The host updates the
// buffer before each replay, so a captured program replays across advancing
// frontiers that fit the captured capacity without recapture.
enum class MtpWindowFrontierSource : std::uint32_t { host_scalars, continuation_packet, device_frontier };

// Only what a captured program depends on: shape, model and kernel plan,
// allocations and the frontier source. Advancing scalars live in
// MtpWindowFrontier.
struct MtpWindowGraphKey {
    std::uint32_t rows = 0;
    std::uint32_t vocabulary_rows = 0;
    std::uint64_t capacity = 0;
    std::uint64_t execution = 0;
    std::uint64_t kernel_plan = 0;
    std::uint64_t allocation_generation = 0;
    std::array<std::uintptr_t, 5> bindings{};
    MtpWindowFrontierSource frontier_source = MtpWindowFrontierSource::host_scalars;
    std::uintptr_t frontier_packet = 0;
    std::uint64_t frontier_packet_generation = 0;
    friend bool operator==(const MtpWindowGraphKey&, const MtpWindowGraphKey&) = default;
};

[[nodiscard]] constexpr bool mtp_window_frontier_is_device(MtpWindowFrontierSource source) noexcept {
    return source == MtpWindowFrontierSource::continuation_packet ||
        source == MtpWindowFrontierSource::device_frontier;
}

// A host-scalar key names no packet; a device-frontier or packet key names a live, aligned one.
[[nodiscard]] constexpr bool mtp_window_graph_key_valid(const MtpWindowGraphKey& key) noexcept {
    if (key.frontier_source == MtpWindowFrontierSource::host_scalars)
        return key.frontier_packet == 0U && key.frontier_packet_generation == 0U;
    return mtp_window_frontier_is_device(key.frontier_source) &&
        key.frontier_packet != 0U && key.frontier_packet % alignof(std::uint64_t) == 0U &&
        key.frontier_packet_generation != 0U;
}

// The rows written from the frontier stay inside the captured capacity.
[[nodiscard]] constexpr bool mtp_window_frontier_fits(
    const MtpWindowGraphKey& key, const MtpWindowFrontier& frontier) noexcept {
    return frontier.position < key.capacity && key.rows <= key.capacity - frontier.position;
}

struct MtpWindowGraphInstall {
    MtpWindowGraphKey key;
    MtpWindowFrontier frontier;
};

enum class MtpWindowGraphAction { eager, capture, replay };

// One executable per owner: a different key never replays and never
// recaptures. Host-scalar programs replay only at their captured frontier;
// packet programs replay at any frontier that fits.
[[nodiscard]] constexpr MtpWindowGraphAction mtp_window_graph_action(bool admitted,
    const MtpWindowGraphInstall* installed, const MtpWindowGraphKey& key,
    const MtpWindowFrontier& frontier) noexcept {
    if (!admitted || !mtp_window_graph_key_valid(key)) return MtpWindowGraphAction::eager;
    const bool device_driven = mtp_window_frontier_is_device(key.frontier_source);
    if (device_driven && !mtp_window_frontier_fits(key, frontier)) return MtpWindowGraphAction::eager;
    if (!installed) return MtpWindowGraphAction::capture;
    if (!(installed->key == key)) return MtpWindowGraphAction::eager;
    return device_driven || installed->frontier == frontier ? MtpWindowGraphAction::replay : MtpWindowGraphAction::eager;
}

} // namespace strix::spec
