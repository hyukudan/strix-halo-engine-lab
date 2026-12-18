#include "strix/serve/packed_slot_cohort.hpp"
#include "strix/serve/serial_slot.hpp"
#include "strix/serve/serial_tp.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace serve = strix::serve;

void check(bool valid, std::string_view what) {
    if (!valid) throw std::runtime_error(std::string(what));
}

template <class Error, class Call>
void rejects(Call call) {
    try {
        call();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("expected rejection");
}

struct Native {
    enum class LogitRows { last, all };
    struct Rows {
        const float* logits = nullptr;
    };

    [[nodiscard]] std::uint32_t vocab() const { return 2U; }

    Rows forward_prefill(const std::uint32_t* ids, std::uint32_t n, LogitRows want) {
        check(!split && want == LogitRows::last, "prefill requires the replica");
        seen.insert(seen.end(), ids, ids + n);
        picks[0] = ids[n - 1U] % 2U;
        logits[0] = static_cast<float>(ids[n - 1U]);
        logits[1] = -logits[0];
        return {logits.data()};
    }

    Rows forward_rows(const std::uint32_t* ids, std::uint32_t n, LogitRows want) {
        check(split && want == LogitRows::all && pending.empty() && n <= picks.size(), "invalid native verify");
        pending.assign(ids, ids + n);
        for (std::uint32_t i = 0; i < n; ++i) {
            picks[i] = ids[i] % 2U;
            logits[2U * i] = static_cast<float>(ids[i]);
            logits[2U * i + 1U] = -logits[2U * i];
        }
        return {read_scores ? logits.data() : nullptr};
    }

    void read_top(Rows, std::uint32_t n, std::uint32_t* out) const { std::copy_n(picks.begin(), n, out); }
    void read_logits(Rows rows, std::uint32_t n, float* out) const { std::copy_n(rows.logits, n * vocab(), out); }
    void commit(std::uint32_t keep) {
        check(split && !pending.empty() && keep <= pending.size(), "invalid native frontier");
        seen.insert(seen.end(), pending.begin(), pending.begin() + keep);
        pending.clear();
    }

    bool split = false, read_scores = true;
    std::vector<std::uint32_t> seen, pending;
    std::array<std::uint32_t, 4> picks{};
    std::array<float, 8> logits{};
};

struct Events {
    unsigned prompt = 0, split = 0, drain = 0;
};

struct Phases {
    Events& events;
    void score_demand(Native& engine, bool read) const { engine.read_scores = read; }
    void recover_scores(Native& engine, Native::Rows& rows, unsigned count) const {
        check(count == engine.pending.size(), "recover the complete live window");
        rows.logits = engine.logits.data();
    }
    void begin_prompt(Native& engine) const {
        engine.split = false;
        engine.seen.clear();
        engine.pending.clear();
        ++events.prompt;
    }
    void begin_decode(Native& engine) const {
        check(!engine.split && !engine.seen.empty(), "split requires committed prompt rows");
        engine.split = true;
        ++events.split;
    }
    void finish_decode() const { ++events.drain; }
};

class CalibrationWire final : public strix::dist::Transport {
public:
    void send(std::span<const std::byte>) override { throw std::logic_error("unexpected probe send"); }
    void receive(std::span<std::byte>) override { throw std::logic_error("unexpected probe receive"); }
    std::string name() const override { return "calibration fixture"; }
    void exchange(std::span<const std::byte> out, std::span<std::byte> in) override {
        check(out.size() == in.size(), "probe must be symmetric");
        sizes.push_back(out.size());
        if (in.size() == sizeof(peer)) std::memcpy(in.data(), &peer, sizeof(peer));
        else std::ranges::copy(out, in.begin());
    }

    double peer = 11;
    std::vector<std::size_t> sizes;
};

struct FakeGather {
    unsigned agreements = 0;
    double agree_max(double value) {
        ++agreements;
        return value;
    }
};

void demand_windows() {
    Native native;
    Events events;
    serve::SerialSlot lane(native, Phases{events});
    serve::PackedSlotCohort backend(lane, 1U, 4U, 32U);
    backend.prefill(0U, std::array{1U, 2U}, true);
    for (bool read : {false, true, false}) {
        std::array<std::uint32_t, 2> picks{};
        backend.verify(std::array{serve::CohortGroup{0U, 2U, read}}, std::array{4U, 7U}, picks);
        check((lane.slot_rows().logits != nullptr) == read && picks == std::array{0U, 1U},
              "replicated score hint controls this window only");
        check(backend.read_row_logits(0U, 1U)[1] == -7.0F, "late read recovers pick-only logits");
        backend.commit(std::array{1U});
    }
}

void serial_lane() {
    Native native;
    Events events;
    serve::SerialSlot lane(native, Phases{events});
    lane.configure_slots(1U);
    rejects<std::invalid_argument>([&] { lane.configure_slots(2U); });
    const std::array group{strix::session::SlotRows{0U, 2U}};
    const std::array prompt{1U, 3U};
    std::array<std::uint32_t, 2> picks{};
    std::array<float, 2> logits{};
    rejects<std::logic_error>([&] { lane.forward_slots(group, prompt, 1U, picks); });
    lane.reset_slot(0U);
    lane.forward_slots(group, prompt, 1U, picks);
    lane.forward_slots(group, prompt, 1U, picks);
    check(picks[1] == 1U && events.split == 0U, "replica pieces publish only the final pick");
    rejects<std::invalid_argument>([&] { lane.read_slot_logits(0U, logits); });
    lane.read_slot_logits(1U, logits);
    check(logits == std::array{3.0F, -3.0F}, "prefill score offset");

    const std::array window{4U, 7U};
    lane.forward_slots(group, window, 0U, picks);
    check(picks == std::array{0U, 1U} && events.split == 1U && events.drain == 1U, "first split window");
    lane.read_slot_logits(1U, logits);
    check(logits == std::array{7.0F, -7.0F}, "verify score offset");
    rejects<std::logic_error>([&] { lane.forward_slots(group, window, 0U, picks); });
    rejects<std::invalid_argument>([&] { lane.commit_slots(std::array{3U}); });
    lane.commit_slots(std::array{1U});
    check(native.seen == std::vector{1U, 3U, 1U, 3U, 4U}, "only the accepted prefix is committed");
    rejects<std::invalid_argument>([&] { lane.read_slot_logits(1U, logits); });
    rejects<std::logic_error>([&] { lane.forward_slots(group, prompt, 1U, picks); });

    lane.forward_slots(group, window, 0U, picks);
    check(events.split == 1U && events.drain == 2U, "split runs once per prompt");
    lane.release_slot(0U);
    check(native.pending.empty() && native.seen.size() == 5U, "release discards the window");
    lane.reset_slot(0U);
    lane.forward_slots(group, window, 1U, picks);
    check(native.seen == std::vector{4U, 7U} && events.prompt == 2U, "second prompt resets the native lease");
    lane.forward_slots(group, prompt, 0U, picks);
    lane.commit_slots(std::array{2U});
    check(native.seen == std::vector{4U, 7U, 1U, 3U} && events.split == 2U && events.drain == 3U,
          "second request settles independently");
}

// A target-only lane can commit each decode row eagerly without a deferred window.
struct CommittedNative {
    enum class LogitRows { last, all };
    struct Rows {
        const float* logits = nullptr;
    };

    [[nodiscard]] std::uint32_t vocab() const { return 2U; }
    Rows forward_prefill(const std::uint32_t* ids, std::uint32_t n, LogitRows want) {
        check(want == LogitRows::last, "prefill publishes the last row");
        return run(ids, n);
    }
    Rows forward_commit(const std::uint32_t* ids, std::uint32_t n, LogitRows want) {
        check(want == LogitRows::last && n == 1U, "a committed decode step is one row");
        ++steps;
        return run(ids, n);
    }
    void read_top(Rows, std::uint32_t n, std::uint32_t* out) const {
        check(n == 1U, "one pick per committed call");
        *out = pick;
    }
    void read_logits(Rows rows, std::uint32_t n, float* out) const { std::copy_n(rows.logits, n * vocab(), out); }

    Rows run(const std::uint32_t* ids, std::uint32_t n) {
        seen.insert(seen.end(), ids, ids + n);
        pick = ids[n - 1U] % 2U;
        logits = {static_cast<float>(ids[n - 1U]), -static_cast<float>(ids[n - 1U])};
        return {logits.data()};
    }
    std::vector<std::uint32_t> seen;
    std::uint32_t pick = 0, steps = 0;
    std::array<float, 2> logits{};
};

struct CommittedPhases {
    static constexpr bool committed_rows = true;
    Events& events;
    void begin_prompt(CommittedNative& engine) const {
        engine.seen.clear();
        ++events.prompt;
    }
    void begin_decode(CommittedNative&) const { ++events.split; }
    void finish_decode() const { ++events.drain; }
};

void committed_lane() {
    static_assert(serve::serial_slot_commits_rows<CommittedPhases> && !serve::serial_slot_commits_rows<Phases>);
    CommittedNative native;
    Events events;
    serve::SerialSlot lane(native, CommittedPhases{events});
    lane.configure_slots(1U);
    const std::array prompt_group{strix::session::SlotRows{0U, 2U}};
    const std::array step_group{strix::session::SlotRows{0U, 1U}};
    const std::array prompt{1U, 3U};
    std::array<std::uint32_t, 2> picks{};
    const auto pick = std::span(picks).first(1U);
    std::array<float, 2> logits{};
    lane.reset_slot(0U);
    lane.forward_slots(prompt_group, prompt, 1U, picks);
    check(picks[1] == 1U && native.steps == 0U, "prompt pieces run the prefill");

    // A window of more than one row would need rows the engine can drop.
    const std::array window{4U, 7U};
    rejects<std::invalid_argument>([&] { lane.forward_slots(prompt_group, window, 0U, picks); });
    const std::array first{4U};
    lane.forward_slots(step_group, first, 0U, pick);
    check(picks[0] == 0U && native.steps == 1U && native.seen == std::vector{1U, 3U, 4U} && events.split == 1U,
          "a decode step commits its row when it runs");
    lane.read_slot_logits(0U, logits);
    check(logits == std::array{4.0F, -4.0F}, "committed step logits");
    rejects<std::logic_error>([&] { lane.forward_slots(step_group, first, 0U, pick); });
    rejects<std::invalid_argument>([&] { lane.commit_slots(std::array{2U}); });
    lane.commit_slots(std::array{1U});
    check(native.seen.size() == 3U, "keeping the row commits nothing twice");
    const std::array second{7U};
    lane.forward_slots(step_group, second, 0U, pick);
    check(picks[0] == 1U && native.seen == std::vector{1U, 3U, 4U, 7U} && events.split == 1U && events.drain == 2U,
          "the second step continues the committed state");

    // Dropping a row the engine already holds ends the request: no further step until the next prompt.
    lane.commit_slots(std::array{0U});
    rejects<std::logic_error>([&] { lane.forward_slots(step_group, first, 0U, pick); });
    lane.release_slot(0U);
    rejects<std::logic_error>([&] { lane.forward_slots(step_group, first, 0U, pick); });
    lane.reset_slot(0U);
    lane.forward_slots(prompt_group, prompt, 1U, picks);
    lane.forward_slots(step_group, first, 0U, pick);
    check(native.seen == std::vector{1U, 3U, 4U} && events.prompt == 2U, "the next prompt starts from a reset engine");
    // A release with the row still pending (cancellation) drops it the same way.
    lane.release_slot(0U);
    lane.reset_slot(0U);
    lane.forward_slots(prompt_group, prompt, 1U, picks);
    check(native.seen == std::vector{1U, 3U} && events.prompt == 3U, "a released lane serves its next request");
}

void policy() {
    check(serve::serial_tp_rates("240.5,220") == std::vector{240.5, 220.0}, "ordered declared rates");
    for (const auto* bad : {"", "1", ",1", "1,", "1,2,3", "1,0", "nan,2", "1,2junk"})
        rejects<std::invalid_argument>([&] { (void)serve::serial_tp_rates(bad); });
    check(serve::SerialTpCost{10.0, 9.0, 0.9}.faster(), "admit a measured gain");
    check(!serve::SerialTpCost{10.0, 9.0, 1.0}.faster(), "refuse a tie including control");
    check(!serve::SerialTpCost{10.0, 9.0, 1.1}.faster(), "refuse a control-adjusted loss");
    check(!serve::SerialTpCost{std::numeric_limits<double>::infinity(), 9.0, 0.0}.faster(), "refuse invalid wall");
    const auto schedule = serve::serial_tp_schedule(64U);
    check(schedule.prompt_slice == 64U && !schedule.forward_prompts && schedule.max_draft == 0 &&
          !schedule.context_draft && !schedule.sampled_drafts, "serial target-only schedule");

    const auto speculative = serve::serial_tp_schedule(64U, true);
    check(speculative.prompt_slice == 64U && !speculative.forward_prompts && speculative.max_draft > 0U &&
          speculative.context_draft && speculative.sampled_drafts, "serial leader drafts, replicated prompt stays separate");

    CalibrationWire wire;
    FakeGather gather;
    bool split = false;
    const auto activate = [&] { split = true; };
    const auto measure = [&] { return split ? 12.0 : 20.0; };
    std::ostringstream trace;
    rejects<std::runtime_error>([&] { serve::require_faster_serial_tp(gather, wire, measure, activate, trace); });
    check(split && gather.agreements == 2U &&
          trace.str().starts_with("serial tp serve: one_rank_ms=11 tensor_ms=12 ") &&
          trace.str().ends_with(" admitted=0\n"), "compare with the faster peer");
    check(wire.sizes == std::vector<std::size_t>{256, 256, 256, 256, sizeof(double)}, "probe shares the control shape");
    wire.peer = std::numeric_limits<double>::quiet_NaN();
    rejects<std::runtime_error>([&] { (void)serve::fastest_serial_tp_rank(wire, 1.0); });
}

}  // namespace

int main() {
    demand_windows();
    serial_lane();
    committed_lane();
    policy();
    std::cout << "serial TP slot tests passed\n";
}
