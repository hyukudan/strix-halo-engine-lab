#include "strix/dist/cooperative_slots.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <functional>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace strix::dist::coop;
void require(bool ok) {
    if (!ok) throw std::runtime_error("cooperative decode assertion");
}

// Single-threaded rendezvous. Pumping the helper inside the owner's receive
// makes the enqueue / transport / finish order deterministic even under CI.
struct Endpoint final : strix::dist::Transport {
    std::vector<std::byte> sent;
    std::deque<std::vector<std::byte>> frames;
    Endpoint* peer = nullptr;
    std::function<void()> pump;
    bool lost = false, corrupt = false;
    bool verifies_delivery() const noexcept override { return true; }
    std::string name() const override { return "fixture"; }
    void send(std::span<const std::byte> bytes) override { sent.assign(bytes.begin(), bytes.end()); frames.push_back(sent); }
    void receive(std::span<std::byte> bytes) override {
        if (lost) throw std::runtime_error("unavailable");
        if (pump) pump();
        require(!peer->frames.empty() && peer->frames.front().size() == bytes.size());
        std::ranges::copy(peer->frames.front(), bytes.begin());
        peer->frames.pop_front();
        if (corrupt) bytes.back() ^= std::byte{1};
    }
    void exchange(std::span<const std::byte>, std::span<std::byte>) override {
        throw std::logic_error("unexpected exchange");
    }
};

struct Bank {
    std::span<const float> data;
    unsigned vocab;
    bool pending = false;
    Slice slice{};
    Projection bind() {
        return {
            [this](Slice part) {
                require(!pending && part.count && part.first + part.count <= vocab);
                slice = part;
                pending = true;
            },
            [this](std::span<Candidate> out) {
                require(pending);
                pending = false;
                for (std::size_t r = 0; r < out.size(); ++r) {
                    const auto row = data.subspan(r * vocab, vocab);
                    auto best = slice.first;
                    for (auto i = slice.first; i < slice.first + slice.count; ++i) {
                        if (!std::isfinite(row[i])) { best = strix::pair::kNonFiniteId; break; }
                        if (row[i] > row[best]) best = i;
                    }
                    out[r] = {best == strix::pair::kNonFiniteId ? 0.0F : row[best], best, 0};
                }
            }};
    }
};

void window(unsigned capacity, unsigned v, bool stale_tail) {
    std::vector<float> logits(std::size_t{capacity} * v, -9.0F);
    unsigned n = capacity;
    const auto mid = v / 2U;
    for (unsigned r = 0; r < n; ++r) {
        auto row = std::span(logits).subspan(std::size_t{r} * v, v);
        row[mid - 1U] = -0.0F;
        row[mid] = 0.0F;
        if (r % 3U == 1U) row[v - 1U] = row[mid] = 3.0F;
        if (r % 3U == 2U) row[0] = row[mid - 1U] = 2.0F;
    }
    Bank local{logits, v}, remote{logits, v};
    Endpoint owner, helper;
    owner.peer = &helper;
    helper.peer = &owner;
    std::vector<std::byte> tx(Head::prefix + n * 4U, std::byte{7}), rx(tx.size());
    Head a(&owner, v, n, tx), b(&helper, v, n, rx);
    bool busy = false;
    unsigned calls = 0;
    owner.pump = [&] {
        require(local.pending && local.slice.first == 0 && local.slice.count == mid);
        ++calls;
        require(b.assist([&](auto hidden) {
            require(hidden.size() == n * 4U);
            require(std::equal(hidden.begin(), hidden.end(), a.hidden().begin()));
            return !busy;
        }, remote.bind()));
        require(helper.sent.size() == 16U * n);
    };
    Window picks{};
    const auto run = [&](Peer availability, Route expected) {
        const auto result = a.select(availability, local.bind(), std::span(picks).first(n));
        require(result == expected && !local.pending && !remote.pending);
        for (unsigned r = 0; r < n; ++r) {
            const auto row = std::span(logits).subspan(std::size_t{r} * v, v);
            const auto best = std::max_element(row.begin(), row.end());
            require(picks[r].id == static_cast<unsigned>(best - row.begin()));
            require(std::bit_cast<unsigned>(picks[r].value) == std::bit_cast<unsigned>(*best));
        }
    };
    run(Peer::busy, Route::local);
    run(Peer::absent, Route::local);
    require(calls == 0);
    run(Peer::idle, Route::split);
    require(remote.slice.first == mid && remote.slice.count == v - mid);
    busy = true;
    run(Peer::idle, Route::declined);
    busy = false;
    run(Peer::idle, Route::split);
    require(calls == 3);
    for (unsigned active : {1U, 2U, 3U, 4U, 7U, 8U, 16U, 1U}) {
        if (active > capacity) continue;
        n = active;
        run(Peer::idle, Route::split);
        require(std::signbit(picks.front().value));
        require(picks[n - 1U].ticket == calls * max_rows + n - 1U);
    }
    n = capacity;
    for (auto size : {0U, capacity + 1U}) {
        bool rejected = false;
        std::array<Candidate, max_rows + 1U> invalid{};
        try { (void)a.select(Peer::idle, local.bind(), std::span(invalid).first(size)); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected);
    }
    const auto refuses = [&] {
        picks.front().id = 777U;
        bool rejected = false;
        try { (void)a.select(Peer::idle, local.bind(), std::span(picks).first(n)); }
        catch (const std::runtime_error&) { rejected = true; }
        require(rejected && picks.front().id == 777U);
    };
    for (auto index : {0U, v - 1U}) {
        auto& value = logits[std::size_t{n - 1U} * v + index];
        const float saved = value;
        value = std::numeric_limits<float>::quiet_NaN();
        refuses();
        value = saved;
    }
    if (stale_tail) {
        // A stale ticket means the link is out of step: the owner drops it.
        owner.corrupt = true;
        refuses();
        owner.corrupt = false;
        require(!a.connected());
    } else {
        owner.lost = true;
        run(Peer::idle, Route::lost);
        require(!a.connected());
    }
    run(Peer::idle, Route::local);
}

void stop_and_shape() {
    Endpoint owner, helper;
    helper.peer = &owner;
    std::array<std::byte, Head::prefix + 4> tx{}, rx{};
    Head a(&owner, 5U, 1U, tx), b(&helper, 5U, 1U, rx);
    a.stop();
    require(!a.connected() && !b.assist({}, {}));
    for (unsigned rows : {0U, 3U, max_rows + 1U}) {
        bool rejected = false;
        try { (void)Head(nullptr, 5U, rows, tx); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected);
    }
}

void slots() {
    constexpr std::array<unsigned, 16> ids{7, 0, 3, 5, 6, 2, 1, 4, 7, 9, 3, 8, 6, 11, 1, 10};
    std::array<unsigned, 8> selected{};
    std::copy_n(ids.begin(), selected.size(), selected.begin());
    constexpr std::array<float, 8> weights{1, 2, 3, 4, 5, 6, 7, 8};
    const auto layout = grouped_slots(12, selected, weights);
    for (unsigned i = 0; i < 8; ++i) {
        const auto index = layout.order[i];
        const auto slot = std::find(selected.begin(), selected.end(), i) - selected.begin();
        require(layout.banks.at(index / 4U).at(index % 4U) == i);
        require(layout.scales.at(index) == weights.at(static_cast<std::size_t>(slot)));
    }
    selected[1] = selected[0];
    bool rejected = false;
    try { (void)grouped_slots(12, selected, weights); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected);
    rejected = false;
    try { (void)slot_plan(12, 8, selected, Peer::idle); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected);
    const auto first = slot_plan(12, 8, std::span(ids).first(8), Peer::idle);
    require(first[0].compute.size() == 4 && first[1].compute.size() == 4);
    const auto both = slot_plan(12, 8, ids, Peer::idle);
    std::array<unsigned, 12> owner{};
    owner.fill(2);
    std::array<unsigned, 16> seen{};
    for (unsigned rank = 0; rank < 2; ++rank) {
        for (const auto& job : both[rank].compute) {
            require(job.expert == ids.at(job.index) && job.row == job.index / 8U);
            require(owner[job.expert] == 2 || owner[job.expert] == rank);
            owner[job.expert] = rank;
            ++seen[job.index];
        }
    }
    require(both[0].combine.size() == ids.size());
    for (unsigned i = 0; i < ids.size(); ++i) require(seen[i] == 1 && both[0].combine[i] == i);
    require(slot_plan(12, 8, ids, Peer::busy)[1].compute.empty());
}
void admission() {
    auto set_env = [](const char* name, const char* value) {
#if defined(_WIN32)
        _putenv_s(name, value ? value : "");
#else
        if (value) setenv(name, value, 1);
        else unsetenv(name);
#endif
    };
    WidthAdmission policy;
    policy.link = {40, 0.0001, 4};
    for (unsigned r = 1; r <= max_rows; ++r) {
        policy.compute[r] = {0.06 * r, 0.03 * r, 0.001};
        require(policy.admits_rows(r, 4096U * r, 16384U * r) == (r > 1));
    }
    require(!policy.admits_rows(0, 1, 1) && !policy.admits_rows(17, 1, 1));
    policy.predict(8, 32, {1000000, 2000000}, 100, 100);
    require(policy.compute[1].single_ms == 0.1 && policy.compute[1].multi_ms == 0.05);
    require(policy.admits_rows(1, 4096, 16384));
    policy.predict(8, 32, {1000000, 0}, 100, 0);
    require(!policy.admits_rows(16, 1, 1));
    require(strix::pair::split::exact(join(WireMode{})));
    require(!strix::pair::split::exact(join(WireMode::fast_bf16_reduce)));
    require(!strix::pair::split::exact(join(WireMode::fast_int8_g256_reduce)));
    require(std::string_view(wire_mode_name(WireMode::exact_slots)) == "exact_slots");
    require(std::string_view(wire_mode_name(WireMode::fast_bf16_reduce)) == "fast_bf16_reduce");
    require(std::string_view(wire_mode_name(WireMode::fast_int8_g256_reduce)) == "int8_g256");
    require(reply_bytes_for(WireMode::exact_slots, 2U, 0U, 256U) == 4U);
    require(reply_bytes_for(WireMode::fast_bf16_reduce, 2U, 0U, 256U) == 4U);
    require(reply_bytes_for(WireMode::fast_int8_g256_reduce, 2U, 0U, 256U) == 4U);
    require(reply_bytes_for(WireMode::exact_slots, 2U, 4U, 256U) == 4096U);
    require(reply_bytes_for(WireMode::fast_bf16_reduce, 2U, 4U, 256U) == 1024U);
    require(reply_bytes_for(WireMode::fast_int8_g256_reduce, 2U, 4U, 256U) ==
            strix::pair::int8_g256_wire::wire_bytes(512U));
    require(resolve_wire_mode("exact_slots") == WireMode::exact_slots);
    require(resolve_wire_mode("fast_bf16_reduce") == WireMode::fast_bf16_reduce);
    require(resolve_wire_mode("int8_g256") == WireMode::fast_int8_g256_reduce);
    require(resolve_wire_mode("fast_int8_g256_reduce") == WireMode::fast_int8_g256_reduce);
    set_env("STRIX_TP2_WIRE_INT8", nullptr);
    require(default_wire_mode(false) == WireMode::exact_slots);
    require(default_wire_mode(true) == WireMode::fast_int8_g256_reduce);
    require(resolve_wire_mode("auto", false) == WireMode::fast_bf16_reduce);
    require(resolve_wire_mode("auto", true) == WireMode::fast_int8_g256_reduce);
    set_env("STRIX_TP2_WIRE_INT8", "1");
    require(default_wire_mode(false) == WireMode::fast_int8_g256_reduce);
    require(resolve_wire_mode("auto", false) == WireMode::fast_int8_g256_reduce);
    set_env("STRIX_TP2_WIRE_INT8", "0");
    require(default_wire_mode(true) == WireMode::exact_slots);
    require(resolve_wire_mode("auto", true) == WireMode::fast_bf16_reduce);
    set_env("STRIX_TP2_WIRE_INT8", nullptr);
    {
        bool rejected = false;
        try { (void)resolve_wire_mode("bogus"); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected);
    }
    constexpr std::array rates{1.0, 1.0};
    for (unsigned rows : {8U, 16U}) {
        std::vector<unsigned> ids(rows * 8U);
        for (unsigned i = 0; i < ids.size(); ++i) ids[i] = (i * 7U) % 19U;
        for (unsigned extra : {0U, 99U, 100U, 200U, 320U, 2100U}) {
            const auto plan = slot_plan(32, 8, ids, Peer::idle, {100, extra});
            const auto expected = strix::pair::split::assign_slots(19, 100, extra, rates);
            std::array<unsigned, 19> seen{};
            for (unsigned rank = 0; rank < 2; ++rank) {
                unsigned unique = 0;
                for (auto job : plan[rank].compute) {
                    require(job.expert == ids.at(job.index) && job.row == job.index / 8U);
                    auto& owner = seen.at(job.expert);
                    if (!owner) ++unique;
                    else require(owner == rank + 1U);
                    owner = rank + 1U;
                }
                require(unique == expected[rank]);
            }
        }
        require(slot_plan(32, 8, ids, Peer::absent)[1].compute.empty());
    }
}
} // namespace

int main() try {
    for (unsigned n : {1U, 2U, 3U, 4U, 7U, 8U, 16U})
        for (unsigned v : {9U, 200058U, 248320U})
            for (bool stale_tail : {false, true}) window(n, v, stale_tail);
    stop_and_shape();
    slots();
    admission();
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
