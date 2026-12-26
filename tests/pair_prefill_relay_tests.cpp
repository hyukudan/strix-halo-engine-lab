// Shared pieces of the pair route "prefill on the pair, decode on one rank" (looped models included):
// - layers::windows(prompt, width, tail) == the one-node chunks of session::prompt_windows::append_chunks;
// - core::LoopedLayers::run(a, 0, k) + run(a, k, visits) issues the same hooks and visits as run(a) for every k;
// - session::visit_state_regions: committed rows of a full cache, the live window of a ring (wrapped too), every history;
// - layers::prefill_relay on two in-process ranks: tail windows, seam bytes, every layer's state on the decoder once,
//   the head's first token, and a hello mismatch stops both ranks before any forward.
#include "core/looped_layers.hpp"
#include "strix/pair/first_token.hpp"
#include "strix/session/kv_row_append.hpp"
#include "strix/session/prompt_windows.hpp"

#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cstring>
#include <deque>
#include <exception>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {
namespace layers = strix::pair::layers;

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++failures; }
}

void windows_follow_one_node_chunks() {
    for (std::size_t prompt = 1; prompt <= 40; ++prompt)
        for (std::uint32_t width = 1; width <= 9; ++width)
            for (std::uint32_t tail = 0; tail <= 5; ++tail) {
                std::vector<std::uint32_t> ids(prompt, 1U);
                std::vector<std::uint32_t> chunks;
                strix::session::prompt_windows::append_chunks(std::span<const std::uint32_t>(ids), width,
                    [&](std::span<const std::uint32_t> chunk, bool) { chunks.push_back(static_cast<std::uint32_t>(chunk.size())); },
                    tail);
                const auto ws = layers::windows(prompt, width, tail);
                bool same = ws.size() == chunks.size();
                std::uint32_t at = 0;
                for (std::size_t i = 0; same && i < ws.size(); ++i) {
                    same = ws[i].rows == chunks[i] && ws[i].start == at;
                    at += ws[i].rows;
                }
                check(same && at == prompt, "pipeline windows differ from the one-node chunks");
                if (tail == 0U) check(ws.size() == (prompt + width - 1U) / width, "plain windows changed");
            }
}

struct Recorder {
    std::vector<std::string> events;
    void save_core_entry() { events.push_back("save"); }
    void capture_previous_pass(unsigned pass) { events.push_back("capture" + std::to_string(pass)); }
    void restore_core_entry() { events.push_back("restore"); }
    void run_layer(strix::core::LayerVisit v) {
        events.push_back("v" + std::to_string(v.logical_layer) + ":" + std::to_string(v.physical_layer) + "/" +
                         std::to_string(v.pass));
    }
};

struct HookRecorder {
    std::vector<std::string> events;
    void save_core_entry() { events.push_back("save"); }
    void capture_previous_pass(unsigned pass) { events.push_back("capture" + std::to_string(pass)); }
    void restore_core_entry() { events.push_back("restore"); }
    void on_pass_end(unsigned pass) { events.push_back("pass_end" + std::to_string(pass)); }
    void on_before_coda() { events.push_back("before_coda"); }
    void run_layer(strix::core::LayerVisit v) {
        events.push_back("v" + std::to_string(v.logical_layer) + ":" + std::to_string(v.physical_layer) + "/" +
                         std::to_string(v.pass));
    }
};

struct DampGateRecorder {
    std::vector<std::string> events;
    void on_pass_end(unsigned pass) { events.push_back("pass_end" + std::to_string(pass)); }
    void on_before_coda() { events.push_back("before_coda"); }
    void run_layer(strix::core::LayerVisit v) {
        events.push_back("v" + std::to_string(v.logical_layer) + ":" + std::to_string(v.physical_layer) + "/" +
                         std::to_string(v.pass));
    }
};

void looped_ranges_compose() {
    using Loop = strix::core::LoopedLayers<8, 2, 5, 3>;
    Recorder whole;
    Loop::run(whole);
    check(whole.events.size() == Loop::visits + 5U, "full walk event count");   // save + 2 x (capture, restore)
    for (unsigned k = 0; k <= Loop::visits; ++k) {
        Recorder split;
        Loop::run(split, 0U, k);
        Loop::run(split, k, Loop::visits);
        check(split.events == whole.events, "visit ranges do not compose to the full walk");
    }
    bool threw = false;
    try { Recorder r; Loop::run(r, 3U, Loop::visits + 1U); } catch (const std::out_of_range&) { threw = true; }
    check(threw, "range past the last visit accepted");

    // LoopedLayers::run with optional on_pass_end / on_before_coda hooks.
    HookRecorder ct_whole;
    Loop::run(ct_whole);
    // 14 visits + save + 2 x (capture, restore) + 3 x pass_end + 1 x before_coda = 23 events.
    check(ct_whole.events.size() == Loop::visits + 5U + 3U + 1U, "compile-time optional hook count");
    for (unsigned k = 0; k <= Loop::visits; ++k) {
        HookRecorder split;
        Loop::run(split, 0U, k);
        Loop::run(split, k, Loop::visits);
        check(split.events == ct_whole.events, "compile-time optional hooks do not compose across cut");
    }

    // Runtime run_loop_plan with restore_entry (per_pass and shared_first).
    for (const auto kv : {strix::core::LoopKv::per_pass, strix::core::LoopKv::shared_first}) {
        const strix::core::LoopPlan rt{8, 2, 5, 3, kv};
        HookRecorder rt_whole;
        strix::core::run_loop_plan(rt, rt_whole);
        check(rt_whole.events == ct_whole.events, "run_loop_plan matches LoopedLayers::run");
        for (unsigned k = 0; k <= rt.visits(); ++k) {
            HookRecorder split;
            strix::core::run_loop_plan(rt, split, 0U, k);
            strix::core::run_loop_plan(rt, split, k, rt.visits());
            check(split.events == rt_whole.events, "run_loop_plan ranges do not compose across cut");
        }
    }

    // Runtime run_loop_plan with prefix_window + damp_gate (no save/capture/restore hooks required).
    strix::core::LoopPlan damp{8, 2, 5, 2, strix::core::LoopKv::prefix_window};
    damp.kv_window = 128U;
    damp.mix = strix::core::LoopMix::damp_gate;
    DampGateRecorder d_whole;
    strix::core::run_loop_plan(damp, d_whole);
    const std::vector<std::string> expected_damp{
        "v0:0/0", "v1:1/0",
        "v2:2/0", "v3:3/0", "v4:4/0", "pass_end0",
        "v5:2/1", "v6:3/1", "v7:4/1", "pass_end1",
        "before_coda", "v8:5/0", "v9:6/0", "v10:7/0",
    };
    check(d_whole.events == expected_damp, "damp_gate event sequence");
    for (unsigned k = 0; k <= damp.visits(); ++k) {
        DampGateRecorder split;
        strix::core::run_loop_plan(damp, split, 0U, k);
        strix::core::run_loop_plan(damp, split, k, damp.visits());
        check(split.events == d_whole.events, "damp_gate ranges do not compose across cut");
    }

    threw = false;
    try { DampGateRecorder r; strix::core::run_loop_plan(strix::core::LoopPlan{4, 2, 5, 2}, r); }
    catch (const std::invalid_argument&) { threw = true; }
    check(threw, "run_loop_plan rejects invalid plan");
    threw = false;
    try { DampGateRecorder r; strix::core::run_loop_plan(damp, r, 0U, damp.visits() + 1U); }
    catch (const std::out_of_range&) { threw = true; }
    check(threw, "run_loop_plan rejects range past last visit");
}

struct Traits {
    using Visit = strix::core::LayerVisit;
    using Loop = strix::core::LoopedLayers<4, 1, 3, 2>;
    static constexpr auto schedule() { return Loop::schedule(); }
    static constexpr unsigned index(Visit v) { return v.logical_layer; }
    static constexpr bool valid(Visit v) { return Loop::valid_visit(v); }
    static constexpr strix::session::VisitCacheLayout<2> layout(Visit v, unsigned context, unsigned max_chunk) {
        const unsigned window = v.physical_layer % 2U == 0U ? 4U : 0U;   // even layers windowed
        return strix::session::make_visit_cache_layout(context, max_chunk, 8U, window, std::array{8U, 3U}, 2U);
    }
};

void visit_state_regions_cover_state() {
    const strix::session::VisitCachePlan<Traits> plan(64U, 4U);
    for (const auto v : Traits::schedule()) {
        const auto& layout = plan.visit(v);
        for (const unsigned committed : {0U, 3U, 5U, 7U, 10U, 64U}) {
            const auto regions = strix::session::visit_state_regions(plan, v, committed);
            // A ring exports its last `window` positions only, a full cache every committed row.
            const unsigned first = layout.kv.ring != 0U && committed > layout.window ? committed - layout.window : 0U;
            const unsigned last = std::min<unsigned>(committed, layout.kv.ring != 0U ? committed : layout.kv_rows);
            const std::uint64_t kv_rows = last - first;
            std::uint64_t want = kv_rows * layout.kv.width * 2U * 2U + (layout.convolution_elements(0) +
                                                                       layout.convolution_elements(1)) * 4U;
            check(strix::session::visit_state_bytes(plan, v, committed) == want, "visit state bytes");
            const auto full_rows = layout.kv.ring != 0U ? layout.kv_rows : last;
            const auto histories = (layout.convolution_elements(0) + layout.convolution_elements(1)) * 4U;
            check(strix::session::visit_state_bytes(plan, v, committed, false) ==
                      std::uint64_t{full_rows} * layout.kv.width * 4U + histories,
                  "relay off switch restores the full ring image");
            // Every exported KV element is the slot of a live position, each live position once per plane.
            std::array<std::vector<unsigned>, 2> seen;
            for (const auto& r : regions) {
                if (r.plane == strix::session::VisitStatePlane::history) continue;
                const auto plane = r.plane == strix::session::VisitStatePlane::keys ? 0U : 1U;
                check(r.offset >= layout.kv_offset && (r.offset - layout.kv_offset) % layout.kv.width == 0U &&
                      r.elements % layout.kv.width == 0U, "kv region rows");
                for (std::uint64_t s = 0; s < r.elements / layout.kv.width; ++s)
                    seen[plane].push_back(static_cast<unsigned>((r.offset - layout.kv_offset) / layout.kv.width + s));
            }
            for (auto& slots : seen) {
                std::vector<unsigned> live;
                for (unsigned p = first; p < last; ++p) live.push_back(layout.kv.ring != 0U ? p % layout.kv.ring : p);
                std::ranges::sort(slots);
                std::ranges::sort(live);
                check(slots == live, "kv regions == the slots of the live positions");
            }
            if (layout.kv.ring != 0U && committed == 10U) check(regions.size() == 2U * 2U + 2U, "wrapped ring: two spans");
        }
    }
}

struct Wire {
    std::mutex mutex;
    std::condition_variable ready;
    std::array<std::deque<std::vector<std::byte>>, 2> messages;
    bool cancelled = false;
};
class FakeLink final : public strix::dist::Transport {
public:
    FakeLink(Wire& wire, unsigned rank) : wire_(wire), rank_(rank) {}
    void send(std::span<const std::byte> data) override {
        const std::lock_guard lock(wire_.mutex);
        if (wire_.cancelled) throw std::runtime_error("fake link cancelled");
        wire_.messages[rank_].emplace_back(data.begin(), data.end());
        wire_.ready.notify_all();
    }
    void receive(std::span<std::byte> out) override {
        std::unique_lock lock(wire_.mutex);
        auto& incoming = wire_.messages[1U - rank_];
        if (!wire_.ready.wait_for(lock, std::chrono::seconds(10), [&] { return wire_.cancelled || !incoming.empty(); }))
            throw std::runtime_error("fake link timed out");
        if (incoming.empty() || incoming.front().size() != out.size()) throw std::runtime_error("fake link framing");
        std::copy(incoming.front().begin(), incoming.front().end(), out.begin());
        incoming.pop_front();
    }
    void exchange(std::span<const std::byte> out, std::span<std::byte> in) override { send(out); receive(in); }
    std::string name() const override { return "fake"; }
    bool supports_peer_abort() const noexcept override { return true; }
    void abort(const std::string&) override {
        const std::lock_guard lock(wire_.mutex);
        wire_.cancelled = true;
        wire_.ready.notify_all();
    }
private:
    Wire& wire_;
    unsigned rank_;
};

// Fake model: `L` layers, one float per row; layer l adds l + 1 and records its state as the sum of its inputs.
void prefill_relay_two_ranks(bool mismatch) {
    constexpr std::uint32_t L = 6, cut = 3, width = 3, tail = 1;
    const std::vector<std::uint32_t> prompt{5, 9, 2, 7, 11, 4, 8};   // windows 3 + 4 (tail absorbed)
    // One-rank reference: per-layer state and the last row's value.
    std::array<float, L> ref_state{};
    float ref_last = 0;
    for (const auto t : prompt) {
        float v = static_cast<float>(t);
        for (std::uint32_t l = 0; l < L; ++l) { ref_state[l] += v; v += static_cast<float>(l + 1U); }
        ref_last = v;
    }
    Wire wire;
    std::array<std::uint32_t, 2> tokens{}, forwards{};
    std::array<std::vector<std::uint32_t>, 2> window_rows;
    std::array<std::array<float, L>, 2> state{};
    std::array<unsigned, 2> seam_checksums{};   // binder checksum calls on seam pieces (payload > one relay float)
    std::array<std::exception_ptr, 2> errors{};
    {
        std::array<std::jthread, 2> threads;
        for (std::uint32_t rank = 0; rank < 2U; ++rank)
            threads[rank] = std::jthread([&, rank] {
                try {
                    FakeLink link(wire, rank);
                    std::vector<float> rows(width + tail);
                    float last = 0;
                    layers::Placement place{{0U, cut, L}, rank};
                    layers::FirstTokenSpec spec;
                    spec.protocol = 1; spec.cut = cut; spec.layers = L; spec.context = 64; spec.prefill_rows = width;
                    spec.vocab = 1000; spec.row_bytes = sizeof(float); spec.gpu_arch = "cpu";
                    layers::FirstTokenOps ops;
                    ops.forward = [&](std::span<const std::uint32_t> ids, const layers::Window& w, std::uint32_t first,
                                      std::uint32_t end, bool head) {
                        ++forwards[rank];
                        window_rows[rank].push_back(w.rows);
                        for (std::size_t i = 0; i < ids.size(); ++i) {
                            float v = first == 0U ? static_cast<float>(ids[i]) : rows[i];
                            for (auto l = first; l < end; ++l) { state[rank][l] += v; v += static_cast<float>(l + 1U); }
                            rows[i] = v;
                        }
                        if (head) last = rows[ids.size() - 1U];
                    };
                    ops.seam = [&](strix::pair::PipeFrame& f, bool save, std::size_t bytes) {
                        if (save) std::memcpy(f.payload.data(), rows.data(), bytes);
                        else std::memcpy(rows.data(), f.payload.data(), bytes);
                    };
                    ops.fence = [] {};
                    ops.top = [&] { return static_cast<std::uint32_t>(last); };
                    layers::RelayOps relay;
                    relay.save = [&](std::uint32_t l) {
                        std::vector<std::byte> b(sizeof(float));
                        std::memcpy(b.data(), &state[rank][l], sizeof(float));
                        return b;
                    };
                    relay.load = [&](std::uint32_t l, std::span<const std::byte> b) {
                        std::memcpy(&state[rank][l], b.data(), sizeof(float));
                    };
                    relay.layer_bytes = [](std::uint32_t) { return std::uint64_t{sizeof(float)}; };
                    relay.checksum = [&seam_checksums, rank](std::span<const std::byte> b) {
                        if (b.size() > sizeof(float)) ++seam_checksums[rank];
                        strix::pair::SeamCrc c;
                        c.update(b);
                        return c.value();
                    };
                    const std::string assets(64U, rank == 1U && mismatch ? 'b' : 'a');
                    const auto r = layers::prefill_relay(place, rank, 1U, prompt, spec, tail, assets, "fake-fp32", link, ops,
                                                         relay);
                    tokens[rank] = r.token;
                } catch (...) {
                    errors[rank] = std::current_exception();
                }
            });
    }
    if (mismatch) {
        check(errors[0] && errors[1] && forwards[0] == 0U && forwards[1] == 0U, "hello mismatch did not stop both ranks");
        return;
    }
    for (const auto& e : errors)
        if (e) { try { std::rethrow_exception(e); } catch (const std::exception& x) { std::fprintf(stderr, "rank error: %s\n", x.what()); } ++failures; return; }
    check(window_rows[0] == std::vector<std::uint32_t>{3U, 4U} && window_rows[1] == window_rows[0], "tail windows");
    // The seam pipe takes the binder's checksum (prefill_two_stage -> Pipe), not only the relay: one piece per window.
    check(seam_checksums[0] == 2U && seam_checksums[1] == 2U, "seam pieces use the binder checksum");
    check(tokens[1] == static_cast<std::uint32_t>(ref_last) && tokens[0] == 0U, "decoder first token");
    check(std::memcmp(state[1].data(), ref_state.data(), sizeof(ref_state)) == 0, "decoder state != one-rank state");
}
} // namespace

int main() {
    windows_follow_one_node_chunks();
    looped_ranges_compose();
    visit_state_regions_cover_state();
    prefill_relay_two_ranks(false);
    prefill_relay_two_ranks(true);
    if (failures) { std::fprintf(stderr, "%d failure(s)\n", failures); return 1; }
    std::puts("pair prefill relay tests: PASS");
    return 0;
}
