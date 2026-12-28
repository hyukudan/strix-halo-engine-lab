#include "strix/engram/async_prefetcher.hpp"
#include "strix/serve/slot_model_runtime.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "FAIL line " << line << ": " << expr << "\n";
        ++g_failures;
    }
}

#define CHECK(expr) check(static_cast<bool>(expr), #expr, __LINE__)

// ---- Lightweight backend-agnostic mock Forward satisfying SlotEngine / RetainingSlotEngine / RowsTarget / DflySource ----
struct MockForward {
    struct Config {
        std::uint32_t hidden = 4U;
        std::uint32_t vocab = 8U;
    };
    struct NextnOut {
        const std::uint32_t* top = nullptr;
        const float* hidden_pre = nullptr;
        const float* hidden_post = nullptr;
    };

    Config cfg{};
    std::uint32_t context = 64U;
    std::uint32_t pos = 0U;
    std::uint32_t configured_slots = 0U;
    std::uint32_t configured_prefill_cap = 0U;
    std::uint32_t bound_slot = 0U;
    bool nextn_enabled = false;
    bool dfly_enabled = true;
    bool dfly_conf = true;

    std::vector<std::uint32_t> slot_pos;
    std::vector<std::uint32_t> greedy_buf;
    std::vector<float> logits_buf;
    std::vector<float> prompt_logits_buf;
    std::vector<float> hidden_buf;
    std::vector<std::uint32_t> last_commit;
    std::uint32_t last_rows_commit = 0U;
    std::uint32_t dfly_hidden_calls = 0U;
    std::uint32_t dfly_block_calls = 0U;
    std::uint32_t clear_slot_calls = 0U;
    std::function<void(const float*, std::uint32_t, std::uint32_t)> prompt_sink;

    MockForward() {
        prompt_logits_buf.assign(cfg.vocab, 0.0F);
        prompt_logits_buf[3] = 5.0F;  // argmax = 3
        hidden_buf.assign(std::size_t{16U} * cfg.hidden, 1.0F);
        logits_buf.assign(std::size_t{16U} * cfg.vocab, 0.0F);
    }

    [[nodiscard]] const Config& config() const noexcept { return cfg; }
    [[nodiscard]] std::uint32_t max_positions() const noexcept { return context; }
    [[nodiscard]] std::uint32_t position() const noexcept { return pos; }
    [[nodiscard]] bool has_nextn() const noexcept { return nextn_enabled; }
    [[nodiscard]] bool has_dfly() const noexcept { return dfly_enabled; }
    [[nodiscard]] bool dfly_confidence() const noexcept { return dfly_conf; }

    void configure_slots(std::uint32_t n, std::uint32_t prefill_cap) {
        configured_slots = n;
        configured_prefill_cap = prefill_cap;
        slot_pos.assign(n, 0U);
    }
    void reset_slot(std::uint32_t slot) { slot_pos.at(slot) = 0U; }
    void bind_slot(std::uint32_t slot) { bound_slot = slot; }
    void clear_slot_image(std::uint32_t) { ++clear_slot_calls; }
    [[nodiscard]] std::uint64_t slot_committed(std::uint32_t slot) const { return slot_pos.at(slot); }

    const float* forward_slots(const strix::session::SlotRows* groups, std::uint32_t n,
                               const std::uint32_t* ids, std::uint32_t prompts) {
        std::uint32_t total = 0U;
        for (std::uint32_t i = 0U; i < n; ++i) {
            total += groups[i].rows;
            if (i < prompts) slot_pos.at(groups[i].slot) += groups[i].rows;
        }
        greedy_buf.resize(total);
        for (std::uint32_t r = 0U; r < total; ++r) {
            greedy_buf[r] = (ids[r] + 1U) % cfg.vocab;
        }
        if (hidden_buf.size() < std::size_t{total} * cfg.hidden) {
            hidden_buf.assign(std::size_t{total} * cfg.hidden, 1.0F);
        }
        if (logits_buf.size() < std::size_t{total} * cfg.vocab) {
            logits_buf.assign(std::size_t{total} * cfg.vocab, 0.0F);
        }
        for (std::uint32_t r = 0U; r < total; ++r) {
            for (std::uint32_t v = 0U; v < cfg.vocab; ++v) {
                logits_buf[std::size_t{r} * cfg.vocab + v] = (v == greedy_buf[r]) ? 4.0F : 0.0F;
            }
        }
        return hidden_buf.data();
    }

    void commit_slots(const std::uint32_t* keep) {
        last_commit.assign(keep, keep + configured_slots);
    }

    [[nodiscard]] const std::vector<float>& slot_prompt_logits() const noexcept { return prompt_logits_buf; }
    [[nodiscard]] std::span<const std::uint32_t> rows_greedy() const noexcept { return greedy_buf; }
    [[nodiscard]] const float* rows_logits_device() const noexcept { return logits_buf.data(); }
    [[nodiscard]] const float* rows_hidden() const noexcept { return hidden_buf.data(); }

    void forward_rows(std::span<const std::uint32_t> tokens, bool, bool = false) {
        greedy_buf.resize(tokens.size());
        logits_buf.assign(tokens.size() * cfg.vocab, 0.0F);
        for (std::size_t r = 0U; r < tokens.size(); ++r) {
            const std::uint32_t pick = (tokens[r] + 2U) % cfg.vocab;
            greedy_buf[r] = pick;
            logits_buf[r * cfg.vocab + pick] = 7.0F;
        }
    }

    void commit_rows(std::uint32_t k) {
        last_rows_commit = k;
        pos += k;
    }

    void read_f32(const float* device, std::size_t floats, float* host) const {
        if (floats > 0U) std::memcpy(host, device, floats * sizeof(float));
    }
    void write_f32(float* device, const float* host, std::size_t floats) const {
        if (floats > 0U) std::memcpy(device, host, floats * sizeof(float));
    }
    void read_ids(const std::uint32_t* device, std::uint32_t n, std::uint32_t* host) const {
        if (n > 0U) std::memcpy(host, device, n * sizeof(std::uint32_t));
    }
    float* alloc_f32(std::size_t n) { return new float[n]{}; }
    void free_f32(float* p) { delete[] p; }
    void copy_f32_async(float* d, const float* src, std::size_t n) {
        if (n > 0U) std::memcpy(d, src, n * sizeof(float));
    }
    NextnOut nextn_rows(const std::uint32_t*, const float*, std::uint32_t, std::uint32_t, bool) {
        return {greedy_buf.data(), hidden_buf.data(), hidden_buf.data()};
    }

    // Slot state retention hooks
    [[nodiscard]] std::size_t slot_state_bytes(std::uint32_t rows) const noexcept {
        return std::size_t{rows} * sizeof(std::uint32_t) + sizeof(std::uint32_t);
    }
    void export_slot_state(std::uint32_t lane, std::uint32_t rows, std::vector<std::byte>& out) const {
        out.resize(slot_state_bytes(rows));
        std::memset(out.data(), static_cast<int>(lane + 1U), out.size());
    }
    void import_slot_state(std::uint32_t lane, std::uint32_t rows, const std::vector<std::byte>& in) {
        if (in.size() != slot_state_bytes(rows)) throw std::invalid_argument("bad state size");
        slot_pos.at(lane) = rows;
    }
    [[nodiscard]] std::string slot_state_layout() const { return "mock-slot-v1"; }

    // Parallel block drafter (DFly) hooks
    [[nodiscard]] strix::spec::BlockPolicy dfly_policy() const {
        return strix::spec::hy4_dfly2_v41();
    }
    [[nodiscard]] bool dfly_room(std::uint64_t p, std::uint32_t width) const noexcept {
        return width >= 2U && p + width <= context;
    }
    void set_prompt_hidden(std::function<void(const float*, std::uint32_t, std::uint32_t)> sink) {
        prompt_sink = std::move(sink);
    }
    void dfly_hidden(const float*, std::uint32_t) { ++dfly_hidden_calls; }
    void dfly_block(std::uint32_t anchor, std::uint32_t, std::uint32_t k,
                    std::uint32_t* proposals, float* conf) {
        ++dfly_block_calls;
        for (std::uint32_t i = 0U; i < k; ++i) {
            proposals[i] = (anchor + i + 1U) % cfg.vocab;
            if (conf) conf[i] = 0.9F;
        }
    }
};

// ---- DFly-only mock Forward with ZERO MTP / NextN methods (no nextn_rows/alloc_f32/free_f32/copy_f32_async/read_ids) ----
struct DflyOnlyMockForward {
    struct Config {
        std::uint32_t hidden = 4U;
        std::uint32_t vocab = 8U;
    };

    Config cfg{};
    std::uint32_t context = 64U;
    std::uint32_t configured_slots = 0U;
    std::uint32_t configured_prefill_cap = 0U;
    std::uint32_t bound_slot = 0U;
    bool dfly_enabled = true;
    bool dfly_conf = true;

    std::vector<std::uint32_t> slot_pos;
    std::vector<std::uint32_t> greedy_buf;
    std::vector<float> prompt_logits_buf;
    std::vector<float> hidden_buf;
    std::uint32_t dfly_block_calls = 0U;

    DflyOnlyMockForward() {
        prompt_logits_buf.assign(cfg.vocab, 0.0F);
        prompt_logits_buf[2] = 6.0F;  // argmax = 2
        hidden_buf.assign(std::size_t{16U} * cfg.hidden, 1.0F);
    }

    [[nodiscard]] const Config& config() const noexcept { return cfg; }
    [[nodiscard]] std::uint32_t max_positions() const noexcept { return context; }
    [[nodiscard]] bool has_dfly() const noexcept { return dfly_enabled; }
    [[nodiscard]] bool dfly_confidence() const noexcept { return dfly_conf; }

    void configure_slots(std::uint32_t n, std::uint32_t prefill_cap) {
        configured_slots = n;
        configured_prefill_cap = prefill_cap;
        slot_pos.assign(n, 0U);
    }
    void reset_slot(std::uint32_t slot) { slot_pos.at(slot) = 0U; }
    void bind_slot(std::uint32_t slot) { bound_slot = slot; }
    [[nodiscard]] std::uint64_t slot_committed(std::uint32_t slot) const { return slot_pos.at(slot); }

    const float* forward_slots(const strix::session::SlotRows* groups, std::uint32_t n,
                               const std::uint32_t* ids, std::uint32_t prompts) {
        std::uint32_t total = 0U;
        for (std::uint32_t i = 0U; i < n; ++i) {
            total += groups[i].rows;
            if (i < prompts) slot_pos.at(groups[i].slot) += groups[i].rows;
        }
        greedy_buf.resize(total);
        for (std::uint32_t r = 0U; r < total; ++r) {
            greedy_buf[r] = (ids[r] + 1U) % cfg.vocab;
        }
        if (hidden_buf.size() < std::size_t{total} * cfg.hidden) {
            hidden_buf.assign(std::size_t{total} * cfg.hidden, 1.0F);
        }
        return hidden_buf.data();
    }

    void commit_slots(const std::uint32_t*) {}
    [[nodiscard]] const std::vector<float>& slot_prompt_logits() const noexcept { return prompt_logits_buf; }
    [[nodiscard]] std::span<const std::uint32_t> rows_greedy() const noexcept { return greedy_buf; }

    [[nodiscard]] strix::spec::BlockPolicy dfly_policy() const {
        return strix::spec::hy4_dfly2_v41();
    }
    [[nodiscard]] bool dfly_room(std::uint64_t p, std::uint32_t width) const noexcept {
        return width >= 2U && p + width <= context;
    }
    void dfly_block(std::uint32_t anchor, std::uint32_t, std::uint32_t k,
                    std::uint32_t* proposals, float* conf) {
        ++dfly_block_calls;
        for (std::uint32_t i = 0U; i < k; ++i) {
            proposals[i] = (anchor + i + 1U) % cfg.vocab;
            if (conf) conf[i] = 0.85F;
        }
    }
};

// ---- Test 1: AsyncPrefetcher FIFO ordering & per-layer incremental readiness ---------------------------------------
void test_async_prefetcher_ordering() {
    std::mutex order_mu;
    std::vector<std::uint32_t> executed_layers;
    std::condition_variable release_cv;
    bool allow_layer11 = false;

    strix::engram::AsyncPrefetcher prefetcher(
        [&](const strix::engram::PrefetchKey& key) {
            if (key.layer == 11U) {
                std::unique_lock<std::mutex> lk(order_mu);
                release_cv.wait(lk, [&] { return allow_layer11; });
            }
            std::lock_guard<std::mutex> lk(order_mu);
            executed_layers.push_back(key.layer);
        },
        /*max_queue_depth=*/4U);

    CHECK(!prefetcher.started());
    CHECK(prefetcher.is_layer_ready(1U));
    CHECK(prefetcher.wait_for_layer(99U) == strix::engram::AsyncPrefetcher::WaitStatus::none);

    const auto t1 = prefetcher.prefetch({.layer = 1U, .pos0 = 10U, .rows = 4U, .speculative = false});
    const auto t2 = prefetcher.prefetch({.layer = 11U, .pos0 = 10U, .rows = 4U, .speculative = false});
    const auto t3 = prefetcher.prefetch({.layer = 21U, .pos0 = 10U, .rows = 4U, .speculative = false});
    const auto t4 = prefetcher.prefetch({.layer = 31U, .pos0 = 10U, .rows = 4U, .speculative = false});
    CHECK(t1 < t2 && t2 < t3 && t3 < t4);
    CHECK(prefetcher.started());

    // Layer 1 must wake and finish BEFORE layer 11 is released!
    CHECK(prefetcher.wait_for_layer(1U) == strix::engram::AsyncPrefetcher::WaitStatus::completed);
    CHECK(prefetcher.is_layer_ready(1U));
    CHECK(!prefetcher.is_layer_ready(11U));
    CHECK(!prefetcher.is_layer_ready(21U));
    {
        std::lock_guard<std::mutex> lk(order_mu);
        CHECK(executed_layers.size() == 1U && executed_layers[0] == 1U);
        allow_layer11 = true;
    }
    release_cv.notify_all();

    CHECK(prefetcher.wait_for_layer(31U) == strix::engram::AsyncPrefetcher::WaitStatus::completed);
    prefetcher.wait_idle();

    {
        std::lock_guard<std::mutex> lk(order_mu);
        const std::vector<std::uint32_t> expected{1U, 11U, 21U, 31U};
        CHECK(executed_layers == expected);
    }

    const auto st = prefetcher.stats();
    CHECK(st.submitted == 4ULL);
    CHECK(st.completed == 4ULL);
    CHECK(st.cancelled == 0ULL);
    CHECK(st.failed == 0ULL);
    CHECK(st.pending == 0U);
    CHECK(!st.in_flight);
}

// ---- Test 2: AsyncPrefetcher bounded queue backpressure & try_prefetch ---------------------------------------------
void test_async_prefetcher_bounded_queue() {
    std::mutex gate_mu;
    std::condition_variable gate_cv;
    bool started_first = false;
    bool release_first = false;

    strix::engram::AsyncPrefetcher prefetcher(/*max_queue_depth=*/2U);
    CHECK(prefetcher.max_queue_depth() == 2U);

    // Job 0 runs on the worker and blocks until release_first.
    prefetcher.prefetch({.layer = 1U}, [&] {
        std::unique_lock<std::mutex> lk(gate_mu);
        started_first = true;
        gate_cv.notify_all();
        gate_cv.wait(lk, [&] { return release_first; });
    });
    {
        std::unique_lock<std::mutex> lk(gate_mu);
        gate_cv.wait(lk, [&] { return started_first; });
    }

    // Fill the bounded queue of depth 2.
    auto r1 = prefetcher.try_prefetch({.layer = 11U}, [](const strix::engram::PrefetchKey&) {});
    auto r2 = prefetcher.try_prefetch({.layer = 21U}, [](const strix::engram::PrefetchKey&) {});
    auto r3 = prefetcher.try_prefetch({.layer = 31U}, [](const strix::engram::PrefetchKey&) {});
    CHECK(r1.has_value());
    CHECK(r2.has_value());
    CHECK(!r3.has_value());  // Queue is full!

    // Blocking prefetch on a producer thread must wait until space opens.
    std::atomic<bool> producer_enqueued{false};
    std::thread producer([&] {
        prefetcher.prefetch({.layer = 31U}, [](const strix::engram::PrefetchKey&) {});
        producer_enqueued.store(true);
    });

    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    CHECK(!producer_enqueued.load());

    {
        std::lock_guard<std::mutex> lk(gate_mu);
        release_first = true;
    }
    gate_cv.notify_all();
    producer.join();
    CHECK(producer_enqueued.load());

    prefetcher.wait_idle();
    CHECK(prefetcher.stats().completed == 4ULL);
}

// ---- Test 3: AsyncPrefetcher cancellation, speculative cancel, error propagation & RAII destruction ----------------
void test_async_prefetcher_cancel_error_and_destruction() {
    // 3a. Speculative cancellation drops queued speculative items while keeping non-speculative items.
    {
        std::mutex gate_mu;
        std::condition_variable gate_cv;
        bool in_first = false;
        bool release_first = false;
        std::vector<std::uint32_t> ran;

        strix::engram::AsyncPrefetcher prefetcher(
            [&](const strix::engram::PrefetchKey& k) {
                if (k.layer == 1U) {
                    std::unique_lock<std::mutex> lk(gate_mu);
                    in_first = true;
                    gate_cv.notify_all();
                    gate_cv.wait(lk, [&] { return release_first; });
                }
                std::lock_guard<std::mutex> lk(gate_mu);
                ran.push_back(k.layer);
            },
            /*max_queue_depth=*/8U);

        prefetcher.prefetch({.layer = 1U, .speculative = false});
        {
            std::unique_lock<std::mutex> lk(gate_mu);
            gate_cv.wait(lk, [&] { return in_first; });
        }
        prefetcher.prefetch({.layer = 11U, .speculative = true});
        prefetcher.prefetch({.layer = 21U, .speculative = false});
        prefetcher.prefetch({.layer = 31U, .speculative = true});

        const std::size_t dropped = prefetcher.cancel_speculative(/*wait_in_flight_speculative=*/true);
        CHECK(dropped == 2U);
        // Cancelled speculative layers must not deadlock wait_for_layer AND must report cancelled (never completed).
        CHECK(prefetcher.wait_for_layer(11U) == strix::engram::AsyncPrefetcher::WaitStatus::cancelled);
        CHECK(prefetcher.wait_for_layer(31U) == strix::engram::AsyncPrefetcher::WaitStatus::cancelled);

        {
            std::lock_guard<std::mutex> lk(gate_mu);
            release_first = true;
        }
        gate_cv.notify_all();
        CHECK(prefetcher.wait_for_layer(21U) == strix::engram::AsyncPrefetcher::WaitStatus::completed);
        prefetcher.wait_idle();

        const std::vector<std::uint32_t> expected{1U, 21U};
        CHECK(ran == expected);
        CHECK(prefetcher.stats().cancelled == 2ULL);
        CHECK(prefetcher.stats().completed == 2ULL);
    }

    // 3b. Exception in one layer propagates to wait_for_layer(L) without poisoning subsequent layers.
    {
        std::atomic<int> ok_ran{0};
        strix::engram::AsyncPrefetcher prefetcher(4U);
        prefetcher.prefetch({.layer = 1U}, [](const strix::engram::PrefetchKey&) {
            throw std::runtime_error("simulated io failure");
        });
        prefetcher.prefetch({.layer = 11U}, [&](const strix::engram::PrefetchKey&) {
            ok_ran.fetch_add(1);
        });

        bool caught = false;
        try {
            prefetcher.wait_for_layer(1U);
        } catch (const std::runtime_error& e) {
            caught = (std::string_view(e.what()) == "simulated io failure");
        }
        CHECK(caught);
        prefetcher.wait_for_layer(11U);
        CHECK(ok_ran.load() == 1);
        CHECK(prefetcher.stats().failed == 1ULL);
        CHECK(prefetcher.stats().completed == 1ULL);
    }

    // 3c. RAII destruction with a blocked in-flight item + queued backlog joins cleanly without running backlog.
    {
        std::mutex gate_mu;
        std::condition_variable gate_cv;
        bool in_first = false;
        bool release_first = false;
        std::atomic<int> executed{0};

        std::thread releaser;
        {
            strix::engram::AsyncPrefetcher prefetcher(8U);
            prefetcher.prefetch({.layer = 1U}, [&] {
                {
                    std::unique_lock<std::mutex> lk(gate_mu);
                    in_first = true;
                    gate_cv.notify_all();
                    gate_cv.wait(lk, [&] { return release_first; });
                }
                executed.fetch_add(1);
            });
            {
                std::unique_lock<std::mutex> lk(gate_mu);
                gate_cv.wait(lk, [&] { return in_first; });
            }
            for (std::uint32_t i = 0U; i < 4U; ++i) {
                prefetcher.prefetch({.layer = 10U + i}, [&] { executed.fetch_add(1); });
            }
            releaser = std::thread([&] {
                std::this_thread::sleep_for(std::chrono::milliseconds(15));
                std::lock_guard<std::mutex> lk(gate_mu);
                release_first = true;
                gate_cv.notify_all();
            });
            // Destructor runs here: must cancel the 4 queued items, wait for the 1 in-flight item, and join cleanly.
        }
        releaser.join();
        CHECK(executed.load() == 1);
    }

    // 3d. IdleGuard unwinds safely on scope exit.
    {
        std::atomic<int> done{0};
        strix::engram::AsyncPrefetcher prefetcher(4U);
        {
            strix::engram::AsyncPrefetcher::IdleGuard guard(&prefetcher, /*cancel_pending=*/false);
            prefetcher.prefetch({.layer = 1U}, [&] {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                done.store(1);
            });
        }
        CHECK(done.load() == 1);
    }

    // 3e. Regression [P1]: cancel_speculative() while an older non-speculative job for the SAME layer
    //     is in-flight or queued MUST NOT mark that layer ready early.
    {
        std::mutex gate_mu;
        std::condition_variable gate_cv;
        bool in_inflight_l1 = false;
        bool release_inflight_l1 = false;
        std::atomic<bool> inflight_l1_finished{false};
        std::atomic<bool> queued_l2_finished{false};
        std::atomic<int> spec_ran{0};

        strix::engram::AsyncPrefetcher prefetcher(8U);

        // Layer 1 non-speculative (seq 1): enters worker and blocks on gate.
        prefetcher.prefetch({.layer = 1U, .speculative = false}, [&] {
            {
                std::unique_lock<std::mutex> lk(gate_mu);
                in_inflight_l1 = true;
                gate_cv.notify_all();
                gate_cv.wait(lk, [&] { return release_inflight_l1; });
            }
            inflight_l1_finished.store(true);
        });
        {
            std::unique_lock<std::mutex> lk(gate_mu);
            gate_cv.wait(lk, [&] { return in_inflight_l1; });
        }

        // Layer 2 non-speculative (seq 2, queued) + Layer 1 speculative (seq 3, queued)
        // + Layer 2 speculative (seq 4, queued).
        prefetcher.prefetch({.layer = 2U, .speculative = false}, [&] { queued_l2_finished.store(true); });
        prefetcher.prefetch({.layer = 1U, .speculative = true}, [&] { spec_ran.fetch_add(1); });
        prefetcher.prefetch({.layer = 2U, .speculative = true}, [&] { spec_ran.fetch_add(1); });

        std::atomic<bool> waiter_l1_done{false};
        std::atomic<bool> waiter_l2_done{false};
        std::thread waiter_l1([&] {
            prefetcher.wait_for_layer(1U);
            waiter_l1_done.store(true);
        });
        std::thread waiter_l2([&] {
            prefetcher.wait_for_layer(2U);
            waiter_l2_done.store(true);
        });

        const std::size_t dropped = prefetcher.cancel_speculative(/*wait_in_flight_speculative=*/true);
        CHECK(dropped == 2U);
        CHECK(!prefetcher.is_layer_ready(1U));
        CHECK(!prefetcher.is_layer_ready(2U));

        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        CHECK(!waiter_l1_done.load());
        CHECK(!waiter_l2_done.load());
        CHECK(!inflight_l1_finished.load());
        CHECK(!queued_l2_finished.load());

        {
            std::lock_guard<std::mutex> lk(gate_mu);
            release_inflight_l1 = true;
        }
        gate_cv.notify_all();

        waiter_l1.join();
        waiter_l2.join();
        CHECK(inflight_l1_finished.load());
        CHECK(queued_l2_finished.load());
        CHECK(waiter_l1_done.load());
        CHECK(waiter_l2_done.load());
        CHECK(spec_ran.load() == 0);
        CHECK(prefetcher.is_layer_ready(1U));
        CHECK(prefetcher.is_layer_ready(2U));
    }

    // 3f. Regression [P1]: cancel(false) while an older job for the SAME layer is in-flight
    //     MUST NOT advance completed_seq past the in-flight job.
    {
        std::mutex gate_mu;
        std::condition_variable gate_cv;
        bool in_inflight = false;
        bool release_inflight = false;
        std::atomic<bool> inflight_done{false};

        strix::engram::AsyncPrefetcher prefetcher(4U);
        prefetcher.prefetch({.layer = 7U, .speculative = false}, [&] {
            {
                std::unique_lock<std::mutex> lk(gate_mu);
                in_inflight = true;
                gate_cv.notify_all();
                gate_cv.wait(lk, [&] { return release_inflight; });
            }
            inflight_done.store(true);
        });
        {
            std::unique_lock<std::mutex> lk(gate_mu);
            gate_cv.wait(lk, [&] { return in_inflight; });
        }
        prefetcher.prefetch({.layer = 7U, .speculative = false}, [] {});

        const std::size_t dropped = prefetcher.cancel(/*wait_in_flight=*/false);
        CHECK(dropped == 1U);
        CHECK(!prefetcher.is_layer_ready(7U));

        std::atomic<bool> waiter_done{false};
        std::thread waiter([&] {
            prefetcher.wait_for_layer(7U);
            waiter_done.store(true);
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        CHECK(!waiter_done.load());

        {
            std::lock_guard<std::mutex> lk(gate_mu);
            release_inflight = true;
        }
        gate_cv.notify_all();
        waiter.join();
        CHECK(inflight_done.load());
        CHECK(waiter_done.load());
    }

    // 3g. Regression [P2]: concurrent stop() threads MUST wait until the worker finishes & joins.
    {
        std::mutex gate_mu;
        std::condition_variable gate_cv;
        bool in_worker = false;
        bool release_worker = false;
        std::atomic<bool> worker_finished{false};

        strix::engram::AsyncPrefetcher prefetcher(4U);
        prefetcher.prefetch({.layer = 5U}, [&] {
            {
                std::unique_lock<std::mutex> lk(gate_mu);
                in_worker = true;
                gate_cv.notify_all();
                gate_cv.wait(lk, [&] { return release_worker; });
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            worker_finished.store(true);
        });
        {
            std::unique_lock<std::mutex> lk(gate_mu);
            gate_cv.wait(lk, [&] { return in_worker; });
        }
        prefetcher.prefetch({.layer = 5U}, [] {});

        std::atomic<bool> stop1_returned{false};
        std::atomic<bool> stop2_returned{false};
        std::atomic<bool> saw_unfinished_on_return{false};
        std::thread s1([&] {
            prefetcher.stop();
            if (!worker_finished.load()) saw_unfinished_on_return.store(true);
            stop1_returned.store(true);
        });
        std::thread s2([&] {
            prefetcher.stop();
            if (!worker_finished.load()) saw_unfinished_on_return.store(true);
            stop2_returned.store(true);
        });

        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        CHECK(!stop1_returned.load());
        CHECK(!stop2_returned.load());

        {
            std::lock_guard<std::mutex> lk(gate_mu);
            release_worker = true;
        }
        gate_cv.notify_all();

        s1.join();
        s2.join();
        CHECK(worker_finished.load());
        CHECK(stop1_returned.load());
        CHECK(stop2_returned.load());
        CHECK(!saw_unfinished_on_return.load());
    }

    // 3h. Regression [P2]: speculative job exception cleared by cancel_speculative() does NOT poison
    //     subsequent non-speculative wait_for_layer() / wait_idle().
    {
        strix::engram::AsyncPrefetcher prefetcher(4U);
        prefetcher.prefetch({.layer = 3U, .speculative = true}, [](const strix::engram::PrefetchKey&) {
            throw std::runtime_error("speculative boom");
        });
        // Wait for the speculative job to finish and fail, then cancel_speculative() must clear its error.
        prefetcher.cancel_speculative(/*wait_in_flight_speculative=*/true);

        std::atomic<int> non_spec_ran{0};
        prefetcher.prefetch({.layer = 3U, .speculative = false}, [&](const strix::engram::PrefetchKey&) {
            non_spec_ran.fetch_add(1);
        });
        bool threw = false;
        strix::engram::AsyncPrefetcher::WaitStatus non_spec_status =
            strix::engram::AsyncPrefetcher::WaitStatus::none;
        try {
            non_spec_status = prefetcher.wait_for_layer(3U);
            prefetcher.wait_idle();
        } catch (...) {
            threw = true;
        }
        CHECK(!threw);
        CHECK(non_spec_status == strix::engram::AsyncPrefetcher::WaitStatus::completed);
        CHECK(non_spec_ran.load() == 1);
    }

    // 3i. Regression [Opus #2]: wait_for_layer MUST return WaitStatus::cancelled (never completed)
    //     when a queued or in-flight-speculative request is cancelled or stopped, even if a newer
    //     request for the same layer subsequently completes.
    {
        using WS = strix::engram::AsyncPrefetcher::WaitStatus;
        std::mutex gate_mu;
        std::condition_variable gate_cv;
        bool in_blocker = false;
        bool release_blocker = false;

        strix::engram::AsyncPrefetcher prefetcher(8U);
        CHECK(prefetcher.wait_for_layer(42U) == WS::none);

        // Hold worker inside layer 1 so layer 42 stays queued.
        prefetcher.prefetch({.layer = 1U, .speculative = false}, [&] {
            std::unique_lock<std::mutex> lk(gate_mu);
            in_blocker = true;
            gate_cv.notify_all();
            gate_cv.wait(lk, [&] { return release_blocker; });
        });
        {
            std::unique_lock<std::mutex> lk(gate_mu);
            gate_cv.wait(lk, [&] { return in_blocker; });
        }

        std::atomic<int> l42_ran{0};
        prefetcher.prefetch({.layer = 42U, .speculative = false}, [&] { l42_ran.fetch_add(1); });

        // Launch concurrent waiter for layer 42 BEFORE cancel().
        std::atomic<bool> waiter_started{false};
        WS waiter_status = WS::none;
        std::thread waiter([&] {
            waiter_started.store(true);
            waiter_status = prefetcher.wait_for_layer(42U);
        });
        while (!waiter_started.load()) std::this_thread::yield();
        std::this_thread::sleep_for(std::chrono::milliseconds(10));

        // Drop queued layer 42 without waiting for blocker, then immediately submit a NEW layer 42 job!
        CHECK(prefetcher.cancel(/*wait_in_flight=*/false) == 1U);
        prefetcher.prefetch({.layer = 42U, .speculative = false}, [&] { l42_ran.fetch_add(1); });
        {
            std::lock_guard<std::mutex> lk(gate_mu);
            release_blocker = true;
        }
        gate_cv.notify_all();

        waiter.join();
        CHECK(waiter_status == WS::cancelled);
        CHECK(prefetcher.wait_for_layer(42U) == WS::completed);
        CHECK(l42_ran.load() == 1);

        // In-flight speculative job cancelled via cancel_speculative(true) reports cancelled.
        in_blocker = false;
        release_blocker = false;
        prefetcher.prefetch({.layer = 77U, .speculative = true}, [&] {
            std::unique_lock<std::mutex> lk(gate_mu);
            in_blocker = true;
            gate_cv.notify_all();
            gate_cv.wait(lk, [&] { return release_blocker; });
        });
        {
            std::unique_lock<std::mutex> lk(gate_mu);
            gate_cv.wait(lk, [&] { return in_blocker; });
        }
        std::thread rel_spec([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            std::lock_guard<std::mutex> lk(gate_mu);
            release_blocker = true;
            gate_cv.notify_all();
        });
        (void)prefetcher.cancel_speculative(/*wait_in_flight_speculative=*/true);
        rel_spec.join();
        CHECK(prefetcher.wait_for_layer(77U) == WS::cancelled);

        // stop() with queued item reports cancelled on wait_for_layer.
        in_blocker = false;
        release_blocker = false;
        prefetcher.prefetch({.layer = 1U}, [&] {
            std::unique_lock<std::mutex> lk(gate_mu);
            in_blocker = true;
            gate_cv.notify_all();
            gate_cv.wait(lk, [&] { return release_blocker; });
        });
        {
            std::unique_lock<std::mutex> lk(gate_mu);
            gate_cv.wait(lk, [&] { return in_blocker; });
        }
        prefetcher.prefetch({.layer = 88U}, [] {});
        std::thread rel_stop([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            std::lock_guard<std::mutex> lk(gate_mu);
            release_blocker = true;
            gate_cv.notify_all();
        });
        prefetcher.stop();
        rel_stop.join();
        CHECK(prefetcher.wait_for_layer(88U) == WS::cancelled);
    }
}

// ---- Test 4: slot_model_runtime.hpp template compilation & behavior with MockForward ------------------------------
void test_slot_model_runtime_templates() {
    MockForward fwd;

    // 4a. SlotEngine & RetainingSlotEngine + PackedSlotCohort + CohortDrafts full instantiation.
    using Engine = strix::serve::RetainingSlotEngine<MockForward>;
    using Drafts = strix::serve::CohortDrafts<MockForward, Engine>;
    using Cohort = strix::serve::PackedSlotCohort<Engine, Drafts>;

    Engine engine(fwd, /*prefill_cap=*/16U);
    const std::string_view arms_arr[] = {"lookup"};
    Cohort cohort(engine, /*slots=*/2U, /*row_limit=*/8U, /*context=*/64U,
                  Drafts::Declared{/*mtp_rows=*/8U, std::span<const std::string_view>(arms_arr)});

    CHECK(fwd.configured_slots == 2U);
    CHECK(fwd.configured_prefill_cap == 16U);
    CHECK(cohort.lanes() == 2U);
    CHECK(cohort.rows_per_forward() == 8U);
    CHECK(cohort.supports_final_logits());
    CHECK(engine.slot_state_layout() == "mock-slot-v1");

    // Solo prompt prefill on lane 0 -> argmax = 3 from MockForward::prompt_logits_buf.
    const std::uint32_t prompt_toks[] = {1U, 2U, 3U};
    cohort.prefill(0U, prompt_toks, /*first=*/true);
    CHECK(cohort.prefill_top(0U) == 3U);
    const auto final_logits = cohort.read_final_logits(0U);
    CHECK(final_logits.size() == fwd.config().vocab && final_logits[3] == 5.0F);
    CHECK(engine.lone_slot(0U));
    CHECK(fwd.slot_committed(0U) == 3U);

    // Lone-lane chain arms should expose DFly + lookup fallback since fwd.has_dfly() == true and has_nextn() == false.
    auto lane_arms = cohort.drafts().lane_chain_arms(0U, /*anchor=*/3U);
    CHECK(lane_arms.size() == 2U);
    CHECK(lane_arms[0].name == "dfly");
    CHECK(lane_arms[1].name == "lookup");
    CHECK(lane_arms[0].available && lane_arms[0].available(3U, 4U));

    // Slot state capture / encode / decode / restore round-trip.
    const auto captured = engine.capture_slot(0U, 3U);
    const auto encoded = engine.encode_slot_state(captured);
    const auto decoded = engine.decode_slot_state(encoded);
    CHECK(engine.restore_slot(1U, decoded, 3U));
    CHECK(fwd.slot_committed(1U) == 3U);
    CHECK(!engine.lone_slot(0U));  // 2 live slots now -> DFly room gate must decline!
    CHECK(lane_arms[0].available && !lane_arms[0].available(3U, 4U));

    engine.release_slot(1U);
    CHECK(fwd.clear_slot_calls == 1U);
    CHECK(engine.lone_slot(0U));

    // 4b. RowsTarget<MockForward> verify & commit.
    strix::serve::RowsTarget<MockForward> target(fwd);
    CHECK(target.supports_row_rule(false));
    CHECK(target.supports_row_rule(true));
    std::vector<std::uint32_t> greedy;
    const std::uint32_t verify_toks[] = {0U, 1U, 2U};
    target.verify(verify_toks, greedy);
    CHECK(greedy.size() == 3U);
    CHECK(greedy[0] == 2U && greedy[1] == 3U && greedy[2] == 4U);
    const auto row1_logits = target.logits(1U);
    CHECK(row1_logits.size() == fwd.config().vocab);
    CHECK(row1_logits[3] == 7.0F);
    target.commit(2U);
    CHECK(fwd.last_rows_commit == 2U);
    CHECK(fwd.position() == 2U);

    // 4c. DflySource<MockForward> prompt-hidden feed (including n == 0 safe no-op & overflow check) & parallel block drafting.
    strix::serve::DflySource<MockForward> dfly(fwd, /*block=*/0U);
    const std::uint32_t p2[] = {4U, 5U};
    dfly.install(p2);
    CHECK(static_cast<bool>(fwd.prompt_sink));
    // Safe no-op on n == 0U before feeding rows.
    fwd.prompt_sink(nullptr, fwd.position(), 0U);
    CHECK(fwd.dfly_hidden_calls == 0U);
    // Out-of-order n == 0U must still throw.
    bool threw_oob = false;
    try {
        fwd.prompt_sink(nullptr, fwd.position() + 1U, 0U);
    } catch (const std::logic_error&) {
        threw_oob = true;
    }
    CHECK(threw_oob);
    // Overflowing n must throw rather than wrap uint32_t.
    bool threw_overflow = false;
    try {
        fwd.prompt_sink(fwd.rows_hidden(), fwd.position(), std::numeric_limits<std::uint32_t>::max());
    } catch (const std::logic_error&) {
        threw_overflow = true;
    }
    CHECK(threw_overflow);

    fwd.prompt_sink(fwd.rows_hidden(), fwd.position(), 2U);
    CHECK(fwd.dfly_hidden_calls == 1U);
    // Safe no-op on n == 0U after all rows fed (must not underflow n - 1U or re-invoke dfly_hidden).
    fwd.prompt_sink(nullptr, fwd.position() + 2U, 0U);
    CHECK(fwd.dfly_hidden_calls == 1U);
    dfly.finish_prompt(/*anchor=*/6U);
    CHECK(!static_cast<bool>(fwd.prompt_sink));

    std::vector<std::uint32_t> drafts;
    dfly.chain().draft({}, 3U, drafts);
    CHECK(fwd.dfly_block_calls == 1U);
    CHECK(drafts.size() == 3U);
    CHECK(drafts[0] == 7U && drafts[1] == 0U && drafts[2] == 1U);

    // 4d. serve_verify_rows helper.
    CHECK(strix::serve::serve_verify_rows(1U) == strix::serve::kDefaultMaxVerifyRows);
    CHECK(strix::serve::serve_verify_rows(4U) == 4U + strix::serve::kDefaultMaxVerifyRows - 1U);

    // 4e. Regression [P2]: DFly-only Forward with ZERO MTP methods compiles & runs cleanly with
    //     SlotEngine + CohortDrafts + PackedSlotCohort.
    {
        DflyOnlyMockForward dfly_only;
        using DflyEngine = strix::serve::SlotEngine<DflyOnlyMockForward>;
        using DflyDrafts = strix::serve::CohortDrafts<DflyOnlyMockForward, DflyEngine>;
        using DflyCohort = strix::serve::PackedSlotCohort<DflyEngine, DflyDrafts>;

        // Also verifies [P3] owned std::string block_decline_reason_ survives temporary string destruction.
        std::string temp_reason = "custom temporary dfly decline reason";
        DflyEngine dfly_engine(dfly_only, /*prefill_cap=*/16U, temp_reason);
        temp_reason.assign(temp_reason.size(), 'X');

        const std::string_view fallback_arms[] = {"lookup"};
        DflyCohort dfly_cohort(dfly_engine, /*slots=*/2U, /*row_limit=*/8U, /*context=*/64U,
                               DflyDrafts::Declared{/*mtp_rows=*/8U, std::span<const std::string_view>(fallback_arms)});

        CHECK(!dfly_engine.has_mtp());
        CHECK(!dfly_cohort.drafts().on());

        const std::uint32_t prompt_ids[] = {0U, 1U, 2U};
        dfly_cohort.prefill(0U, prompt_ids, /*first=*/true);
        CHECK(dfly_cohort.prefill_top(0U) == 2U);
        CHECK(dfly_engine.lone_slot(0U));

        auto dfly_arms = dfly_cohort.drafts().lane_chain_arms(0U, /*anchor=*/2U);
        CHECK(dfly_arms.size() == 2U);
        CHECK(dfly_arms[0].name == "dfly");
        CHECK(dfly_arms[1].name == "lookup");
        CHECK(dfly_arms[0].available && dfly_arms[0].available(3U, 4U));

        std::vector<std::uint32_t> block_out;
        CHECK(dfly_arms[0].chain != nullptr);
        dfly_arms[0].chain->draft({}, 3U, block_out);
        CHECK(dfly_only.dfly_block_calls == 1U);
        CHECK(block_out.size() == 3U);
        CHECK(block_out[0] == 3U && block_out[1] == 4U && block_out[2] == 5U);

        // Activating a second slot exercises the owned block_decline_reason_ path cleanly.
        dfly_cohort.prefill(1U, prompt_ids, /*first=*/true);
        CHECK(!dfly_engine.lone_slot(0U));
        CHECK(dfly_arms[0].available && !dfly_arms[0].available(3U, 4U));
    }

    // 4f. Regression [P3]: BlockArmPolicy adapts default seeds for !logit_correction (8.0, 0.5, 8.0)
    //     vs logit_correction (5.0, 0.05, 2.0), while honoring explicit overrides.
    {
        const strix::serve::BlockArmPolicy defaults{};
        CHECK(defaults.effective_seed_flush_ms(false) == 8.0);
        CHECK(defaults.effective_seed_step_ms(false) == 0.5);
        CHECK(defaults.effective_survival_weight(false) == 8.0);
        CHECK(defaults.effective_seed_flush_ms(true) == 5.0);
        CHECK(defaults.effective_seed_step_ms(true) == 0.05);
        CHECK(defaults.effective_survival_weight(true) == 2.0);

        const auto p_v40 = strix::spec::hy4_dfly2();
        const auto p_v41 = strix::spec::hy4_dfly2_v41();
        CHECK(!p_v40.logit_correction);
        CHECK(p_v41.logit_correction);

        auto arm_v40 = strix::serve::make_block_arm(
            dfly.chain(), p_v40, defaults, [](std::uint64_t, std::uint32_t) { return true; }, false);
        strix::spec::BlockConfig cfg_v40{};
        arm_v40.tune(cfg_v40);
        CHECK(cfg_v40.chain_seed_flush_ms == 8.0);
        CHECK(cfg_v40.chain_seed_step_ms == 0.5);

        auto arm_v41 = strix::serve::make_block_arm(
            dfly.chain(), p_v41, defaults, [](std::uint64_t, std::uint32_t) { return true; }, false);
        strix::spec::BlockConfig cfg_v41{};
        arm_v41.tune(cfg_v41);
        CHECK(cfg_v41.chain_seed_flush_ms == 5.0);
        CHECK(cfg_v41.chain_seed_step_ms == 0.05);

        strix::serve::BlockArmPolicy custom{};
        custom.seed_flush_ms = 3.25;
        custom.seed_step_ms = 0.25;
        custom.survival_weight = 4.5;
        CHECK(custom.effective_seed_flush_ms(false) == 3.25);
        CHECK(custom.effective_seed_flush_ms(true) == 3.25);
        CHECK(custom.effective_seed_step_ms(false) == 0.25);
        CHECK(custom.effective_seed_step_ms(true) == 0.25);
        CHECK(custom.effective_survival_weight(false) == 4.5);
        CHECK(custom.effective_survival_weight(true) == 4.5);
    }
}

}  // namespace

int main() {
    test_async_prefetcher_ordering();
    test_async_prefetcher_bounded_queue();
    test_async_prefetcher_cancel_error_and_destruction();
    test_slot_model_runtime_templates();

    if (g_failures != 0) {
        std::cerr << "zero_hc_runtime_tests: " << g_failures << " failure(s)\n";
        return 1;
    }
    std::cout << "zero_hc_runtime_tests: PASS\n";
    return 0;
}
