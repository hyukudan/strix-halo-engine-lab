#include "strix/tinyasr/backend.hpp"
#include "strix/tinyasr/batch_scheduler.hpp"
#include "strix/tinyasr/zipformer_device.cuh"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <vector>

using namespace strix::tinyasr;

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

// Minimal IEEE-754 float -> fp16 encoder for CPU INT4 TZF test.
std::uint16_t f32_to_f16(float val) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &val, sizeof(bits));
    const std::uint32_t sign = (bits >> 16) & 0x8000U;
    std::int32_t exp = static_cast<std::int32_t>((bits >> 23) & 0xFFU) - 127 + 15;
    std::uint32_t mant = bits & 0x007FFFFFU;
    if (exp <= 0) return static_cast<std::uint16_t>(sign);
    if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7C00U);
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10) | (mant >> 13));
}

void test_zero_wait_b1_when_idle() {
    BatchSchedulerConfig cfg;
    cfg.max_batch = 64;
    cfg.max_wait_ms = 500;  // Intentionally huge: idle dispatch MUST ignore this!
    cfg.streaming_max_wait_ms = 500;

    std::atomic<std::size_t> observed_batch{0};
    BatchScheduler sched(cfg, [&](const DispatchedBatch& b) {
        observed_batch.store(b.jobs.size(), std::memory_order_release);
        return BatchExecutionResult{};
    });
    sched.start();

    BatchJobRequest req;
    req.request_id = 42;
    req.num_frames = 100;
    req.duration_s = 2.0;

    const auto t0 = std::chrono::steady_clock::now();
    auto handle = sched.submit(req);
    CHECK(handle.accepted());
    auto res = handle.future.get();
    const auto t1 = std::chrono::steady_clock::now();
    const double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    CHECK(res.status == BatchStatus::Ok);
    CHECK(res.batch_size == 1);
    CHECK(observed_batch.load() == 1);
    // Must dispatch immediately without sleeping for the 500 ms coalesce window.
    CHECK(wall_ms < 100.0);

    const auto m = sched.metrics();
    CHECK(m.jobs_submitted == 1);
    CHECK(m.jobs_completed == 1);
    CHECK(m.batches_dispatched == 1);
    CHECK(std::fabs(m.avg_batch - 1.0) < 1e-6);
    CHECK(std::fabs(m.padding_pct) < 1e-6);

    sched.stop();
    std::printf("[PASS] test_zero_wait_b1_when_idle (wall_ms=%.3f ms)\n", wall_ms);
}

void run_bucketing_case(std::size_t concurrency) {
    BatchSchedulerConfig cfg;
    cfg.max_batch = concurrency;
    cfg.max_concurrency = 0;  // No rigid ceiling
    cfg.max_padded_ratio = 1.15;
    cfg.prioritize_streaming = true;
    cfg.fair_round_robin = false;

    BatchScheduler sched(cfg);

    // Mixed lengths across 4 distinct buckets so no single batch exceeds 1.15 padding ratio.
    const std::size_t lengths[4] = {100, 108, 250, 500};
    std::vector<SubmitHandle> handles;
    handles.reserve(concurrency);

    for (std::size_t i = 0; i < concurrency; ++i) {
        BatchJobRequest req;
        req.request_id = i + 1;
        req.num_frames = lengths[i % 4];
        req.duration_s = static_cast<double>(req.num_frames) * 0.02;
        auto h = sched.submit(req);
        CHECK(h.accepted());
        handles.push_back(std::move(h));
    }

    std::size_t total_popped = 0;
    std::size_t num_batches = 0;
    while (auto b = sched.pop_next_batch_for_test()) {
        ++num_batches;
        CHECK(!b->jobs.empty());
        CHECK(b->jobs.size() <= concurrency);
        const double ratio = static_cast<double>(b->padded_frames) / static_cast<double>(b->real_frames);
        CHECK(ratio <= cfg.max_padded_ratio + 1e-6);
        total_popped += b->jobs.size();
        sched.complete_batch_for_test(*b, 1.5);
    }

    CHECK(total_popped == concurrency);
    // With lengths {100,108} bucketed together and {250}, {500} separate -> 3 batches.
    CHECK(num_batches == 3);

    for (auto& h : handles) {
        auto r = h.future.get();
        CHECK(r.status == BatchStatus::Ok);
    }

    const auto m = sched.metrics();
    CHECK(m.jobs_completed == concurrency);
    CHECK(m.batches_dispatched == num_batches);
    CHECK(m.padding_pct <= 15.0 + 1e-6);
    CHECK(m.rtf > 0.0);

    std::printf("[PASS] dynamic bucketing C=%zu (batches=%zu, avg_batch=%.2f, padding=%.2f%%, rtf=%.6f)\n",
                concurrency, num_batches, m.avg_batch, m.padding_pct, m.rtf);
}

void test_dynamic_bucketing_no_ceiling() {
    run_bucketing_case(64);
    run_bucketing_case(128);
    run_bucketing_case(256);
}

void test_streaming_priority_and_fairness() {
    BatchSchedulerConfig cfg;
    cfg.max_batch = 8;
    cfg.max_padded_ratio = 1.15;
    cfg.prioritize_streaming = true;
    cfg.fair_round_robin = true;

    BatchScheduler sched(cfg);

    // Enqueue 3 offline jobs first (two from request 10, one from request 20).
    for (int i = 0; i < 2; ++i) {
        BatchJobRequest r;
        r.request_id = 10;
        r.num_frames = 200;
        r.duration_s = 4.0;
        r.priority = JobPriority::Offline;
        CHECK(sched.submit(r).accepted());
    }
    {
        BatchJobRequest r;
        r.request_id = 20;
        r.num_frames = 200;
        r.duration_s = 4.0;
        r.priority = JobPriority::Offline;
        CHECK(sched.submit(r).accepted());
    }

    // Now enqueue 2 live streaming chunks (16 frames each).
    for (int i = 0; i < 2; ++i) {
        BatchJobRequest s;
        s.request_id = 900 + static_cast<std::uint64_t>(i);
        s.num_frames = 16;
        s.duration_s = 0.32;
        s.is_streaming = true;
        CHECK(sched.submit(s).accepted());
    }

    // First popped batch MUST be the 2 streaming chunks only.
    auto b1 = sched.pop_next_batch_for_test();
    CHECK(b1.has_value());
    CHECK(b1->is_streaming);
    CHECK(b1->jobs.size() == 2);

    // Second popped batch contains the 3 offline jobs.
    auto b2 = sched.pop_next_batch_for_test();
    CHECK(b2.has_value());
    CHECK(!b2->is_streaming);
    CHECK(b2->jobs.size() == 3);

    CHECK(!sched.pop_next_batch_for_test().has_value());
    std::printf("[PASS] test_streaming_priority_and_fairness\n");
}

void test_backpressure_and_cancellation() {
    BatchSchedulerConfig cfg;
    cfg.max_batch = 16;
    cfg.max_queued_jobs = 3;
    cfg.max_queued_seconds = 5.0;

    BatchScheduler sched(cfg);

    auto gone_flag = std::make_shared<std::atomic<bool>>(false);

    BatchJobRequest r1;
    r1.request_id = 1;
    r1.num_frames = 100;
    r1.duration_s = 2.0;
    r1.client_gone = [gone_flag]() { return gone_flag->load(); };
    auto h1 = sched.submit(r1);
    CHECK(h1.accepted());

    BatchJobRequest r2;
    r2.request_id = 2;
    r2.num_frames = 100;
    r2.duration_s = 2.0;
    auto h2 = sched.submit(r2);
    CHECK(h2.accepted());

    // Exceeds max_queued_seconds (2.0 + 2.0 + 2.0 = 6.0 > 5.0) -> Overloaded!
    BatchJobRequest r_big;
    r_big.request_id = 3;
    r_big.num_frames = 100;
    r_big.duration_s = 2.0;
    auto h_big = sched.submit(r_big);
    CHECK(h_big.status == BatchStatus::Overloaded);
    CHECK(h_big.future.get().status == BatchStatus::Overloaded);

    // Fits within seconds budget (4.5 <= 5.0) and fills max_queued_jobs (3/3).
    BatchJobRequest r3;
    r3.request_id = 4;
    r3.num_frames = 50;
    r3.duration_s = 0.5;
    auto h3 = sched.submit(r3);
    CHECK(h3.accepted());

    // Exceeds max_queued_jobs (3) -> Overloaded!
    BatchJobRequest r_overflow;
    r_overflow.request_id = 5;
    r_overflow.num_frames = 10;
    r_overflow.duration_s = 0.1;
    auto h_ov = sched.submit(r_overflow);
    CHECK(h_ov.status == BatchStatus::Overloaded);
    CHECK(h_ov.future.get().status == BatchStatus::Overloaded);

    // Cancel r1 via client_gone and r3 via explicit cancel().
    gone_flag->store(true);
    CHECK(sched.cancel(h3.job_id));

    auto b = sched.pop_next_batch_for_test();
    CHECK(b.has_value());
    CHECK(b->jobs.size() == 1);
    CHECK(b->job_ids[0] == h2.job_id);

    CHECK(h1.future.get().status == BatchStatus::Cancelled);
    CHECK(h2.future.get().status == BatchStatus::Ok);
    CHECK(h3.future.get().status == BatchStatus::Cancelled);

    const auto m = sched.metrics();
    CHECK(m.jobs_rejected == 2);
    CHECK(m.jobs_cancelled == 2);
    std::printf("[PASS] test_backpressure_and_cancellation\n");
}

void test_cpu_backend_tzf_split_attn_and_conv() {
    auto backend = make_tinyasr_cpu_backend();
    CHECK(backend != nullptr);
    CHECK(backend->kind() == BackendKind::Cpu);

    // 1. Verify TZF row-padded stride helper: K=48, group=64 -> padded_k=64, 32 bytes/row.
    CHECK(device::tzf_int4_padded_k(48U, 64U) == 64U);
    CHECK(device::tzf_int4_row_bytes(48U, 64U) == 32U);

    // Test INT4 linear with K=48, group_size=64, FP16 scale, symmetric offset 8.
    constexpr std::uint32_t M = 2, N = 2, K = 48, G = 64;
    const std::uint32_t row_bytes = device::tzf_int4_row_bytes(K, G);
    std::vector<float> x(M * K, 1.0f);
    std::vector<std::uint8_t> w(N * row_bytes, 0x99U);  // both nibbles = 9 -> (9 - 8) = +1
    std::vector<std::uint16_t> scales(N * 1, f32_to_f16(0.5f));
    std::vector<float> y(M * N, 0.0f);

    DeviceBuffer dx, dw, ds, dy;
    CHECK(backend->allocate(x.size() * sizeof(float), dx).ok);
    CHECK(backend->allocate(w.size(), dw).ok);
    CHECK(backend->allocate(scales.size() * sizeof(std::uint16_t), ds).ok);
    CHECK(backend->allocate(y.size() * sizeof(float), dy).ok);
    CHECK(backend->upload(x.data(), dx, x.size() * sizeof(float)).ok);
    CHECK(backend->upload(w.data(), dw, w.size()).ok);
    CHECK(backend->upload(scales.data(), ds, scales.size() * sizeof(std::uint16_t)).ok);

    LaunchConfig cfg;
    cfg.fp16_scales = true;
    CHECK(backend->linear_int4(dx, dw, ds, nullptr, nullptr, dy, M, N, K, G, cfg).ok);
    CHECK(backend->download(dy, y.data(), y.size() * sizeof(float)).ok);
    // Expected: 48 * 1.0 * (9 - 8) * 0.5 = 24.0
    for (float v : y) {
        CHECK(std::fabs(v - 24.0f) < 1e-3f);
    }

    // 2. Verify split attention: qk_dim=4, v_dim=2, H=2, B=2, T=3, S=3, valid_lens={2, 3}.
    constexpr std::uint32_t B = 2, H = 2, T = 3, S = 3, QK = 4, VD = 2;
    std::vector<float> q(B * T * H * QK, 0.0f);
    std::vector<float> k(B * S * H * QK, 0.0f);
    std::vector<std::uint32_t> vl = {2U, 3U};
    std::vector<float> attn_w(B * H * T * S, 0.0f);
    DeviceBuffer dq, dk, dvl, da;
    CHECK(backend->allocate(q.size() * sizeof(float), dq).ok);
    CHECK(backend->allocate(k.size() * sizeof(float), dk).ok);
    CHECK(backend->allocate(vl.size() * sizeof(std::uint32_t), dvl).ok);
    CHECK(backend->allocate(attn_w.size() * sizeof(float), da).ok);
    CHECK(backend->upload(q.data(), dq, q.size() * sizeof(float)).ok);
    CHECK(backend->upload(k.data(), dk, k.size() * sizeof(float)).ok);
    CHECK(backend->upload(vl.data(), dvl, vl.size() * sizeof(std::uint32_t)).ok);

    CHECK(backend->attn_weights(dq, dk, nullptr, &dvl, da, B, H, T, S, QK, 1.0f, false).ok);
    CHECK(backend->download(da, attn_w.data(), attn_w.size() * sizeof(float)).ok);
    // Batch 0 has valid_len=2, so position s=2 must be masked (-1000 -> ~0 prob), s=0,1 ~0.5.
    CHECK(std::fabs(attn_w[0] - 0.5f) < 1e-4f);
    CHECK(std::fabs(attn_w[1] - 0.5f) < 1e-4f);
    CHECK(attn_w[2] < 1e-6f);
    // Batch 1 has valid_len=3 -> uniform 1/3.
    const std::size_t b1_off = H * T * S;
    CHECK(std::fabs(attn_w[b1_off + 0] - (1.0f / 3.0f)) < 1e-4f);
    CHECK(std::fabs(attn_w[b1_off + 2] - (1.0f / 3.0f)) < 1e-4f);

    // Reuse head 0 weights only (NLA-style) with distinct v_dim=2.
    std::vector<float> v(B * S * 1 * VD, 3.0f);
    std::vector<float> out_nla(B * T * 1 * VD, 0.0f);
    DeviceBuffer dv, do_nla;
    CHECK(backend->allocate(v.size() * sizeof(float), dv).ok);
    CHECK(backend->allocate(out_nla.size() * sizeof(float), do_nla).ok);
    CHECK(backend->upload(v.data(), dv, v.size() * sizeof(float)).ok);
    CHECK(backend->attn_apply(da, dv, do_nla, B, H, T, S, VD, 0U, 1U).ok);
    CHECK(backend->download(do_nla, out_nla.data(), out_nla.size() * sizeof(float)).ok);
    for (float val : out_nla) {
        CHECK(std::fabs(val - 3.0f) < 1e-4f);
    }

    // 3. Verify causal + chunkwise conv + SwooshR activation on zero input gives SwooshR(0).
    std::vector<float> cx(1 * 4 * 2, 0.0f);
    std::vector<float> cw(2 * 3, 1.0f);
    std::vector<float> cy(1 * 4 * 2, 1.0f);
    DeviceBuffer dcx, dcw, dcy;
    CHECK(backend->allocate(cx.size() * sizeof(float), dcx).ok);
    CHECK(backend->allocate(cw.size() * sizeof(float), dcw).ok);
    CHECK(backend->allocate(cy.size() * sizeof(float), dcy).ok);
    CHECK(backend->upload(cx.data(), dcx, cx.size() * sizeof(float)).ok);
    CHECK(backend->upload(cw.data(), dcw, cw.size() * sizeof(float)).ok);
    CHECK(backend->dwconv1d_causal_chunkwise(
        dcx, dcw, nullptr, nullptr, nullptr, nullptr, dcy,
        1U, 4U, 2U, 3U, 0U, ActivationKind::SwooshR).ok);
    CHECK(backend->download(dcy, cy.data(), cy.size() * sizeof(float)).ok);
    const float expected_swooshr0 = std::log1p(std::exp(-1.0f)) - 0.313261687f;
    for (float val : cy) {
        CHECK(std::fabs(val - expected_swooshr0) < 1e-5f);
    }

    std::printf("[PASS] test_cpu_backend_tzf_split_attn_and_conv\n");
}

void test_conv_chunkwise_edge_scales_and_dual_bias() {
    auto backend = make_tinyasr_cpu_backend();
    CHECK(backend != nullptr);

    constexpr std::uint32_t B = 2, T = 9, C = 3, K_CAUSAL = 3, K_CHUNK = 5;
    const std::vector<std::uint32_t> vl = {9U, 6U};  // test both full and shorter-than-T stream

    auto det = [](std::size_t idx, float scale) {
        return std::sin(static_cast<float>(idx) * 0.73f + 0.31f) * scale;
    };

    std::vector<float> x(B * T * C);
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = det(i + 1, 1.3f);
    std::vector<float> cw(C * K_CAUSAL);
    for (std::size_t i = 0; i < cw.size(); ++i) cw[i] = det(i + 101, 0.4f);
    std::vector<float> kw(C * K_CHUNK);
    for (std::size_t i = 0; i < kw.size(); ++i) kw[i] = det(i + 201, 0.35f);
    std::vector<float> ks(2 * C * K_CHUNK);
    for (std::size_t i = 0; i < ks.size(); ++i) ks[i] = det(i + 301, 0.5f);
    std::vector<float> cb(C), kb(C);
    for (std::size_t c = 0; c < C; ++c) {
        cb[c] = det(c + 401, 0.6f);
        kb[c] = det(c + 501, 0.8f);
    }

    DeviceBuffer dx, dcw, dkw, dks, dcb, dkb, dvl, dy;
    CHECK(backend->allocate(x.size() * sizeof(float), dx).ok);
    CHECK(backend->allocate(cw.size() * sizeof(float), dcw).ok);
    CHECK(backend->allocate(kw.size() * sizeof(float), dkw).ok);
    CHECK(backend->allocate(ks.size() * sizeof(float), dks).ok);
    CHECK(backend->allocate(cb.size() * sizeof(float), dcb).ok);
    CHECK(backend->allocate(kb.size() * sizeof(float), dkb).ok);
    CHECK(backend->allocate(vl.size() * sizeof(std::uint32_t), dvl).ok);
    CHECK(backend->allocate(x.size() * sizeof(float), dy).ok);

    CHECK(backend->upload(x.data(), dx, x.size() * sizeof(float)).ok);
    CHECK(backend->upload(cw.data(), dcw, cw.size() * sizeof(float)).ok);
    CHECK(backend->upload(kw.data(), dkw, kw.size() * sizeof(float)).ok);
    CHECK(backend->upload(ks.data(), dks, ks.size() * sizeof(float)).ok);
    CHECK(backend->upload(cb.data(), dcb, cb.size() * sizeof(float)).ok);
    CHECK(backend->upload(kb.data(), dkb, kb.size() * sizeof(float)).ok);
    CHECK(backend->upload(vl.data(), dvl, vl.size() * sizeof(std::uint32_t)).ok);

    CHECK(backend->dwconv1d_causal_chunkwise_with_bias(
        dx, dcw, &dkw, &dks, &dcb, &dkb, &dvl, dy,
        B, T, C, K_CAUSAL, K_CHUNK, ActivationKind::SwooshR).ok);

    std::vector<float> y(B * T * C, 0.0f);
    CHECK(backend->download(dy, y.data(), y.size() * sizeof(float)).ok);

    // Exact reference per scaling.py:642-702
    const auto swooshr = [](float v) {
        const float z = v - 1.0f;
        const float sp = (z > 20.0f) ? z : std::log1p(std::exp(z));
        return sp - 0.08f * v - 0.313261687f;
    };
    const std::int32_t pad_causal = static_cast<std::int32_t>(K_CAUSAL - 1U);
    const std::int32_t pad_chunk  = static_cast<std::int32_t>(K_CHUNK / 2U);
    float max_diff = 0.0f;
    for (std::uint32_t b = 0; b < B; ++b) {
        const std::uint32_t L = vl[b];
        const std::size_t b_off = static_cast<std::size_t>(b) * T * C;
        for (std::uint32_t t = 0; t < T; ++t) {
            for (std::uint32_t c = 0; c < C; ++c) {
                float expected = 0.0f;
                if (t < L) {
                    float acc_causal = cb[c];
                    for (std::uint32_t k = 0; k < K_CAUSAL; ++k) {
                        const std::int32_t st = static_cast<std::int32_t>(t) - pad_causal + static_cast<std::int32_t>(k);
                        if (st >= 0 && static_cast<std::uint32_t>(st) < L) {
                            acc_causal += x[b_off + static_cast<std::size_t>(st) * C + c] * cw[c * K_CAUSAL + k];
                        }
                    }
                    float acc_chunk = kb[c];
                    for (std::uint32_t k = 0; k < K_CHUNK; ++k) {
                        const std::int32_t st = static_cast<std::int32_t>(t) - pad_chunk + static_cast<std::int32_t>(k);
                        if (st >= 0 && static_cast<std::uint32_t>(st) < L) {
                            acc_chunk += x[b_off + static_cast<std::size_t>(st) * C + c] * kw[c * K_CHUNK + k];
                        }
                    }
                    float edge = 1.0f;
                    if (t < K_CHUNK) edge += ks[c * K_CHUNK + t];
                    if ((L - t) <= K_CHUNK) edge += ks[C * K_CHUNK + c * K_CHUNK + (K_CHUNK - (L - t))];
                    expected = swooshr(acc_causal + acc_chunk * edge);
                }
                const float diff = std::fabs(y[b_off + static_cast<std::size_t>(t) * C + c] - expected);
                if (diff > max_diff) max_diff = diff;
                CHECK(diff < 1e-5f);
            }
        }
    }
    std::printf("[PASS] test_conv_chunkwise_edge_scales_and_dual_bias (max_diff=%.2e)\n", max_diff);
}

void test_scheduler_s1_to_s6() {
    // S1: executor exception resolves batch as Error (no std::terminate).
    {
        BatchScheduler sched({}, [](const DispatchedBatch&) -> BatchExecutionResult {
            throw std::runtime_error("boom");
        });
        sched.start();
        BatchJobRequest r;
        r.request_id = 1;
        r.num_frames = 10;
        auto h = sched.submit(r);
        auto res = h.future.get();
        CHECK(res.status == BatchStatus::Error);
        CHECK(res.error.find("boom") != std::string::npos);
        sched.stop();
    }

    // S2: true rotating round-robin across 4 requests.
    {
        BatchSchedulerConfig cfg;
        cfg.max_batch = 1;
        cfg.fair_round_robin = true;
        cfg.prioritize_streaming = false;
        BatchScheduler sched(cfg);
        for (std::uint64_t rid = 1; rid <= 4; ++rid) {
            for (int k = 0; k < 2; ++k) {
                BatchJobRequest r;
                r.request_id = rid;
                r.num_frames = 100;
                CHECK(sched.submit(r).accepted());
            }
        }
        std::vector<std::uint64_t> order;
        while (auto b = sched.pop_next_batch_for_test()) {
            CHECK(b->jobs.size() == 1);
            order.push_back(b->jobs[0].request_id);
        }
        const std::vector<std::uint64_t> expected = {1, 2, 3, 4, 1, 2, 3, 4};
        CHECK(order == expected);
    }

    // S3: stop() breaks out promptly and resolves remaining queued jobs as Stopped.
    {
        std::atomic<int> executed{0};
        std::atomic<bool> started_first{false};
        std::mutex gate_mu;
        std::condition_variable gate_cv;
        bool release_first = false;

        BatchSchedulerConfig cfg;
        cfg.max_batch = 1;
        cfg.max_wait_ms = 0;
        BatchScheduler sched(cfg, [&](const DispatchedBatch&) -> BatchExecutionResult {
            if (executed.fetch_add(1) == 0) {
                started_first.store(true);
                std::unique_lock<std::mutex> lk(gate_mu);
                gate_cv.wait(lk, [&]() { return release_first; });
            }
            return BatchExecutionResult{};
        });
        sched.start();
        std::vector<SubmitHandle> hs;
        for (int i = 0; i < 6; ++i) {
            BatchJobRequest r;
            r.request_id = static_cast<std::uint64_t>(i + 1);
            r.num_frames = 50;
            hs.push_back(sched.submit(r));
        }
        while (!started_first.load()) std::this_thread::yield();
        auto stopper = std::thread([&]() { sched.stop(); });
        // Give stop() a moment to set stop_requested_ before releasing job 0.
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        {
            std::lock_guard<std::mutex> lk(gate_mu);
            release_first = true;
        }
        gate_cv.notify_all();
        stopper.join();

        int stopped_count = 0;
        for (auto& h : hs) {
            if (h.future.get().status == BatchStatus::Stopped) ++stopped_count;
        }
        CHECK(executed.load() == 1);
        CHECK(stopped_count == 5);
    }

    // S4: never-started scheduler destroyed with queued jobs resolves futures as Stopped.
    {
        std::future<BatchJobResult> fut;
        {
            BatchScheduler sched;
            BatchJobRequest r;
            r.request_id = 7;
            r.num_frames = 25;
            auto h = sched.submit(r);
            CHECK(h.accepted());
            fut = std::move(h.future);
        }
        CHECK(fut.get().status == BatchStatus::Stopped);
    }

    // S5: executor returning fewer outputs than batch size resolves as Error.
    {
        BatchSchedulerConfig cfg;
        cfg.max_batch = 2;
        cfg.max_wait_ms = 50;
        BatchScheduler sched(cfg, [](const DispatchedBatch&) -> BatchExecutionResult {
            BatchExecutionResult r;
            r.status = BatchStatus::Ok;
            r.outputs.resize(1);  // mismatch when batch has 2 jobs
            return r;
        });
        BatchJobRequest r1, r2;
        r1.request_id = 1; r1.num_frames = 100;
        r2.request_id = 2; r2.num_frames = 100;
        auto h1 = sched.submit(r1);
        auto h2 = sched.submit(r2);
        sched.start();
        CHECK(h1.future.get().status == BatchStatus::Error);
        CHECK(h2.future.get().status == BatchStatus::Error);
        sched.stop();
    }

    // S6: client_gone() may safely call scheduler.metrics() without deadlocking.
    {
        BatchScheduler sched;
        BatchJobRequest r;
        r.request_id = 1;
        r.num_frames = 10;
        r.client_gone = [&]() {
            (void)sched.metrics();
            return false;
        };
        auto h = sched.submit(r);
        CHECK(h.accepted());
        auto b = sched.pop_next_batch_for_test();
        CHECK(b.has_value());
        CHECK(h.future.get().status == BatchStatus::Ok);
    }

    std::printf("[PASS] test_scheduler_s1_to_s6\n");
}

}  // namespace

int main() {
    test_zero_wait_b1_when_idle();
    test_dynamic_bucketing_no_ceiling();
    test_streaming_priority_and_fairness();
    test_backpressure_and_cancellation();
    test_cpu_backend_tzf_split_attn_and_conv();
    test_conv_chunkwise_edge_scales_and_dual_bias();
    test_scheduler_s1_to_s6();

    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED with %d error(s)\n", g_failures);
        return 1;
    }
    std::printf("ALL tinyasr_batch_scheduler_tests PASSED\n");
    return 0;
}
