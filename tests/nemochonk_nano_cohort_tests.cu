// GPU unit test for NanoCohortBackend::capture_lane / restore_lane parity:
// verifies bit-exact round-trip of gdp_mem_slots, gdp_hist_slots, and attn_cache_slots
// (KV + scales + optional indexer KV + scales), cross-lane restore, lane isolation,
// and metadata/dimension mismatch guards.

#include "models/nemochonk/nano_cohort_backend.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef __HIPCC__
#define STRIX_NANO_TEST_API(name) hip##name
#else
#define STRIX_NANO_TEST_API(name) cuda##name
#endif

namespace strix::nemochonk::nano_serve {

struct NanoCohortBackendTestAccess {
    static void seed_lane(NanoCohortBackend& backend, std::uint32_t lane, std::uint32_t rows,
                          std::uint32_t prefill_top, bool has_prefill_top) {
        backend.pos_.at(lane) = rows;
        backend.prefill_top_.at(lane) = prefill_top;
        backend.has_prefill_top_.at(lane) = has_prefill_top;
    }
};

} // namespace strix::nemochonk::nano_serve

namespace {

namespace gn = strix::nemochonk::gguf_nano;
namespace gpu = strix::exec::gpu_rows;
namespace ns = strix::nemochonk::nano_serve;
namespace sv = strix::serve;

void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error("nemochonk_nano_cohort_tests: " + msg);
}

float make_pattern_float(std::uint32_t seed, std::size_t idx) {
    // Deterministic bit-rich finite float pattern (positive, negative, sub-unit, varying exponents).
    const std::uint32_t h = (seed * 2654435761U) ^ static_cast<std::uint32_t>(idx * 2246822519U + 13U);
    const float sign = (h & 1U) ? -1.0f : 1.0f;
    const float mant = static_cast<float>((h >> 1U) & 0xFFFFU) / 4096.0f + 0.03125f;
    return sign * mant;
}

gn::Byte make_pattern_byte(std::uint32_t seed, std::size_t idx) {
    return static_cast<gn::Byte>(((seed * 131U) ^ (idx * 37U) ^ (idx >> 3U)) & 0xFFU);
}

struct SlotHostMirror {
    struct Gdp {
        unsigned layer = 0;
        std::vector<float> mem;
        std::vector<float> hist;
    };
    struct Attn {
        unsigned layer = 0;
        std::vector<gn::Byte> kv;
        std::vector<float> kv_scales;
        std::vector<gn::Byte> index;
        std::vector<float> index_scales;
    };
    std::vector<Gdp> gdp;
    std::vector<Attn> attn;
};

SlotHostMirror build_pattern(const gn::NanoRunner& runner, std::uint32_t seed, unsigned rows) {
    SlotHostMirror m;
    for (const auto& [l, st] : runner.gdp_state) {
        SlotHostMirror::Gdp g;
        g.layer = l;
        g.mem.resize(st->memory.n);
        g.hist.resize(st->history.n);
        for (std::size_t i = 0; i < g.mem.size(); ++i) g.mem[i] = make_pattern_float(seed + l * 17U, i);
        for (std::size_t i = 0; i < g.hist.size(); ++i) g.hist[i] = make_pattern_float(seed + l * 31U + 5U, i);
        m.gdp.push_back(std::move(g));
    }
    for (const auto& [l, as_ptr] : runner.attn_cache_slots) {
        const auto& as = *as_ptr;
        SlotHostMirror::Attn a;
        a.layer = l;
        const std::size_t d_groups = (static_cast<std::size_t>(as.d) + 127U) >> 7U;
        a.kv.resize(static_cast<std::size_t>(rows) * 2U * as.d);
        a.kv_scales.resize(static_cast<std::size_t>(rows) * 2U * d_groups);
        for (std::size_t i = 0; i < a.kv.size(); ++i) a.kv[i] = make_pattern_byte(seed + l * 13U, i);
        for (std::size_t i = 0; i < a.kv_scales.size(); ++i) a.kv_scales[i] = make_pattern_float(seed + l * 23U, i);
        if (as.m > 0U) {
            const std::size_t m_groups = (static_cast<std::size_t>(as.m) + 127U) >> 7U;
            a.index.resize(static_cast<std::size_t>(rows) * as.m);
            a.index_scales.resize(static_cast<std::size_t>(rows) * m_groups);
            for (std::size_t i = 0; i < a.index.size(); ++i) a.index[i] = make_pattern_byte(seed + l * 41U, i);
            for (std::size_t i = 0; i < a.index_scales.size(); ++i) a.index_scales[i] = make_pattern_float(seed + l * 53U, i);
        }
        m.attn.push_back(std::move(a));
    }
    return m;
}

void write_slot_device(gn::NanoRunner& runner, unsigned slot, const SlotHostMirror& m) {
    for (const auto& g : m.gdp) {
        auto& ms = *runner.gdp_mem_slots.at(g.layer);
        auto& hs = *runner.gdp_hist_slots.at(g.layer);
        gpu::check(STRIX_NANO_TEST_API(MemcpyAsync)(
            ms.p + size_t(slot) * g.mem.size(), g.mem.data(),
            g.mem.size() * sizeof(float), STRIX_NANO_TEST_API(MemcpyHostToDevice), runner.stream));
        gpu::check(STRIX_NANO_TEST_API(MemcpyAsync)(
            hs.p + size_t(slot) * g.hist.size(), g.hist.data(),
            g.hist.size() * sizeof(float), STRIX_NANO_TEST_API(MemcpyHostToDevice), runner.stream));
    }
    for (const auto& a : m.attn) {
        auto& as = *runner.attn_cache_slots.at(a.layer);
        gpu::check(STRIX_NANO_TEST_API(MemcpyAsync)(
            as.kv.p + size_t(slot) * as.kv_stride, a.kv.data(),
            a.kv.size() * sizeof(gn::Byte), STRIX_NANO_TEST_API(MemcpyHostToDevice), runner.stream));
        gpu::check(STRIX_NANO_TEST_API(MemcpyAsync)(
            as.kv_scales.p + size_t(slot) * as.kv_sc_stride, a.kv_scales.data(),
            a.kv_scales.size() * sizeof(float), STRIX_NANO_TEST_API(MemcpyHostToDevice), runner.stream));
        if (as.m > 0U) {
            gpu::check(STRIX_NANO_TEST_API(MemcpyAsync)(
                as.index.p + size_t(slot) * as.idx_stride, a.index.data(),
                a.index.size() * sizeof(gn::Byte), STRIX_NANO_TEST_API(MemcpyHostToDevice), runner.stream));
            gpu::check(STRIX_NANO_TEST_API(MemcpyAsync)(
                as.index_scales.p + size_t(slot) * as.idx_sc_stride, a.index_scales.data(),
                a.index_scales.size() * sizeof(float), STRIX_NANO_TEST_API(MemcpyHostToDevice), runner.stream));
        }
    }
    gpu::check(STRIX_NANO_TEST_API(StreamSynchronize)(runner.stream));
}

SlotHostMirror read_slot_device(gn::NanoRunner& runner, unsigned slot, unsigned rows) {
    SlotHostMirror m;
    for (const auto& [l, st] : runner.gdp_state) {
        auto& ms = *runner.gdp_mem_slots.at(l);
        auto& hs = *runner.gdp_hist_slots.at(l);
        SlotHostMirror::Gdp g;
        g.layer = l;
        g.mem.resize(st->memory.n);
        g.hist.resize(st->history.n);
        gpu::check(STRIX_NANO_TEST_API(MemcpyAsync)(
            g.mem.data(), ms.p + size_t(slot) * g.mem.size(),
            g.mem.size() * sizeof(float), STRIX_NANO_TEST_API(MemcpyDeviceToHost), runner.stream));
        gpu::check(STRIX_NANO_TEST_API(MemcpyAsync)(
            g.hist.data(), hs.p + size_t(slot) * g.hist.size(),
            g.hist.size() * sizeof(float), STRIX_NANO_TEST_API(MemcpyDeviceToHost), runner.stream));
        m.gdp.push_back(std::move(g));
    }
    for (const auto& [l, as_ptr] : runner.attn_cache_slots) {
        const auto& as = *as_ptr;
        SlotHostMirror::Attn a;
        a.layer = l;
        const std::size_t d_groups = (static_cast<std::size_t>(as.d) + 127U) >> 7U;
        a.kv.resize(static_cast<std::size_t>(rows) * 2U * as.d);
        a.kv_scales.resize(static_cast<std::size_t>(rows) * 2U * d_groups);
        gpu::check(STRIX_NANO_TEST_API(MemcpyAsync)(
            a.kv.data(), as.kv.p + size_t(slot) * as.kv_stride,
            a.kv.size() * sizeof(gn::Byte), STRIX_NANO_TEST_API(MemcpyDeviceToHost), runner.stream));
        gpu::check(STRIX_NANO_TEST_API(MemcpyAsync)(
            a.kv_scales.data(), as.kv_scales.p + size_t(slot) * as.kv_sc_stride,
            a.kv_scales.size() * sizeof(float), STRIX_NANO_TEST_API(MemcpyDeviceToHost), runner.stream));
        if (as.m > 0U) {
            const std::size_t m_groups = (static_cast<std::size_t>(as.m) + 127U) >> 7U;
            a.index.resize(static_cast<std::size_t>(rows) * as.m);
            a.index_scales.resize(static_cast<std::size_t>(rows) * m_groups);
            gpu::check(STRIX_NANO_TEST_API(MemcpyAsync)(
                a.index.data(), as.index.p + size_t(slot) * as.idx_stride,
                a.index.size() * sizeof(gn::Byte), STRIX_NANO_TEST_API(MemcpyDeviceToHost), runner.stream));
            gpu::check(STRIX_NANO_TEST_API(MemcpyAsync)(
                a.index_scales.data(), as.index_scales.p + size_t(slot) * as.idx_sc_stride,
                a.index_scales.size() * sizeof(float), STRIX_NANO_TEST_API(MemcpyDeviceToHost), runner.stream));
        }
        m.attn.push_back(std::move(a));
    }
    gpu::check(STRIX_NANO_TEST_API(StreamSynchronize)(runner.stream));
    return m;
}

template <class T>
bool bit_equal(const std::vector<T>& a, const std::vector<T>& b) {
    if (a.size() != b.size()) return false;
    return a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

void require_mirror_bit_exact(const SlotHostMirror& expected, const SlotHostMirror& actual, const std::string& label) {
    require(expected.gdp.size() == actual.gdp.size(), label + ": gdp layer count mismatch");
    for (std::size_t i = 0; i < expected.gdp.size(); ++i) {
        require(expected.gdp[i].layer == actual.gdp[i].layer, label + ": gdp layer id mismatch");
        require(bit_equal(expected.gdp[i].mem, actual.gdp[i].mem), label + ": gdp_mem_slots bit mismatch");
        require(bit_equal(expected.gdp[i].hist, actual.gdp[i].hist), label + ": gdp_hist_slots bit mismatch");
    }
    require(expected.attn.size() == actual.attn.size(), label + ": attn layer count mismatch");
    for (std::size_t i = 0; i < expected.attn.size(); ++i) {
        require(expected.attn[i].layer == actual.attn[i].layer, label + ": attn layer id mismatch");
        require(bit_equal(expected.attn[i].kv, actual.attn[i].kv), label + ": attn kv bit mismatch");
        require(bit_equal(expected.attn[i].kv_scales, actual.attn[i].kv_scales), label + ": attn kv_scales bit mismatch");
        require(bit_equal(expected.attn[i].index, actual.attn[i].index), label + ": attn index bit mismatch");
        require(bit_equal(expected.attn[i].index_scales, actual.attn[i].index_scales), label + ": attn index_scales bit mismatch");
    }
}

void clobber_slot_device(gn::NanoRunner& runner, unsigned slot) {
    for (const auto& [l, st] : runner.gdp_state) {
        auto& ms = *runner.gdp_mem_slots.at(l);
        auto& hs = *runner.gdp_hist_slots.at(l);
        gpu::check(STRIX_NANO_TEST_API(MemsetAsync)(
            ms.p + size_t(slot) * st->memory.n, 0xA5, st->memory.n * sizeof(float), runner.stream));
        gpu::check(STRIX_NANO_TEST_API(MemsetAsync)(
            hs.p + size_t(slot) * st->history.n, 0x5A, st->history.n * sizeof(float), runner.stream));
    }
    for (const auto& [l, as_ptr] : runner.attn_cache_slots) {
        auto& as = *as_ptr;
        gpu::check(STRIX_NANO_TEST_API(MemsetAsync)(
            as.kv.p + size_t(slot) * as.kv_stride, 0xCC, as.kv_stride * sizeof(gn::Byte), runner.stream));
        gpu::check(STRIX_NANO_TEST_API(MemsetAsync)(
            as.kv_scales.p + size_t(slot) * as.kv_sc_stride, 0x33, as.kv_sc_stride * sizeof(float), runner.stream));
        if (as.m > 0U) {
            gpu::check(STRIX_NANO_TEST_API(MemsetAsync)(
                as.index.p + size_t(slot) * as.idx_stride, 0xEE, as.idx_stride * sizeof(gn::Byte), runner.stream));
            gpu::check(STRIX_NANO_TEST_API(MemsetAsync)(
                as.index_scales.p + size_t(slot) * as.idx_sc_stride, 0x77, as.idx_sc_stride * sizeof(float), runner.stream));
        }
    }
    gpu::check(STRIX_NANO_TEST_API(StreamSynchronize)(runner.stream));
}

gn::ModelConfig make_tiny_config() {
    gn::ModelConfig cfg;
    cfg.n_layers = 4;
    cfg.hidden = 128;
    cfg.vocab = 64;
    cfg.hc_count = 3;
    cfg.attn_heads = 4;
    cfg.kv_heads = 1;
    cfg.head_dim = 256;
    cfg.idx_heads = 2;
    cfg.idx_dim = 128;
    cfg.idx_top_k = 32;
    cfg.gdp_heads = 4;
    cfg.gdp_k = 128;
    cfg.gdp_v = 64;
    cfg.gdp_r = 3;
    cfg.gdp_t = 4;
    cfg.experts = 8;
    cfg.top_k = 2;
    cfg.latent = 32;
    return cfg;
}

void init_synthetic_runner(gn::NanoRunner& runner, unsigned slots, bool skip_indexer) {
    runner.skip_indexer = skip_indexer;
    runner.local_gdp_heads = runner.cfg.gdp_heads;
    const unsigned idx_d = skip_indexer ? 0U : runner.cfg.idx_dim;
    for (unsigned l : {0U, 2U}) {
        runner.gdp_state.emplace(l, std::make_unique<gpu::Recurrent<128, 64, 3, 4>>(runner.local_gdp_heads));
    }
    for (unsigned l : {1U, 3U}) {
        runner.attn_cache.emplace(l, std::make_unique<gn::DeviceAttnCache>(
                                         runner.capacity, runner.cfg.head_dim, idx_d, runner.cfg.idx_top_k));
    }
    runner.init_multislot(slots, /*with_mtp=*/false);
}

void test_round_trip(bool skip_indexer) {
    const std::string tag = skip_indexer ? "skip_indexer=1" : "skip_indexer=0";
    const gn::ModelConfig cfg = make_tiny_config();
    constexpr unsigned kCap = 32U;
    constexpr unsigned kSlots = 3U;
    constexpr unsigned kRows = 11U;

    gn::NanoRunner runner(cfg, kCap, /*graph=*/false, /*max_batch=*/8U);
    init_synthetic_runner(runner, kSlots, skip_indexer);

    ns::NanoCohortBackend backend(runner, kSlots, kCap);
    require(backend.lane_state_supported(), tag + ": lane_state_supported must be true");
    require(backend.decode_rows_reusable(), tag + ": decode_rows_reusable must be true");

    // Seed slot 0 and slot 1 with distinct deterministic patterns.
    const auto pat0 = build_pattern(runner, 101U, kRows);
    const auto pat1 = build_pattern(runner, 202U, kRows);
    write_slot_device(runner, 0U, pat0);
    write_slot_device(runner, 1U, pat1);
    ns::NanoCohortBackendTestAccess::seed_lane(backend, 0U, kRows, 42U, true);
    ns::NanoCohortBackendTestAccess::seed_lane(backend, 1U, kRows, 17U, true);

    // 1. Capture slot 0.
    const auto snap = backend.capture_lane(0U, kRows, sv::CohortBackend::LaneStatePurpose::prompt);
    require(snap.owner != nullptr && snap.bytes > 0U, tag + ": capture_lane returned valid RankState");

    // 2. Clobber slot 0 on GPU and release lane 0.
    clobber_slot_device(runner, 0U);
    backend.release(0U);
    require(backend.lane_position(0U) == 0U, tag + ": release cleared lane position");

    // Confirm slot 0 actually changed on device before restore.
    const auto clobbered = read_slot_device(runner, 0U, kRows);
    require(!bit_equal(pat0.gdp[0].mem, clobbered.gdp[0].mem), tag + ": clobber mutated gdp_mem_slots");
    require(!bit_equal(pat0.attn[0].kv, clobbered.attn[0].kv), tag + ": clobber mutated attn kv");

    // 3. Restore snapshot back into slot 0 and verify bit-exact GDP + KV parity.
    require(backend.restore_lane(0U, snap, kRows), tag + ": restore_lane into slot 0 succeeded");
    require(backend.lane_position(0U) == kRows, tag + ": lane_position restored");
    require(backend.prefill_top(0U) == 42U, tag + ": prefill_top restored");
    const auto restored0 = read_slot_device(runner, 0U, kRows);
    require_mirror_bit_exact(pat0, restored0, tag + " slot 0 round-trip");

    // Confirm slot 1 was never disturbed.
    const auto intact1 = read_slot_device(runner, 1U, kRows);
    require_mirror_bit_exact(pat1, intact1, tag + " slot 1 isolation");

    // 4. Restore slot 0's snapshot into a different lane (slot 2) for cross-lane parity.
    clobber_slot_device(runner, 2U);
    require(backend.restore_lane(2U, snap, kRows), tag + ": restore_lane into slot 2 succeeded");
    require(backend.lane_position(2U) == kRows && backend.prefill_top(2U) == 42U, tag + ": slot 2 metadata restored");
    const auto restored2 = read_slot_device(runner, 2U, kRows);
    require_mirror_bit_exact(pat0, restored2, tag + " cross-lane slot 2 parity");

    // 5. Metadata / dimension guards: invalid restores must decline cleanly (return false) and leave target untouched.
    require(!backend.restore_lane(1U, strix::session::RankState{}, kRows), tag + ": empty state declined");
    require(!backend.restore_lane(1U, snap, kRows - 1U), tag + ": mismatched rows declined");
    require(!backend.restore_lane(1U, snap, 0U), tag + ": zero rows declined");
    require(!backend.restore_lane(1U, snap, kCap + 1U), tag + ": rows > max_positions declined");
    auto bad_bytes = snap;
    bad_bytes.bytes += 4U;
    require(!backend.restore_lane(1U, bad_bytes, kRows), tag + ": mismatched byte count declined");
    // Foreign payload with wrong magic must decline cleanly.
    auto foreign = std::make_shared<std::vector<std::uint64_t>>(8U, 0xDEADBEEFULL);
    require(!backend.restore_lane(1U, {foreign, snap.bytes}, kRows), tag + ": foreign magic declined");

    // Verify lane 1 remained completely untouched after all declined restores.
    require(backend.lane_position(1U) == kRows && backend.prefill_top(1U) == 17U, tag + ": declined restores untouched host");
    require_mirror_bit_exact(pat1, read_slot_device(runner, 1U, kRows), tag + " declined restores untouched device");

    // 6. Cross-runner dimension mismatch guard (indexer enabled vs skipped).
    gn::NanoRunner other_runner(cfg, kCap, /*graph=*/false, /*max_batch=*/8U);
    init_synthetic_runner(other_runner, kSlots, !skip_indexer);
    ns::NanoCohortBackend other_backend(other_runner, kSlots, kCap);
    require(!other_backend.restore_lane(0U, snap, kRows), tag + ": mismatched indexer dim declined");
    require(other_backend.lane_position(0U) == 0U, tag + ": declined cross-runner restore left lane fresh");

    // 7. capture_lane rejects mismatched frontier rows.
    bool threw = false;
    try {
        (void)backend.capture_lane(0U, kRows - 1U, sv::CohortBackend::LaneStatePurpose::prompt);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, tag + ": capture_lane rejects non-frontier rows");
}

} // namespace

int main() {
    try {
        int device_count = 0;
        const auto err = STRIX_NANO_TEST_API(GetDeviceCount)(&device_count);
        if (err != STRIX_NANO_TEST_API(Success) || device_count <= 0) {
            std::cerr << "nemochonk_nano_cohort_tests: no GPU device available\n";
            return 1;
        }
        gpu::check(STRIX_NANO_TEST_API(SetDevice)(0));

        test_round_trip(/*skip_indexer=*/false);
        test_round_trip(/*skip_indexer=*/true);
        std::cout << "nemochonk_nano_cohort_tests: ok (skip_indexer=0 and skip_indexer=1 bit-exact GDP+KV parity)\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
