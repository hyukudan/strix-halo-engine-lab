// The deferred queue double runs the production scalar SYCL bodies on the CPU.
#include "intel/core/reference.hpp"

#include <sycl/sycl.hpp>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using namespace strix;
namespace fake = sycl::test;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class T, std::size_t N> bool same(const std::array<T, N>& a, const std::array<T, N>& b) {
    return std::memcmp(a.data(), b.data(), N * sizeof(T)) == 0;
}

struct Results {
    std::array<float, 34> embedding{};
    std::array<float, 6> linear{};
    std::array<float, 8> norm{}, rotary{}, attention{};
    std::array<float, 4> routed{};
    std::array<std::uint32_t, 3> ids{};
    std::array<float, 3> weights{};
};

Results exercise(bool batched, bool reuse) {
    auto stats = std::make_shared<intel::ReferenceStats>();
    intel::ReferenceOptions options;
    options.batch_submissions = batched;
    options.reuse_scratch = reuse;
    options.stats = stats;
    auto ref = intel::open_reference(options);
    const auto queue = fake::queues.back();
    Results result;
    std::array<std::uint8_t, 102> packed{};
    for (std::size_t r = 0; r < 3; ++r) {
        packed[r * 34 + 1] = 0x3cU;
        for (std::size_t k = 0; k < 32; ++k)
            packed[r * 34 + k + 2] = static_cast<std::uint8_t>(r * 32 + k);
    }
    const core::Q8Rows matrix{packed.data(), 3, 32, 34};
    result.embedding.fill(-1.0F);
    auto row = std::span(result.embedding).subspan(1, 32);
    ref->gather(matrix, 2, row);
    require(stats->waits == (batched ? 1U : 3U) && stats->upload_bytes == packed.size(), "cold image upload");
    require(row[0] == 64.0F && row[31] == 95.0F, "gather row and last lane");
    ref->gather(matrix, 1, row);
    require(row[0] == 32.0F && row[31] == 63.0F && result.embedding.front() == -1.0F &&
            result.embedding.back() == -1.0F, "warm gather and guards");
    std::array<float, 64> x{};
    x[0] = 2.0F;
    x[63] = -3.0F;
    ref->linear(matrix, x, result.linear);
    require(result.linear == std::array{0.0F, 64.0F, 128.0F, -93.0F, -189.0F, -285.0F}, "batched linear");
    require(stats->uploads == 2 && stats->waits == (batched ? 3U : 8U), "shared immutable image");
    result.norm = {1.0F, 2.0F, 3.0F, 4.0F, -3.0F, 2.0F, 0.0F, -0.0F};
    constexpr std::array scale{1.0F, -1.0F, 2.0F, 0.5F};
    ref->rms_norm(result.norm, scale, result.norm, 4, 1.0e-6F);
    require(result.norm[1] < 0.0F && result.norm[2] > 1.0F, "in-place norm");
    result.rotary = result.norm;
    constexpr std::array angles{0.0F, 1.0F};
    ref->rope(result.rotary, angles, 4);
    require(result.rotary[0] == -result.norm[2] && result.rotary[6] == result.norm[4] &&
            result.rotary[1] == result.norm[1] && result.rotary[7] == result.norm[7], "partial in-place rotary");
    ref->rope(result.rotary, {}, 4);
    constexpr std::array keys{0.6F, -1.0F, 1.0F, -0.3F, 0.0F, 5.0F};
    constexpr std::array values{1.0F, 2.0F, 3.0F, -4.5F, -2.0F, 4.0F};
    const auto before = *stats;
    ref->attention({result.rotary, keys, values, 3, 4, 1, 2}, result.attention);
    require(result.attention[0] != result.attention[6] && result.attention[7] != 0.0F, "GQA output");
    require(stats->uploads - before.uploads == 3 && stats->kernels - before.kernels == 2 &&
            stats->downloads - before.downloads == 1 && stats->waits - before.waits == (batched ? 1U : 6U),
            "ordered two-kernel attention");
    require(stats->operators == 6 && stats->waits == (batched ? 6U : 22U) && stats->waits == queue->waits &&
            stats->kernels == queue->kernels && stats->upload_bytes + stats->download_bytes == queue->copy_bytes &&
            queue->pending.empty(), "synchronous reference counters");
    require(stats->gather.calls == 2 && stats->q8_linear.calls == 1 && stats->rms_norm.calls == 1 &&
            stats->rope.calls == 1 && stats->attention.calls == 1, "empty rotation must not create a stage");
    require((stats->scratch_hits != 0) == reuse, "scratch and batching must be independent");
    ref.reset();
    require(stats->live_bytes == 0 && stats->allocations == stats->releases, "retire all dense operands");

    auto routed = intel::open_routed_reference(intel::LinearPolicy::reference, options);
    constexpr std::size_t width = 641;
    std::array<float, 2 * width> w{}, input{};
    w[0] = 2.0F;
    w[640] = 4.0F;
    w[width + 32] = -0.5F;
    input.fill(3.0F);
    input[width] = -2.0F;
    routed->linear({w, 2, width}, input, result.routed);
    require(result.routed == std::array{18.0F, -1.5F, 8.0F, -1.5F}, "routed chunk tail");
    w[640] = 0.0F;
    routed->linear({w, 2, width}, input, result.routed);
    require(result.routed[0] == 6.0F, "borrowed FP32 rows must upload on every call");

    moe::RoutePolicy policy;
    policy.experts = 4;
    policy.top_k = 2;
    policy.selection_bias = true;
    policy.key = moe::RouteKey::ordered_bits;
    policy.order = moe::RouteOrder::ascending_id;
    constexpr std::array scores{1.0F, 1.0F, 0.5F, 0.5F}, bias{0.0F, 0.0F, 2.0F, 0.0F};
    result.ids.fill(1234U);
    result.weights.fill(-7.0F);
    routed->route(policy, scores, bias, result.ids, result.weights);
    require(result.ids == std::array{0U, 2U, 1234U} && result.weights[2] == -7.0F, "two route readbacks and guards");
    require(stats->operators == 9 && stats->waits == (batched ? 9U : 35U), "routed terminal completions");
    require(stats->f32_linear.calls == 2 && stats->route.calls == 1 && stats->fp32_weight_bytes == 2 * sizeof(w),
            "routed coefficient accounting");
    return result;
}
} // namespace

void intel_reference_submission_test() {
    fake::execute = true;
    const auto control = exercise(false, false);
    for (const auto& candidate : {exercise(true, false), exercise(false, true), exercise(true, true)}) {
        require(same(control.embedding, candidate.embedding) && same(control.linear, candidate.linear) &&
                same(control.norm, candidate.norm) && same(control.rotary, candidate.rotary) &&
                same(control.attention, candidate.attention) && same(control.routed, candidate.routed) &&
                same(control.ids, candidate.ids) && same(control.weights, candidate.weights), "operator output bits changed");
    }
}

void intel_reference_drain_test() {
    fake::execute = true;
    {
        intel::ReferenceOptions options;
        options.stats = std::make_shared<intel::ReferenceStats>();
        auto ref = intel::open_reference(options);
        const auto queue = fake::queues.back();
        const auto live = fake::live;
        queue->fail_from_wait = 3; // cold upload and kernel complete, download and drain throw
        std::array<std::uint8_t, 34> packed{};
        std::array<float, 32> output{};
        output.fill(-7.0F);
        const auto original = output;
        bool failed = false;
        try { ref->gather({packed.data(), 1, 32, 34}, 0, output); }
        catch (const std::runtime_error&) { failed = true; }
        ref.reset();
        require(failed && queue->completed == 2 && queue->pending.size() == 1 && fake::live == live &&
                queue->releases == 1 && options.stats->quarantined_bytes == sizeof(output),
                "late failure must retain the queue and readback, retiring the completed image");
        fake::drain(queue, queue->submitted);
        require(same(output, original), "late readback published to a borrowed destination");
    }
    enum class Failure { second_kernel, download, async, first_wait, both_waits };
    for (const auto failure : {Failure::second_kernel, Failure::download, Failure::async,
                               Failure::first_wait, Failure::both_waits}) {
        intel::ReferenceOptions options;
        options.batch_submissions = true;
        options.reuse_scratch = true;
        options.stats = std::make_shared<intel::ReferenceStats>();
        auto ref = intel::open_reference(options);
        const auto queue = fake::queues.back();
        switch (failure) {
            case Failure::second_kernel: queue->fail_kernel = 2; break;
            case Failure::download: queue->fail_copy = 4; break;
            case Failure::async: fake::async_wait = true; break;
            case Failure::first_wait: queue->fail_wait = 1; break;
            case Failure::both_waits: fake::fault = fake::Fault::wait; break;
        }
        std::array<float, 2> q{1.0F, 2.0F}, k{3.0F, -4.0F}, v{5.0F, 6.0F};
        const auto original = q;
        bool failed = false;
        try { ref->attention({q, k, v, 1, 1, 1, 2}, q); }
        catch (const std::runtime_error&) { failed = true; }
        fake::fault = fake::Fault::none;
        require(failed && same(q, original) && !options.stats->operators, "failed submission published a result");
        const auto submitted = queue->submitted;
        bool poisoned = false;
        try { ref->attention({q, k, v, 1, 1, 1, 2}, q); }
        catch (const std::runtime_error& error) {
            poisoned = std::string_view(error.what()).find("poisoned") != std::string_view::npos;
        }
        require(poisoned && queue->submitted == submitted && queue->allocations == 5, "poisoned queue reused");
        ref.reset();
        if (failure == Failure::both_waits) {
            require(queue->releases == 0 && queue->pending.size() == 6 &&
                    options.stats->quarantined_bytes == 9 * sizeof(float), "unknown completion freed storage");
            q.fill(-7.0F);
            fake::drain(queue, submitted);
            require(q == std::array{-7.0F, -7.0F}, "delayed copy wrote to expired caller storage");
        } else {
            require(queue->pending.empty() && queue->releases == 5, "drained work leaked");
        }
    }
}

void intel_reference_scratch_test() {
    fake::execute = true;
    constexpr std::uint32_t width = 42U * 256U;
    constexpr std::size_t row_bytes = 34 * (width / 32);
    static_assert(row_bytes == 11424);
    std::vector<std::uint8_t> packed(5 * row_bytes);
    for (std::size_t i = 0; i < packed.size(); i += 34) {
        packed[i + 1] = 0x3cU;
        packed[i + 2] = static_cast<std::uint8_t>(i / row_bytes + 1);
        packed[i + 33] = 0xffU;
    }
    const core::Q8Rows matrix{packed.data(), 5, width, row_bytes};
    std::vector<float> output(width + 2, -11.0F);
    auto live = std::span(output).subspan(1, width);
    intel::ReferenceOptions options;
    options.stats = std::make_shared<intel::ReferenceStats>();
    options.batch_submissions = true;
    options.reuse_scratch = true;
    options.gather_image_limit = row_bytes;
    auto ref = intel::open_reference(options);
    const auto queue = fake::queues.back();
    ref->gather(matrix, 4, live);
    require(queue->largest_allocation == live.size_bytes() && queue->allocations == 2 &&
            options.stats->upload_bytes == row_bytes && options.stats->staged_row_bytes == row_bytes &&
            options.stats->image_bytes == 0, "cold packed row should not allocate or upload a table");
    require(live.front() == 5.0F && live.back() == -1.0F, "last packed row");
    ref->gather(matrix, 1, live);
    require(live.front() == 2.0F && output.front() == -11.0F && output.back() == -11.0F, "reused row and guards");
    require(queue->allocations == 2 && options.stats->scratch_hits == 2 &&
            options.stats->scratch_bytes == row_bytes + live.size_bytes(), "fixed-size row scratch");

    // A projection registers its immutable image even when a cold gather
    // would stream one row. The next gather must reuse the tied head.
    std::vector<float> x(width);
    x.front() = 3.0F;
    std::array<float, 5> logits{};
    ref->linear(matrix, x, logits);
    require(logits == std::array{3.0F, 6.0F, 9.0F, 12.0F, 15.0F}, "projection after streamed gather");
    const auto resident = *options.stats;
    ref->gather(matrix, 2, live);
    require(live.front() == 3.0F && resident.image_bytes == packed.size() &&
            options.stats->upload_bytes == resident.upload_bytes && options.stats->image_hits == 1 &&
            options.stats->allocations == resident.allocations, "tied head residency");
    bool refused = false;
    std::vector<float> reshaped(width * 5U);
    try { ref->gather({packed.data(), 1, width * 5U, row_bytes * 5U}, 0, reshaped); }
    catch (const std::invalid_argument&) { refused = true; }
    require(refused, "mismatched matrix view");
    ref.reset();
    require(options.stats->live_bytes == 0 && options.stats->scratch_bytes == 0 && options.stats->image_bytes == 0 &&
            queue->allocations == queue->releases, "scratch and image retirement");

    packed[2] = 7U; // A new reference starts a fresh immutable model lifetime.
    fake::max_allocation_bytes = live.size_bytes();
    options.gather_image_limit = packed.size();
    options.device_bytes = live.size_bytes() + row_bytes;
    ref = intel::open_reference(options);
    const auto bounded = fake::queues.back();
    ref->gather(matrix, 0, live);
    require(live.front() == 7.0F && bounded->allocations == 2 &&
            options.stats->live_bytes == options.device_bytes, "per-allocation pressure must stage one row");
    const auto before = bounded->submitted;
    refused = false;
    try { ref->linear(matrix, x, logits); }
    catch (const std::length_error&) { refused = true; }
    require(refused && bounded->submitted == before && options.stats->allocation_failures == 1,
            "oversize image refused before submission");
    ref->gather(matrix, 4, live);
    require(bounded->allocations == 2 && live.front() == 5.0F, "admission failure must not poison queue");
    ref.reset();
    fake::max_allocation_bytes = 1ULL << 31;
    options.gather_image_limit = 0;
    options.device_bytes = packed.size() + live.size_bytes() - 1;
    ref = intel::open_reference(options);
    const auto tight = fake::queues.back();
    refused = false;
    try { ref->gather(matrix, 0, live); }
    catch (const std::length_error&) { refused = true; }
    require(refused && !tight->submitted && tight->releases == tight->allocations &&
            options.stats->live_bytes == 0, "failed cold bind retained an uninitialized image");
}
