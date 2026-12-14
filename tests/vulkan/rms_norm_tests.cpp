#include "vulkan/core/backend.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <iostream>

namespace {
namespace vk = strix::vulkan;
using vk::Access;
using vk::RmsStep;
using vk::Tensor;

void check(bool value, const char* reason) {
    if (!value) throw std::runtime_error(reason);
}

template<class Error, class Apply>
void rejects(Apply apply) {
    try { apply(); } catch (const Error&) { return; }
    throw std::runtime_error("expected a refusal");
}

void build_test(bool native, bool compiled) {
    const auto info = vk::build_info();
    check(info.native == native && info.spirv == compiled && !info.compiler.empty() &&
          info.shader_sha256.size() == 64, "build capability mismatch");
    vk::Options options;
    options.loader = std::filesystem::current_path() / "missing-strix-vulkan-test-loader";
    rejects<strix::session::UnsupportedOperation>([&] { (void)vk::open_runtime(options); });
    options.loader = "relative-test-loader";
    rejects<std::invalid_argument>([&] { (void)vk::open_runtime(options); });
    options.loader.clear();
    options.memory = static_cast<vk::MemoryPolicy>(999);
    rejects<std::invalid_argument>([&] { (void)vk::open_runtime(options); });
    if (!native) rejects<strix::session::UnsupportedOperation>([] { (void)vk::open_reference(); });
}

// Same-device, same-shader schedule comparisons are bitwise, including signed
// zeros and NaN payloads. The independent serial CPU result is a ULP check.
void exact(std::span<const float> a, std::span<const float> b) {
    check(!a.empty() && a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size_bytes()) == 0,
          "RMSNorm scheduling changed output bits");
}

std::uint32_t key(float v) {
    const auto bits = std::bit_cast<std::uint32_t>(v);
    return bits & 0x80000000U ? 0U - bits : 0x80000000U + bits;
}

struct Oracle {
    std::vector<float> results;
    std::uint32_t largest = 0;
    std::size_t compared = 0;
    void compare(std::span<const float> x, std::span<const float> scale, std::span<const float> y,
                 unsigned width, float epsilon) {
        results.insert(results.end(), y.begin(), y.end());
        for (std::size_t base = 0; base < x.size(); base += width) {
            float sum = 0.0F;
            for (unsigned i = 0; i < width; ++i) sum += x[base + i] * x[base + i];
            const float mean = sum / static_cast<float>(width) + epsilon;
            const float inv = std::isfinite(mean) ? 1.0F / std::sqrt(mean) : std::numeric_limits<float>::quiet_NaN();
            for (unsigned i = 0; i < width; ++i) {
                const float expected = (x[base + i] * inv) * (scale.empty() ? 1.0F : scale[i]);
                const float got = y[base + i];
                ++compared;
                if (std::isnan(expected)) {
                    check(std::isnan(got), "exceptional row did not produce NaN");
                } else if (std::isinf(expected)) {
                    check(got == expected, "infinite result changed sign or class");
                } else {
                    check(std::isfinite(got), "finite reference produced a nonfinite result");
                    const auto a = key(expected), b = key(got);
                    largest = std::max(largest, std::max(a, b) - std::min(a, b));
                    check(largest <= 4U, "scalar FP32 comparison exceeded four ULP");
                }
            }
        }
    }
};

std::vector<float> pattern(std::size_t count) {
    std::vector<float> values(count);
    for (std::size_t i = 0; i < count; ++i)
        values[i] = static_cast<float>(static_cast<int>((i * 43U + 7U) % 97U) - 48) * 0.03125F;
    return values;
}

void scalar(vk::Runtime& runtime, Oracle& oracle, std::span<const float> x, unsigned width, float epsilon) {
    auto scale = pattern(width);
    for (bool scaled : {false, true}) {
        const auto weights = scaled ? std::span<const float>(scale) : std::span<const float>{};
        std::vector<float> baseline(x.size());
        runtime.rms_norm(x, weights, baseline, width, epsilon);
        oracle.compare(x, weights, baseline, width, epsilon);
        const auto first = runtime.statistics();
        std::vector<float> aliased(x.begin(), x.end());
        runtime.rms_norm(aliased, weights, aliased, width, epsilon);
        exact(baseline, aliased);
        const auto warm = runtime.statistics();
        check(warm.allocations == first.allocations && warm.maps == first.maps &&
              warm.pool_hits == first.pool_hits + (scaled ? 3U : 2U) &&
              warm.command_pools == first.command_pools && warm.descriptor_pools == first.descriptor_pools &&
              warm.sets == first.sets && warm.fences == first.fences && warm.waits == first.waits + 1U &&
              warm.submissions == first.submissions + 1U, "warm reference recreated resources");
        if (scaled) {
            std::copy(scale.begin(), scale.end(), aliased.begin());
            runtime.rms_norm(x, std::span(aliased).first(width), aliased, width, epsilon);
            exact(baseline, aliased);
        }
        const std::array tensors{Tensor{x.size(), Access::input}, Tensor{x.size(), Access::output},
                                 Tensor{width, Access::input}};
        const RmsStep op{0, 1, width, epsilon, scaled ? 2U : RmsStep::no_scale};
        auto batch = runtime.prepare(std::span(tensors).first(scaled ? 3U : 2U), std::span(&op, 1));
        batch->write(0, x);
        if (scaled) batch->write(2, scale);
        batch->execute();
        batch->read(1, aliased);
        exact(baseline, aliased);
    }
}

void resident(vk::Runtime& runtime, vk::MemoryPolicy memory) {
    constexpr unsigned width = 33U, n = width * 5U;
    constexpr std::array tensors{Tensor{n, Access::input}, Tensor{width, Access::input},
                                 Tensor{n, Access::intermediate}, Tensor{n, Access::output}, Tensor{n, Access::output}};
    constexpr std::array steps{RmsStep{0, 2, width, 0.01F, 1}, RmsStep{0, 3, width, 0.5F},
                               RmsStep{2, 4, width, 0.125F, 1}};
    auto x = pattern(n), scale = pattern(width);
    std::array<float, n> tmp{}, ref_a{}, ref_b{}, result{};
    runtime.rms_norm(x, scale, tmp, width, steps[0].epsilon);
    runtime.rms_norm(x, {}, ref_a, width, steps[1].epsilon);
    runtime.rms_norm(tmp, scale, ref_b, width, steps[2].epsilon);

    auto batch = runtime.prepare(tensors, steps);
    rejects<std::logic_error>([&] { batch->read(3, result); });
    batch->write(0, x);
    rejects<std::logic_error>([&] { batch->execute(); });
    batch->write(1, scale);
    const auto before = runtime.statistics();
    std::fill(x.begin(), x.end(), 2.0F);
    scale[0] += 1.0F;
    batch->execute();
    batch->read(3, result);
    exact(ref_a, result);
    batch->read(4, result);
    exact(ref_b, result);
    const auto first = runtime.statistics();
    check(first.submissions == before.submissions + 1 && first.dispatches == before.dispatches + steps.size() &&
          first.waits == before.waits + 1 && first.host_reads - before.host_reads == 2U * sizeof(result) &&
          first.host_writes == before.host_writes, "resident plan crossed a host boundary between steps");
    if (memory == vk::MemoryPolicy::staged)
        check(first.uploads - before.uploads == (n + width) * sizeof(float) &&
              first.downloads - before.downloads == 2U * sizeof(result), "staged transfer range");
    if (memory == vk::MemoryPolicy::mapped)
        check(!first.uploads && !first.downloads, "mapped storage issued a transfer");

    batch->execute();
    batch->read(4, result);
    exact(ref_b, result);
    const auto warm = runtime.statistics();
    check(warm.uploads == first.uploads && warm.fences == 1 && warm.command_pools == 1 &&
          warm.maps == first.maps && warm.allocations == first.allocations && warm.sets == first.sets &&
          warm.descriptor_pools == first.descriptor_pools, "warm batch lost input residency or recreated resources");

    // Interleaving a borrowed call must leave the batch's input and scale intact.
    runtime.rms_norm(x, scale, result, width, steps[2].epsilon);
    batch->execute();
    batch->read(4, result);
    exact(ref_b, result);
    batch->write(0, x);
    rejects<std::logic_error>([&] { batch->read(4, result); });
    const auto changed = runtime.statistics();
    batch->execute();
    if (memory == vk::MemoryPolicy::staged)
        check(runtime.statistics().uploads - changed.uploads == sizeof(result), "unchanged scale was transferred again");
    batch->read(4, result);
    const auto original_scale = pattern(width);
    runtime.rms_norm(x, original_scale, tmp, width, steps[0].epsilon);
    runtime.rms_norm(tmp, original_scale, ref_b, width, steps[2].epsilon);
    exact(ref_b, result);
    batch->write(1, scale);
    batch->execute();
    batch->read(4, result);
    runtime.rms_norm(x, scale, tmp, width, steps[0].epsilon);
    runtime.rms_norm(tmp, scale, ref_b, width, steps[2].epsilon);
    exact(ref_b, result);
    batch.reset();
    auto second = runtime.prepare(tensors, steps);
    rejects<std::logic_error>([&] { second->execute(); });
    rejects<std::logic_error>([&] { second->read(4, result); });
}

std::vector<float> exercise(vk::Options options, const char* mode) {
    strix::core::gpu_port::Capabilities caps;
    auto runtime = vk::open_runtime(options, &caps);
    check(runtime->statistics().cpu_device, "only software Vulkan is allowed in this fixture");
    const std::array values{1.0F, 2.0F, 3.0F, 4.0F};
    auto result = values;
    if (!vk::build_info().spirv) {
        rejects<strix::session::UnsupportedOperation>([&] { runtime->rms_norm(values, {}, result, 2, 0.1F); });
        rejects<strix::session::UnsupportedOperation>([&] { (void)runtime->prepare({}, {}); });
        check(runtime->statistics().allocations == 0 && result == values, "missing shader reached dispatch");
        std::cout << "CPU Vulkan source-only refusal PASS\n";
        return {};
    }
    for (const float epsilon : {0.0F, -1.0F, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()})
        rejects<std::invalid_argument>([&] { runtime->rms_norm(values, {}, result, 2, epsilon); });
    rejects<std::invalid_argument>([&] { runtime->rms_norm(values, values, result, 2, 1.0F); });
    rejects<std::invalid_argument>([&] { runtime->rms_norm(values, {}, result, 3, 1.0F); });
    check(!runtime->statistics().allocations && result == values, "invalid reference changed state");

    // Reusing a physical allocation cannot resurrect a released session slice.
    auto queue = runtime->create_queue();
    auto old = runtime->allocate(sizeof(values));
    const strix::session::BufferSlice stale{old, 0, sizeof(values)};
    old.reset();
    auto next = runtime->allocate(sizeof(values));
    rejects<std::invalid_argument>([&] { runtime->upload(queue, stale, std::as_bytes(std::span(values))); });
    next.reset();

    Oracle oracle;
    for (const auto width : {1U, 3U, 17U, 31U, 32U, 33U, 63U, 65U, 4096U})
        scalar(*runtime, oracle, pattern(width * 3U), width, 1.0e-5F);
    using F = std::numeric_limits<float>;
    const std::array exceptional{0.0F, -0.0F, 0.0F, F::denorm_min(), -F::denorm_min(), 0.0F,
                                 F::max(), 1.0F, F::lowest(), 0.0F, F::infinity(), 3.0F,
                                 -F::infinity(), 0.0F, 1.0F, F::quiet_NaN(), 1.0F, 0.0F};
    scalar(*runtime, oracle, exceptional, 3, 1.0F);
    resident(*runtime, options.memory);

    const auto stats = runtime->statistics();
    check(stats.mapped_bytes && stats.held_bytes >= stats.mapped_bytes && stats.peak_bytes >= stats.held_bytes &&
          stats.submissions == stats.waits && stats.dispatches > stats.submissions &&
          stats.allocations > stats.frees && stats.mapped_types && stats.storage_types &&
          stats.mapped_heaps && stats.storage_heaps, "incomplete resource ledger");
    std::cout << "CPU Vulkan mode=" << mode << " device=" << caps.name << " ordinal=" << caps.ordinal
              << " api=" << stats.api_version << " driver=" << stats.driver_version
              << " subgroup=" << caps.subgroup_width.value_or(0)
              << " cooperative_matrix=" << (caps.cooperative_matrix ? (*caps.cooperative_matrix ? "yes" : "no") : "unknown")
              << " storage_types=" << stats.storage_types
              << " mapped_types=" << stats.mapped_types << " storage_heaps=" << stats.storage_heaps
              << " mapped_heaps=" << stats.mapped_heaps << " values=" << oracle.compared
              << " host_max_ulp=" << oracle.largest << " schedule=EXACT"
              << " allocations=" << stats.allocations << " frees=" << stats.frees << " hits=" << stats.pool_hits
              << " peak_bytes=" << stats.peak_bytes << " dispatches=" << stats.dispatches
              << " submissions=" << stats.submissions << " waits=" << stats.waits << " maps=" << stats.maps
              << " host_writes=" << stats.host_writes << " host_reads=" << stats.host_reads
              << " uploads=" << stats.uploads << " downloads=" << stats.downloads
              << " flushes=" << stats.flushes << " invalidations=" << stats.invalidations << '\n';
    // Each batch retains the executor, even after the public runtime is gone.
    constexpr vk::Tensor tensors[]{{4, vk::Access::input}, {4, vk::Access::output}};
    constexpr vk::RmsStep step{0, 1, 2, 0.1F};
    runtime->rms_norm(values, {}, result, step.width, step.epsilon);
    auto retained = runtime->prepare(tensors, std::span(&step, 1));
    retained->write(0, values);
    runtime.reset();
    retained->execute();
    auto actual = values;
    retained->read(1, actual);
    exact(result, actual);
    return oracle.results;
}

void software_test(const char* loader, bool validation) {
    vk::Options options;
    options.loader = loader;
    options.cpu_only = true;
    if (validation) options.validation_errors = std::make_shared<std::atomic_uint>(0U);
    options.ordinal = SIZE_MAX;
    rejects<strix::session::UnsupportedOperation>([&] { (void)vk::open_runtime(options); });
    options.ordinal.reset();
    const auto reference = exercise(options, "auto");
    if (vk::build_info().spirv) {
        options.memory = vk::MemoryPolicy::mapped;
        exact(reference, exercise(options, "mapped"));
        options.memory = vk::MemoryPolicy::staged;
        exact(reference, exercise(options, "staged"));
    }
    if (validation) check(!options.validation_errors->load(), "validation layer reported an error");
    std::cout << "Vulkan native fixture PASS validation=" << validation << '\n';
}
} // namespace

int main(int argc, char** argv) try {
    check(argc == 4, "expected mode and two arguments");
    const auto build = vk::build_info();
    std::cout << "native=" << build.native << " spirv=" << build.spirv << " compiler=" << build.compiler
              << " shader_sha256=" << build.shader_sha256 << '\n';
    const auto enabled = [](const char* value) { return std::string_view(value) == "1"; };
    if (std::string_view(argv[1]) == "build") build_test(enabled(argv[2]), enabled(argv[3]));
    else if (std::string_view(argv[1]) == "software") software_test(argv[2], enabled(argv[3]));
    else throw std::invalid_argument("unknown Vulkan fixture mode");
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
