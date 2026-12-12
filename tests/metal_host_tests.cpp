#include "metal/core/backend.hpp"
#include "metal/core/runtime.hpp"
#include "metal_operator_cases.hpp"
#include "metal_test_driver.hpp"
#include "strix_metal_rms_shader.hpp"
#include "strix_metal_dense_shader.hpp"

#include <array>
#include <iostream>
#include <limits>

namespace {
using namespace metal_test;
namespace port = strix::core::gpu_port;
namespace metal = strix::metal;
namespace session = strix::session;
namespace detail = metal::detail;

struct Fixture {
    TestDriver* driver = nullptr;
    detail::Runtime backend;
    explicit Fixture(metal::Options options = {}) : backend(make_driver(), options) {}
    std::unique_ptr<TestDriver> make_driver() {
        auto result = std::make_unique<TestDriver>();
        driver = result.get();
        return result;
    }
};

void device() {
    using session::UnsupportedOperation;
    metal::DeviceInfo unavailable;
    unavailable.name = "unchanged";
    expect<UnsupportedOperation>([&] { (void)metal::open_backend({}, &unavailable); }, "unavailable");
    check(unavailable.name == "unchanged", "failed open published observations");
    std::array<metal::DeviceInfo, 4> devices{};
    for (std::size_t i = 0; i < devices.size(); ++i) {
        devices[i].registry_id = i + 1;
        devices[i].max_threads = 128;
        devices[i].max_buffer_bytes = 4096;
        devices[i].unified_memory = i != 0;
        devices[i].apple_family = i ? static_cast<unsigned>(6 + i) : 0;
    }
    check(detail::select_device(devices, {}) == 0, "legacy first compute device");
    metal::Options options;
    options.require_apple_gpu = true;
    check(detail::select_device(devices, options) == 1, "Apple eligibility");
    for (std::size_t i = 1; i < devices.size(); ++i) {
        options.registry_id = devices[i].registry_id;
        check(detail::select_device(devices, options) == i, "registry selection");
    }
    std::swap(devices[1], devices[3]);
    check(detail::select_device(devices, options) == 1, "registry after reorder");
    devices[3].registry_id = devices[1].registry_id;
    expect<UnsupportedOperation>([&] { (void)detail::select_device(devices, options); }, "ambiguous");
    options.registry_id = 17;
    expect<UnsupportedOperation>([&] { (void)detail::select_device(devices, options); }, "no eligible");
    options.registry_id.reset();
    devices[1].unified_memory = false;
    devices[2].max_threads = 0;
    devices[3].max_buffer_bytes = 0;
    expect<UnsupportedOperation>([&] { (void)detail::select_device(devices, options); }, "no eligible");
    expect<UnsupportedOperation>([] { (void)detail::select_device({}, {}); }, "no device");
    const auto unknown = [] {
        auto driver = std::make_unique<TestDriver>();
        driver->info.recommended_working_set = 0;
        return driver;
    };
    expect<UnsupportedOperation>([&] { detail::Runtime missing(unknown(), {}); }, "missing working set");
    options.buffer_budget = 256;
    detail::Runtime capped(unknown(), options);
    check(capped.memory_budget().available == 256 && !capped.memory_budget().probe_known,
          "explicit budget with unknown working set");
}

void bindings() {
    Fixture fixture;
    auto& backend = fixture.backend;
    auto q = backend.create_queue();
    auto arena = backend.allocate(128);
    const session::BufferSlice x{arena, 0, 32}, scale{arena, 32, 16}, out{arena, 48, 32};
    const metal::RmsNorm good{x, scale, out, 4, 0.25F};
    auto execute = [&](const metal::RmsNorm& op) {
        const std::array<metal::Command, 2> commands{good, op};
        metal::Batch plan(backend, q, commands);
        backend.execute(plan);
    };
    auto bad = good;
    bad.scale = session::BufferSlice{arena, 28, 16};
    expect<std::invalid_argument>([&] { execute(bad); }, "overlapping");
    bad.scale = session::BufferSlice{arena, 36, 16};
    expect<std::invalid_argument>([&] { execute(bad); }, "overlapping");
    bad.scale.reset();
    bad.output = {arena, 4, 32};
    expect<std::invalid_argument>([&] { execute(bad); }, "overlapping");
    bad.output = {arena, 33, 32};
    expect<std::invalid_argument>([&] { execute(bad); }, "alignment");
    bad.output = {arena, 100, 32};
    expect<std::out_of_range>([&] { execute(bad); }, "byte range");
    bad.output = {arena, 48, 31};
    expect<std::invalid_argument>([&] { execute(bad); }, "FP32 extent");
    bad.output = out;
    bad.scale = session::BufferSlice{};
    expect<std::invalid_argument>([&] { execute(bad); }, "FP32 extent");
    bad = good;
    bad.width = 0;
    expect<std::invalid_argument>([&] { execute(bad); }, "invalid reference");
    bad = good;
    bad.epsilon = std::numeric_limits<float>::quiet_NaN();
    expect<std::invalid_argument>([&] { execute(bad); }, "invalid reference");
    constexpr auto big = std::size_t{1} << 32;
    expect<std::overflow_error>([] { (void)port::rms_norm_parameters(big, 0, big, 1, 0.25F); }, "count");

    // Distinct state objects can describe overlapping native backing.
    auto a = fixture.driver->allocate(128), b = fixture.driver->allocate(128);
    b->identity = a->identity;
    const detail::Dispatch alias{detail::Kernel::rms, {detail::View{a, 0, 32}, detail::View{b, 4, 16},
        detail::View{b, 48, 32}}, port::RmsNormParameters{4, 2, 1, 0.25F}};
    expect<std::invalid_argument>([&] { detail::validate_bindings(alias); }, "overlapping");
    auto overflow = alias;
    overflow.threads = 32;
    overflow.groups_x = big / 32;
    expect<std::overflow_error>([&] { detail::validate_bindings(overflow); }, "grid position");
    check(!fixture.driver->submissions, "partial submission after late rejection");
    execute(good);
    check(fixture.driver->submissions == 1 && fixture.driver->last_count == 2, "wrong submission count");
}

void resources() {
    Fixture shared_spans;
    check_overlapping_spans(shared_spans.backend);
    Fixture fixture;
    auto& backend = fixture.backend;
    auto q = backend.create_queue();
    auto old = backend.allocate(64);
    const session::BufferSlice expired{old, 0, 64};
    old.reset();
    auto fresh = backend.allocate(64);
    check(fixture.driver->allocations == 1, "repeated backing allocation");
    std::array<std::byte, 64> stale{};
    expect<std::invalid_argument>([&] { backend.download(q, expired, stale); }, "released");
    fresh.reset();

    std::array<float, 4> x{1.0F, 2.0F, -3.0F, -0.0F}, y{};
    std::array<float, 2> scale{1.0F, 2.0F};
    backend.rms_norm(x, scale, y, 2, 0.25F);
    const auto warm = fixture.driver->allocations;
    scale[0] = -1.0F;
    x[1] = -7.0F;
    backend.rms_norm(x, scale, y, 2, 0.25F);
    equal_words(y, serial(x, scale, 2, 0.25F), "mutable inputs at reused addresses");
    check(fixture.driver->allocations == warm, "warm staging allocation");
    const auto before = x;
    backend.rms_norm(x, {}, x, 2, 0.25F);
    equal_words(x, serial(before, {}, 2, 0.25F), "in-place host call");
    backend.rms_norm(x, {}, y, 2, 0.25F);
    check(fixture.driver->allocations == warm + 1, "unscaled placeholder lifetime");
    fixture.driver->fail = true;
    const auto unchanged = y;
    expect<std::runtime_error>([&] { backend.rms_norm(x, scale, y, 2, 0.25F); }, "completion");
    equal_words(y, unchanged, "published failed dispatch");
    const auto launches = fixture.driver->submissions;
    expect<std::runtime_error>([&] { backend.rms_norm(x, {}, y, 2, 0.25F); }, "poisoned");
    check(fixture.driver->submissions == launches, "submitted to failed queue");

    metal::Options options;
    options.buffer_budget = 64;
    Fixture limited(options);
    auto live = limited.backend.allocate(64);
    const auto budget = limited.backend.memory_budget();
    check(!budget.probe_known && !budget.available && budget.reserved == 64, "incorrect memory observation");
    expect<std::length_error>([&] { (void)limited.backend.allocate(1); }, "budget");
    live.reset();
    auto smaller = limited.backend.allocate(63);
    auto remaining = limited.backend.allocate(1);
    check(limited.backend.memory_budget().reserved == 64, "oversized idle lease blocked an exact fit");
    smaller.reset();
    remaining.reset();
    limited.driver->info.max_buffer_bytes = 15;
    expect<session::UnsupportedOperation>([&] { limited.backend.rms_norm(x, {}, y, 2, 0.25F); }, "buffer limits");

    Fixture pressure(options);
    auto active = pressure.backend.allocate(24);
    auto idle = pressure.backend.allocate(16);
    idle.reset();
    auto& observed = pressure.driver->info;
    observed.allocated_bytes = observed.recommended_working_set - 8;
    check(pressure.backend.memory_budget().available == 8, "external Metal memory not charged");
    const auto attempts = pressure.driver->allocations;
    expect<std::length_error>([&] { (void)pressure.backend.allocate(32); }, "budget");
    check(pressure.driver->allocations == attempts && pressure.backend.memory_budget().reserved == 24,
          "pressure must release idle leases only");
    observed.allocated_bytes = observed.recommended_working_set + 1;
    check(!pressure.backend.memory_budget().available, "overcommitted working set wrapped");
    observed.allocated_bytes = 24;
    auto recovered = pressure.backend.allocate(40);
    check(pressure.backend.memory_budget().reserved == 64, "failed to recover after pressure");

    options.reuse_staging = false;
    Fixture uncached(options);
    uncached.backend.rms_norm(x, scale, y, 2, 0.25F);
    uncached.backend.rms_norm(x, scale, y, 2, 0.25F);
    check(uncached.driver->allocations == 6 && !uncached.backend.memory_budget().reserved,
          "disabled staging pool retained a lease");
    equal_words(y, serial(x, scale, 2, 0.25F), "uncached reference");

    options.buffer_budget = 2 * sizeof(x);
    Fixture short_by_scale(options);
    expect<std::length_error>([&] { short_by_scale.backend.rms_norm(x, {}, y, 2, 0.25F); }, "budget");
    check(!short_by_scale.driver->allocations, "missing placeholder capacity detected after allocation");
    short_by_scale.backend.rms_norm(scale, {}, scale, 2, 0.25F);
    check(short_by_scale.driver->submissions == 1, "failed admission poisoned a queue");
}

void batch() {
    Fixture fixture;
    auto& backend = fixture.backend;
    auto q = backend.create_queue();
    auto first = backend.allocate(256);
    auto second = backend.allocate(256);
    auto run = [&](metal::Command command) {
        metal::Batch plan(backend, q, {&command, 1});
        backend.execute(plan);
    };
    session::BufferSlice x{first, 0, 132}, y{second, 0, 132};
    metal::RmsNorm op{x, {}, y, 1, 1.0F, metal::RmsMode::packed_rows};
    run(op);
    check(fixture.driver->threads == 32 && fixture.driver->groups == 2, "packed row tail");
    op.mode = metal::RmsMode::ordered_columns;
    run(op);
    check(fixture.driver->threads == 32 && fixture.driver->groups == 33, "one group per row");
    fixture.driver->reported = {16, 128};
    run(op);
    check(fixture.driver->threads == 16 && fixture.driver->groups == 33, "ignored pipeline SIMD width");
    fixture.driver->reported = {64, 32};
    run(op);
    check(fixture.driver->threads == 1 && fixture.driver->kernel == detail::Kernel::rms, "unsafe SIMD fallback");
    fixture.driver->reported = {32, 16};
    op.mode = metal::RmsMode::wave32;
    expect<session::UnsupportedOperation>([&] { run(op); }, "32-lane");
    fixture.driver->reported = {32, 128};
    metal::Matrix m{{first, 0, 68}, metal::MatrixFormat::q8_0, 2, 32, 34};
    const session::BufferSlice row{second, 0, 128};
    expect<std::invalid_argument>([&] { run(metal::Gather{m, 2, row}); }, "gather row");
    m.row_bytes = 33;
    expect<std::invalid_argument>([&] { run(metal::Gather{m, 0, row}); }, "pitch");
    m.row_bytes = std::numeric_limits<std::size_t>::max();
    expect<std::overflow_error>([&] { run(metal::Gather{m, 0, row}); }, "extent");
    m.row_bytes = 34;
    m.data.bytes = 67;
    expect<std::invalid_argument>([&] { run(metal::Gather{m, 0, row}); }, "extent");
    m.width = 31;
    expect<std::invalid_argument>([&] { run(metal::Gather{m, 0, {second, 0, 124}}); }, "incomplete block");
    expect<std::invalid_argument>([&] { run(metal::Rope{x, row, y, 3}); }, "RoPE");
    Fixture other;
    auto foreign = other.backend.allocate(132);
    op.input = {foreign, 0, 132};
    expect<std::invalid_argument>([&] { run(op); }, "foreign");
    op.input = x;
    fixture.driver->fail = true;
    expect<std::runtime_error>([&] { run(op); }, "completion");
    expect<std::runtime_error>([&] { run(op); }, "poisoned");
    fixture.driver->fail = false;
    q = backend.create_queue();
    run(op);
}

void check_block_scales() {
    namespace ggml = strix::weight::ggml_exact;
    std::array<std::uint8_t, 210> bytes{};
    bytes.fill(0x80);
    for (unsigned h = 0; h <= 0xffffU; ++h) {
        const auto set = [&](std::size_t offset, unsigned word) {
            bytes[offset] = static_cast<std::uint8_t>(word);
            bytes[offset + 1] = static_cast<std::uint8_t>(word >> 8U);
        };
        set(0, h);
        set(2, 0x3c00U);
        set(208, h);
        check(ggml::q8_0_finite(bytes.data()) == std::isfinite(ggml::q8_0_value(bytes.data(), 3)), "Q8_0 scale");
        check(ggml::q6_k_finite(bytes.data()) == std::isfinite(ggml::q6_k_value(bytes.data(), 34)), "Q6_K scale");
        check(ggml::q4_k_finite(bytes.data()) == std::isfinite(ggml::q4_k_value(bytes.data(), 33)), "Q4_K scale");
        set(0, 0x7bffU);
        set(2, h);
        check(ggml::q4_k_finite(bytes.data()) == std::isfinite(ggml::q4_k_value(bytes.data(), 130)), "Q4_K minimum");
    }
}

void numerics() {
    check_block_scales();
    check(std::string_view(metal::rms_norm_msl).find("rms_norm_wave32") != std::string_view::npos &&
          std::string_view(metal::dense_msl).find("dense_linear") != std::string_view::npos, "stale source");
    Fixture fixture;
    check_numerics(fixture.backend);
    check_chain(fixture.backend);
    for (const auto width : {16U, 64U}) {
        metal::Options options;
        options.reference_rms = metal::RmsMode::wave32;
        Fixture fallback(options);
        fallback.driver->reported = {width, 128};
        Words x(3 * 129, 1.0F), y(x.size());
        x[0] = 4096.0F;
        x[133] = -9.0F;
        x.back() = -0.0F;
        fallback.backend.rms_norm(x, {}, y, 129, 0.125F);
        equal_words(y, wave(x, {}, 129, 0.125F), "threadgroup tree");
        check(fallback.driver->threads == 32, "physical width changed the arithmetic");
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::invalid_argument("expected test case");
        const std::string_view test = argv[1];
        if (test == "device") device();
        else if (test == "bindings") bindings();
        else if (test == "resources") resources();
        else if (test == "batch") batch();
        else if (test == "numerics") numerics();
        else throw std::invalid_argument("unknown test case");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
