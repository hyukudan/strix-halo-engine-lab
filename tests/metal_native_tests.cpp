#include "metal/core/backend.hpp"
#include "metal_operator_cases.hpp"

#include <iostream>

namespace {
namespace metal = strix::metal;
using namespace metal_test;

// Compare exceptional values against the same device control. In particular
// NaN payloads and subnormal handling need independent device qualification.
Words check_reference(metal::Options options) {
    strix::core::gpu_port::Capabilities caps;
    auto reference = metal::open_reference(options, &caps);
    check_overlapping_spans(*reference);
    std::cout << "BASE device=" << caps.name << " simd=" << caps.subgroup_width.value_or(0)
              << " library=" << (options.use_metallib ? "offline" : "source") << '\n';
    std::array<float, 4> x{1.0F, -0.0F, -2.0F, 4.0F};
    std::array<float, 2> w{1.0F, 1.0F};
    constexpr float eps = 0.25F;
    for (const bool scaled : {false, true, true}) {
        const auto scale = scaled ? std::span<const float>(w) : std::span<const float>{};
        const auto expected = serial(x, scale, 2, eps);
        reference->rms_norm(x, scale, x, 2, eps);
        equal_words(x, expected, "native in-place RMSNorm");
        // Mutate both spans without changing their addresses.
        x[0] = 2.0F;
        x[1] = -1.0F;
        x[2] = 4.0F;
        x[3] = 0.5F;
        if (scaled) w = {-0.75F, 2.0F};
    }
    const auto original = x;
    expect<std::invalid_argument>([&] { reference->rms_norm(x, {}, x, 3, eps); }, "invalid reference");
    equal_words(x, original, "invalid shape published output");

    using F = std::numeric_limits<float>;
    Words special{0.0F, -0.0F, F::denorm_min(), -F::denorm_min(), F::max(), 1.0F,
                  F::infinity(), 2.0F, -F::infinity(), -2.0F, F::quiet_NaN(), 4.0F};
    reference->rms_norm(special, {}, special, 2, eps);
    for (std::size_t i = 4; i < special.size(); ++i) check(std::isnan(special[i]), "nonfinite RMSNorm guard");
    // Exercise non-exact products under the original contraction policy. The
    // device control provides the expected bits for these input rows.
    Words fractional(31 * 127);
    for (std::size_t i = 0; i < fractional.size(); ++i)
        fractional[i] = static_cast<float>(int(i % 101) - 50) / 31.0F;
    reference->rms_norm(fractional, {}, fractional, 127, eps);
    for (float value : fractional) check(std::isfinite(value), "invalid finite control output");
    special.insert(special.end(), fractional.begin(), fractional.end());
    return special;
}
} // namespace

int main() {
    try {
        metal::Options options;
        metal::DeviceInfo device;
        std::unique_ptr<strix::session::Backend> backend;
        try {
            backend = metal::open_backend(options, &device);
        } catch (const strix::session::UnsupportedOperation& e) {
            const std::string_view reason = e.what();
            if (reason != "Metal: no device found" && reason != "Metal: no eligible compute device found") throw;
            std::cout << "No dispatch: " << reason << '\n';
            return 77;
        }
        options.registry_id = device.registry_id;
        std::cout << "Metal name=" << device.name << " Apple family=" << device.apple_family
                  << " unified=" << device.unified_memory << " max_buffer=" << device.max_buffer_bytes
                  << " program=" << device.program << '\n';
        check(device.program.starts_with("msl-v1:"), "wrong source library");
        const auto control = check_reference(options);
        options.reference_rms = metal::RmsMode::packed_rows;
        equal_words(control, check_reference(options), "packed BASE control");
        options.reference_rms = metal::RmsMode::ordered_columns;
        equal_words(control, check_reference(options), "ordered BASE control");
        check_numerics(*backend);
        check_chain(*backend);
#if defined(STRIX_TEST_METALLIB)
        options.use_metallib = true;
        options.reference_rms = metal::RmsMode::scalar;
        equal_words(control, check_reference(options), "offline BASE control");
        metal::DeviceInfo artifact;
        auto offline = metal::open_backend(options, &artifact);
        check(artifact.program.starts_with("metallib-v1:") && artifact.registry_id == device.registry_id,
              "offline library or selected device changed");
        std::cout << "Metal program=" << artifact.program << '\n';
        check_numerics(*offline);
        check_chain(*offline);
#endif
        std::cout << "Native Metal operator dispatch and word checks passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
