#include "moe_core/kquant_header_scales.hpp"
#include "strix/hc_parallel_projection_oracle.hpp"
#include "strix/prefill_moe_policy.hpp"

#include <bit>
#include <cstdint>
#include <cstdio>
#include <string_view>

int main() {
    using Plan = strix::moe_core::KQuantScaleReuse;
    static_assert(Plan::eligible(82, true, false, false));
    static_assert(!Plan::eligible(80, true, false, false) && !Plan::eligible(88, true, false, false));
    static_assert(!Plan::eligible(82, false, false, false) && !Plan::eligible(82, true, true, false) &&
                  !Plan::eligible(82, true, false, true));
    static_assert(Plan::resources(0, 2, 2) && Plan::resources(0, 1, 2));
    static_assert(!Plan::resources(1, 2, 2) && !Plan::resources(0, 2, 1) && !Plan::resources(0, 0, 1));
    const auto request = [](const char* value) {
        return strix::PrefillMoePolicy::resolve([&](std::string_view key) -> const char* {
            return key == "STRIX_QPF2K_MOE_REUSE_SCALES" ? value : nullptr;
        }).reuse_scales;
    };
    if (request(nullptr) || request("0") || request("1x") || !request("1")) {
        std::fprintf(stderr, "Q4_K scale reuse switch must be explicit\n");
        return 1;
    }
    using strix::hc_parallel_projection_oracle::half_to_float;
    strix::moe_core::KQuantHeaderScales scales;
    unsigned conversions = 0;
    const auto widen = [&](std::uint16_t bits) {
        ++conversions;
        return half_to_float(bits);
    };
    const auto bits = [](float value) { return std::bit_cast<std::uint32_t>(value); };
    // Exercise every encoding in each half, including signed zero, subnormals,
    // infinities and NaNs, with a different header at every K256 boundary.
    for (std::uint32_t lo = 0; lo < 65536U; ++lo) {
        const auto hi = lo ^ 0xa53cU;
        const auto header = lo | (hi << 16U);
        for (unsigned phase = 0; phase < 4U; ++phase) {
            scales.refresh(phase, header, widen);
            if (bits(scales.d) != bits(half_to_float(static_cast<std::uint16_t>(lo))) ||
                bits(scales.dm) != bits(half_to_float(static_cast<std::uint16_t>(hi))) ||
                conversions != 2U * (lo + 1U)) {
                std::fprintf(stderr, "K256 header scale mismatch at lo=%u phase=%u calls=%u\n",
                    static_cast<unsigned>(lo), phase, conversions);
                return 1;
            }
        }
    }
    std::printf("K256_SCALE_REUSE_HOST encodings=65536 phases=4 conversions=%u PASS\n", conversions);
}
