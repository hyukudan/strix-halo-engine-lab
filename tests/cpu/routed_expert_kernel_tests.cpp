// Standalone raw-row parity exercises every available body without exp tables or worker timing.
#include "cpu/core/isa.hpp"
#include "cpu/core/routed_expert_kernels.hpp"

#if defined(__aarch64__) || defined(_M_ARM64)
#include "cpu/arch/neon/widen.hpp"
#include "strix/weight/formats/ieee_half.hpp"
#endif

#include <array>
#include <cstdio>
#include <cstring>
#include <random>
#include <string_view>
#include <vector>

namespace {
namespace ex = strix::cpu::expert;
using u32 = std::uint32_t;
using u8 = std::uint8_t;
using i8 = std::int8_t;
using i32 = std::int32_t;
constexpr auto batch = ex::detail::kMaxAssign;
constexpr u32 width = 2560;

struct Inputs {
    std::array<std::array<i8, width + 1>, batch> code{};
    std::array<std::array<float, width / 32>, batch> delta{};
    std::array<std::array<i32, width / 32>, batch> sum{};
    std::array<ex::RowA8, batch> row;
    std::array<const ex::RowA8*, batch> rows;
    std::array<const i8*, batch> codes;
    std::array<const float*, batch> deltas;
    std::array<const i32*, batch> sums;

    explicit Inputs(std::mt19937& rng) {
        for (u32 a = 0; a < batch; ++a) {
            for (u32 j = 0; j < width; ++j) {
                const int v = a == 0 ? -128 : a == 1 ? 127 : static_cast<int>(rng() & 255U) - 128;
                code[a][j + 1] = static_cast<i8>(v);
                sum[a][j / 32] += v;
            }
            for (auto& d : delta[a]) d = static_cast<float>(rng() % 997U + 1U) * 0.00013F;
            codes[a] = code[a].data() + 1;
            deltas[a] = delta[a].data();
            sums[a] = sum[a].data();
            row[a] = {codes[a], deltas[a], sums[a]};
            rows[a] = &row[a];
        }
    }
};

bool compare(const ex::detail::Kernels& body) {
    std::mt19937 rng(0xc03eU);
    const Inputs in(rng);
    const auto& scalar = ex::detail::scalar_kernels();
    unsigned checks = 0;
    for (const bool gate : {true, false}) {
        for (u32 fmt = 0; fmt < 2; ++fmt) {
            const auto bytes = gate ? ex::detail::kGateBlockBytes[fmt] : ex::detail::kDownBlockBytes[fmt];
            for (const u32 length : {1U, 2U, 5U, 10U}) {
                const u32 blocks = gate ? length : 4U * length;
                for (u32 pattern = 0; pattern < 4; ++pattern) {
                    // Deliberately misalign each row and end it at the exact final byte.
                    std::vector<u8> storage(1U + blocks * bytes);
                    auto* w = storage.data() + 1;
                    for (auto& byte : storage)
                        byte = pattern == 0 ? u8{0x80} : pattern == 1 ? u8{0xff} : static_cast<u8>(rng());
                    for (u32 b = 0; b < blocks; ++b) {
                        auto* p = w + b * bytes;
                        const std::uint16_t d = pattern == 3 ? 0x8001U : static_cast<std::uint16_t>(0x2400U + rng() % 0x1800U);
                        const std::uint16_t m = static_cast<std::uint16_t>(0xac00U + rng() % 0x1000U);
                        std::memcpy(p, &d, 2);
                        if (gate || fmt == 0) std::memcpy(p + 2, &m, 2);
                    }
                    for (const auto n : {1U, 2U, 3U, 4U, 5U, 8U, 15U, batch}) {
                        std::array<float, batch + 2> expected{}, actual{};
                        expected.fill(-111.0F);
                        actual = expected;
                        const auto run = [&](const ex::detail::Kernels& k, float* out) {
                            if (gate) k.gate[fmt](w, blocks, in.rows.data(), n, out);
                            else k.down[fmt](w, blocks, in.codes.data(), in.deltas.data(), in.sums.data(), n, out);
                        };
                        run(scalar, expected.data() + 1);
                        run(body, actual.data() + 1);
                        if (std::memcmp(expected.data(), actual.data(), expected.size() * sizeof(float))) {
                            std::printf("FAIL %s %s%u blocks=%u pattern=%u assignments=%u\n", body.name,
                                        gate ? "gate" : "down", fmt, blocks, pattern, n);
                            return false;
                        }
                        ++checks;
                    }
                }
            }
        }
    }
    std::printf("PASS %s, %u bitwise routed-row comparisons\n", body.name, checks);
    return true;
}
}  // namespace

int main(int argc, char** argv) {
    const auto& automatic = *ex::detail::select_kernels();
    std::printf("Automatic routed kernel %s\n", automatic.name);
    if (argc > 1 && std::string_view(argv[1]) != automatic.name) return 1;
    const auto caps = strix::cpu::caps();
    const auto* expected = &ex::detail::scalar_kernels();
    for (const auto kernel : {ex::Kernel::avx2, ex::Kernel::avx_vnni, ex::Kernel::avx512_vnni,
                              ex::Kernel::neon, ex::Kernel::dotprod}) {
        const auto* body = ex::detail::select_kernels(kernel);
        if (!body) continue;
        const bool arm = kernel == ex::Kernel::neon || kernel == ex::Kernel::dotprod;
        if ((arm ? !caps.neon : !caps.avx2 || !caps.f16c) ||
            (kernel == ex::Kernel::dotprod && !caps.dotprod) || (kernel == ex::Kernel::avx_vnni && !caps.avx_vnni) ||
            (kernel == ex::Kernel::avx512_vnni && !(caps.avx512f && caps.avx512bw && caps.avx512vnni))) return 1;
        if (body == &ex::detail::scalar_kernels() || !compare(*body)) return 1;
        expected = body;
    }
#if defined(_M_X64) || defined(__x86_64__)
    if (caps.avx2 && caps.f16c && expected == &ex::detail::scalar_kernels()) return 1;
#elif defined(__aarch64__) || defined(_M_ARM64)
    if (caps.neon && expected == &ex::detail::scalar_kernels()) return 1;
    if (caps.neon) {
        for (u32 base = 0; base < 65536; base += 4) {
            std::uint16_t h[4];
            float ref[4], got[4];
            for (u32 i = 0; i < 4; ++i) {
                h[i] = static_cast<std::uint16_t>(base + i);
                ref[i] = strix::weight::ieee_half::decode(h[i]);
            }
            vst1q_f32(got, strix::cpu::arch::neon::half4(vld1_u16(h)));
            if (std::memcmp(ref, got, sizeof(got)) != 0) {
                std::fprintf(stderr, "half conversion mismatch from 0x%04x\n", base);
                return 1;
            }
        }
    }
#endif
    return expected == &automatic ? 0 : 1;
}
