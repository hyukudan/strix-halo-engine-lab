#pragma once
// Row kernels of the host routed-expert executor (core/routed_expert.cpp): one weight row against up to kMaxAssign
// assignments (A8 rows), so the row is read once for all of them. A table per ISA (src/cpu/arch/<isa>), bit-identical
// by contract (see routed_expert.hpp); the scalar table in routed_expert.cpp is the bitwise oracle.
#include <cstdint>

#include "cpu/core/routed_expert.hpp"

namespace strix::cpu::expert::detail {

inline constexpr std::uint32_t kMaxAssign = 16;  // assignments per kernel call (the executor chunks larger groups)
inline constexpr std::uint32_t kGateBlockBytes[2] = {144, 176};  // Q4_K, Q5_K (256 weights)
inline constexpr std::uint32_t kDownBlockBytes[2] = {24, 34};    // Q5_1, Q8_0 (32 weights)

struct ClaimShape {
    std::uint32_t gate_groups;
    std::uint32_t down_outputs;
};

// Legal widths are multiples of 128, so these power-of-two claims never
// cross an expert boundary. Keep at least two waves where the shape permits.
constexpr ClaimShape claim_shape(Shape shape, std::uint32_t experts, unsigned participants) {
    const std::uint64_t waves = 2ULL * participants;
    const auto claims = [=](std::uint32_t width, std::uint32_t minimum) {
        auto chunk = 128U;
        while (chunk > minimum && std::uint64_t{experts} * (width / chunk) < waves) chunk /= 2;
        return chunk;
    };
    return {claims(shape.ffn, 32U) / 32U, claims(shape.hidden, 16U)};
}

// out[a] = gate/up value of this weight row (hidden / 256 super-blocks) for rows[a], a < na.
using GateRowFn = void (*)(const std::uint8_t* wrow, std::uint32_t blocks, const RowA8* const* rows, std::uint32_t na,
                           float* out);
// out[a] = rawdot of this down row (ffn / 32 blocks) against h codes/deltas/sums of assignment a, a < na.
using DownRowFn = void (*)(const std::uint8_t* wrow, std::uint32_t groups, const std::int8_t* const* codes,
                           const float* const* deltas, const std::int32_t* const* sums, std::uint32_t na, float* out);

struct Kernels {
    const char* name = "scalar";
    GateRowFn gate[2] = {nullptr, nullptr};  // [GateFormat]
    DownRowFn down[2] = {nullptr, nullptr};  // [DownFormat]
};

float half_to_float(std::uint16_t h) noexcept;  // exact, same as the CUDA tests' half_to_float
const Kernels& scalar_kernels() noexcept;
const Kernels* select_kernels(Kernel kernel = Kernel::automatic) noexcept;

// Dispatch once per weight row. Fixed assignment counts let the compiler keep the common
// cases in registers. The generic body still shares the decoded bytes across a full batch.
template <class Rows>
struct RowKernels {
    template <bool Q5K>
    static void gate(const std::uint8_t* w, std::uint32_t blocks, const RowA8* const* rows,
                     std::uint32_t n, float* out) {
        switch (n) {
        case 1: return Rows::template gate<Q5K, 1>(w, blocks, rows, 1, out);
        case 2: return Rows::template gate<Q5K, 2>(w, blocks, rows, 2, out);
        case 4: return Rows::template gate<Q5K, 4>(w, blocks, rows, 4, out);
        default: return Rows::template gate<Q5K, 0>(w, blocks, rows, n, out);
        }
    }

    template <bool Q51>
    static void down(const std::uint8_t* w, std::uint32_t groups, const std::int8_t* const* codes,
                     const float* const* deltas, const std::int32_t* const* sums, std::uint32_t n, float* out) {
        switch (n) {
        case 1: return Rows::template down<Q51, 1>(w, groups, codes, deltas, sums, 1, out);
        case 2: return Rows::template down<Q51, 2>(w, groups, codes, deltas, sums, 2, out);
        case 4: return Rows::template down<Q51, 4>(w, groups, codes, deltas, sums, 4, out);
        default: return Rows::template down<Q51, 0>(w, groups, codes, deltas, sums, n, out);
        }
    }

    static constexpr Kernels table(const char* name) noexcept {
        return {name, {gate<false>, gate<true>}, {down<true>, down<false>}};
    }
};

}  // namespace strix::cpu::expert::detail

#if defined(_M_X64) || defined(__x86_64__)
namespace strix::cpu::arch::avx2 {
const expert::detail::Kernels* expert_kernels() noexcept;
const expert::detail::Kernels* vnni_kernels() noexcept;
}
namespace strix::cpu::arch::avx512 {
const expert::detail::Kernels* vnni_kernels() noexcept;
}
#elif defined(__aarch64__) || defined(_M_ARM64)
namespace strix::cpu::arch::neon {
const expert::detail::Kernels* expert_kernels() noexcept;
const expert::detail::Kernels* dotprod_kernels() noexcept;
}
#endif
