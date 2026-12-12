#pragma once

#include "strix/weight/cache.hpp"
#include "strix/weight/source.hpp"

namespace strix::weight::cpu {

// Raw dense operands only. No recoding, implicit replacement of a Q8 weight,
// activation quantization, or model selection is performed by this binding.
inline constexpr KernelId q4k_a8_kernel = 0x43505502;
inline constexpr KernelId q5k_a8_kernel = 0x43505503;
inline constexpr KernelId q51_a8_kernel = 0x43505504;

class PackedA8Binding {
public:
    // Pin an immutable mapping if available or read the compact payload once.
    static Status prepare(const WeightView& weight, PackedA8Binding& result);
    Status validate(const WeightView& weight) const;
    const std::uint8_t* data() const noexcept {
        return reinterpret_cast<const std::uint8_t*>(image_.bytes.data());
    }
private:
    MappedBytes image_{};
    Slice source_{};
    TensorId tensor_{};
    KernelId kernel_{};
    std::uint64_t outputs_{}, width_{};
};

// Borrowed for a synchronous call. The code pitch is measured in elements.
// Deltas and sums have pitch / 32 entries per row. Output is [rows, N].
struct PackedA8Arguments {
    const PackedA8Binding* binding{};
    std::span<const std::int8_t> codes;
    std::span<const float> deltas;
    std::span<const std::int32_t> sums;
    std::span<float> output;
    std::uint32_t rows{}, pitch{}, out_stride{};
};

namespace detail {
Candidate packed_a8_candidate(KernelId kernel) noexcept;
Status dispatch_packed_a8(const Plan&, const WeightView&, const KernelArguments&, void* output);
}  // namespace detail
}  // namespace strix::weight::cpu

namespace strix::weight {
template<> struct ArgumentTraits<cpu::PackedA8Arguments> {
    static constexpr KernelId schema = 0x43504138;
    static constexpr std::uint32_t abi_revision = 1;
};
}  // namespace strix::weight
