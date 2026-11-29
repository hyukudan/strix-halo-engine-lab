// Compile / ISA probe of the Strix pack operand in the grouped expert family's streamed body: explicit instantiations of
// stream_rows<TailAhead, SpOperand<Bits>, Columns, Outputs> for SP3 (gate/up shape) and SP2 (down shape) on gfx1151.
// `strix-hip-microscaled-r1-sp-isa` is built to read VGPR / scratch / spill from the ISA (hipcc -S --offload-device-only);
// its main only reports that the kernels exist. A bit check against the host reference needs a GPU ticket.
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "moe_core/microscaled_r1_sp_launch.hpp"

#include <cstdio>

namespace {

namespace r1 = strix::moe_core::microscaled_r1;

// One wave per group of `Outputs` rows: y[row] = sum_k w[row][k] * x[k], butterfly over the wave.
template <unsigned Bits, unsigned Outputs, bool TailAhead>
__global__ void sp_rows(const r1::SpOperand<Bits> weights, const float* x, float* y, unsigned width, unsigned rows) {
    using Operand = r1::SpOperand<Bits>;
    const unsigned lane = threadIdx.x % r1::detail::kWarp;
    const unsigned col = (blockIdx.x * (blockDim.x / r1::detail::kWarp) + threadIdx.x / r1::detail::kWarp) * Outputs;
    if (col >= rows) return;
    const unsigned live = rows - col < Outputs ? rows - col : Outputs;
    const r1::detail::WaveRows<Operand, Outputs> row_of{weights, col, 1U, live};
    typename Operand::Tile16Address addr[Outputs];
    float out[Outputs];
#pragma unroll
    for (unsigned i = 0; i < Outputs; ++i) {
        addr[i] = row_of(i);
        out[i] = 0.0F;
    }
    r1::detail::stream_rows<TailAhead>(weights, row_of, addr, x, width, lane, out);
#pragma unroll
    for (unsigned i = 0; i < Outputs; ++i) {
        float v = out[i];
        for (unsigned d = r1::detail::kWarp / 2U; d != 0U; d /= 2U) v += __shfl_xor(v, static_cast<int>(d), static_cast<int>(r1::detail::kWarp));
        if (lane == 0U && i < live) y[col + i] = v;
    }
}

template __global__ void sp_rows<3, 4, false>(r1::SpOperand<3>, const float*, float*, unsigned, unsigned);
template __global__ void sp_rows<3, 4, true>(r1::SpOperand<3>, const float*, float*, unsigned, unsigned);
template __global__ void sp_rows<3, 1, false>(r1::SpOperand<3>, const float*, float*, unsigned, unsigned);
template __global__ void sp_rows<2, 4, false>(r1::SpOperand<2>, const float*, float*, unsigned, unsigned);
template __global__ void sp_rows<2, 4, true>(r1::SpOperand<2>, const float*, float*, unsigned, unsigned);

}  // namespace

// The launch kernels of microscaled_r1_sp_launch.hpp (one-row bodies on the family's Args), the shapes the Inkling
// expert bank takes: gate_up 2 columns (4 outputs) in SP3 / SP2, down 4 columns in SP3 and 2 / 4 columns in SP2.
template __global__ void strix::moe_core::microscaled_r1::detail::gate_up_sp<3, 8, 2, false>(strix::moe_core::microscaled_r1::Args);
template __global__ void strix::moe_core::microscaled_r1::detail::gate_up_sp<3, 8, 2, true>(strix::moe_core::microscaled_r1::Args);
template __global__ void strix::moe_core::microscaled_r1::detail::gate_up_sp<2, 8, 2, false>(strix::moe_core::microscaled_r1::Args);
template __global__ void strix::moe_core::microscaled_r1::detail::down_combine_sp<3, 8, 4, false>(strix::moe_core::microscaled_r1::Args);
template __global__ void strix::moe_core::microscaled_r1::detail::down_combine_sp<3, 8, 4, true>(strix::moe_core::microscaled_r1::Args);
template __global__ void strix::moe_core::microscaled_r1::detail::down_combine_sp<2, 8, 2, false>(strix::moe_core::microscaled_r1::Args);
template __global__ void strix::moe_core::microscaled_r1::detail::down_combine_sp<2, 8, 2, true>(strix::moe_core::microscaled_r1::Args);
template __global__ void strix::moe_core::microscaled_r1::detail::down_combine_sp<2, 8, 4, false>(strix::moe_core::microscaled_r1::Args);

int main() {
    std::printf("microscaled_r1_sp_hip: compile/ISA probe only (no GPU run)\n");
    return 0;
}
