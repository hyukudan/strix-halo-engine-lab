#pragma once

#include "strix/dist/lockstep_execution_hip.hpp"

namespace strix::dist::lockstep {
// Preserve the leaves of each Q8_0 row. A sharded segment owns whole
// outputs and therefore never changes the dot product's reduction tree.
template<class Site>
void append_q8_range(Site& part, const Site& source, unsigned member, unsigned first, unsigned count) {
    auto& dst = part.segments;
    if (!count || !source.width || source.width % 32U || member >= source.segments.count ||
        dst.count >= std::size(part.output) ||
        first + std::uint64_t{count} > source.segments.first[member + 1U] - source.segments.first[member])
        throw std::invalid_argument("invalid Q8 column range");
    const auto m = dst.count++;
    dst.weights[m] = source.segments.weights[member] + std::size_t{first} * (source.width / 32U) * 34U;
    dst.types[m] = source.segments.types[member];
    part.width = source.width;
    part.outputs = dst.first[m + 1U] = dst.first[m] + count;
    for (unsigned r = 0; r < Site::rows; ++r) {
        part.input[r] = source.input[r];
        part.output[m][r] = source.output[member][r] + first;
    }
}

inline Execution* column_execution(hipStream_t stream) {
    auto* session = ExecutionScope::checked(stream);
    return session && session->columns ? session : nullptr;
}

inline void gather_heads(Execution& pair, std::span<float* const> planes, unsigned groups, unsigned group_width,
                         const Execution::Work& independent = {}) {
    if (!groups || !group_width || group_width % 2U || planes.empty())
        throw std::invalid_argument("unsupported head geometry");
    ColumnGroup out;
    out.resident = true;
    for (auto* plane : planes) out.append(plane, groups, group_width / 2U);
    pair.gather(out, independent);
}
} // namespace strix::dist::lockstep
