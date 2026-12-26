#pragma once

#include "strix/lowprec/capability.hpp"

namespace strix::hip::arch {

// Both panels staged as expanded half words. Include padding, scales and
// epilogue scratch in extra_bytes. The runtime may impose a smaller limit.
[[nodiscard]] constexpr bool cdna4_tile_fits(lowprec::MatrixClass operand, unsigned m, unsigned n, unsigned k,
                                             unsigned threads, unsigned stages, unsigned extra_bytes = 0U,
                                             unsigned block_limit = kGfx950.lds_bytes) {
    constexpr auto device = lowprec::capabilities(lowprec::Device::cdna4);
    const auto tile = device.instruction_tile(operand);
    const unsigned waves = waves_per_block(kGfx950.target, threads);
    if (!waves || !stages || !m || !n || !k || !tile.k || operand == lowprec::MatrixClass::int8 ||
        m % tile.m || n % tile.n || k % tile.k)
        return false;
    const unsigned budget = block_limit < kGfx950.lds_bytes ? block_limit : kGfx950.lds_bytes;
    if (extra_bytes >= budget) return false;
    // Divide before multiplying so even malformed dimensions cannot wrap.
    const unsigned extent = (budget - extra_bytes) / stages / 2U / k;
    return m <= extent && n <= extent - m && ((m / tile.m) * (n / tile.n)) % waves == 0U;
}

}  // namespace strix::hip::arch
