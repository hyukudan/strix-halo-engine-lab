#pragma once

#include <cstdint>

namespace strix::attn_core {

// One wave32 stages a 16-row strip of 64 V channels. Pad the LDS row
// by one dword so consecutive rows do not all hit the same bank.
struct VStrip {
    static constexpr unsigned elements = 16U * 66U;

#if defined(__HIPCC__)
    __host__ __device__
#endif
    static constexpr unsigned slot(unsigned row, unsigned channel) {
        return row * 66U + channel;
    }

#if defined(__HIPCC__)
    __host__ __device__
#endif
    static constexpr unsigned fragment_slot(unsigned lane, unsigned u, unsigned e) {
        return slot(2U * e + lane / 16U, 16U * u + lane % 16U);
    }

    // Adjacent half-wave lanes write consecutive keys of one flattened
    // (head, dimension) channel. Only real keys overwrite the zeroed buffer.
#if defined(__HIPCC__)
    __host__ __device__
#endif
    static void drain(const std::uint16_t* strip, unsigned lane, unsigned row0, unsigned channel0,
                      unsigned keys, std::uint16_t* vt, std::uint64_t pitch) {
        const unsigned r = lane % 16U;
        if (row0 + r >= keys) return;
        for (unsigned c = lane / 16U; c < 64U; c += 2U)
            vt[(channel0 + c) * pitch + row0 + r] = strip[slot(r, c)];
    }
};

}  // namespace strix::attn_core
