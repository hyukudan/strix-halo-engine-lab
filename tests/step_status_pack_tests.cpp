#include "strix/exec/step_status_pack.hpp"

#include <array>
#include <cstdio>
#include <cstring>

using namespace strix::exec;

int main() {
    constexpr auto packed = pack_step_status(0x89abcdefU, 0xa5, 1, 0x12345678U);
    constexpr std::array<unsigned char, 16> bytes{
        0xef, 0xcd, 0xab, 0x89, 0xa5, 1, 0, 0, 0x78, 0x56, 0x34, 0x12, 0, 0, 0, 0};
    static_assert(std::bit_cast<decltype(bytes)>(packed) == bytes);

    StepStatusPack slots[2]{};
    for (auto& slot : slots) {
        if (reinterpret_cast<std::uintptr_t>(&slot) % 16 != 0) return 1;
        std::memcpy(&slot, bytes.data(), bytes.size());
        if (slot.token_id != packed.token_id || slot.bad_flag != 0xa5 || slot.eos_flag != 1 ||
            slot.reserved || slot.pos != packed.pos || slot.padding) return 2;
    }

    auto carry = pack_step_status(UINT32_MAX, 0, 0, UINT32_MAX - 1);
    if (!advance_step_position(carry) || carry.pos != UINT32_MAX || carry.bad_flag) return 3;
    if (advance_step_position(carry) || !carry.bad_flag || carry.pos != UINT32_MAX ||
        carry.token_id != UINT32_MAX) return 4;
    for (unsigned bad = 1; bad <= 256; ++bad) {
        auto failed = pack_step_status(0, bad, 0, UINT32_MAX);
        if (advance_step_position(failed) || failed.pos != UINT32_MAX ||
            failed.bad_flag != (bad > 255 ? 255 : bad)) return 5;
    }
    auto eos = pack_step_status(42, 0, 1, 0);
    if (advance_step_position(eos) || eos.pos || eos.bad_flag || eos.eos_flag != 1) return 6;
    std::puts("step status pack passed");
}
