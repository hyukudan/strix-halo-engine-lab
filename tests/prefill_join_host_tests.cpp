// Host tests for shared prefill join metadata and traits (src/xport/prefill_join_hip.hpp).
#include "xport/prefill_join_hip.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>

namespace {
namespace x = strix::xport;
using Kind = x::PrefillWireKind;

int checks = 0;
void require(bool ok, const char* what) {
    ++checks;
    if (!ok) throw std::runtime_error(std::string("prefill_join_host_tests: ") + what);
}

void test_chunk_alignment() {
    require(x::prefill_wire_chunk_alignment(Kind::i4b64) == 36U, "i4b64 alignment is 36");
    require(x::prefill_wire_chunk_alignment(Kind::i6b64) == 52U, "i6b64 alignment is 52");
    require(x::prefill_wire_chunk_alignment(Kind::i8b64) == 68U, "i8b64 alignment is 68");
    require(x::prefill_wire_chunk_alignment(Kind::int8_g256) == 4U, "int8_g256 alignment is 4");
    require(x::prefill_wire_chunk_alignment(Kind::f32) == 4U, "f32 alignment is 4");
    require(x::prefill_wire_chunk_alignment(Kind::f16) == 2U, "f16 alignment is 2");
    require(x::prefill_wire_chunk_alignment(Kind::bf16) == 2U, "bf16 alignment is 2");

    require(x::prefill_wire_is_chunk_aligned(Kind::i4b64, 0U), "0 is aligned");
    require(x::prefill_wire_is_chunk_aligned(Kind::i4b64, 36U), "36 is aligned for i4b64");
    require(x::prefill_wire_is_chunk_aligned(Kind::i4b64, 36U * 42U), "36*42 is aligned for i4b64");
    require(!x::prefill_wire_is_chunk_aligned(Kind::i4b64, 4U), "4 is not aligned for i4b64");
    require(!x::prefill_wire_is_chunk_aligned(Kind::i4b64, 32U), "32 is not aligned for i4b64");
    require(x::prefill_wire_is_chunk_aligned(Kind::int8_g256, 258U * 4U), "int8_g256 word count is 4B aligned");
    require(!x::prefill_wire_is_chunk_aligned(Kind::int8_g256, 6U), "6 is not 4B aligned for int8_g256");

    require(x::prefill_wire_align_up(0U, 36U) == 0U, "align_up 0");
    require(x::prefill_wire_align_up(36U, 36U) == 36U, "align_up exact");
    require(x::prefill_wire_align_up(37U, 36U) == 72U, "align_up rounds up");
    require(x::prefill_wire_align_up(5U, 4U) == 8U, "align_up 4");
    require(x::prefill_wire_align_up(5U, 0U) == 5U, "align_up alignment 0 is identity");
    require(x::prefill_wire_align_up(5U, 1U) == 5U, "align_up alignment 1 is identity");
}

void test_wire_bytes() {
    // Nano-95B 2K / 8K and Flash-422B 2K / 8K sanity checks.
    require(x::prefill_wire_bytes(Kind::i4b64, 0U) == 0U, "i4b64 0 bytes");
    require(x::prefill_wire_bytes(Kind::i4b64, 1U) == 36U, "i4b64 1 elem pads to 1 block (36B)");
    require(x::prefill_wire_bytes(Kind::i4b64, 64U) == 36U, "i4b64 64 elems is 36B");
    require(x::prefill_wire_bytes(Kind::i4b64, 65U) == 72U, "i4b64 65 elems is 72B");
    require(x::prefill_wire_bytes(Kind::i4b64, 2688U) == 42U * 36U, "i4b64 H=2688 exact 42 blocks");
    require(x::prefill_wire_bytes(Kind::i4b64, 242688U) == (242688U / 64U) * 36U, "i4b64 Nano token exact");

    require(x::prefill_wire_bytes(Kind::int8_g256, 0U) == 0U, "int8_g256 0 bytes");
    require(x::prefill_wire_bytes(Kind::int8_g256, 256U) == (64U + 1U) * 4U, "int8_g256 1 group = 260B");
    require(x::prefill_wire_bytes(Kind::int8_g256, 512U) == (128U + 1U) * 4U, "int8_g256 2 groups = 516B");
    require(x::prefill_wire_bytes(Kind::int8_g256, 257U) == (128U + 1U) * 4U, "int8_g256 tail rounds up to 2 groups");

    require(x::prefill_wire_bytes(Kind::f32, 128U) == 512U, "f32 128 elems = 512B");
    require(x::prefill_wire_bytes(Kind::f16, 128U) == 256U, "f16 128 elems = 256B");
    require(x::prefill_wire_bytes(Kind::bf16, 128U) == 256U, "bf16 128 elems = 256B");
    require(x::prefill_wire_bytes(Kind::i6b64, 64U) == 52U, "i6b64 64 elems = 52B");
    require(x::prefill_wire_bytes(Kind::i8b64, 64U) == 68U, "i8b64 64 elems = 68B");

    // Verify wire_bytes matches exchange_payload_bytes verbatim for all ExchangeFormat kinds.
    for (const x::ExchangeFormat f : {x::ExchangeFormat::f32, x::ExchangeFormat::f16, x::ExchangeFormat::bf16,
                                      x::ExchangeFormat::i8b64, x::ExchangeFormat::i6b64, x::ExchangeFormat::i4b64}) {
        const Kind k = x::from_exchange_format(f);
        require(x::to_exchange_format(k) == f, "roundtrip ExchangeFormat");
        for (const std::size_t elems : {0U, 64U, 256U, 2688U, 4096U}) {
            require(x::prefill_wire_bytes(k, elems) == x::exchange_payload_bytes(f, 1U, elems),
                    "prefill_wire_bytes matches exchange_payload_bytes");
        }
    }
}

void test_traits_and_policy() {
    require(x::Int8G256IncumbentTrait::chunk_alignment() == 4U, "int8_g256 trait alignment");
    require(x::Int8G256IncumbentTrait::wire_bytes(256U) == 260U, "int8_g256 trait wire_bytes");
    require(!x::Int8G256IncumbentTrait::kUsesInvalidCounter, "int8_g256 trait invalid counter flag");

    using I4Trait = x::ExchangeFormatTrait<x::ExchangeFormat::i4b64>;
    require(I4Trait::chunk_alignment() == 36U, "i4b64 trait alignment");
    require(I4Trait::wire_bytes(64U) == 36U, "i4b64 trait wire_bytes");
    require(I4Trait::kUsesInvalidCounter, "i4b64 trait requires invalid counter");

    require(!x::prefill_wire_uses_invalid_counter(Kind::f32), "f32 needs no invalid counter");
    require(!x::prefill_wire_uses_invalid_counter(Kind::int8_g256), "int8_g256 needs no invalid counter");
    require(x::prefill_wire_uses_invalid_counter(Kind::f16), "f16 needs invalid counter");
    require(x::prefill_wire_uses_invalid_counter(Kind::bf16), "bf16 needs invalid counter");
    require(x::prefill_wire_uses_invalid_counter(Kind::i4b64), "i4b64 needs invalid counter");
    require(x::prefill_wire_uses_invalid_counter(Kind::i6b64), "i6b64 needs invalid counter");
    require(x::prefill_wire_uses_invalid_counter(Kind::i8b64), "i8b64 needs invalid counter");

    require(!x::prefill_wire_requires_turbo(Kind::f32), "f32 does not require turbo");
    require(!x::prefill_wire_requires_turbo(Kind::f16), "f16 does not require turbo");
    require(!x::prefill_wire_requires_turbo(Kind::bf16), "bf16 does not require turbo");
    require(x::prefill_wire_requires_turbo(Kind::i4b64), "i4b64 requires turbo");
    require(x::prefill_wire_requires_turbo(Kind::i6b64), "i6b64 requires turbo");
    require(x::prefill_wire_requires_turbo(Kind::i8b64), "i8b64 requires turbo");
    require(x::prefill_wire_requires_turbo(Kind::int8_g256), "int8_g256 requires turbo");

    bool threw = false;
    try {
        (void)x::to_exchange_format(Kind::int8_g256);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "to_exchange_format(int8_g256) throws");

    require(std::string(x::prefill_wire_name(Kind::i4b64)) == "i4b64", "name i4b64");
    require(std::string(x::prefill_wire_name(Kind::int8_g256)) == "int8_g256", "name int8_g256");
}

}  // namespace

int main() {
    test_chunk_alignment();
    test_wire_bytes();
    test_traits_and_policy();
    std::printf("prefill_join_host_tests: %d checks passed\n", checks);
    return 0;
}
