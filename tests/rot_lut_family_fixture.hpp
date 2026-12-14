#pragma once
// Synthetic pack of the device fixture of the model-family rot-lut binding (hip_rot_lut_family_tests.hip). The pack
// coder is host code (rot_lut_family_fixture.cpp); the device fixture sees only the written file, the checkpoint
// identity and the BF16 source bytes the pack was coded from.
#include "strix/weight/pack_source.hpp"
#include "strix/weight/source.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace strix::test::rot_lut_family {

struct FixtureMatrix {
    std::string name, role;
    std::size_t rows = 0, columns = 0;
    std::vector<std::uint8_t> bf16;  // rows x columns little-endian BF16

    [[nodiscard]] weight::PackMatrixSource source() const {
        weight::PackMatrixSource out{};
        out.encoding = weight::PackMatrixSource::Encoding::bf16;
        out.rows = rows;
        out.columns = columns;
        out.codes = {weight::memory_source(std::as_bytes(std::span(bf16))), {0, bf16.size()}};
        return out;
    }
};

struct Fixture {
    weight::Digest256 checkpoint{};
    std::vector<FixtureMatrix> matrices;
};

// Writes a checked 6-bit pack at `path`: head.weight (32 x 256), layer.0.up.weight (16 x 512) and the two experts
// layer.0.bank.weight#0 / #1 (16 x 256 each). Throws std::runtime_error when the pack cannot be written.
[[nodiscard]] Fixture write_fixture_pack(const std::string& path);

// Writes a checked pack of one `bits`-bit matrix `tensor` (rows x columns, pack label `role`) bound to a fixed
// checkpoint digest, which it returns (the hybrid overlay window fixture: a vocabulary head under a family's name).
[[nodiscard]] weight::Digest256 write_single_pack(const std::string& path, const std::string& tensor, const std::string& role,
                                                  unsigned bits, std::size_t rows, std::size_t columns);

}  // namespace strix::test::rot_lut_family
