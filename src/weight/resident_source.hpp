#pragma once

#include "strix/weight/source.hpp"

namespace strix::weight {

// Position-independent staging reads use the original indexed handle where
// supported. Other source types keep their own read contract.
[[nodiscard]] Status read_for_resident_load(const Source& source, ByteRange range, std::span<Byte> out);

// Preferred byte alignment for resident staging reads of `source` (4096 when
// direct unbuffered reads are available on the indexed handle, 1 otherwise).
[[nodiscard]] std::uint64_t resident_source_alignment(const Source& source) noexcept;

}  // namespace strix::weight
