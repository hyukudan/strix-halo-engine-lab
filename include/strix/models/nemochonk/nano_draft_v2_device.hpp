#pragma once

#include "strix/models/nemochonk/nano_dflash_loader.hpp"
#include <cstring>

namespace strix::models::nemochonk::nano_draft_v2 {
// Called after load and shape admission. Keep the source intact on rejection.
inline void expand_device_matrices(Header& h, std::vector<char>& bytes) {
    detail::require(h.format == Format::mxfp4 && bytes.size() == h.file_bytes, "expected MXFP4 arena");
    // Expand once at load. Only losslessly representable matrices
    // may use the packed FP16 device path.
    auto packed = h;
    packed.format = Format::fp16;
    packed.sha256.clear();
    packed.header_sha256.clear();
    packed.file_bytes = 0;
    for (auto& entry : packed.tensors) {
        auto& t = entry.second;
        t.offset = packed.file_bytes;
        if (t.columns) t.nbytes = t.rows * t.columns * sizeof(std::uint16_t);
        packed.file_bytes += (t.nbytes + 255) / 256 * 256;
    }
    std::vector<char> decoded(packed.file_bytes);
    for (const auto& [name, t] : h.tensors) {
        auto* dst = decoded.data() + packed.tensors.at(name).offset;
        if (!t.columns) {
            std::memcpy(dst, bytes.data() + t.offset, t.nbytes);
            continue;
        }
        const auto values = nano_dflash::detail::decode(bytes, t, h.format);
        for (float value : values) {
            std::uint16_t half_value{};
            if (!weight::ieee_half::encode_finite(value, half_value) ||
                weight::ieee_half::decode(half_value) != value)
                throw std::invalid_argument("GRU V2 MXFP4 weight outside exact FP16 range");
            std::memcpy(dst, &half_value, sizeof(half_value));
            dst += sizeof(half_value);
        }
    }
    bytes.swap(decoded);
    h = std::move(packed);
}
} // namespace strix::models::nemochonk::nano_draft_v2
