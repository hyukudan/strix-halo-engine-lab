#include "strix/models/nemochonk/flash_screen_head_bind.hpp"

using Head = strix::nemochonk::FlashScreenHead;
using strix::core::screen_head_iu4::prefix;
static_assert(Head::prefix_bytes == 67108864 && Head::code_bytes == 738197504 &&
              Head::scale_count == 23068672 && Head::width - prefix == 3584);

constexpr auto packed = Head::code_bytes + Head::scale_count * sizeof(std::uint16_t);
static_assert(Head::admits_device(true, 1, 0, Head::vocab, Head::width, packed));
static_assert(!Head::admits_device(false, 1, 0, Head::vocab, Head::width, packed));
static_assert(!Head::admits_device(true, 2, 0, Head::vocab, Head::width, packed));
static_assert(!Head::admits_device(true, 1, 1, Head::vocab, Head::width, packed));
static_assert(!Head::admits_device(true, 1, 0, Head::vocab / 2, Head::width, packed));
static_assert(!Head::admits_device(true, 1, 0, Head::vocab, 3072, packed));
static_assert(!Head::admits_device(true, 1, 0, Head::vocab, Head::width, packed - 1));

int main() {
    constexpr unsigned width = Head::width;
    std::vector<std::uint8_t> codes(Head::code_bytes);
    std::vector<std::uint16_t> scales(Head::scale_count, 0x3c00);
    try {
        (void)Head::bind(std::span(codes).subspan(width / 2), std::span(scales).subspan(width / 64));
        throw std::runtime_error("accepted truncated Flash vocabulary");
    } catch (const std::invalid_argument &) {}

    // Only the last eight tokens are nonzero. Their prefixes tie, and each
    // distinct signed tail matches exactly one query. Every mismatch loses
    // twice its scale, so the exact full-vocabulary maximum is known.
    std::vector<float> hidden(8 * width);
    for (unsigned t = 0; t < 8; ++t) {
        const unsigned id = Head::vocab - 1 - t;
        scales[(id + 1) * (width / 64) - 1] = 0x4000;
        for (unsigned j = 0; j < width / 2; ++j) {
            const bool negative = j >= prefix / 2 && (j & (1U << t));
            codes[id * (width / 2) + j] = negative ? 0xf0 : 0x10;
            hidden[t * width + 2 * j + 1] = negative ? -1.f : 1.f;
        }
    }
    const auto head = Head::bind(codes, scales);
    for (unsigned rows : {1U, 2U, 4U, 8U}) {
        const auto batch = head.argmax_batch(std::span(hidden).first(rows * width), {8, 1});
        if (batch.size() != rows) throw std::runtime_error("Flash batch size");
        for (unsigned t = 0; t < rows; ++t) {
            const auto &r = batch[t];
            if (r.id != Head::vocab - 1 - t || r.score != width / 2 + 32 || r.exhaustive)
                throw std::runtime_error("Flash screened top-1");
        }
    }
}
