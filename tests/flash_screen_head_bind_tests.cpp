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

constexpr unsigned half_rows = Head::vocab / 2;
static_assert(Head::admits_device(true, 2, 0, half_rows, Head::width, packed / 2));
static_assert(Head::admits_device(true, 2, half_rows, half_rows, Head::width, packed / 2));
static_assert(!Head::admits_device(false, 2, 0, half_rows, Head::width, packed / 2));
static_assert(!Head::admits_device(true, 2, 1, half_rows, Head::width, packed / 2));
static_assert(!Head::admits_device(true, 2, Head::vocab, half_rows, Head::width, packed / 2));
static_assert(!Head::admits_device(true, 2, 0, half_rows, Head::width, packed));
static_assert(!Head::admits_device(true, 3, 0, half_rows, Head::width, packed / 2));

// Rotated-sign statistical screening geometry and admission (full vocab and world=2 shards).
static_assert(Head::rot_prefix == 2048U &&
              Head::RotConfig::columns == 5632U && Head::RotConfig::size == 262144U &&
              Head::RotConfig::words == 176U && Head::RotConfig::blocks == 1024U &&
              Head::RotConfig::probes == 256U &&
              Head::RotShard2Config::columns == 5632U && Head::RotShard2Config::size == 131072U &&
              Head::RotShard2Config::words == 176U && Head::RotShard2Config::blocks == 512U &&
              Head::RotShard2Config::probes == 128U &&
              Head::rot_prefix_bytes == 67108864ULL &&
              Head::rot_shard2_prefix_bytes == 33554432ULL &&
              Head::rot_sign_bytes == 184549376ULL);
static_assert(Head::admits_rotation("turbo", 1, 1, 0, Head::vocab, Head::width, packed, true, false));
static_assert(Head::admits_rotation("turbo", 1, 1, 0, Head::vocab, Head::width, packed, true, false, 1));
static_assert(Head::admits_rotation("turbo", 1, 2, 0, half_rows, Head::width, packed / 2, true, false, 1));
static_assert(Head::admits_rotation("turbo", 1, 2, half_rows, half_rows, Head::width, packed / 2, true, false, 0));
static_assert(!Head::admits_rotation("turbo", 1, 1, 0, Head::vocab, Head::width, packed, true, false, 2));
static_assert(!Head::admits_rotation("exact", 1, 1, 0, Head::vocab, Head::width, packed, true, false));
static_assert(!Head::admits_rotation("fast", 1, 1, 0, Head::vocab, Head::width, packed, true, false));
static_assert(!Head::admits_rotation("turbo", 2, 1, 0, Head::vocab, Head::width, packed, true, false));
static_assert(!Head::admits_rotation("turbo", 1, 1, 0, Head::vocab, Head::width, packed, false, false));
static_assert(!Head::admits_rotation("turbo", 1, 1, 0, Head::vocab, Head::width, packed, true, true));
static_assert(!Head::admits_rotation("turbo", 1, 2, 0, half_rows, 3072, packed / 2, true, false));
static_assert(!Head::admits_rotation("turbo", 1, 2, 0, half_rows, Head::width, packed, true, false));

static void check_shards() {
    using strix::core::screen_head_iu4::ShardWinner;
    constexpr unsigned cols = Head::width;
    constexpr Head::Shard left{0, 2}, right{2, 2};
    std::vector<std::uint8_t> codes(4 * cols / 2);
    std::vector<std::uint16_t> scales(4 * cols / 64, 0x3c00);
    std::vector<float> x(cols);
    x.front() = 1;
    x.back() = 0x1p-30f;
    codes[cols / 2] = codes[cols] = 1;
    codes[3 * cols / 2 - 1] = 0x10;
    const Head::Binding a{std::span(codes).first(cols), std::span(scales).first(cols / 32)};
    const Head::Binding b{std::span(codes).last(cols), std::span(scales).last(cols / 32)};
    const Head::Binding full(codes, scales);
    const auto ref = full.argmax_single(x, {.greedy = false});
    const auto l = a.argmax_single(x, {2, 2}), r = b.argmax_single(x, {2, 2});
    const auto u = ShardWinner::local(left, l.id, l.score);
    const auto v = ShardWinner::local(right, r.id, r.score);
    if (l.exhaustive || r.exhaustive || float(l.score) != float(r.score) ||
        v.score != 1 + 0x1p-30 || u.merge(v).id != 2 || v.merge(u).id != ref.id ||
        u.merge(v).score != ref.score || u.merge(v).rejected)
        throw std::runtime_error("lost full-row score across shards");
    x.back() = 0;
    const auto tie = b.argmax_single(x);
    const auto w = ShardWinner::local(right, tie.id, tie.score);
    if (u.merge(w).id != 1 || w.merge(u).id != 1)
        throw std::runtime_error("cross-shard tie");
    const auto forced = b.argmax_single(x, {2, 2, 2.0});
    if (!forced.exhaustive || forced.score != tie.score || forced.id != tie.id)
        throw std::runtime_error("uncertified shard must rescan");
    for (auto bad : {ShardWinner::local(right, 2, 1), ShardWinner::local(right, 0, INFINITY)})
        if (!u.merge(bad).rejected || !bad.merge(u).rejected)
            throw std::runtime_error("both peers must fall back");
}

int main() {
    check_shards();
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
