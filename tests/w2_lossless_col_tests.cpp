#include <strix/moe/w2_col_readers.hpp>
#include <strix/moe/w2_lossless_col.hpp>

#include <bit>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

using namespace strix::moe;

static void check(bool ok, const char* message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

static void rejects(auto action) {
    try {
        action();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("invalid S2 input accepted");
}

static void test_s2() {
    std::mt19937 rng(57);
    for (const std::size_t groups : {16U, 17U, 18U, 19U, 31U, 128U}) {
        const W2LosslessColLayout col(3, groups * 32, 12);
        std::vector<std::uint8_t> data(col.total_bytes);
        for (auto& byte : data) {
            byte = static_cast<std::uint8_t>(rng());
        }
        for (std::size_t e = 0; e < col.num_experts; ++e) {
            for (std::size_t d = 0; d < col.out_dim; ++d) {
                const auto base = rng() % 253;
                for (std::size_t g = 0; g < groups; ++g) {
                    data[col.scales_column(e, g) + d] = static_cast<std::uint8_t>(base + rng() % 4);
                }
            }
        }
        const auto normal = pack_s2(col, data);
        check(normal.layout.exceptions == 0 && unpack_s2(col, normal) == data, "random S2 roundtrip");
        for (std::size_t g = 0; g < groups; ++g) {
            const auto offset = col.scales_column(0, g);
            data[offset] = static_cast<std::uint8_t>(g % 4);
            data[offset + 1] = g == groups - 1 ? 4 : 0;
            data[offset + 2] = 255;
            data[offset + 3] = static_cast<std::uint8_t>(252 + g % 4);
        }
        auto packed = pack_s2(col, data);
        const auto& s = packed.layout;
        auto& b = packed.bytes;
        check(s.exceptions == 2 && s.base_offset == col.codes_bytes &&
              s.delta_offset == col.codes_bytes + 36 &&
              s.raw_offset == s.delta_offset + 36 * ((groups + 3) / 4) &&
              b.size() == s.raw_offset + 2 * groups, "S2 plane offsets");
        check(b[s.base_offset] == 0 && b[s.base_offset + 1] == 255 &&
              b[s.base_offset + 2] == 255 && b[s.base_offset + 3] == 252 &&
              b[s.delta_offset] == 0xe4 && b[s.delta_offset + 2] == 1 &&
              b[s.raw_offset + groups - 1] == 4 && b[s.raw_offset + groups] == 255,
              "S2 boundary encoding");
        check(unpack_s2(col, packed) == data, "mixed S2 roundtrip");
        rejects([&] { (void)unpack_s2({1, col.mid_dim, 36}, packed); });
        const auto corrupt = [&](std::size_t index, std::uint8_t value) {
            const auto saved = b[index];
            b[index] = value;
            rejects([&] { (void)unpack_s2(col, packed); });
            b[index] = saved;
        };
        corrupt(s.delta_offset + 2, 0);
        corrupt(s.delta_offset + 3 * 12 + 1, 128);
        corrupt(s.base_offset, 254);
        if (groups % 4) {
            corrupt(s.delta_index(0, s.delta_rows - 1, 0), 128);
            corrupt(s.delta_index(0, 4, 1), 1);
        }
        b.pop_back();
        rejects([&] { (void)unpack_s2(col, packed); });
        data.push_back(0);
        rejects([&] { (void)pack_s2(col, data); });
    }
    const W2LosslessColLayout all(2, 512, 130);
    const std::vector<std::uint8_t> raw(all.total_bytes, 255);
    const auto packed = pack_s2(all, raw);
    check(packed.layout.exceptions == 260 && packed.bytes[packed.layout.delta_index(1, 1, 126)] == 1 &&
          unpack_s2(all, packed) == raw, "all exceptions and multi-byte ordinal");
    rejects([&] { (void)W2S2Layout(all, 261); });
    rejects([] { (void)W2S2Layout({1, 15 * 32, 2}, 0); });
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    const W2LosslessColLayout huge(1, (limit / 34) * 32, 2);
    rejects([&] { (void)W2S2Layout(huge, 2); });
    if constexpr (sizeof(std::size_t) >= 8) {
        constexpr std::size_t columns = 0x100000002ULL;
        rejects([&] { (void)W2S2Layout({1, 512, columns}, columns); });
    }
}


template<bool S2, bool List>
static void check_reader(const W2LosslessColLayout& col, const std::uint8_t* weights,
                         NzView nz, unsigned slot, std::span<const float> x,
                         std::span<const float> reference) {
    auto cursor = W2NzCursor::begin<List>(nz, slot, x.size());
    std::vector<float> y(col.out_dim);
    for (std::size_t k = 0; k < x.size(); k += 32) {
        unsigned mask = cursor.mask(k);
        while (mask) {
            const auto j = k + static_cast<unsigned>(std::countr_zero(mask));
            mask &= mask - 1;
            if (x[j] == 0) continue;
            for (std::size_t d = 0; d < y.size(); ++d) {
                const auto pair = weights[col.codes_column(1, j) + d / 2];
                const auto nibble = static_cast<std::uint8_t>((pair >> (4 * (d % 2))) & 15U);
                const auto scale = w2_scale<S2>(weights + col.codes_bytes, col.num_experts,
                    x.size() / 32, y.size(), 1, k / 32, d);
                const float w = e2m1_nibble_to_fp32(nibble) * e8m0_to_fp32(scale);
                y[d] += w * x[j];
            }
        }
    }
    for (std::size_t d = 0; d < y.size(); ++d)
        check(std::bit_cast<std::uint32_t>(y[d]) == std::bit_cast<std::uint32_t>(reference[d]),
              "W2 reader changed dot bits");
}

static void test_s2_list() {
    constexpr unsigned mid = 17 * 32, width = 162;
    const W2LosslessColLayout col(2, mid, width);
    std::mt19937 rng(113);
    std::vector<std::uint8_t> data(col.total_bytes);
    for (auto& b : data) b = static_cast<std::uint8_t>(rng());
    for (unsigned e = 0; e < 2; ++e)
        for (unsigned g = 0; g < mid / 32; ++g)
            for (unsigned d = 0; d < width; ++d)
                data[col.scales_column(e, g) + d] = static_cast<std::uint8_t>(
                    d == 0 ? 0 : 120 + (g + d + e) % (d % 8 ? 13 : 4));
    // Check special bytes separately from the finite dot contract.
    data[col.scales_column(0, 0)] = 255;
    const auto packed = pack_s2(col, data);
    check(w2_scale<true>(packed.bytes.data() + col.codes_bytes, 2, mid / 32, width, 0, 0, 0) == 255,
          "raw scale 255 lost");
    check(packed.layout.exceptions > 256, "need multi-byte exception ordinals");
    for (unsigned m : {1U, 2U, 4U, 8U, 16U, 31U, 32U}) {
        for (unsigned mode = 0; mode < 4; ++mode) {
            std::vector<float> x(m * mid, -0.0F);
            std::vector<unsigned> rows(m, 1);
            std::vector<std::uint16_t> idx(2 * mid);
            std::uint16_t count[2] = {};
            for (unsigned k = 0; k < mid; ++k) {
                bool live = false;
                for (unsigned t = 0; t < m; ++t) {
                    if (mode == 1 || (mode >= 2 && (k == mid - 1 || (k + 37 * t) % 97 == 0))) {
                        x[t * mid + k] = static_cast<float>(1 + rng() % 999) / 137.0F;
                        live = true;
                    }
                }
                if (live) idx[mid + count[1]++] = static_cast<std::uint16_t>(k);
            }
            if (mode == 3) count[1] = mid + 1; // overflow sentinel
            const NzView nz{idx.data(), count, rows.data(), mid};
            auto cursor = W2NzCursor::begin<true>(nz, m - 1, mid);
            for (unsigned k = 0; k < mid; k += 32) {
                unsigned expected = mode == 3 ? ~0U : 0U;
                for (unsigned j = 0; j < 32; ++j)
                    for (unsigned t = 0; t < m; ++t)
                        if (x[t * mid + k + j] != 0) expected |= 1U << j;
                check(cursor.mask(k) == expected, "wrong list union or fallback");
            }
            for (unsigned t = 0; t < m; ++t) {
                const std::span<const float> row(x.data() + t * mid, mid);
                const auto ref = sparse_w2_lossless_col_dot(col, data, 1, row);
                check_reader<false, false>(col, data.data(), nz, t, row, ref);
                check_reader<true, false>(col, packed.bytes.data(), nz, t, row, ref);
                check_reader<false, true>(col, data.data(), nz, t, row, ref);
                check_reader<true, true>(col, packed.bytes.data(), nz, t, row, ref);
            }
        }
    }
}

int main() {
    test_s2_list();
    test_s2();
    // Five blocks allow exactly 80% zeros. Six outputs exercise non-block-aligned rows.
    constexpr std::size_t experts = 3, mid = 160, out = 6;
    const W2LosslessColLayout layout(experts, mid, out);
    const auto soa = make_mxfp4_soa_layout(experts * out, mid);
    check(layout.codes_bytes == soa.codes_bytes && layout.scales_bytes == soa.scales_bytes &&
          layout.total_bytes == soa.total_bytes, "plane sizes differ");

    std::mt19937 rng(173);
    std::vector<std::uint8_t> source(soa.total_bytes);
    auto src = make_mxfp4_soa_mutable_view(source, soa.rows, mid);
    for (auto& byte : source) {
        byte = static_cast<std::uint8_t>(rng());
    }
    for (std::size_t i = 0; i < soa.scales_bytes; ++i) {
        src.scales[i] = static_cast<std::uint8_t>(115 + rng() % 24);
    }
    // Isolate a negative subnormal result in row zero, with both signed zero codes.
    for (std::size_t j = 0; j < mid / 2; ++j) {
        src.codes[j] = 0x80;
    }
    src.codes[0] = 0x89;
    src.scales[0] = 0;

    const auto col = transpose_w2_lossless_col(layout, source);
    check(col.size() == source.size(), "allocation size differs");
    for (std::size_t e = 0; e < experts; ++e) {
        for (std::size_t r = 0; r < out; ++r) {
            const auto row = e * out + r;
            for (std::size_t k = 0; k < mid; ++k) {
                const auto a = src.codes[row * (mid / 2) + k / 2];
                const auto b = col[(e * mid + k) * (out / 2) + r / 2];
                check(((a >> (4 * (k % 2))) & 15) == ((b >> (4 * (r % 2))) & 15), "code changed");
                check(src.scales[row * (mid / 32) + k / 32] ==
                      col[soa.codes_bytes + (e * (mid / 32) + k / 32) * out + r], "scale changed");
            }
        }
    }

    std::vector<float> x(mid), weights(mid);
    for (const int zeros : {0, 80, 100}) {
        for (std::size_t k = 0; k < mid; ++k) {
            const bool skip = zeros == 100 || (zeros == 80 && k % 5 != 0);
            x[k] = skip ? (k % 2 ? -0.0F : 0.0F) : 1.0F + static_cast<float>(rng() % 999) / 999.0F;
        }
        if (zeros != 100) {
            x[0] = 1.0F;
        }
        for (std::size_t e = 0; e < experts; ++e) {
            const auto y = sparse_w2_lossless_col_dot(layout, col, e, x);
            check(y.size() == out, "wrong output size");
            for (std::size_t r = 0; r < out; ++r) {
                const auto row = e * out + r;
                dequant_mxfp4_soa_row_fp32({src.codes + row * (mid / 2), mid / 2},
                                           {src.scales + row * (mid / 32), mid / 32}, weights);
                float dense = 0.0F;
                for (std::size_t k = 0; k < mid; ++k) {
                    dense += weights[k] * x[k];
                }
                check(std::bit_cast<std::uint32_t>(dense) == std::bit_cast<std::uint32_t>(y[r]),
                      "dense and sparse dot bits differ");
                if (row == 0) {
                    check(dense == (zeros == 100 ? 0.0F : -0x1p-128F), "subnormal lost");
                }
            }
        }
        std::cout << zeros << "% zeros: all dots bit-exact\n";
    }
}
