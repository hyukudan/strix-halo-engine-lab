// F9 gated delta window form (src/ops/recur/gated_delta_window.hpp): host emulation of its reduction trees and of the
// deferred commit, against the shared serial reference gated_delta_step_ref (ScalarGate).
// 1. key_sum (lane l holds keys l, l+32, l+64, l+96; in-lane (p0 + p2) + (p1 + p3), then cross-lane 16..1) is the
//    128-leaf halving tree, bit for bit.
// 2. sum128 (LDS strides 64 and 32, shuffles 16..1) is the same tree.
// 3. The scatter variant (column_sums: xor32 exchanges 16, 8, 4 with the lower-key subtree first, then 2..1, column c
//    rooted in lane (c&1)*16 + (c&2)*4 + (c&4)) gives every column the same tree, for 8 and 4 columns.
// 4. A run of windows with deferred commit (each window commits the previous window's rows, without output, before its
//    own rows) leaves the state and the outputs of a serial row-by-row run.
// Build: -ffp-contract=off -fno-fast-math (device contraction is proven by ISA comparison of the binders, not here).
#include "ops/recur/gated_delta_policy.hpp"
#include "ops/recur/gated_delta_projection_tile.hpp"
#include "strix/gdn_prefill_activations.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

namespace recur = strix::ops::recur;

constexpr std::uint32_t kD = 128;
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}
bool same(float a, float b) { return std::memcmp(&a, &b, sizeof a) == 0; }

void check_projection_tiles() {
    namespace tile = recur::gdn_projection_tile;
    check(tile::projection_requested({}, true) &&
        !tile::projection_requested(false, true) &&
        !tile::projection_requested({}, false) &&
        tile::projection_requested(true, false),
        "requesting scan history implies the projection halo only when projection has no override");
    namespace bf16 = strix::gdn_prefill::bf16;
    constexpr unsigned channels = 4U;
    constexpr std::array weights{0.25F, -0.5F, 0.125F, 1.0F};
    bool matches = true, detects_bad_border = false;
    for (const unsigned count : {1U, 3U, 4U, 7U, 127U, 128U, 129U, 130U, 131U, 132U, 161U, 256U, 259U, 1024U}) {
        std::vector<std::uint16_t> raw(count * channels);
        std::vector<std::uint16_t> edges(tile::count(count) * tile::slots * channels);
        std::array<std::uint16_t, 4U * channels> history{};
        for (unsigned i = 0; i < raw.size(); ++i)
            raw[i] = bf16::float_to_bf16(static_cast<float>((i * 13U) % 31U) - 16.25F);
        for (unsigned i = 0; i < history.size(); ++i)
            history[i] = bf16::float_to_bf16(static_cast<float>(i) + 1.5F);
        for (unsigned first = 0; first < count; first += tile::rows) {
            const auto tile_rows = tile::size(count, first);
            for (unsigned slot = 0; slot < tile::slots; ++slot) {
                const unsigned local = tile::edge_row(tile_rows, slot);
                if (local >= tile_rows) continue;
                const auto edge = (first / tile::rows) * tile::slots + slot;
                for (unsigned ch = 0; ch < channels; ++ch)
                    edges[edge * channels + ch] = raw[(first + local) * channels + ch];
            }
        }
        for (unsigned row = 0; row < count; ++row) {
            const unsigned local = row % tile::rows;
            for (unsigned ch = 0; ch < channels; ++ch) {
                float ref = 0.0F, tiled = 0.0F, wrong = 0.0F;
                for (unsigned tap = 0; tap < weights.size(); ++tap) {
                    const int u = static_cast<int>(row + tap) - static_cast<int>(tile::carry);
                    const auto flat = static_cast<unsigned>(u);
                    const auto want = u < 0 ? history[static_cast<unsigned>(u + 4) * channels + ch] : raw[flat * channels + ch];
                    const auto got = u < 0 ? want : local < tile::carry ? edges[tile::edge_index(count, flat) * channels + ch]
                                                                       : raw[(row - local + (local + tap - tile::carry)) * channels + ch];
                    ref += bf16::bf16_to_float(want) * weights[tap];
                    tiled += bf16::bf16_to_float(got) * weights[tap];
                    const auto bad = row >= tile::rows && local + tap < tile::carry ? std::uint16_t{0} : got;
                    wrong += bf16::bf16_to_float(bad) * weights[tap];
                }
                matches &= same(ref, tiled);
                detects_bad_border |= !same(ref, wrong);
            }
        }
        for (unsigned tap = 0; tap < tile::tail; ++tap) {
            const int u = static_cast<int>(count + tap) - static_cast<int>(tile::tail);
            if (u < 0) continue;
            const auto row = static_cast<unsigned>(u);
            for (unsigned ch = 0; ch < channels; ++ch)
                matches &= edges[tile::edge_index(count, row) * channels + ch] == raw[row * channels + ch];
        }
    }
    check(matches, "tiled causal convolution and final carry match the untiled route at every border");
    check(detects_bad_border, "dropping the preceding rows changes the convolution at a tile border");
}

// Block shapes of the projection's tile epilogue: the wide 256 x 256 block (16 waves, 64 KiB K-loop arena) holds two
// projection tiles and two heads; its waves convolve every non-carry row exactly once, as the narrow 128 x 128 block's.
void check_projection_blocks() {
    namespace tile = recur::gdn_projection_tile;
    check(tile::block_fits(256U, 256U, kD, 16U, 65536U) && tile::block_fits(128U, 128U, kD, 8U, 40960U),
        "wide (256 x 256, 16 waves, 64 KiB) and narrow (128 x 128, 8 waves) blocks fit their K-loop arena");
    check(!tile::block_fits(256U, 256U, kD, 16U, 65535U) && !tile::block_fits(256U, 256U, kD, 12U, 65536U) &&
        !tile::block_fits(192U, 256U, kD, 16U, 65536U) && !tile::block_fits(256U, 192U, kD, 16U, 65536U) &&
        !tile::block_fits(256U, 256U, kD, 1U, 65536U),
        "a head image beyond the arena, a ragged wave span, a partial projection tile or a span over two tiles is refused");
    // Qwen4-35B-A3B: 16 key heads, 32 value heads of 128 (q|k|v 8192 columns, z 4096).
    constexpr std::uint32_t qkv = (2U * 16U + 32U) * kD, z = 32U * kD;
    check(tile::wide_block(4U, qkv, qkv + z, true) && tile::wide_block(3U, qkv, qkv + z, true) &&
        tile::wide_block(4U, qkv, qkv, false),
        "forms 3 / 4 take the wide block for the coupled q|k|v|z and the decoupled q|k|v launches");
    check(!tile::wide_block(4U, qkv, qkv + z, false) && !tile::wide_block(0U, qkv, qkv + z, true) &&
        !tile::wide_block(1U, qkv, qkv + z, true) && !tile::wide_block(4U, (2U * 16U + 31U) * kD, qkv + z, true) &&
        !tile::wide_block(4U, 0U, z, true) && !tile::wide_block(4U, qkv + z, qkv, true),
        "no vector z store, forms 0..2, q|k|v off the 256-column grid or an empty / oversized q|k|v keeps the narrow block");

    const auto cover = [](std::uint32_t count, unsigned block_rows, unsigned waves, std::vector<unsigned>& hits) {
        hits.assign(count, 0U);
        bool inside = true;
        for (std::uint32_t first = 0; first < count; first += block_rows)
            for (unsigned wave = 0; wave < waves; ++wave) {
                const auto span = tile::wave_rows(count, first, block_rows, waves, wave);
                inside &= span.begin <= span.end && span.end <= tile::rows && span.tile_first % tile::rows == 0U &&
                    span.tile_first >= first && span.tile_first < first + block_rows;
                for (unsigned row = span.begin; row < span.end; ++row)
                    if (span.tile_first + row < count) ++hits[span.tile_first + row];
                    else inside = false;
            }
        return inside;
    };
    bool exact = true, same_rows = true;
    std::vector<unsigned> wide, narrow;
    for (const std::uint32_t count : {1U, 3U, 4U, 17U, 127U, 128U, 129U, 131U, 255U, 256U, 257U, 259U, 384U, 385U, 1000U, 4096U}) {
        exact &= cover(count, 256U, 16U, wide) && cover(count, 128U, 8U, narrow);
        for (std::uint32_t row = 0; row < count; ++row)
            exact &= wide[row] == (row % tile::rows >= tile::carry ? 1U : 0U);
        same_rows &= wide == narrow;
    }
    check(exact, "wide-block waves convolve every row past a tile's carry exactly once, inside their own tile");
    check(same_rows, "wide and narrow blocks convolve the same rows");
}

void check_prefill_activations() {
    namespace act = strix::gdn_prefill;
    constexpr std::array low_bits{0U, 1U, 0x7fffU, 0x8000U, 0x8001U, 0xffffU};
    bool codec_identity = true;
    for (std::uint32_t hi = 0; hi < 0x10000U; ++hi) {
        for (auto lo : low_bits) {
            const auto x = std::bit_cast<float>((hi << 16U) | lo);
            float incumbent = 0.0F;
            std::uint16_t compact = 0;
            act::store_activation(incumbent, x);
            act::store_activation(compact, x);
            codec_identity &= act::bf16::float_to_bf16(incumbent) == compact;
            codec_identity &= same(incumbent, act::bf16::bf16_to_float(compact));
        }
    }
    check(codec_identity, "QKV conv inputs and Z FP32 inputs match across BF16 rounding boundaries");

    // Packed BF16 pairs (the lanes kernel's compact value prefetch) widen to the same floats as the unpacked halves.
    bool pair_identity = true;
    for (std::uint32_t bits = 0; bits < 0x10000U; ++bits) {
        const auto other = static_cast<std::uint16_t>(bits * 40503U + 0x8001U);
        const std::uint32_t low_first = bits | static_cast<std::uint32_t>(other) << 16U;
        const std::uint32_t high_first = other | bits << 16U;
        const auto expected = act::bf16::bf16_to_float(static_cast<std::uint16_t>(bits));
        pair_identity &= same(act::widen_bf16_low(low_first), expected);
        pair_identity &= same(act::widen_bf16_high(high_first), expected);
        pair_identity &= same(act::widen_bf16_high(low_first), act::bf16::bf16_to_float(other));
    }
    check(pair_identity, "compact value pairs widen bitwise like the unpacked BF16 halves");

    constexpr std::size_t rows = 3, qk = 16, values = 24, qkv = qk + values, stride = qkv + values * 2U + 8U;
    std::array<float, rows * stride> incumbent{};
    alignas(16) std::array<std::byte, rows * stride * sizeof(float)> packed{};
    auto* workspace = reinterpret_cast<float*>(packed.data());
    const act::StridedRows old{incumbent.data(), incumbent.data() + qkv, incumbent.data() + qkv + values,
        incumbent.data() + qkv + values + 4U, incumbent.data() + qkv + values + 8U, stride};
    const act::StridedRows now{workspace, workspace + qkv, workspace + qkv + values, workspace + qkv + values + 4U,
        workspace + qkv + values + 8U, stride, act::compact_activations(workspace, stride, qk, qkv, values)};
    check(now.compact.qkv != nullptr && now.compact.z != nullptr, "compact GDN layout fits the R1 projection region");
    if (!now.compact.qkv) return;
    check(act::compact_activations(workspace, stride, qk * 4U, qkv, values).qkv == nullptr,
        "compact GDN requires space for both normalized Q/K and packed projections");
    for (std::size_t r = 0; r < rows; ++r) {
        now.beta[r * stride] = 17.0F;
        now.gate[r * stride] = -2.0F;
        now.core[r * stride] = -13.0F;
        for (std::size_t c = 0; c < qkv + values; ++c) {
            const auto x = std::bit_cast<float>(0x3f008001U ^ static_cast<std::uint32_t>((r * (qkv + values) + c) << 16U));
            if (c < qkv) {
                act::store_activation(old.qkv[r * stride + c], x);
                act::store_activation(now.compact.qkv_row(r)[c], x);
            } else {
                act::store_activation(old.z[r * stride + c - qkv], x);
                act::store_activation(now.compact.z_row(r)[c - qkv], x);
            }
        }
    }
    bool qkv_identity = true, z_identity = true, conv_identity = true, neighbors_intact = true;
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < qkv; ++c) {
            qkv_identity &= old.raw(r, c) == now.raw(r, c);
            // Normalized Q/K have full-precision values. Convolved V is already BF16-rounded.
            const auto normalized = std::bit_cast<float>(0x3ec00001U + static_cast<std::uint32_t>(r * qkv + c));
            const auto convolved = c < qk ? normalized : act::bf16::round_bf16(old.qkv[r * stride + c]);
            old.store_conv(r, c, convolved, c < qk);
            now.store_conv(r, c, convolved, c < qk);
            if (c < qk) conv_identity &= same(old.qkv[r * stride + c], now.qkv[r * stride + c]);
            else conv_identity &= same(old.value(r, c), now.value(r, c));
        }
        for (std::size_t c = 0; c < values; ++c) z_identity &= same(old.gate_z(r, c), now.gate_z(r, c));
        neighbors_intact &= now.beta[r * stride] == 17.0F && now.gate[r * stride] == -2.0F && now.core[r * stride] == -13.0F;
    }
    check(qkv_identity && z_identity, "strided Q/K/V convolution limbs and Z epilogue inputs match");
    check(conv_identity, "recurrence inputs preserve normalized FP32 Q/K and widened BF16 V");
    check(neighbors_intact, "packed projection and convolution stores preserve beta, gate and core");
}

float halving_tree(std::array<float, kD> p) {
    for (std::uint32_t h = kD / 2U; h > 0; h >>= 1U)
        for (std::uint32_t l = 0; l < h; ++l) p[l] = p[l] + p[l + h];
    return p[0];
}
// Cross-lane read of lane l + d inside a 16-lane row (DPP row_shl), lane l ^ 16 for d = 16 (row exchange); a lane whose
// source is outside the row keeps its own value (only the root lanes are consumed).
float down(const std::array<float, 32>& v, std::uint32_t lane, std::uint32_t d) {
    if (d == 16U) return v[lane ^ 16U];
    return (lane % 16U) + d < 16U ? v[lane + d] : v[lane];
}
float key_sum(const std::array<float, kD>& p) {
    std::array<float, 32> s{};
    for (std::uint32_t l = 0; l < 32U; ++l) s[l] = (p[l] + p[l + 64U]) + (p[l + 32U] + p[l + 96U]);
    for (std::uint32_t d = 16U; d; d /= 2U) {
        std::array<float, 32> n{};
        for (std::uint32_t l = 0; l < 32U; ++l) n[l] = s[l] + down(s, l, d);
        s = n;
    }
    return s[0];
}
float sum128(const std::array<float, kD>& p) {
    std::array<float, kD> scratch = p;
    for (std::uint32_t l = 0; l < 64U; ++l) scratch[l] = scratch[l] + scratch[l + 64U];
    std::array<float, 32> s{};
    for (std::uint32_t l = 0; l < 32U; ++l) s[l] = scratch[l] + scratch[l + 32U];
    for (std::uint32_t d = 16U; d; d /= 2U) {
        std::array<float, 32> n{};
        for (std::uint32_t l = 0; l < 32U; ++l) n[l] = l + d < 32U ? s[l] + s[l + d] : s[l];
        s = n;
    }
    return s[0];
}
// columns[c][key] -> per-column roots through the scatter tree.
template <std::uint32_t C> std::array<float, C> column_sums(const std::vector<std::array<float, kD>>& columns) {
    std::array<std::array<float, C>, 32> sums{};
    for (std::uint32_t l = 0; l < 32U; ++l)
        for (std::uint32_t c = 0; c < C; ++c) {
            const auto& p = columns[c];
            sums[l][c] = (p[l] + p[l + 64U]) + (p[l + 32U] + p[l + 96U]);
        }
    const auto scatter = [&](std::uint32_t distance, std::uint32_t count) {
        auto next = sums;
        for (std::uint32_t l = 0; l < 32U; ++l)
            for (std::uint32_t c = 0; c < count / 2U; ++c) {
                const bool upper = (l & distance) != 0U;
                const float local = sums[l][2U * c + (upper ? 1U : 0U)];
                // xor32 delivers the value the source lane (l ^ distance, opposite half) selected with its own flag.
                const float peer = sums[l ^ distance][2U * c + (upper ? 1U : 0U)];
                next[l][c] = upper ? peer + local : local + peer;
            }
        sums = next;
    };
    scatter(16U, C);
    scatter(8U, C / 2U);
    if constexpr (C == 8U) scatter(4U, 2U);
    std::array<float, 32> sum{};
    for (std::uint32_t l = 0; l < 32U; ++l) sum[l] = sums[l][0];
    for (std::uint32_t d = (C == 4U ? 4U : 2U); d; d /= 2U) {
        std::array<float, 32> n{};
        for (std::uint32_t l = 0; l < 32U; ++l) n[l] = sum[l] + down(sum, l, d);
        sum = n;
    }
    std::array<float, C> out{};
    for (std::uint32_t c = 0; c < C; ++c) out[c] = sum[(c & 1U) * 16U + (c & 2U) * 4U + (c & 4U)];
    return out;
}

struct Row {
    std::vector<float> q, k, v;
    float beta, gate;
};
// Window step on one value head (state [key][column], all columns): the device expressions with key_sum.
void window_step(std::vector<float>& state, const Row& r, float* out) {
    const float decay = std::exp(r.gate);
    for (std::uint32_t col = 0; col < kD; ++col) {
        std::array<float, kD> p{};
        for (std::uint32_t l = 0; l < kD; ++l) {
            state[l * kD + col] = state[l * kD + col] * decay;
            p[l] = state[l * kD + col] * r.k[l];
        }
        const float delta = (r.v[col] - key_sum(p)) * r.beta;
        for (std::uint32_t l = 0; l < kD; ++l) {
            state[l * kD + col] += r.k[l] * delta;
            p[l] = state[l * kD + col] * r.q[l];
        }
        if (out) out[col] = key_sum(p);
    }
}

}  // namespace

int main() {
    check_projection_tiles();
    check_projection_blocks();
    check_prefill_activations();
    std::mt19937 rng(20261122U);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    for (int trial = 0; trial < 2000; ++trial) {
        std::array<float, kD> p{};
        const float scale = std::ldexp(1.0F, trial % 40 - 20);
        for (auto& x : p) x = normal(rng) * scale;
        const float ref = halving_tree(p);
        check(same(key_sum(p), ref), "key_sum == 128-leaf halving tree");
        check(same(sum128(p), ref), "sum128 == 128-leaf halving tree");
    }
    for (int trial = 0; trial < 400; ++trial) {
        std::vector<std::array<float, kD>> columns(8);
        for (auto& c : columns)
            for (auto& x : c) x = normal(rng);
        const auto eight = column_sums<8>(columns);
        const auto four = column_sums<4>(columns);
        for (std::uint32_t c = 0; c < 8U; ++c) check(same(eight[c], halving_tree(columns[c])), "scatter 8: column tree");
        for (std::uint32_t c = 0; c < 4U; ++c) check(same(four[c], halving_tree(columns[c])), "scatter 4: column tree");
    }
    // Deferred commit over windows of 3, 1, 4 and 2 rows (one value head, key head 0).
    const std::uint32_t sizes[] = {3U, 1U, 4U, 2U};
    std::vector<Row> rows;
    for (std::uint32_t w : sizes)
        for (std::uint32_t i = 0; i < w; ++i) {
            Row r{std::vector<float>(kD), std::vector<float>(kD), std::vector<float>(kD), 0.0F, 0.0F};
            for (std::uint32_t l = 0; l < kD; ++l) {
                r.q[l] = normal(rng) * 0.08F;
                r.k[l] = normal(rng) * 0.08F;
                r.v[l] = normal(rng);
            }
            r.beta = 1.0F / (1.0F + std::exp(-normal(rng)));
            r.gate = -std::fabs(normal(rng)) * 0.3F;
            rows.push_back(r);
        }
    std::vector<float> serial(kD * kD), windowed(kD * kD);
    for (auto& x : serial) x = normal(rng) * 0.1F;
    windowed = serial;
    std::vector<float> serial_out(rows.size() * kD), window_out(rows.size() * kD);
    const recur::ScalarGate policy{};
    for (std::size_t i = 0; i < rows.size(); ++i)
        recur::gated_delta_step_ref(policy, rows[i].q.data(), rows[i].k.data(), rows[i].v.data(), rows[i].beta,
                                    &rows[i].gate, 0U, kD, serial.data(), serial_out.data() + i * kD);
    // Window w runs the previous window's rows in a register copy (no output), then its own rows; the committed state is
    // the copy after the pending rows only (the window's own rows are committed by the next window).
    std::size_t begin = 0, pending_begin = 0, pending_count = 0;
    for (std::uint32_t w : sizes) {
        std::vector<float> regs = windowed;
        for (std::size_t i = 0; i < pending_count; ++i) window_step(regs, rows[pending_begin + i], nullptr);
        if (pending_count) windowed = regs;
        for (std::uint32_t i = 0; i < w; ++i) window_step(regs, rows[begin + i], window_out.data() + (begin + i) * kD);
        pending_begin = begin;
        pending_count = w;
        begin += w;
    }
    for (std::size_t i = 0; i < pending_count; ++i) window_step(windowed, rows[pending_begin + i], nullptr);
    bool outputs = true, state = true;
    for (std::size_t i = 0; i < serial_out.size(); ++i) outputs = outputs && same(serial_out[i], window_out[i]);
    for (std::size_t i = 0; i < serial.size(); ++i) state = state && same(serial[i], windowed[i]);
    check(outputs, "deferred windows: outputs == serial reference");
    check(state, "deferred windows: committed state == serial reference");
    if (failures) {
        std::printf("recur gdn window tests: %d failures\n", failures);
        return 1;
    }
    std::printf("recur gdn window tests: PASS\n");
    return 0;
}
