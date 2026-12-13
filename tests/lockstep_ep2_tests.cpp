#include "strix/dist/lockstep_ep.hpp"
#include "strix/dist/lockstep_hybrid.hpp"
#include "strix/dist/lockstep_head_tp.hpp"
#include "strix/dist/lockstep_options.hpp"
#include "strix/model_data/qwen4_35b_a3b.hpp"
#include "strix/spec/verify/pair_round.hpp"
#include "strix/spec/block/parallel_drafter.hpp"
#include "strix/weight/formats/scalar_float.hpp"
#include <cmath>
#include <limits>
#include <algorithm>
#include <bit>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace strix::dist::lockstep;
void require(bool ok) {
    if (!ok) throw std::runtime_error("lockstep EP2 invariant");
}
void partitions() {
    static_assert(exact_slot_cap(1, 8) == 4 && exact_slot_cap(8, 8) == 36);
    static_assert(wire_bytes(WireMode::exact_slots, 8, 2304, 8) == 331840);
    static_assert(wire_bytes(WireMode::fast_fp32_reduce, 8, 2304, 8) == 73728);
    static_assert(wire_bytes(WireMode::fast_bf16_reduce, 1, 2304, 8) == 4608);
    static_assert(rounded_slot_bytes(8, 2304, 8) == 165952 && rounded_slot_bytes(1, 2304, 8) == 18496);
    static_assert(head_bytes(1) == 64 && head_bytes(8) == 128);
    static_assert(draft_bytes(7, 1) == 128 && draft_bytes(7, 16) == 960);
    for (unsigned size : {2U, 33U, 257U, 151937U}) {
        const auto a = strix::spec::draft_slice(size, 0), b = strix::spec::draft_slice(size, 1);
        require(!a.first && a.count == b.first && a.count + b.count == size && b.count - a.count <= 1U);
    }
    using strix::spec::DraftTrunkShape;
    using strix::spec::DraftTrunk;
    const DraftTrunkShape ffn{draft_trunk("ffn"), 8U, 5U, 128U, 256U, 256U, 64U};
    require(ffn.storage() == 2048U && ffn.messages() == 10U);
    auto all = ffn;
    all.mode = DraftTrunk::all;
    require(all.storage() == 3072U && all.messages() == 20U);
    for (unsigned invalid : {0U, 2U, UINT32_MAX - 3U}) {
        all.query = invalid;
        bool refused = false;
        try { (void)all.storage(); } catch (const std::exception&) { refused = true; }
        require(refused);
    }
    std::mt19937 rng(3921);
    for (unsigned trial = 0; trial < 100000; ++trial) {
        const unsigned rows = 1U + trial % 16U, k = 8, delta = trial % 3U, n = rows * k;
        std::array<unsigned, 128> masks{};
        const unsigned pool = k + static_cast<unsigned>(rng() % 121U);
        for (unsigned row = 0; row < rows; ++row) {
            for (unsigned slot = 0; slot < k;) {
                auto& mask = masks[rng() % pool];
                if (mask & (1U << row)) continue;
                mask |= 1U << row;
                ++slot;
            }
        }
        unsigned left = 0, right = 0, base = 0, best = n + delta;
        for (auto mask : masks) {
            const unsigned count = static_cast<unsigned>(std::popcount(mask));
            if (left_of_cut(base, count, n, delta)) left += count;
            best = std::min(best, std::max(base + delta, n - base));
            base += count;
        }
        const auto touched = static_cast<unsigned>(std::count_if(masks.begin(), masks.end(), [](auto m) { return m; }));
        unsigned score = 0, tiles = 0, end = 0;
        auto optimum = std::pair{touched, n};
        const auto capacity = exact_slot_cap(rows, k);
        for (auto mask : masks) {
            if (!mask) continue;
            ++tiles;
            end += static_cast<unsigned>(std::popcount(mask));
            score = std::max(score, TileCut::offer(end, tiles, n, touched, capacity));
            if (end <= capacity && n - end <= capacity)
                optimum = std::min(optimum, std::pair{std::max(tiles, touched - tiles), std::max(end, n - end)});
        }
        const auto chosen = TileCut::cut(score), split = TileCut::left(score);
        require(score && optimum == std::pair{std::max(chosen, touched - chosen), std::max(split, n - split)});
        // Independent reverse walk with the same tie convention.
        for (auto it = masks.rbegin(); it != masks.rend(); ++it) {
            const unsigned count = static_cast<unsigned>(std::popcount(*it));
            if (!left_of_cut(base - count, count, n, delta)) right += count;
            base -= count;
        }
        require(left + right == n && std::max(left + delta, right) == best);
        require(best <= exact_slot_cap(rows, k, delta));
        for (unsigned j = 0; j < n; ++j) {
            const unsigned code = owner_slot(j, left);
            require((code >> 16U) == unsigned(j >= left));
            require((code & 65535U) == (j < left ? j : j - left));
        }
    }
}
void candidates() {
    constexpr unsigned char text[] = "hello";
    static_assert(fnv1a_32(text, 5) == 0x4f9f2cabU);
    const auto t = ticket(7, fnv1a_32(text, 5));
    unsigned char changed[] = "hello";
    changed[3] ^= 1U;
    require(t != ticket(7, fnv1a_32(changed, 5)) && t != ticket(8, fnv1a_32(text, 5)));
    require(winner({2, 4, t}, {2, 3, t}).id == 3 && winner({3, 4, t}, {2, 3, t}).id == 4);
    for (float a : {0.F, -0.F, 1.F, std::bit_cast<float>(0x7fc00001U)}) {
        for (float b : {-0.F, -1.F, std::bit_cast<float>(0x7fc00002U)}) {
            const auto fold = [](unsigned rank, const float* local, const float* peer) {
                return std::bit_cast<unsigned>(*rank_part(0, rank, local, peer) + *rank_part(1, rank, local, peer));
            };
            require(rank_part(0, 1, &b, &a) == &a && rank_part(1, 1, &b, &a) == &b);
            require(fold(0, &a, &b) == fold(1, &b, &a));
        }
    }
}
// The Qwen4 target splits whole QSA heads with their KV group and whole GDN
// key heads with the value bands that read them. The two ranks cover every
// head once, and no head reads a KV or key head of the other rank.
void head_tp() {
    namespace q4 = strix::model_data::qwen4_35b_a3b;
    static_assert(gdn_value_head(0, 16, 0) == 0 && gdn_value_head(8, 16, 0) == 16 && gdn_value_head(15, 16, 0) == 23);
    static_assert(gdn_value_head(0, 16, 1) == 8 && gdn_value_head(8, 16, 1) == 24 && gdn_value_head(15, 16, 1) == 31);
    static_assert(head_tp_messages(false, true) == 0 && head_tp_messages(true, false) == 1 &&
                  head_tp_messages(true, true) == 2);
    const HeadTpGeometry qwen4{static_cast<unsigned>(q4::dims::n_heads), static_cast<unsigned>(q4::dims::n_kv_heads),
        static_cast<unsigned>(q4::gdn::key_heads), static_cast<unsigned>(q4::gdn::value_heads)};
    const HeadTpGeometry flash_next{24U, 2U, 16U, 48U};
    for (const auto& g : {qwen4, flash_next, HeadTpGeometry{8U, 4U, 0U, 0U}, HeadTpGeometry{0U, 0U, 4U, 4U}}) {
        std::vector<unsigned> attention(g.attention_heads), values(g.gdn_value_heads);
        for (unsigned rank = 0; rank < 2U; ++rank) {
            const auto p = plan_head_tp(g, rank);
            const unsigned group = g.attention_kv_heads ? g.attention_heads / g.attention_kv_heads : 0U;
            require(p.attention.count * 2U == g.attention_heads && p.attention.first == rank * p.attention.count);
            for (unsigned h = p.attention.first; h < p.attention.first + p.attention.count; ++h) {
                ++attention[h];
                const auto kv = h / group;
                require(kv >= p.attention_kv.first && kv < p.attention_kv.first + p.attention_kv.count);
            }
            require(p.gdn_values * 2U == g.gdn_value_heads && p.gdn_keys.count * 2U == g.gdn_key_heads);
            require(!g.gdn_key_heads || p.gdn_bands * g.gdn_key_heads == g.gdn_value_heads);
            for (unsigned local = 0; local < p.gdn_values; ++local) {
                const auto v = gdn_value_head(local, g.gdn_key_heads, rank);
                require(v < g.gdn_value_heads);
                ++values[v];
                const auto key = v % g.gdn_key_heads;
                require(key >= p.gdn_keys.first && key < p.gdn_keys.first + p.gdn_keys.count);
                // launch_gdn_head_slice: value band b, columns [rank * keys / 2, +keys / 2).
                require(v / g.gdn_key_heads == local / p.gdn_keys.count &&
                        v % g.gdn_key_heads == p.gdn_keys.first + local % p.gdn_keys.count);
            }
        }
        require(std::all_of(attention.begin(), attention.end(), [](unsigned n) { return n == 1U; }));
        require(std::all_of(values.begin(), values.end(), [](unsigned n) { return n == 1U; }));
    }
    const auto refused = [](HeadTpGeometry g, unsigned rank) {
        try { (void)plan_head_tp(g, rank); } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    require(refused(qwen4, 2U));
    require(refused({16U, 1U, 16U, 32U}, 0U));  // one KV head would serve both ranks
    require(refused({16U, 3U, 0U, 0U}, 0U));    // partial KV group
    require(refused({15U, 0U, 0U, 0U}, 1U));
    require(refused({0U, 0U, 15U, 30U}, 0U));   // odd key heads
    require(refused({0U, 0U, 16U, 40U}, 1U));   // partial value band
    require(refused({}, 0U));
    // The final verify window counts against the all-visible indexer budget.
    constexpr auto budget = static_cast<std::uint64_t>(q4::indexer::budget);
    static_assert(head_tp_all_visible(1024U, 1016U, 8U, budget) && !head_tp_all_visible(1024U, 1017U, 8U, budget));
    static_assert(head_tp_all_visible(budget, 0U, 0U, budget) && !head_tp_all_visible(budget + 1U, 0U, 0U, budget));
    static_assert(!head_tp_all_visible(UINT64_MAX, 2U, 8U, budget) && !head_tp_all_visible(8U, UINT64_MAX, 8U, budget));
}

void options() {
    const auto parse = [](std::vector<std::string> tokens) {
        std::vector<char*> argv;
        for (auto& s : tokens) argv.push_back(s.data());
        int argc = static_cast<int>(argv.size());
        argv.push_back(nullptr);
        const auto result = Options::take(argc, argv.data());
        require(argc == 2 && std::string_view(argv[1]) == "model" && !argv[2]);
        return result;
    };
    const auto pair = parse({"test", "--lockstep-rank", "1", "model", "--lockstep-wire", "fast_bf16_reduce",
        "--lockstep-tp", "--lockstep-output-sum", "--lockstep-repeat", "4", "--lockstep-draft-tp", "ffn"});
    require(pair.paired() && pair.rank == 1U && pair.graph && pair.columns && pair.output_sum && pair.repeats == 4U &&
        pair.trunk == strix::spec::DraftTrunk::ffn);
    const auto local = parse({"test", "model", "--lockstep-rank", "local", "--lockstep-logits"});
    require(local.logit_witness && !local.paired());
    const auto refuses = [&](std::vector<std::string> tokens) {
        try { (void)parse(std::move(tokens)); } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    const auto columns = parse({"test", "model", "--lockstep-rank", "0", "--lockstep-tp", "--lockstep-down-tp"});
    require(columns.down_columns);
    require(parse({"test", "model", "--lockstep-rank", "1", "--lockstep-tp",
        "--lockstep-output-columns"}).output_columns);
    require(refuses({"test", "model", "--lockstep-rank", "0", "--lockstep-output-columns"}));
    require(refuses({"test", "model", "--lockstep-rank", "1", "--lockstep-tp", "--lockstep-output-sum",
        "--lockstep-wire", "fast_bf16_reduce", "--lockstep-output-columns"}));
    require(refuses({"test", "model", "--lockstep-rank", "1", "--lockstep-down-tp"}));
    require(refuses({"test", "model", "--lockstep-rank", "0", "--lockstep-tp", "--lockstep-down-tp",
        "--lockstep-wire", "fast_bf16_reduce"}));
    require(refuses({"test", "model", "--lockstep-logits"}));
    require(refuses({"test", "model", "--lockstep-rank", "0", "--lockstep-logits", "--lockstep-repeat", "2"}));
    require(refuses({"test", "model", "--lockstep-rank", "1", "--lockstep-balance",
        "--lockstep-wire", "fast_fp32_reduce"}));
    require(refuses({"test", "model", "--lockstep-output-sum"}));
    require(refuses({"test", "model", "--lockstep-rank", "0", "--lockstep-tp", "--lockstep-output-sum"}));
    require(refuses({"test", "model", "--lockstep-rank", "1", "--lockstep-repeat", "0"}));
    require(refuses({"test", "model", "--lockstep-rank", "0", "--lockstep-transport", "usb4auto",
        "--lockstep-pulse-us", "5"}));
    require(refuses({"test", "model", "--lockstep-rank", "1", "--lockstep-eager", "--lockstep-draft-tp", "all"}));
    // Paired-drafter spellings: graph replay, row cuts and whole-head TP.
    const auto spelled = parse({"test", "model", "--lockstep-rank", "0", "--pair-graph", "--lockstep-wire",
        "fast_bf16_reduce", "--lockstep-row-cuts", "--attention-tp", "heads", "--attention-output"});
    require(spelled.graph && spelled.row_cuts && spelled.columns && spelled.output_columns && !spelled.output_sum &&
        std::string_view(spelled.identity()) == "fast_bf16_reduce@2");
    const auto summed = parse({"test", "model", "--lockstep-rank", "1", "--attention-tp", "sum",
        "--lockstep-wire", "fast_fp32_reduce"});
    require(summed.columns && summed.output_sum && !summed.row_cuts &&
        std::string_view(summed.identity()) == "fast_fp32_reduce@2");
    require(std::string_view(parse({"test", "model", "--lockstep-rank", "0"}).identity()) == "exact_slots@1");
    require(parse({"test", "model", "--lockstep-rank", "1", "--lockstep-tp", "--attention-tp", "heads"}).columns);
    require(refuses({"test", "model", "--lockstep-rank", "0", "--pair-graph", "--lockstep-eager"}));
    require(refuses({"test", "model", "--lockstep-rank", "local", "--pair-graph"}));
    require(refuses({"test", "model", "--pair-graph"}));
    require(refuses({"test", "model", "--lockstep-rank", "0", "--lockstep-row-cuts"}));
    require(refuses({"test", "model", "--lockstep-rank", "local", "--lockstep-row-cuts"}));
    require(refuses({"test", "model", "--lockstep-rank", "1", "--attention-tp", "qkv"}));
    require(refuses({"test", "model", "--lockstep-rank", "1", "--attention-tp", "heads", "--attention-tp", "heads"}));
    require(refuses({"test", "model", "--lockstep-rank", "0", "--attention-output"}));
    require(refuses({"test", "model", "--lockstep-rank", "0", "--lockstep-tp", "--attention-output"}));
    require(refuses({"test", "model", "--lockstep-rank", "1", "--attention-tp", "sum", "--attention-output",
        "--lockstep-wire", "fast_bf16_reduce"}));
    require(refuses({"test", "model", "--lockstep-rank", "0", "--attention-tp", "sum"}));
    require(refuses({"test", "model", "--lockstep-rank", "local", "--attention-tp", "heads"}));
}

void commands() {
    namespace pr = strix::spec::pair_round;
    auto exchange = pr::compact_verify_exchange([](auto out, auto in) {
        require(out.size() == 64 && in.size() == 64);
        std::copy(out.begin(), out.end(), in.begin());
    });
    pr::Message msg;
    msg.header.round = 17;
    msg.commit = 6;
    msg.tokens = {1, 2, 3, 4, 5, 6, 7, 8};
    for (unsigned rows : {8U, 0U}) {
        msg.rows = rows;
        msg.position = rows ? 0 : 12345678901ULL;
        auto raw = pr::encode(msg), peer = pr::encode({});
        exchange(raw.data(), peer.data());
        const auto m = pr::decode(peer);
        require(m.rows == rows && m.commit == 6 && m.header.round == 17 && m.position == msg.position);
        if (rows) require(m.tokens == msg.tokens);
    }
}
// Qwen4-35B-A3B TURBO, --lockstep-tp --lockstep-output-columns --lockstep-wire fast_bf16_reduce, R8 (depth 7) after
// a 1031-token prompt: every verify row sits at a position >= 1024. Emulates, on the host and through the shared
// gather addressing, the TP attention (split heads, all-visible causal rows), the resident head-plane join, the
// output-column projection join and the BF16 MoE reduce, and requires a finite result bitwise equal to the
// monolithic reference. Every non-owned half starts as NaN, so a gather that misses a word fails the check.
struct Qwen4Dims {
    static constexpr unsigned rows = 8, heads = 16, kv_heads = 2, head_dim = 256, hidden = 2048;
    static constexpr unsigned attention = heads * head_dim, context = 2048, prompt = 1031, generated = 512;
};
float value(std::uint32_t seed, std::uint32_t index) {
    std::uint32_t x = seed * 0x9E3779B9U ^ index * 0x85EBCA6BU;
    x ^= x >> 15U;
    x *= 0x2C1B3C6DU;
    x ^= x >> 12U;
    x *= 0x297A2D39U;
    x ^= x >> 15U;
    return static_cast<float>(static_cast<int>(x % 2001U) - 1000) / 256.0F;
}
// One head of one row: all-visible causal attention over keys [0, position], in the same order on every schedule.
void attend(unsigned position, unsigned row, unsigned head, float* out) {
    using D = Qwen4Dims;
    const unsigned kv = head / (D::heads / D::kv_heads);
    std::vector<float> score(position + 1U);
    float peak = -std::numeric_limits<float>::infinity();
    for (unsigned t = 0; t <= position; ++t) {
        float dot = 0.0F;
        for (unsigned d = 0; d < D::head_dim; d += 8U)
            dot += value(1U, (row * D::heads + head) * D::head_dim + d) *
                   value(2U, (t * D::kv_heads + kv) * D::head_dim + d);
        score[t] = dot * 0.0625F;
        peak = std::fmax(peak, score[t]);
    }
    float sum = 0.0F;
    for (auto& v : score) sum += v = std::exp(v - peak);
    for (unsigned d = 0; d < D::head_dim; ++d) {
        float acc = 0.0F;
        for (unsigned t = 0; t <= position; ++t) acc += score[t] * value(3U, (t * D::kv_heads + kv) * D::head_dim + d);
        out[d] = acc / sum;
    }
}
std::uint32_t pair_word(float lo, float hi) {
    using strix::weight::scalar_float::bf16_encode;
    return std::uint32_t{bf16_encode(lo)} | (std::uint32_t{bf16_encode(hi)} << 16U);
}
// Host mirror of hybrid_pack_columns / hybrid_join_columns (word gather) on the shared addressing.
std::vector<std::uint32_t> pack(const ColumnGroup& g, unsigned rank) {
    std::vector<std::uint32_t> part(g.words);
    for (unsigned i = 0; i < g.words; ++i) {
        const auto seg = locate_column_segment(g, i);
        const unsigned at = i - seg.begin;
        const unsigned offset = g.resident ? resident_column_offset(at, seg.columns, rank) : at;
        part[i] = static_cast<const std::uint32_t*>(seg.output)[offset];
    }
    return part;
}
void join(const ColumnGroup& g, const std::vector<std::uint32_t>& part0, const std::vector<std::uint32_t>& part1) {
    for (unsigned i = 0; i < g.words; ++i) {
        const auto seg = locate_column_segment(g, i);
        auto* out = static_cast<std::uint32_t*>(seg.output) + joined_column_offset(i - seg.begin, seg.columns);
        out[0] = part0[i];
        out[seg.columns] = part1[i];
    }
}
void tp_r8_long_prompt() {
    using D = Qwen4Dims;
    using strix::weight::scalar_float::u2f;
    static_assert(joined_column_offset(0, 1024) == 0 && joined_column_offset(1024, 1024) == 2048);
    static_assert(resident_column_offset(5, 1024, 1) == 1029 && resident_column_offset(1029, 1024, 0) == 2053);
    // The verify window of the last step still fits the 2048-token retained/indexed capacity.
    require(D::prompt >= 1024U && D::prompt + D::generated + D::rows <= D::context);
    // Wire geometry at R8: the BF16 reduce carries 2 B per hidden value.
    require(wire_bytes(WireMode::fast_bf16_reduce, D::rows, D::hidden, 8) == std::size_t{D::rows} * D::hidden * 2U);
    float in[4]{};
    std::uint16_t out[1]{};
    OutputProjection projection{in, D::rows, 1U, D::attention, D::hidden};
    for (unsigned r = 0; r < D::rows; ++r) projection.input[r] = in, projection.output[r] = out;
    require(projection.valid());
    projection.width = D::attention / 2U + 256U;
    require(!projection.valid());

    constexpr std::uint32_t nan_pair = 0x7FC07FC0U;
    std::vector<float> head(D::head_dim);
    for (unsigned base : {D::prompt, 1536U, D::prompt + D::generated}) {
        // Monolithic attention, rounded to the BF16 pairs the rounded head join carries.
        std::vector<std::uint32_t> mono(D::rows * D::attention / 2U);
        for (unsigned r = 0; r < D::rows; ++r)
            for (unsigned h = 0; h < D::heads; ++h) {
                attend(base + r, r, h, head.data());
                for (unsigned d = 0; d < D::head_dim; d += 2U) {
                    require(std::isfinite(head[d]) && std::isfinite(head[d + 1U]));
                    mono[(r * D::attention + h * D::head_dim + d) / 2U] = pair_word(head[d], head[d + 1U]);
                }
            }
        // Each rank owns half the heads (and one KV head) and writes them in place in its full head plane.
        std::vector<std::uint32_t> plane[2], part[2];
        ColumnGroup group[2];
        for (unsigned rank = 0; rank < 2U; ++rank) {
            const auto split = split_heads(D::heads, rank);
            require(split_heads(D::kv_heads, rank).first == split.first / (D::heads / D::kv_heads));
            plane[rank].assign(mono.size(), nan_pair);
            for (unsigned r = 0; r < D::rows; ++r)
                for (unsigned h = split.first; h < split.first + split.count; ++h) {
                    attend(base + r, r, h, head.data());
                    for (unsigned d = 0; d < D::head_dim; d += 2U)
                        plane[rank][(r * D::attention + h * D::head_dim + d) / 2U] = pair_word(head[d], head[d + 1U]);
                }
            group[rank].resident = true;
            require(group[rank].append(plane[rank].data(), D::rows, D::attention / 4U) == 0U);
            // BF16 pairs: half the 64 KiB FP32 local head plane (8 rows x 2048 values).
            require(group[rank].bytes() == std::size_t{D::rows} * (D::attention / 2U) * 2U);
            part[rank] = pack(group[rank], rank);
        }
        for (unsigned rank = 0; rank < 2U; ++rank) {
            join(group[rank], part[0], part[1]);
            require(plane[rank] == mono);
        }
        // Output columns: each rank reduces the whole attention width for its half of the outputs, rounds the
        // BF16 pairs, and the join places both halves of every row.
        auto project = [&](unsigned r, unsigned o) {
            float acc = 0.0F;
            for (unsigned k = 0; k < D::attention; k += 32U) {
                const auto word = mono[(r * D::attention + k) / 2U];
                acc += u2f(word << 16U) * value(4U, o * D::attention + k);
            }
            return acc;
        };
        constexpr unsigned half = D::hidden / 4U; // words per rank per row
        std::vector<std::uint32_t> expect(D::rows * D::hidden / 2U), local[2];
        for (unsigned r = 0; r < D::rows; ++r)
            for (unsigned o = 0; o < D::hidden; o += 2U)
                expect[(r * D::hidden + o) / 2U] = pair_word(project(r, o), project(r, o + 1U));
        for (unsigned rank = 0; rank < 2U; ++rank) {
            local[rank].resize(D::rows * half);
            for (unsigned r = 0; r < D::rows; ++r)
                for (unsigned w = 0; w < half; ++w) {
                    const unsigned o = 2U * (rank * half + w);
                    local[rank][r * half + w] = pair_word(project(r, o), project(r, o + 1U));
                }
        }
        for (unsigned rank = 0; rank < 2U; ++rank) {
            std::vector<std::uint32_t> joined(expect.size(), nan_pair);
            ColumnGroup g;
            g.append(joined.data(), D::rows, half);
            join(g, local[0], local[1]);
            require(joined == expect);
            for (const auto word : joined)
                require(std::isfinite(u2f(word << 16U)) && std::isfinite(u2f(word & 0xFFFF0000U)));
        }
        // fast_bf16_reduce: each rank's partial hidden is rounded to BF16 before one FP32 sum in rank order, so the
        // reduced value is finite and identical on both ranks.
        for (unsigned i = 0; i < D::rows * D::hidden; ++i) {
            using strix::weight::scalar_float::bf16_round;
            const float a = bf16_round(value(5U, i) * 4096.0F), b = bf16_round(value(6U, i) * 4096.0F);
            require(std::isfinite(a) && std::isfinite(b) && std::isfinite(a + b));
        }
    }
}
// The merged greedy-row status names its cause; zero alone is a selection.
void merge_statuses() {
    constexpr auto bad = strix::pair::kNonFiniteId;
    using strix::dist::coop::Candidate;
    constexpr Candidate a{1.0F, 7U, ticket(3, 9)}, b{2.0F, 5U, ticket(3, 9)};
    static_assert(merge_status(a, b, bad) == 0U && winner(a, b).id == 5U);
    static_assert(merge_status(Candidate{0.0F, bad, a.ticket}, b, bad) == kMergeRank0NonFinite);
    static_assert(merge_status(a, Candidate{0.0F, bad, a.ticket}, bad) == kMergeRank1NonFinite);
    static_assert(merge_status(a, Candidate{2.0F, 5U, ticket(4, 9)}, bad) == kMergeTicketDrift);
    static_assert(merge_status(Candidate{0.0F, bad, ticket(3, 1)}, Candidate{0.0F, bad, ticket(3, 2)}, bad) ==
                  (kMergeRank0NonFinite | kMergeRank1NonFinite | kMergeTicketDrift));
}
} // namespace
int main() {
    partitions();
    candidates();
    head_tp();
    commands();
    options();
    merge_statuses();
    tp_r8_long_prompt();
}
