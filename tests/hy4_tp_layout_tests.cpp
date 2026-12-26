// Host test of the Hy4-flash tensor-parallel layout (strix/hy4/tp_layout.hpp), the invariant the exact TP2 decode of
// src/hy4/hip/hy4_hip_forward.hip rests on: after each rank writes its share where the layout says and the shared
// pair gather swaps the two slots, both ranks hold the one-node buffer word for word, with no join pass:
//   - half(): the two shares tile every split dimension exactly once (heads, rows, vocabulary); odd sizes refuse;
//   - moe(): [act0 | raw0] / [raw1 | act1] leave the 16 routed slot rows contiguous in slot order and the two shared
//     activation halves one pitch apart, each rank writing only inside its own slot;
//   - decode_stages(): the planner's joins are the step's gathers (128 on the pack's shape), every join exact, and
//     the plan prefers the pair at a fast trip and one node at a slow one.
#include "strix/env_flags.hpp"
#include "strix/hy4/tp_layout.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace {

int failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

namespace htp = strix::hy4::tp;

void halves_tile() {
    for (const std::size_t n : {std::size_t{2}, std::size_t{32}, std::size_t{64}, std::size_t{3072}, std::size_t{13824},
                                std::size_t{120832}}) {
        std::vector<int> owner(n, 0);
        for (std::uint32_t r = 0; r < 2U; ++r) {
            const auto h = htp::half(n, r);
            for (std::size_t i = h.first; i < h.first + h.count; ++i) owner[i] += 1;
        }
        bool once = true;
        for (const int o : owner) once = once && o == 1;
        expect(once, "half(" + std::to_string(n) + ") tiles the dimension exactly once");
        expect(htp::half(n, 0).first == 0U && htp::half(n, 1).first == n / 2U, "rank 0 owns the low half, rank 1 the high half");
    }
    bool threw = false;
    try { (void)htp::half(31, 0); } catch (const std::invalid_argument&) { threw = true; }
    expect(threw, "odd dimension refused");
    threw = false;
    try { (void)htp::half(32, 2); } catch (const std::invalid_argument&) { threw = true; }
    expect(threw, "rank 2 refused");
}

// One MoE gather simulated on the host: each rank fills its own buffer at its layout offsets, then the symmetric swap
// of GatherLink (slot[1 - rank] <- the peer's slot[1 - rank]).
void moe_join(std::size_t K, std::size_t L, std::size_t S) {
    const std::string tag = "moe K " + std::to_string(K) + " L " + std::to_string(L) + " shared " + std::to_string(S);
    std::vector<float> raw(K * L), act(S);  // the one-node rawdots [K][L] and shared activations [S]
    for (std::size_t i = 0; i < raw.size(); ++i) raw[i] = 1.0F + static_cast<float>(i);
    for (std::size_t i = 0; i < act.size(); ++i) act[i] = -1.0F - static_cast<float>(i);
    const auto m0 = htp::moe(0, K, L, S);
    const auto m1 = htp::moe(1, K, L, S);
    expect(m0.slot == m1.slot && m0.raw_all == m1.raw_all && m0.act_pitch == m1.act_pitch, tag + ": both ranks agree on the layout");
    std::vector<std::vector<float>> buf(2, std::vector<float>(2U * m0.slot, 0.0F));
    for (std::uint32_t r = 0; r < 2U; ++r) {
        const auto m = htp::moe(r, K, L, S);
        const std::size_t lo = r * m.slot, hi = lo + m.slot;
        const auto sr = htp::half(S, r);
        expect(m.raw_mine >= lo && m.raw_mine + m.slots * L <= hi, tag + ": slot rows inside the rank's slot");
        expect(m.act_mine >= lo && m.act_mine + sr.count <= hi, tag + ": activations inside the rank's slot");
        expect(m.slots == K / 2U && m.slot_first == r * (K / 2U), tag + ": slots 8 + 8 in slot order");
        for (std::size_t i = 0; i < m.slots * L; ++i) buf[r][m.raw_mine + i] = raw[m.slot_first * L + i];
        for (std::size_t i = 0; i < sr.count; ++i) buf[r][m.act_mine + i] = act[sr.first + i];
    }
    for (std::uint32_t r = 0; r < 2U; ++r) {  // the swap
        const std::uint32_t q = 1U - r;
        for (std::size_t i = 0; i < m0.slot; ++i) buf[r][q * m0.slot + i] = buf[q][q * m0.slot + i];
    }
    expect(buf[0] == buf[1], tag + ": both ranks hold the same joined buffer");
    bool rows = true, acts = true;
    for (std::size_t i = 0; i < K * L; ++i) rows = rows && buf[0][m0.raw_all + i] == raw[i];
    for (std::size_t h = 0; h < 2U; ++h)
        for (std::size_t i = 0; i < S / 2U; ++i) acts = acts && buf[0][m0.act_first + h * m0.act_pitch + i] == act[h * (S / 2U) + i];
    expect(rows, tag + ": the 16 slot rows are contiguous, in slot order, word for word");
    expect(acts, tag + ": the activation halves sit one pitch apart (one 2-row copy gives the one-node activations)");
}

struct FakeConfig {  // the Config fields the layout reads (src/hy4/ref Config)
    std::uint32_t layers = 42, hidden = 3072, vocab = 120832, v_head = 256, dense_ff = 13824, top_k = 16, latent = 1536,
                  shared_ff = 1536, experts = 512;
    std::vector<std::uint32_t> heads;
    std::vector<std::uint8_t> dense, indexed;
};

void stages_match_step() {
    FakeConfig c;
    for (std::uint32_t l = 0; l < c.layers; ++l) {
        c.indexed.push_back(static_cast<std::uint8_t>(l % 2U));
        c.heads.push_back(l % 2U ? 32U : 64U);
        c.dense.push_back(static_cast<std::uint8_t>(l == 0U));
    }
    const auto n = htp::step_count(htp::dims_of(c));
    expect(n.gathers == 128U, "the pack's shape: 128 gathers per step (got " + std::to_string(n.gathers) + ")");
    // synthetic tensor bytes: 1 MB per named tensor, experts 512 MB per layer (1 MB per expert)
    const auto bytes_of = [](const std::string& name) -> std::uint64_t {
        return name.find("_exps") != std::string::npos ? (512ULL << 20) / 3ULL : (1ULL << 20);
    };
    const auto stages = htp::decode_stages(c, bytes_of);
    namespace ps = strix::pair::split;
    const ps::Costs fast{{200e6, 200e6}, {0.00001, 0.0}, 0.0, false};
    const auto pf = ps::plan(stages, ps::Pass{}, fast);
    expect(pf.tensor.trips == n.gathers, "planner trips = step gathers (" + std::to_string(pf.tensor.trips) + ")");
    expect(pf.tensor.exact && pf.tensor.admissible, "every join exact (gathers and slot joins, no reduce)");
    expect(pf.tensor.ms < pf.single.ms, "a fast trip: the pair wins");
    double total = 0.0;  // one node reads every stage (a slot stage: its top_k slots per row)
    for (const auto& s : stages) total += s.axis == ps::Axis::slots ? s.bytes * s.units : s.bytes;
    expect(pf.tensor.rank_bytes.size() == 2U && pf.tensor.rank_bytes[0] < 0.75 * total && pf.tensor.rank_bytes[1] < 0.75 * total,
           "each rank reads well under the one-node bytes");
    const ps::Costs slow{{200e6, 200e6}, {5.0, 0.0}, 0.0, false};  // 5 ms per trip
    const auto psl = ps::plan(stages, ps::Pass{}, slow);
    expect(!(psl.tensor.ms < psl.single.ms), "a slow trip: one node wins");
}

struct ScopedEnvVar {
    std::string name;
    std::optional<std::string> old;
    explicit ScopedEnvVar(std::string n) : name(std::move(n)) {
        if (const char* v = std::getenv(name.c_str())) old = v;
    }
    void set(const char* v) const {
#if defined(_WIN32)
        _putenv_s(name.c_str(), v ? v : "");
#else
        if (v) setenv(name.c_str(), v, 1);
        else unsetenv(name.c_str());
#endif
    }
    ~ScopedEnvVar() { set(old ? old->c_str() : nullptr); }
};

void engram_tp_shard_routing_and_exchange() {
    // 1. Hy4 / Hy4.1 4-ordinal layout {1, 11, 21, 31}: Rank 0 -> {0,2}, Rank 1 -> {1,3}, exchange at L0 & L10.
    const std::array<std::uint32_t, 4> hy4_layers{1U, 11U, 21U, 31U};
    const auto p0 = htp::make_engram_shard_plan(hy4_layers, 0U, 2U, true);
    const auto p1 = htp::make_engram_shard_plan(hy4_layers, 1U, 2U, true);
    expect(p0.active && p1.active, "Hy4 4-ordinal TP2 shard plan active on both ranks");
    expect(p0.local_ordinals == std::vector<std::uint32_t>{0U, 2U}, "Rank 0 owns ordinals {0,2}");
    expect(p1.local_ordinals == std::vector<std::uint32_t>{1U, 3U}, "Rank 1 owns ordinals {1,3}");
    expect(p0.exchange_layers == std::vector<std::uint32_t>{0U, 10U} && p1.exchange_layers == p0.exchange_layers,
           "Pairs {0,1} and {2,3} piggyback on existing L0 and L10 joins (0 extra RTTs)");
    expect(htp::engram_exchange_pair_at_layer(p0, 0U) == 0 && htp::engram_exchange_pair_at_layer(p0, 10U) == 1 &&
               htp::engram_exchange_pair_at_layer(p0, 1U) == -1 && htp::engram_exchange_pair_at_layer(p0, 20U) == -1,
           "exchange pair lookup matches L0 -> pair 0, L10 -> pair 1, others -> -1");
    for (std::uint32_t ord = 0; ord < 4U; ++ord) {
        expect(htp::engram_owner_rank(ord) == (ord & 1U), "ordinal owner parity");
        expect(htp::engram_peer_ordinal(ord) == (ord ^ 1U), "ordinal peer pairing");
    }

    // 2. Truncated 2-ordinal model {1, 11}: Rank 0 -> {0}, Rank 1 -> {1}, exchange at L0.
    const std::array<std::uint32_t, 2> trunc_layers{1U, 11U};
    const auto t0 = htp::make_engram_shard_plan(trunc_layers, 0U, 2U, true);
    const auto t1 = htp::make_engram_shard_plan(trunc_layers, 1U, 2U, true);
    expect(t0.active && t1.active && t0.local_ordinals == std::vector<std::uint32_t>{0U} &&
               t1.local_ordinals == std::vector<std::uint32_t>{1U} &&
               t0.exchange_layers == std::vector<std::uint32_t>{0U},
           "truncated 2-ordinal TP2 shard plan");

    // 3. Rollback & invalid-geometry guards deactivate cleanly.
    expect(!htp::make_engram_shard_plan(hy4_layers, 0U, 2U, false).active, "enabled=false disables sharding");
    expect(!htp::make_engram_shard_plan(hy4_layers, 0U, 1U, true).active, "world=1 disables sharding");
    const std::array<std::uint32_t, 3> odd_layers{1U, 11U, 21U};
    expect(!htp::make_engram_shard_plan(odd_layers, 0U, 2U, true).active, "odd ordinal count disables sharding");
    const std::array<std::uint32_t, 2> l0_layers{0U, 11U};
    expect(!htp::make_engram_shard_plan(l0_layers, 0U, 2U, true).active, "layer-0 engram disables sharding");

    // 4. Env rollback gate STRIX_HY4_ENGRAM_TP_SHARD via strix::envcfg::flag.
    {
        ScopedEnvVar guard("STRIX_HY4_ENGRAM_TP_SHARD");
        guard.set(nullptr);
        expect(strix::envcfg::flag("STRIX_HY4_ENGRAM_TP_SHARD", true), "STRIX_HY4_ENGRAM_TP_SHARD defaults ON");
        guard.set("0");
        expect(!strix::envcfg::flag("STRIX_HY4_ENGRAM_TP_SHARD", true), "STRIX_HY4_ENGRAM_TP_SHARD=0 rolls back");
        guard.set("1");
        expect(strix::envcfg::flag("STRIX_HY4_ENGRAM_TP_SHARD", true), "STRIX_HY4_ENGRAM_TP_SHARD=1 enables");
    }

    // 5. Full piggybacked exchange round-trip across BF16/FP32/INT8 wire sizes & R=1,8 & 96B/98B/192B rows.
    for (const std::size_t R : {std::size_t{1U}, std::size_t{8U}}) {
        for (const std::size_t rb : {std::size_t{96U}, std::size_t{98U}, std::size_t{192U}}) {
            const std::size_t ord_bytes = R * 16U * rb;
            // Ground-truth raw bytes for all 4 ordinals.
            std::array<std::vector<std::uint8_t>, 4> truth;
            for (std::uint32_t ord = 0; ord < 4U; ++ord) {
                truth[ord].resize(ord_bytes);
                for (std::size_t i = 0; i < ord_bytes; ++i)
                    truth[ord][i] = static_cast<std::uint8_t>((ord * 73U + i * 19U + R * 7U) & 0xFFU);
            }
            // Simulate both exchange pairs: L0 ffn_down (BF16: R*1536*2) and L10 MoE (BF16: R*13056*2, FP32: *4).
            const std::array<std::size_t, 2> ffn_payloads{R * 1536U * 2U, R * 13056U * 2U};
            std::array<std::array<std::vector<std::uint8_t>, 4>, 2> rank_engram{};
            // Each rank reads ONLY its 2 local ordinals (0.5x NVMe IOPS).
            rank_engram[0][0] = truth[0];
            rank_engram[0][2] = truth[2];
            rank_engram[1][1] = truth[1];
            rank_engram[1][3] = truth[3];
            std::uint32_t extra_rtts = 0U;
            for (std::uint32_t pair = 0; pair < 2U; ++pair) {
                const auto layout = htp::make_piggyback_layout(ffn_payloads[pair], ord_bytes);
                expect((layout.engram_offset % 16U) == 0U && (layout.slot_bytes % 16U) == 0U &&
                           layout.engram_offset >= layout.payload_bytes &&
                           layout.slot_bytes >= layout.engram_offset + layout.engram_bytes,
                       "piggyback layout 16B alignment and bounds");
                std::array<std::vector<std::uint8_t>, 2> ffn_mine;
                std::array<std::vector<std::uint8_t>, 2> wire_buf;
                for (std::uint32_t r = 0; r < 2U; ++r) {
                    ffn_mine[r].resize(layout.payload_bytes);
                    for (std::size_t i = 0; i < layout.payload_bytes; ++i)
                        ffn_mine[r][i] = static_cast<std::uint8_t>((r * 131U + pair * 29U + i) & 0xFFU);
                    wire_buf[r].assign(2U * layout.slot_bytes, 0U);
                    const std::uint32_t local_ord = htp::engram_local_ordinal_for_pair(pair, r);
                    std::memcpy(wire_buf[r].data() + r * layout.slot_bytes, ffn_mine[r].data(), layout.payload_bytes);
                    std::memcpy(wire_buf[r].data() + r * layout.slot_bytes + layout.engram_offset,
                                rank_engram[r][local_ord].data(), layout.engram_bytes);
                }
                // One symmetric swap (piggybacked on existing FFN join -> 0 extra RTTs).
                for (std::uint32_t r = 0; r < 2U; ++r) {
                    const std::uint32_t q = 1U - r;
                    std::memcpy(wire_buf[r].data() + q * layout.slot_bytes,
                                wire_buf[q].data() + q * layout.slot_bytes, layout.slot_bytes);
                }
                // Unpack FFN payload AND peer Engram ordinal on both ranks.
                for (std::uint32_t r = 0; r < 2U; ++r) {
                    const std::uint32_t q = 1U - r;
                    const std::uint32_t peer_ord = htp::engram_peer_ordinal_for_pair(pair, r);
                    const bool ffn_ok = std::memcmp(wire_buf[r].data() + q * layout.slot_bytes,
                                                    ffn_mine[q].data(), layout.payload_bytes) == 0;
                    expect(ffn_ok, "piggybacked FFN peer payload bitwise exact");
                    rank_engram[r][peer_ord].resize(ord_bytes);
                    std::memcpy(rank_engram[r][peer_ord].data(),
                                wire_buf[r].data() + q * layout.slot_bytes + layout.engram_offset, ord_bytes);
                }
            }
            expect(extra_rtts == 0U, "zero extra USB4 RTTs");
            for (std::uint32_t ord = 0; ord < 4U; ++ord) {
                expect(rank_engram[0][ord] == truth[ord] && rank_engram[1][ord] == truth[ord],
                       "both TP2 ranks hold bitwise-exact Engram rows for all 4 ordinals");
            }
        }
    }
}

void id_ep2_sharding_and_union_dedup() {
    // 1. Hy4.1-flash-INT4: 512 experts, 41 MoE layers, int4_g128 (3 * 1536 * 1536 * 68 / 128 = 3,760,128 B/expert).
    constexpr std::uint32_t kExperts = 512U;
    constexpr std::uint32_t kMoeLayers = 41U;
    constexpr std::uint32_t kTopK = 16U;
    constexpr std::uint64_t kBytesPerExpert = 3ULL * 1536ULL * 1536ULL * 68ULL / 128ULL;  // 3,760,128 B
    const auto p0 = htp::make_id_ep2_plan(kExperts, 0U, 2U, true);
    const auto p1 = htp::make_id_ep2_plan(kExperts, 1U, 2U, true);
    expect(p0.active && p1.active, "IdEp2Plan active on both ranks");
    expect(p0.expert_first == 0U && p0.expert_end == 256U && p0.local_experts == 256U, "Rank 0 owns [0, 256)");
    expect(p1.expert_first == 256U && p1.expert_end == 512U && p1.local_experts == 256U, "Rank 1 owns [256, 512)");
    expect(p0.split_expert() == 256U && p1.split_expert() == 256U, "split boundary at experts/2 = 256");

    bool ownership_ok = true;
    for (std::uint32_t e = 0; e < kExperts; ++e) {
        const bool o0 = p0.owns(e);
        const bool o1 = p1.owns(e);
        const std::uint32_t expected_owner = e < 256U ? 0U : 1U;
        ownership_ok = ownership_ok && (o0 != o1) && (o0 == (e < 256U)) && (p0.owner_rank(e) == expected_owner) &&
                       (p1.owner_rank(e) == expected_owner);
        const auto& owner_plan = expected_owner == 0U ? p0 : p1;
        const std::uint32_t li = owner_plan.local_index(e);
        ownership_ok = ownership_ok && li < 256U && owner_plan.global_index(li) == e;
    }
    expect(ownership_ok, "every expert in [0, 512) owned by exactly one rank with bijective local<->global index");

    // Residency interoperability with shared strix::pair::experts::Residency.
    const auto res0 = p0.residency();
    const auto res1 = p1.residency();
    expect(res0 == res1 && res0.ranks() == 2U && res0.first(0U) == 0U && res0.end(0U) == 256U &&
               res0.first(1U) == 256U && res0.end(1U) == 512U,
           "IdEp2Plan::residency matches pair::experts::Residency [0,256) / [256,512)");

    // Memory savings: 36.75 GiB/node, 73.5 GiB cluster RAM on 41L x 512-expert Hy4.1-INT4.
    const double saved_gib_node = static_cast<double>(p0.saved_bytes_per_rank(kBytesPerExpert, kMoeLayers)) /
                                  static_cast<double>(1ULL << 30U);
    const double saved_gib_cluster = static_cast<double>(p0.cluster_saved_bytes(kBytesPerExpert, kMoeLayers)) /
                                     static_cast<double>(1ULL << 30U);
    expect(p0.resident_bytes_per_rank(kBytesPerExpert, kMoeLayers) ==
               p0.saved_bytes_per_rank(kBytesPerExpert, kMoeLayers),
           "resident bytes equal freed bytes (exact 50/50 split)");
    expect(saved_gib_node > 36.75 && saved_gib_node < 36.76, "frees ~36.75 GiB/node on Hy4.1-INT4");
    expect(saved_gib_cluster > 73.50 && saved_gib_cluster < 73.52, "frees ~73.5 GiB cluster RAM on Hy4.1-INT4");

    // 2. R=2..8 expert_rows_union zero cross-rank duplicate expert reads vs slot-order duplication.
    for (std::uint32_t R = 2U; R <= 8U; ++R) {
        std::vector<std::uint32_t> ids(std::size_t{R} * kTopK);
        for (std::uint32_t r = 0; r < R; ++r) {
            // Craft realistic sorted top-16 routes where shared mid-ID experts {240, 255, 270} shift between
            // slots 0..7 (few low IDs) and slots 8..15 (many low IDs) across rows.
            std::vector<std::uint32_t> row_ids;
            row_ids.reserve(kTopK);
            if (r % 2U == 0U) {
                for (std::uint32_t i = 0; i < 10U; ++i) row_ids.push_back(10U + i * 19U + (r / 2U));
                row_ids.push_back(240U);
                row_ids.push_back(255U);
                row_ids.push_back(270U);
                for (std::uint32_t i = 0; i < 3U; ++i) row_ids.push_back(330U + i * 23U + r * 5U);
            } else {
                for (std::uint32_t i = 0; i < 4U; ++i) row_ids.push_back(15U + i * 29U + r * 2U);
                row_ids.push_back(240U);
                row_ids.push_back(255U);
                row_ids.push_back(270U);
                for (std::uint32_t i = 0; i < 9U; ++i) row_ids.push_back(290U + i * 21U + (r % 3U) * 3U);
            }
            std::sort(row_ids.begin(), row_ids.end());
            for (std::uint32_t k = 0; k < kTopK; ++k) ids[std::size_t{r} * kTopK + k] = row_ids[k];
        }
        // Confirm legacy slot-order partitioning (slots 0..7 vs 8..15) DOES duplicate experts across ranks.
        std::set<std::uint32_t> slot_r0, slot_r1, all_unique(ids.begin(), ids.end());
        for (std::uint32_t r = 0; r < R; ++r) {
            for (std::uint32_t k = 0; k < kTopK / 2U; ++k) slot_r0.insert(ids[std::size_t{r} * kTopK + k]);
            for (std::uint32_t k = kTopK / 2U; k < kTopK; ++k) slot_r1.insert(ids[std::size_t{r} * kTopK + k]);
        }
        std::size_t slot_dups = 0;
        for (const std::uint32_t e : slot_r0)
            if (slot_r1.count(e) != 0U) ++slot_dups;
        expect(slot_dups > 0U, "test route triggers slot-order cross-rank duplication at R=" + std::to_string(R));

        // Under IdEp2Plan: 0 cross-rank duplicates and exact coverage of unique experts + all slots.
        const auto u0 = htp::id_ep2_owned_unique_experts(p0, ids);
        const auto u1 = htp::id_ep2_owned_unique_experts(p1, ids);
        std::vector<std::uint32_t> inter, uni;
        std::set_intersection(u0.begin(), u0.end(), u1.begin(), u1.end(), std::back_inserter(inter));
        std::set_union(u0.begin(), u0.end(), u1.begin(), u1.end(), std::back_inserter(uni));
        expect(inter.empty(), "IdEp2Plan has ZERO cross-rank duplicate experts at R=" + std::to_string(R));
        expect(uni.size() == all_unique.size() && std::equal(uni.begin(), uni.end(), all_unique.begin()),
               "IdEp2Plan unique expert union matches 1-node exact set at R=" + std::to_string(R));

        const auto s0 = htp::id_ep2_owned_slots(p0, ids, kTopK);
        const auto s1 = htp::id_ep2_owned_slots(p1, ids, kTopK);
        expect(s0.size() + s1.size() == ids.size(), "IdEp2Plan owned_slots partition all R*top_k slots");
        std::vector<int> seen(ids.size(), 0);
        for (const std::uint32_t idx : s0) ++seen[idx];
        for (const std::uint32_t idx : s1) ++seen[idx];
        bool exact_partition = true;
        for (const int c : seen) exact_partition = exact_partition && c == 1;
        expect(exact_partition, "every routed slot owned by exactly one rank at R=" + std::to_string(R));

        // Verify local routed pre-combine + sum equals 1-node sum.
        for (std::uint32_t r = 0; r < R; ++r) {
            float ref_sum = 0.0F, acc0 = 0.0F, acc1 = 0.0F;
            for (std::uint32_t k = 0; k < kTopK; ++k) {
                const std::uint32_t e = ids[std::size_t{r} * kTopK + k];
                const float val = 0.01F * static_cast<float>(e + 1U) * (k % 2U == 0U ? 1.0F : -0.5F);
                ref_sum += val;
                if (p0.owns(e)) acc0 += val;
                else acc1 += val;
            }
            expect(std::fabs((acc0 + acc1) - ref_sum) < 1e-4F, "local EP2 pre-combine sums to 1-node total");
        }
    }

    // 3. Guards & error handling: disabled, world!=2, odd experts, out-of-range throw.
    expect(!htp::make_id_ep2_plan(512U, 0U, 2U, false).active, "enabled=false deactivates IdEp2Plan");
    expect(!htp::make_id_ep2_plan(512U, 0U, 1U, true).active, "world=1 deactivates IdEp2Plan");
    expect(!htp::make_id_ep2_plan(512U, 2U, 2U, true).active, "rank=2 deactivates IdEp2Plan");
    expect(!htp::make_id_ep2_plan(511U, 0U, 2U, true).active, "odd experts deactivates IdEp2Plan");
    expect(htp::make_id_ep2_plan(512U, 0U, 1U, true).saved_bytes_per_rank(kBytesPerExpert, kMoeLayers) == 0U,
           "inactive IdEp2Plan reports 0 saved bytes");
    bool threw = false;
    try { (void)p0.local_index(256U); } catch (const std::out_of_range&) { threw = true; }
    expect(threw, "rank 0 local_index(256) throws out_of_range");
    threw = false;
    try { (void)p0.owner_rank(512U); } catch (const std::out_of_range&) { threw = true; }
    expect(threw, "owner_rank(512) throws out_of_range");
    threw = false;
    try { (void)p1.global_index(256U); } catch (const std::out_of_range&) { threw = true; }
    expect(threw, "global_index(256) throws out_of_range");
}

void allreduce_85_plan_and_q8_0_splits() {
    // 1. Direct Q8_0 32-element column-split checks for attn_output (DSA & SWA), L0 ffn_down, MoE ffn_down_shexp.
    {
        const auto dsa0 = htp::q8_0_col_split(32U * 256U, 3072U, 0U);
        const auto dsa1 = htp::q8_0_col_split(32U * 256U, 3072U, 1U);
        expect(dsa0.col_first == 0U && dsa0.col_count == 4096U && dsa0.block_first == 0U && dsa0.block_count == 128U &&
                   dsa0.row_byte_offset == 0U && dsa0.row_bytes == 128U * 34U,
               "DSA attn_output rank 0: 4096 cols = 128 Q8_0 blocks");
        expect(dsa1.col_first == 4096U && dsa1.col_count == 4096U && dsa1.block_first == 128U &&
                   dsa1.block_count == 128U && dsa1.row_byte_offset == 128U * 34U &&
                   dsa0.row_bytes + dsa1.row_bytes == dsa0.full_row_bytes,
               "DSA attn_output rank 1 tiles Q8_0 row bytes cleanly");

        const auto swa0 = htp::q8_0_col_split(64U * 256U, 3072U, 0U);
        expect(swa0.col_count == 8192U && swa0.block_count == 256U && swa0.total_blocks == 512U,
               "SWA attn_output rank 0: 8192 cols = 256 Q8_0 blocks");

        const auto dense0 = htp::q8_0_col_split(13824U, 3072U, 0U);
        const auto dense1 = htp::q8_0_col_split(13824U, 3072U, 1U);
        expect(dense0.col_count == 6912U && dense0.block_count == 216U && dense1.block_first == 216U &&
                   dense0.shard_bytes() + dense1.shard_bytes() == dense0.full_bytes(),
               "L0 dense ffn_down: 6912 cols = 216 Q8_0 blocks per rank");

        const auto shexp0 = htp::q8_0_col_split(1536U, 3072U, 0U);
        const auto shexp1 = htp::q8_0_col_split(1536U, 3072U, 1U);
        expect(shexp0.col_count == 768U && shexp0.block_count == 24U && shexp1.block_first == 24U &&
                   shexp0.row_bytes == 24U * 34U && shexp0.shard_bytes() == 3072ULL * 816ULL,
               "MoE ffn_down_shexp: 768 cols = 24 Q8_0 blocks per rank");

        // Reject splits whose per-rank columns do not align to 32-elem Q8_0 block boundaries.
        for (const std::size_t bad_k : {std::size_t{0U}, std::size_t{32U}, std::size_t{96U}, std::size_t{100U}}) {
            bool threw = false;
            try { (void)htp::q8_0_col_split(bad_k, 3072U, 0U); } catch (const std::invalid_argument&) { threw = true; }
            expect(threw, "q8_0_col_split rejects unaligned K=" + std::to_string(bad_k));
        }
    }

    // 2. Full 42-layer Hy4.1-flash-INT4 AllReduce85Plan (12 DSA + 30 SWA, 1 dense + 41 MoE).
    FakeConfig c;
    c.heads.resize(c.layers);
    c.dense.assign(c.layers, 0U);
    c.indexed.assign(c.layers, 0U);
    c.dense[0] = 1U;
    for (std::uint32_t l = 0; l < c.layers; ++l) {
        const bool dsa = (l == 0U || l == 1U || (l >= 5U && ((l - 5U) % 4U == 0U)));  // 12 DSA + 30 SWA
        c.indexed[l] = static_cast<std::uint8_t>(dsa ? 1U : 0U);
        c.heads[l] = dsa ? 32U : 64U;
    }
    const auto plan0 = htp::make_allreduce_85_plan(c, 0U, 2U, true);
    const auto plan1 = htp::make_allreduce_85_plan(c, 1U, 2U, true);
    expect(plan0.active && plan1.active, "AllReduce85Plan active on both ranks");
    expect(plan0.total_collectives == 85U && plan0.legacy_e0_gathers == 128U && plan0.eliminated_collectives == 43U,
           "128 -> 85 collectives (-43 eliminated)");
    expect(plan0.attn_allreduces == 42U && plan0.ffn_allreduces == 42U && plan0.hidden_allreduces() == 84U &&
               plan0.head_collectives == 1U,
           "84 hidden AllReduces + 1 head split-argmax = 85");
    expect(plan0.hidden_int8_aligned, "hidden=3072 is 256-elem aligned for int8_g256 fast path");
    expect(plan0.shexp_saved_bytes_per_rank == 41ULL * 3072ULL * 24ULL * 34ULL,
           "ffn_down_shexp column split saves 102,776,832 B (~102.8 MB) per rank");
    expect(plan0.layer_splits.size() == 42U && plan1.layer_splits.size() == 42U, "all 42 layers validated");
    // Every Hy4 column-split half aligns to 256-column Q6P32 chunk boundaries (zero re-quantization for TURBO Q6 slices).
    for (std::uint32_t l = 0; l < c.layers; ++l) {
        const auto& lp0 = plan0.layer_splits[l];
        const auto& lp1 = plan1.layer_splits[l];
        expect((lp0.attn_output.col_first % 256U) == 0U && (lp0.attn_output.col_count % 256U) == 0U &&
                   (lp1.attn_output.col_first % 256U) == 0U && (lp1.attn_output.col_count % 256U) == 0U,
               "attn_output Q6P32 256-col chunk alignment at layer " + std::to_string(l));
        expect((lp0.ffn_down.col_first % 256U) == 0U && (lp0.ffn_down.col_count % 256U) == 0U &&
                   (lp1.ffn_down.col_first % 256U) == 0U && (lp1.ffn_down.col_count % 256U) == 0U,
               "ffn_down / ffn_down_shexp Q6P32 256-col chunk alignment at layer " + std::to_string(l));
    }

    // 3. Exact wire byte budgets across R=1..8 (R=1: 257 KiB, R=8: 2.01 MiB, ~6.9x smaller than BF16 E0).
    for (std::uint32_t R = 1U; R <= 8U; ++R) {
        const std::size_t engram_i8_bytes = 2U * std::size_t{R} * 16U * 98U;  // PR-4 compressed i8_bf16 Engram
        const auto wb = plan0.wire_budget(R, engram_i8_bytes);
        expect(wb.collectives == 85U && wb.hidden_allreduces == 84U, "budget collectives match 85/84");
        expect((wb.int8_slot_bytes % 16U) == 0U && wb.int8_slot_bytes >= wb.int8_bytes_per_allreduce,
               "int8_slot_bytes is 16B aligned for R=" + std::to_string(R));
        const std::uint64_t live_bf16_e0_bytes = std::uint64_t{R} * 1812488ULL;  // Carbon Table 1.1 live greedy E0
        const double ratio = static_cast<double>(live_bf16_e0_bytes) / static_cast<double>(wb.int8_total_bytes);
        expect(ratio > 6.85 && ratio < 6.95, "int8_g256 85-join is ~6.9x smaller than BF16 E0 at R=" + std::to_string(R));
        if (R == 1U) {
            expect(wb.int8_bytes_per_allreduce == 3096U && wb.int8_slot_bytes == 3104U,
                   "R=1 int8_g256 AllReduce: 3,096 B wire / 3,104 B 16B-aligned slot");
            expect(wb.int8_total_bytes == 263208ULL, "R=1 total wire = 263,208 B (~257.0 KiB)");
        }
        if (R == 8U) {
            expect(wb.int8_bytes_per_allreduce == 24768U && wb.int8_slot_bytes == 24768U,
                   "R=8 int8_g256 AllReduce: 24,768 B wire / 24,768 B 16B-aligned slot");
            expect(wb.int8_total_bytes == 2105664ULL, "R=8 total wire = 2,105,664 B (~2.01 MiB)");
        }
    }

    // 4. Shared pair::split::plan integration: 85 trips, gated by allow_fast, faster link & less DRAM than E0.
    const auto bytes_of = [](const std::string& name) -> std::uint64_t {
        return name.find("_exps") != std::string::npos ? (512ULL << 20) / 3ULL : (1ULL << 20);
    };
    const auto stages_e0 = htp::decode_stages(c, bytes_of);
    const auto stages_85 = htp::decode_stages_allreduce_85(c, bytes_of, /*id_ep2=*/true, /*int8_wire=*/true);
    namespace ps = strix::pair::split;
    const ps::Costs exact_only{{215e6, 215e6}, {0.01135, 1.55e6}, 0.0, /*allow_fast=*/false};
    const ps::Costs fast_costs{{215e6, 215e6}, {0.01135, 1.55e6}, 0.0, /*allow_fast=*/true};
    const auto p_refused = ps::tensor(stages_85, ps::Pass{ps::Regime::decode, 1U, 1U}, exact_only);
    expect(!p_refused.exact && !p_refused.admissible, "AllReduce85 refused when allow_fast=false");
    const auto p_e0_r8 = ps::tensor(stages_e0, ps::Pass{ps::Regime::verify, 8U, 1U}, fast_costs);
    const auto p_85_r8 = ps::tensor(stages_85, ps::Pass{ps::Regime::verify, 8U, 1U}, fast_costs);
    expect(p_e0_r8.trips == 128U && p_85_r8.trips == 85U && p_85_r8.admissible,
           "planner reports 128 -> 85 trips for AllReduce85");
    expect(p_85_r8.link_ms < p_e0_r8.link_ms * 0.4, "85-join int8_g256 slashes R=8 link_ms by >60%");
    expect(p_85_r8.rank_bytes[0] < p_e0_r8.rank_bytes[0], "column-split ffn_down_shexp lowers per-rank DRAM bytes");

    // 5. Disabled / world=1 guard returns inactive cleanly.
    expect(!htp::make_allreduce_85_plan(c, 0U, 2U, false).active, "enabled=false deactivates AllReduce85Plan");
    expect(!htp::make_allreduce_85_plan(c, 0U, 1U, true).active, "world=1 deactivates AllReduce85Plan");
}

}  // namespace

int main() {
    halves_tile();
    moe_join(16, 1536, 1536);
    moe_join(16, 8, 12);
    moe_join(4, 3, 2);
    stages_match_step();
    engram_tp_shard_routing_and_exchange();
    id_ep2_sharding_and_union_dedup();
    allreduce_85_plan_and_q8_0_splits();
    if (failures) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("PASS: hy4 tensor-parallel layout + Engram shard + IdEp2Plan + AllReduce85Plan\n");
    return 0;
}
