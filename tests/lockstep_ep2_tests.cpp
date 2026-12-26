#include "strix/dist/lockstep_ep.hpp"
#include "strix/pair/handshake.hpp"
#include "strix/dist/lockstep_hybrid.hpp"
#include "strix/dist/lockstep_head_tp.hpp"
#include "strix/dist/lockstep_options.hpp"
#include "strix/model_data/qwen4_35b_a3b.hpp"
#include "strix/spec/verify/pair_round.hpp"
#include "strix/spec/block/parallel_drafter.hpp"
#include "strix/spec/mtp/selector_exchange.hpp"
#include "strix/head_argmax.hpp"
#include "strix/weight/formats/scalar_float.hpp"
#include <array>
#include <cstring>
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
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
// Qwen4-35B-A3B lockstep geometry: hidden 2048, top-8 routed experts, vocab 248320.
constexpr unsigned kQwen4Width = 2048U, kQwen4TopK = 8U, kQwen4Vocab = 248320U;
namespace coop = strix::dist::coop;

// Host model of the split greedy head: each rank takes the first maximum of
// its vocabulary half (lowest local id on a tie), maps it to a global id and
// both ranks merge in rank order with winner(). It must equal the first
// maximum over the whole vocabulary for every row of R1 and of the R2/R4/R8
// verify windows, including ties that straddle the cut.
coop::Candidate local_pick(const float* row, coop::Slice slice, std::uint64_t t) {
    coop::Candidate best{-std::numeric_limits<float>::infinity(), slice.first, t};
    for (unsigned i = 0; i < slice.count; ++i) {
        const float v = row[slice.first + i];
        if (v > best.value) best = {v, slice.first + i, t};
    }
    return best;
}
unsigned split_argmax(const float* row, unsigned vocab, std::uint64_t t) {
    const auto a = local_pick(row, head_slice(vocab, 0U), t), b = local_pick(row, head_slice(vocab, 1U), t);
    // Rank 0 holds (a local, b peer); rank 1 holds (b local, a peer).
    const auto on0 = winner(*rank_part(0U, 0U, &a, &b), *rank_part(1U, 0U, &a, &b));
    const auto on1 = winner(*rank_part(0U, 1U, &b, &a), *rank_part(1U, 1U, &b, &a));
    require(on0.id == on1.id && on0.ticket == t && on1.ticket == t);
    return on0.id;
}
unsigned full_argmax(const float* row, unsigned vocab) {
    return static_cast<unsigned>(std::max_element(row, row + vocab) - row);
}
void split_head() {
    static_assert(head_slice(kQwen4Vocab, 0U).first == 0U && head_slice(kQwen4Vocab, 0U).count == 124160U);
    static_assert(head_slice(kQwen4Vocab, 1U).first == 124160U && head_slice(kQwen4Vocab, 1U).count == 124160U);
    static_assert(head_slice(151937U, 1U).first == 75968U && head_slice(151937U, 1U).count == 75969U);
    for (unsigned vocab : {2U, 3U, 257U, 151937U, kQwen4Vocab}) {
        const auto a = head_slice(vocab, 0U), b = head_slice(vocab, 1U);
        require(!a.first && a.count && b.first == a.count && a.count + b.count == vocab && b.count - a.count <= 1U);
    }
    // One exchange carries one candidate per row for every admitted window.
    for (unsigned rows : {1U, 2U, 4U, 8U, 16U}) require(head_bytes(rows) >= rows * sizeof(coop::Candidate));
    std::mt19937 rng(2048);
    for (unsigned vocab : {2U, 3U, 257U, 1031U}) {
        std::vector<float> logits(std::size_t{coop::max_rows} * vocab);
        for (unsigned trial = 0; trial < 2000U; ++trial) {
            // Few distinct levels force frequent ties, also across the cut.
            const unsigned levels = 1U + trial % 7U;
            for (auto& v : logits) v = static_cast<float>(rng() % levels) - 3.0F;
            if (trial % 5U == 0U) {
                const auto cut = head_slice(vocab, 1U).first;
                logits[cut] = logits[cut - 1U] = 9.0F;  // straddling tie: the lower id wins
            }
            for (unsigned rows : {1U, 2U, 4U, 8U, 16U}) {
                for (unsigned r = 0; r < rows; ++r) {
                    const float* row = logits.data() + std::size_t{r} * vocab;
                    require(split_argmax(row, vocab, ticket(trial, r)) == full_argmax(row, vocab));
                }
            }
        }
    }
    std::vector<float> wide(std::size_t{8} * kQwen4Vocab);
    std::normal_distribution<float> normal(0.0F, 4.0F);
    for (auto& v : wide) v = normal(rng);
    wide[std::size_t{3} * kQwen4Vocab + 124159U] = wide[std::size_t{3} * kQwen4Vocab + 124160U] = 99.0F;
    for (unsigned r = 0; r < 8U; ++r) {
        const float* row = wide.data() + std::size_t{r} * kQwen4Vocab;
        require(split_argmax(row, kQwen4Vocab, ticket(r, 7U)) == full_argmax(row, kQwen4Vocab));
    }
    require(split_argmax(wide.data() + std::size_t{3} * kQwen4Vocab, kQwen4Vocab, 0U) == 124159U);
}

// The routed combine payload per exchange at the Qwen4 geometry. The BF16
// reduction is half of the FP32 reduction for every verify window.
void qwen4_wire() {
    namespace codec = strix::pair::int8_g256_wire;
    for (unsigned rows = 1U; rows <= 16U; ++rows) {
        const auto n = rows * kQwen4Width;
        const auto bytes = wire_bytes(WireMode::int8_g256, rows, kQwen4Width, kQwen4TopK);
        require(bytes == aligned_bytes(codec::wire_bytes(n)));
        std::vector<unsigned> tx(bytes / 4U), rx(bytes / 4U);
        std::vector<float> partial(n);
        for (unsigned i = 0; i < n; ++i) partial[i] = static_cast<float>(i % 128U);
        codec::pack_ref(partial.data(), n, tx.data());
        for (auto& value : partial) value *= -0.5F;
        codec::pack_ref(partial.data(), n, rx.data());
        for (unsigned i = 0; i < n; ++i) {
            const auto left = codec::decode_at_ref(tx.data(), codec::groups(n), i);
            const auto right = codec::decode_at_ref(rx.data(), codec::groups(n), i);
            require(left + right == -partial[i]);
        }
    }
    static_assert(OutputProjection::limit >= 16U && ColumnGroup::limit >= 16U);
    static_assert(wire_bytes(WireMode::int8_g256, 1, kQwen4Width, kQwen4TopK) == 2112U);
    static_assert(wire_bytes(WireMode::int8_g256, 16, kQwen4Width, kQwen4TopK) == 33024U);
    strix::pair::PairHello a{};
    a.protocol = 1U;
    a.rank = 0U;
    a.max_rows = 16U;
    a.placement = static_cast<unsigned>(WireMode::int8_g256);
    auto b = a;
    b.rank = 1U;
    require(hello_mismatch(a, b).empty() && hello_mismatch(b, a).empty());
    b.max_rows = 8U;
    require(!hello_mismatch(a, b).empty() && !hello_mismatch(b, a).empty());
    b.max_rows = a.max_rows;
    b.placement = static_cast<unsigned>(WireMode::fast_bf16_reduce);
    require(!hello_mismatch(a, b).empty() && !hello_mismatch(b, a).empty());
    static_assert(wire_bytes(WireMode::exact_slots, 1, kQwen4Width, kQwen4TopK) == 32832U);
    static_assert(wire_bytes(WireMode::exact_slots, 8, kQwen4Width, kQwen4TopK) == 294976U);
    static_assert(wire_bytes(WireMode::fast_fp32_reduce, 1, kQwen4Width, kQwen4TopK) == 8192U);
    static_assert(wire_bytes(WireMode::fast_bf16_reduce, 1, kQwen4Width, kQwen4TopK) == 4096U);
    static_assert(wire_bytes(WireMode::fast_bf16_reduce, 8, kQwen4Width, kQwen4TopK) == 32768U);
    for (unsigned rows : {1U, 2U, 4U, 8U, 16U}) {
        const auto exact = wire_bytes(WireMode::exact_slots, rows, kQwen4Width, kQwen4TopK);
        const auto fp32 = wire_bytes(WireMode::fast_fp32_reduce, rows, kQwen4Width, kQwen4TopK);
        const auto bf16 = wire_bytes(WireMode::fast_bf16_reduce, rows, kQwen4Width, kQwen4TopK);
        require(2U * bf16 == fp32 && bf16 < exact && bf16 % 64U == 0U);
    }
    for (auto mode : {WireMode::exact_slots, WireMode::fast_fp32_reduce, WireMode::fast_bf16_reduce, WireMode::int8_g256})
        require(wire_mode(wire_name(mode)) == mode);
    require(std::string_view(wire_identity(WireMode::fast_bf16_reduce, true)) == "fast_bf16_reduce@2");
    require(std::string_view(wire_identity(WireMode::exact_slots, true)) == "exact_slots@1");
}
// Emulate the two raw resident halves. Include low FP32 bits that a
// rounded block-drafter exchange would discard, and paired BF16 stores.
template<class T> void draft_plane(unsigned elements) {
    std::vector<T> reference(elements);
    std::vector<T> replica[2]{std::vector<T>(elements), std::vector<T>(elements)};
    for (unsigned i = 0; i < elements; ++i) {
        if constexpr (sizeof(T) == 4U) reference[i] = std::bit_cast<float>(0x3f800001U + i);
        else reference[i] = static_cast<T>(i + 1U);
    }
    for (unsigned rank : {0U, 1U}) {
        const auto slice = strix::spec::draft_slice(elements, rank);
        std::copy_n(reference.data() + slice.first, slice.count, replica[rank].data() + slice.first);
    }
    for (unsigned rank : {0U, 1U}) {
        const auto plane = strix::spec::DraftPlane::split(replica[rank].data(), elements);
        const auto bytes = plane.half_words * sizeof(unsigned);
        require(bytes * 2U == elements * sizeof(T));
        const auto offset = (1U - rank) * bytes;
        std::memcpy(static_cast<std::byte*>(plane.output) + offset,
            reinterpret_cast<const std::byte*>(replica[1U - rank].data()) + offset, bytes);
        require(std::memcmp(plane.output, reference.data(), 2U * bytes) == 0);
    }
}
void native_draft() {
    namespace dims = strix::model_data::qwen4_35b_a3b::dims;
    using namespace strix::spec;
    draft_plane<float>(2U * dims::n_heads * dims::head_dim);
    draft_plane<float>(dims::n_kv_heads * dims::head_dim);
    draft_plane<std::uint16_t>(dims::hidden);
    draft_plane<float>(8U * 512U);
    std::array<unsigned, 9> visits{};
    for (unsigned rank : {0U, 1U})
        for (unsigned local = 0; local <= 4U; ++local) {
            const auto slot = mtp_draft_slot(8U, rank, local);
            require(slot == (local == 4U ? 8U : rank * 4U + local));
            ++visits.at(slot);
        }
    for (unsigned slot = 0; slot < visits.size(); ++slot) require(visits[slot] == (slot == 8U ? 2U : 1U));

    namespace head = strix::head_argmax;
    struct Part { head::Pick2 pick; unsigned bad, ordinal; };
    struct Stamp { unsigned x, y, z, w; };
    constexpr unsigned tile = mtp_draft_selector_threads;
    for (unsigned count : {tile + 1U, 2U * tile, 2U * tile + 1U, 32768U, 98337U, 248320U}) {
        const auto a = MtpSelectorSplit::make(count, 0), b = MtpSelectorSplit::make(count, 1);
        require(!a.first && a.rows == b.first && a.rows + b.rows == count && a.rows % tile == 0U);
        require(a.bytes() == b.bytes() && a.bytes() % 64U == 0U && a.blocks == b.blocks);
        require(a.bytes() >= a.stamp_bytes + a.left_blocks * mtp_draft_selector_partial_bytes);
        unsigned previous = 17U;
        for (unsigned step = 0; step < 7U; ++step) {
            // Compact vocabulary in descending global-ID order. A tie across
            // the cut must select the lower global ID on the second rank.
            const auto left = previous % a.rows, right = b.first + previous % b.rows;
            const auto score = [&](unsigned i) { return i == left || i == right ? 2.0F : -1.0F; };
            head::Pick2 serial;
            for (unsigned i = 0; i < count; ++i) head::push2(serial, score(i), count - 1U - i, head::KeyOrder{});
            std::vector<Part> packet[2];
            for (unsigned rank : {0U, 1U}) {
                const auto slice = MtpSelectorSplit::make(count, rank);
                for (unsigned first = slice.first; first < slice.first + slice.rows; first += tile) {
                    Part p{{}, 0U, first / tile};
                    for (unsigned i = first; i < std::min(first + tile, count); ++i)
                        head::push2(p.pick, score(i), count - 1U - i, head::KeyOrder{});
                    packet[rank].push_back(p);
                }
            }
            const Stamp stamp{previous, count, step, 0x1234U};
            for (unsigned rank : {0U, 1U}) {
                const auto* local = packet[rank].data();
                const auto* peer = packet[1U - rank].data();
                MtpOrderedParts<Part> parts{rank ? peer : local, rank ? local : peer, a.left_blocks,
                    mtp_selector_drift(stamp, stamp)};
                head::Pick2 merged;
                for (unsigned i = 0; i < a.blocks; ++i) {
                    require(parts[i].ordinal == i && !parts[i].bad);
                    merged = head::merge2(merged, parts[i].pick, head::KeyOrder{});
                }
                require(merged.first.index == serial.first.index && merged.index2 == serial.index2 &&
                    merged.first.index == count - 1U - right);
                for (auto changed : {Stamp{previous + 1U, count, step, stamp.w}, Stamp{previous, count + 1U, step, stamp.w},
                        Stamp{previous, count, step + 1U, stamp.w}, Stamp{previous, count, step, stamp.w ^ 1U}}) {
                    parts.drift = mtp_selector_drift(stamp, changed);
                    require(parts[0].bad && parts[a.blocks - 1U].bad);
                }
            }
            previous = serial.first.index;
        }
    }
    for (auto count : {0U, 1U, tile, tile + 1U}) {
        bool refused = false;
        try { (void)MtpSelectorSplit::make(count, count > tile ? 2U : 0U); }
        catch (const std::invalid_argument&) { refused = true; }
        require(refused);
    }
}

// Qwen4 2x, --lockstep-tp --lockstep-output-sum --lockstep-mtp-head, prompt1k R8: a depth-7 chain at ~100 %
// acceptance read "MTP draft head selected a non-finite row". Each rank scores its own vocabulary half from its own
// replicated draft trunk row, and the stamp carried that row's digest. A single differing bit in the two ranks' rows
// marked every partial bad, so the step failed although both ranks fold the very same exchanged partials. Host mirror
// of draft_selector_finish + draft_argmax_finish_body + HipMtpDraftHead::read over a compact vocabulary of the size a
// 1031-token prompt admits: rank 1's trunk row differs from step 4 on. The proposals must stay finite, rank-identical
// and equal to the serial fold of the exchanged scores; a rows/depth/exchange/vocabulary mismatch must still fail.
void selector_r8_hidden_drift() {
    using namespace strix::spec;
    namespace head = strix::head_argmax;
    struct Part { head::Pick2 pick; unsigned bad = 0U, valid = 0U; };
    struct Stamp { unsigned x, y, z, w; };
    constexpr unsigned tile = mtp_draft_selector_threads, depth = 7U, count = 31751U, sequence = 0x5A17U;
    const auto a = MtpSelectorSplit::make(count, 0), b = MtpSelectorSplit::make(count, 1);
    require(a.blocks == (count + tile - 1U) / tile && a.left_blocks * 2U >= a.blocks &&
            b.blocks == a.blocks && b.left_blocks == a.left_blocks);
    // Score of compact row i from rank r's trunk row at depth k. Rank 1's row differs from depth 4 on (one ULP of a
    // logit), the drift a replicated trunk can show; rank 0's half is scored by rank 0 only, rank 1's by rank 1 only.
    const auto score = [&](unsigned rank, unsigned k, unsigned i) {
        float v = static_cast<float>(static_cast<int>((i * 2654435761U + k * 40503U) % 20011U) - 10005) / 1024.0F;
        if (i % 977U == k) v = 12.0F; // a clear winner per depth
        if (rank == 1U && k >= 4U) v = std::nextafter(v, 64.0F);
        return v;
    };
    const auto token = [&](unsigned i) { return count - 1U - i; }; // compact rows hold descending global ids
    const auto read_mask = [](unsigned status, unsigned steps) { return status & ((1U << (2U * steps)) - 1U); };
    for (const bool protocol : {false, true}) {
        unsigned status[2]{}, hidden[2]{}, traps[2]{};
        std::uint32_t chosen[2][depth]{};
        for (unsigned k = 0; k < depth; ++k) {
            // Each rank's packet: its own selector blocks, stamped with its own trunk digest.
            std::vector<Part> packet[2];
            Stamp stamp[2]{};
            head::Pick2 serial;
            for (unsigned rank : {0U, 1U}) {
                const auto slice = MtpSelectorSplit::make(count, rank);
                for (unsigned first = slice.first; first < slice.first + slice.rows; first += tile) {
                    Part p;
                    for (unsigned i = first; i < std::min(first + tile, count); ++i) {
                        head::push2(p.pick, score(rank, k, i), token(i), head::KeyOrder{});
                        head::push2(serial, score(rank, k, i), token(i), head::KeyOrder{});
                    }
                    p.valid = 1U;
                    packet[rank].push_back(p);
                }
                stamp[rank] = {0x1000U + (rank && k >= 4U ? 1U : 0U), count, k, sequence + k};
            }
            if (protocol && k == 5U) stamp[1].y = count + 1U; // rank 1 admitted one more context row
            for (unsigned rank : {0U, 1U}) {
                const auto& local = stamp[rank];
                const auto& peer = stamp[1U - rank];
                // draft_selector_finish: left is rank 0's packet on both ranks.
                const auto& mine = packet[rank];
                const auto& theirs = packet[1U - rank];
                const MtpOrderedParts<Part> parts{rank ? theirs.data() : mine.data(), rank ? mine.data() : theirs.data(),
                    a.left_blocks, mtp_selector_protocol_drift(rank ? peer : local, rank ? local : peer)};
                traps[rank] += parts.drift;
                hidden[rank] += mtp_selector_hidden_drift(local, peer);
                head::Pick2 merged;
                unsigned bad = 0U, valid = 0U;
                for (unsigned i = 0; i < a.blocks; ++i) {
                    const auto p = parts[i];
                    bad |= p.bad;
                    valid |= p.valid;
                    merged = head::merge2(merged, p.pick, head::KeyOrder{});
                }
                // strix::argmax::status: bit0 a non-finite (or poisoned) partial, bit1 no valid row.
                status[rank] |= (bad | (valid ? 0U : 2U)) << (2U * k);
                chosen[rank][k] = merged.first.index;
                if (!parts.drift) require(merged.first.index == serial.first.index && merged.index2 == serial.index2);
            }
        }
        // Both ranks fold the same packets: identical proposals at every depth, drift or not.
        for (unsigned k = 0; k < depth; ++k) require(chosen[0][k] == chosen[1][k]);
        require(hidden[0] == (protocol ? 2U : 3U) && hidden[1] == hidden[0]);
        if (!protocol) {
            // HipMtpDraftHead::read(7) at R8: no step may report a failed row.
            require(!read_mask(status[0], depth) && !read_mask(status[1], depth) && !traps[0] && !traps[1]);
        } else {
            // A rows mismatch at depth 5 still poisons that step on both ranks (and only that step).
            require(read_mask(status[0], depth) == (1U << 10U) && read_mask(status[1], depth) == (1U << 10U));
            require(traps[0] == 1U && traps[1] == 1U);
        }
    }
    // The classification itself: the digest word alone is hidden drift; any other word is protocol drift.
    constexpr Stamp s{7U, count, 3U, sequence};
    static_assert(!mtp_selector_protocol_drift(s, Stamp{8U, count, 3U, sequence}) &&
                  mtp_selector_hidden_drift(s, Stamp{8U, count, 3U, sequence}));
    static_assert(mtp_selector_protocol_drift(s, Stamp{7U, count + 1U, 3U, sequence}) &&
                  mtp_selector_protocol_drift(s, Stamp{7U, count, 4U, sequence}) &&
                  mtp_selector_protocol_drift(s, Stamp{7U, count, 3U, sequence ^ 1U}));
    static_assert(!mtp_selector_hidden_drift(s, Stamp{8U, count, 4U, sequence}) && !mtp_selector_hidden_drift(s, s));
    static_assert(mtp_selector_trap_words == 2U && mtp_selector_protocol_trap != mtp_selector_hidden_trap);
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
    require(refuses({"test", "model", "--parallel-draft"}));
    require(refuses({"test", "model", "--lockstep-rank", "local", "--parallel-draft"}));
    require(refuses({"test", "model", "--lockstep-rank", "1", "--parallel-draft", "--lockstep-eager"}));
    require(refuses({"test", "model", "--lockstep-rank", "0", "--parallel-draft", "--parallel-draft"}));
    require(refuses({"test", "model", "--lockstep-rank", "0", "--lockstep-draft-tp", "bad"}));
    for (const auto* mode : {"off", "ffn", "all"}) {
        auto split = parse({"test", "model", "--lockstep-rank", "0", "--parallel-draft", "--lockstep-draft-tp", mode});
        auto block = split;
        block.bind_draft(true, false, false);
        require(!block.mtp_head && block.trunk == draft_trunk(mode));
        split.bind_draft(false, true, false);
        require(split.mtp_head && split.trunk == draft_trunk(mode));
    }
    auto native = parse({"test", "model", "--lockstep-rank", "1"});
    native.bind_draft(false, true, false);
    require(!native.mtp_head);
    auto implicit = pair;
    implicit.bind_draft(false, true, false);
    require(implicit.mtp_head);
    for (bool teacher : {false, true}) {
        auto invalid = pair;
        bool refused = false;
        try { invalid.bind_draft(false, teacher, teacher); } catch (const std::invalid_argument&) { refused = true; }
        require(refused);
    }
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
    // --lockstep-head states the always-split paired head; it needs a peer.
    const auto head = parse({"test", "--lockstep-head", "model", "--lockstep-rank", "0"});
    require(head.head && head.head_identity() == "split_greedy@1" && head.wire == WireMode::exact_slots);
    require(!parse({"test", "model", "--lockstep-rank", "1"}).head);
    require(parse({"test", "model", "--lockstep-rank", "1"}).head_identity() == "split_greedy@1");
    require(local.head_identity() == "single");
    require(refuses({"test", "model", "--lockstep-head"}));
    require(refuses({"test", "model", "--lockstep-rank", "local", "--lockstep-head"}));
    // Tier admission: EXACT keeps exact slots; FAST/TURBO admit a reduced wire.
    const auto admits = [](const Options& o, bool exact) {
        try { o.admit_tier(exact); } catch (const std::invalid_argument&) { return false; }
        return true;
    };
    const auto compact = parse({"test", "model", "--lockstep-rank", "0", "--lockstep-tp",
        "--lockstep-wire", "int8_g256"});
    require(!admits(compact, true) && admits(compact, false));
    require(std::string_view(compact.identity()) == "int8_g256@2");
    const auto bf16 = parse({"test", "model", "--lockstep-rank", "0", "--lockstep-head",
        "--lockstep-wire", "fast_bf16_reduce"});
    const auto fp32 = parse({"test", "model", "--lockstep-rank", "1", "--lockstep-wire", "fast_fp32_reduce"});
    const auto slots = parse({"test", "model", "--lockstep-rank", "1", "--lockstep-wire", "exact_slots"});
    require(bf16.wire == WireMode::fast_bf16_reduce && bf16.head && fp32.wire == WireMode::fast_fp32_reduce);
    require(!admits(bf16, true) && !admits(fp32, true) && !admits(pair, true));
    require(admits(bf16, false) && admits(fp32, false) && admits(pair, false));
    require(admits(slots, true) && admits(slots, false) && admits(head, true) && admits(local, true));
    require(refuses({"test", "model", "--lockstep-rank", "0", "--lockstep-wire", "fast_bf16_reduce",
        "--lockstep-wire", "exact_slots"}));
    require(refuses({"test", "model", "--lockstep-rank", "0", "--lockstep-wire", "bf16"}));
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
    alignas(16) float in[4]{}; // valid() requires 16-byte aligned inputs (MSVC aligns a plain float[4] to 4)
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
    split_head();
    qwen4_wire();
    native_draft();
    selector_r8_hidden_drift();
    head_tp();
    commands();
    options();
    merge_statuses();
    tp_r8_long_prompt();
}
