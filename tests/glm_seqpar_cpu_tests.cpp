#include "strix/pair/selected_row_split.hpp"
#include "strix/sparse_select_policy.hpp"
#include "glm/prefill/glm_pf_idx_split.hpp"
#include <algorithm>
#include <cstdlib>
#include "glm/xfer/glm_seqpar.hpp"
#include "xport/wire.hpp"
#include "xport/exchange_format.hpp"
#include "strix/session/prefill_session.hpp"
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace strix::glm::xfer;
namespace {
void require(bool value) { if (!value) throw std::runtime_error("seqpar host test failed"); }
template<class F> void rejects(F f) {
    bool rejected = false;
    try { f(); } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected);
}
void split(unsigned rows) {
    const auto a = seqpar_rows(rows, 0), b = seqpar_rows(rows, 1);
    require(a.first == 0 && a.count == rows / 2 && b.first == a.count && b.count == a.count);
    require(b.first + b.count == rows);
    require(a.elements() == 0 && b.elements() == std::size_t{rows / 2} * 4096);
    require(b.elements(4 * 4096) == b.elements() * 4);
    require(seqpar_last_source(rows, 0) == 0 && seqpar_last_source(rows, 1) == rows - 1);
    require(a.bytes() == b.bytes() && a.bytes() + b.bytes() == GlmSchedule::row_bytes(rows));
    // RS sends the other half; AG sends our half. Payload per direction = AR.
    for (unsigned rank = 0; rank < 2; ++rank)
        require(seqpar_rows(rows, 1 - rank).bytes() + seqpar_rows(rows, rank).bytes() == GlmSchedule::row_bytes(rows));
}
// Simulate the exact production pointer policy at a small width, including
// signed zero and rounding-sensitive values. Poison non-owner residual/output
// storage so an incorrect gather source or destination is observable.
void roundtrip(unsigned rows, unsigned pipeline = 1) {
    constexpr unsigned width = 7;
    const std::array<float, 8> values{0.0F, -0.0F, 1.0F, -1.0F, 0x1p24F, -0x1p24F, 0x1p-24F, -0x1p-24F};
    std::array<std::vector<float>, 2> p, xn, wire;
    std::vector<float> expected(rows * width);
    for (unsigned rank = 0; rank < 2; ++rank) {
        p[rank].resize(rows * width);
        xn[rank].assign(rows * width, -999.0F);
        for (unsigned i = 0; i < rows * width; ++i) p[rank][i] = values[(i + rank * 3) % values.size()];
    }
    for (unsigned i = 0; i < rows * width; ++i) expected[i] = p[0][i] + p[1][i];
    for (unsigned tile_index = 0; tile_index < seqpar_tiles(rows, pipeline); ++tile_index) {
        const auto tile = seqpar_tile(rows, pipeline, tile_index);
        for (unsigned sender = 0; sender < 2; ++sender) {
            const auto destination = seqpar_owner(tile, 1U - sender);
            wire[sender].assign(p[sender].begin() + static_cast<std::ptrdiff_t>(destination.elements(width)),
                                p[sender].begin() + static_cast<std::ptrdiff_t>(destination.elements(width) + destination.count * width));
        }
        for (unsigned rank = 0; rank < 2; ++rank) {
            const auto own = seqpar_owner(tile, rank);
            for (unsigned r = 0; r < own.count; ++r)
                for (unsigned c = 0; c < width; ++c) {
                    const auto i = own.elements(width) + r * width + c;
                    const auto local = p[rank][i], peer = wire[1U - rank][r * width + c];
                    // Rank order is independent of owner: never local+peer on rank 1.
                    xn[rank][i] = rank == 0 ? local + peer : peer + local;
                }
        }
        for (unsigned rank = 0; rank < 2; ++rank) {
            const auto peer = seqpar_owner(tile, 1U - rank);
            for (unsigned r = 0; r < peer.count; ++r)
                for (unsigned c = 0; c < width; ++c) {
                    const auto i = peer.elements(width) + r * width + c;
                    xn[rank][i] = xn[1U - rank][i];
                }
        }
    }
    for (unsigned rank = 0; rank < 2; ++rank) {
        for (unsigned i = 0; i < rows * width; ++i)
            require(std::bit_cast<std::uint32_t>(xn[rank][i]) == std::bit_cast<std::uint32_t>(expected[i]));
    }
}
void tiled_plan(unsigned rows, unsigned pipeline) {
    const auto tiles = seqpar_tiles(rows, pipeline);
    require(tiles == (pipeline == 2 && rows % 4 == 0 ? 2U : 1U));
    std::vector<unsigned> owners(rows, 0);
    std::array<std::size_t, 2> payload{};
    unsigned next_column = 0;
    for (unsigned i = 0; i < tiles; ++i) {
        const auto tile = seqpar_tile(rows, pipeline, i);
        require(tile.first == next_column);
        next_column += tile.count;
        require(tile.count == rows / tiles);
        const auto a = seqpar_owner(tile, 0), b = seqpar_owner(tile, 1);
        require(a.first == tile.first && a.first + a.count == b.first);
        require(b.first + b.count == tile.first + tile.count && a.count == b.count);
        for (unsigned rank = 0; rank < 2; ++rank) {
            const auto own = seqpar_owner(tile, rank);
            // No row may be absent, duplicated, or owned on both ranks.
            for (unsigned r = own.first; r < own.first + own.count; ++r) {
                require(owners[r] == 0);
                owners[r] = rank + 1;
            }
            payload[rank] += 2 * own.bytes(); // one RS and one AG per tile
        }
    }
    require(next_column == rows);
    for (auto owner : owners) require(owner != 0);
    require(owners.front() == 1 && owners.back() == 2); // final-row handoff
    for (auto bytes : payload) require(bytes == GlmSchedule::row_bytes(rows));
    rejects([=] { (void)seqpar_tile(rows, pipeline, tiles); });
}

// A real direct-wire call with adjacent live owner bytes: the separate trailer
// must never land in the consumer's next row. Also check the exact payload and
// trailer bytes sent, independent of the serializer under test.
void direct_wire() {
    constexpr std::size_t n = 37;
    std::array<std::byte, n + 2> out{}, in{};
    out.fill(std::byte{0x61});
    in.fill(std::byte{0x7b});
    Trailer local{}, peer{};
    local.sequence = 19;
    local.plan = GlmSeqparTraits::kPlan;
    local.flags = GlmTraits::kDeferred | GlmTraits::kPrevious;
    local.prev_crc32c = 0xa1b2c3d4U;
    local.bytes = n;
    struct Transport {
        const Trailer& trailer;
        unsigned calls = 0;
        void exchange(std::span<const std::byte> tx, std::span<std::byte> rx) {
            require(tx.size() == rx.size());
            if (calls++ == 0) {
                require(tx.size() == n);
                for (std::size_t i = 0; i < n; ++i) {
                    require(tx[i] == std::byte{0x61});
                    rx[i] = std::byte{0x42};
                }
            } else {
                require(calls == 2 && tx.size() == sizeof(Trailer));
                require(std::memcmp(tx.data(), &trailer, sizeof(Trailer)) == 0);
                std::memcpy(rx.data(), &trailer, sizeof(Trailer));
            }
        }
    } transport{local};
    const auto wire = [&](auto tx, auto rx, strix::xport::DirectFramePart part) {
        require(part == (transport.calls == 0 ? strix::xport::DirectFramePart::payload
                                              : strix::xport::DirectFramePart::trailer));
        transport.exchange(tx, rx);
    };
    strix::xport::exchange_frame_direct(wire, out.data() + 1, in.data() + 1, n, local, peer);
    require(transport.calls == 2 && std::memcmp(&local, &peer, sizeof(Trailer)) == 0);
    require(in.front() == std::byte{0x7b} && in.back() == std::byte{0x7b});
    for (std::size_t i = 1; i <= n; ++i) require(in[i] == std::byte{0x42});
    for (auto b : out) require(b == std::byte{0x61});
}

void bandwidth_bound() {
    const auto half = seqpar_tile(8192, 2, 0);
    const auto message = seqpar_owner(half, 0).bytes();
    require(message == 33554432U); // RS and AG each, per direction
    require(2U * message == 67108864U);
    require(8U * message == 268435456U); // both halves and sublayers, per layer
    const double exchange = static_cast<double>(2U * message) / 4.6e9;
    const double compute = 14.2 / 45.0 / 2.0 / 2.0;
    require(exchange < compute);
}
}
// Exercise the production scheduler over consecutive layers. Lane state models
// publications/consumers, independently of how quickly the DMA queue progresses.
void single_stream_schedule(unsigned tiles) {
    using S = strix::pair::RowShardStep;
    struct Lane { unsigned gather = 0, reduce = 0, attention = 0, post = 0; };
    std::array<Lane, 2> lanes{};
    unsigned grouped = 0;
    for (unsigned layer = 0; layer < 3; ++layer) {
        unsigned attention_done = 0;
        strix::pair::run_row_shard_layer(tiles, [&](S step, unsigned i) {
            require(i < tiles);
            auto& lane = lanes[i];
            switch (step) {
            case S::pre_attn:
                require(lane.gather == 0 && lane.reduce == 0 && lane.post == 2 * layer);
                lane.gather = 1;
                break;
            case S::attn:
                require(lane.gather == 1 && i == attention_done++);
                lane.gather = 0;
                lane.attention = 1;
                break;
            case S::reduce_attn:
                require(lane.attention == 1 && lane.reduce == 0);
                lane.reduce = 1;
                break;
            case S::post_attn:
                require(lane.reduce == 1);
                lane.reduce = 0;
                ++lane.post;
                break;
            case S::pre_ffn:
                require(lane.post == 2 * layer + 1 && lane.gather == 0);
                lane.gather = 2;
                break;
            case S::ffn:
                require(attention_done == tiles && grouped++ == layer);
                for (unsigned j = 0; j < tiles; ++j) {
                    require(lanes[j].gather == 2 && lanes[j].reduce == 0);
                    lanes[j].gather = 0;
                }
                break;
            case S::reduce_ffn:
                require(grouped == layer + 1 && lane.reduce == 0);
                lane.reduce = 2;
                break;
            case S::post_ffn:
                require(lane.reduce == 2);
                lane.reduce = lane.attention = 0;
                ++lane.post;
                break;
            }
        });
    }
    require(grouped == 3);
    for (unsigned i = 0; i < tiles; ++i)
        require(lanes[i].post == 6 && lanes[i].gather == 0 && lanes[i].reduce == 0);
}
void moe_pieces(unsigned rows) {
    unsigned calls = 0, first = 0;
    while (first < rows) {
        const auto piece = seqpar_moe_piece(rows, first);
        require(piece.first == first && piece.count > 0 && piece.count <= 8192);
        first += piece.count;
        ++calls;
    }
    require(first == rows && calls == (rows + 8191U) / 8192U);
}
// Even prefill pieces: every multi-row piece is even while seqpar is on; planning (LayerUnits) equals execution.
static void even_pieces() {
    static_assert(seqpar_piece_rows(2037, 8192, false) == 2037 && seqpar_piece_rows(9000, 8192, false) == 8192);
    static_assert(seqpar_piece_rows(2037, 8192, true) == 2036 && seqpar_piece_rows(1, 8192, true) == 1);
    static_assert(seqpar_piece_rows(2048, 8192, true) == 2048 && seqpar_piece_rows(5000, 2049, true) == 2048);
    static_assert(seqpar_piece_rows(1, 1, true) == 1 && seqpar_piece_rows(3, 1, true) == 1);
    for (unsigned max_rows : {1U, 2U, 3U, 7U, 64U, 2048U, 2049U, 8192U})
        for (unsigned prompt : {1U, 2U, 3U, 63U, 64U, 65U, 2037U, 2048U, 2049U, 8191U, 8192U, 8193U, 20001U}) {
            for (bool on : {false, true}) {
                unsigned done = 0, count = 0;
                std::vector<unsigned> sizes;
                while (done < prompt) {
                    const unsigned n = seqpar_piece_rows(prompt - done, max_rows, on);
                    require(n >= 1 && n <= max_rows && n <= prompt - done);
                    if (on && n > 1) require(n % 2 == 0);
                    if (on && max_rows >= 2 && n == 1) require(done + 1 == prompt);  // only a final 1-row piece
                    sizes.push_back(n);
                    done += n;
                    ++count;
                }
                require(done == prompt);
                const strix::session::LayerUnits lu{prompt, max_rows, 3, on};
                require(lu.pieces() == count && lu.total() == 3ULL * count);
                std::uint64_t first = 0;
                for (std::size_t k = 0; k < sizes.size(); ++k) {
                    for (unsigned layer = 0; layer < 3; ++layer) require(lu.piece_rows_at(k * 3 + layer) == sizes[k]);
                    first += sizes[k];
                }
                require(lu.all_pieces_pausable([=](std::uint32_t r) { return !on || r == 1 || seqpar_admits(r); }));
                if (on && prompt % 2 == 1 && max_rows >= 2 && prompt > 1)
                    require(!lu.all_pieces_pausable([](std::uint32_t r) { return seqpar_admits(r); }));  // the 1-row tail
            }
        }
    const strix::session::LayerUnits off{2037, 8192, 45};
    require(off.pieces() == 1 && off.piece_rows_at(0) == 2037);
    const strix::session::LayerUnits on{2037, 8192, 45, true};
    require(on.pieces() == 2 && on.total() == 90 && on.piece_rows_at(44) == 2036 && on.piece_rows_at(45) == 1);
}

// Grouped prompt pass (Engine::prefill_mtp_group): every member's rows land in the forward of its solo piece route, in
// its solo piece order, each run one solo piece; forward A is even (seqpar admitted) and forward B never mixes in a
// seqpar piece. Solo pieces come from the same seqpar_piece_rows as prefill_mtp_advance.
static void group_pieces_match_solo() {
    const std::vector<std::vector<std::uint32_t>> cases = {
        {44}, {45}, {1}, {2}, {44, 45}, {45, 45}, {1, 1}, {1, 2, 3, 4, 5, 6, 7, 8}, {63, 64, 65, 1, 2, 40, 41, 47}, {1024}};
    for (const auto& lens : cases)
        for (bool on : {false, true}) {
            const unsigned max_rows = 1024;
            std::uint64_t total = 0;
            for (auto n : lens) total += n;
            if (total > max_rows) continue;
            const GroupPieces g = group_pieces(lens, max_rows, on);
            if (!g.a.empty()) require(seqpar_admits(g.rows_a()));
            if (!on) require(g.a.empty());
            for (unsigned m = 0; m < lens.size(); ++m) {
                std::vector<std::pair<unsigned, unsigned>> solo, grouped;  // (first, count) per piece, in order
                bool solo_seqpar_first = false;
                for (unsigned done = 0; done < lens[m];) {
                    const unsigned n = seqpar_piece_rows(lens[m] - done, max_rows, on);
                    if (done == 0) solo_seqpar_first = on && seqpar_admits(n);
                    solo.push_back({done, n});
                    done += n;
                }
                bool in_a = false;
                for (const auto& r : g.a)
                    if (r.member == m) {
                        grouped.push_back({r.first, r.count});
                        in_a = true;
                        require(on && seqpar_admits(r.count));
                    }
                for (const auto& r : g.b)
                    if (r.member == m) {
                        grouped.push_back({r.first, r.count});
                        require(!(on && seqpar_admits(r.count)) || !on);  // legacy pieces only
                    }
                require(grouped == solo);
                require(in_a == solo_seqpar_first);
            }
            for (const auto* runs : {&g.a, &g.b})  // member order within each forward
                for (std::size_t i = 1; i < runs->size(); ++i) require((*runs)[i - 1].member < (*runs)[i].member);
        }
    const std::vector<std::uint32_t> big = {1025};
    rejects([&] { (void)group_pieces(big, 1024, true); });
    const std::vector<std::uint32_t> zero = {4, 0};
    rejects([&] { (void)group_pieces(zero, 1024, true); });
    const std::vector<std::uint32_t> over = {600, 600};
    rejects([&] { (void)group_pieces(over, 1024, true); });
}

// BF16 wire oracle (STRIX_GLM_PF_WIRE_BF16=1). RS: the owner rounds its own term in place (xport round_exchange) and
// widens the peer's packed term; the row sum is rne(rank 0) + rne(rank 1) whichever rank owns the row, so it equals
// the packed join of both images. An unrounded local term (the FP32 owner) must differ somewhere.
void bf16_wire_roundtrip() {
    using namespace strix::xport;
    const std::array<float, 8> a{1.00390625F, 1.01171875F, -0.0F, 0.0F, -2.01F, 1e-30F, 1000.5F, -1.00390625F};
    const std::array<float, 8> b{0.003F, -0.004F, -0.0F, 0.0F, 1.0F, -1e-31F, 0.25F, 0.007F};
    std::array<std::byte, 16> wa{}, wb{};
    std::array<float, 8> joined{};
    require(pack_exchange(ExchangeFormat::bf16, a, wa));
    require(pack_exchange(ExchangeFormat::bf16, b, wb));
    exchange_peer_sum(ExchangeFormat::bf16, wa, wb, joined);
    // Owner rank 0 rounds a locally and widens b's image; owner rank 1 widens a's image and rounds b locally.
    auto a_local = a, b_local = b;
    std::array<float, 8> a_image{}, b_image{};
    require(round_exchange(ExchangeFormat::bf16, a_local) && round_exchange(ExchangeFormat::bf16, b_local));
    widen_exchange(ExchangeFormat::bf16, wa, a_image);
    widen_exchange(ExchangeFormat::bf16, wb, b_image);
    require(std::bit_cast<std::uint32_t>(a_local[2]) == 0x80000000U && a_local[0] == 1.0F && a_local[1] == 1.015625F);
    bool negative_control = false;
    for (unsigned i = 0; i < a.size(); ++i) {
        volatile float owner0 = a_local[i], peer0 = b_image[i], owner1 = b_local[i], peer1 = a_image[i];
        const float sum0 = owner0 + peer0;  // rank 0 owns the row: own term first
        const float sum1 = peer1 + owner1;  // rank 1 owns the row: rank 0's term first
        require(std::bit_cast<std::uint32_t>(sum0) == std::bit_cast<std::uint32_t>(joined[i]));
        require(std::bit_cast<std::uint32_t>(sum1) == std::bit_cast<std::uint32_t>(joined[i]));
        volatile float raw = a[i];
        const float unrounded = raw + peer0;
        negative_control |= std::bit_cast<std::uint32_t>(unrounded) != std::bit_cast<std::uint32_t>(joined[i]);
    }
    require(negative_control);
    for (unsigned rows : {4U, 8192U, 65536U}) {
        const auto cap = GlmSchedule::row_bytes(rows / 2);
        require(seqpar_workspace_bytes(rows, 4, cap, true) - seqpar_workspace_bytes(rows, 4, cap, false) ==
                GlmSchedule::row_bytes(rows) * 3 / 2);
        for (unsigned lane = 0; lane < 2; ++lane) {
            const auto tile = seqpar_tile(rows, 2, lane);
            // Each AG / RS payload is half its FP32 bytes; the peer and owner halves have equal size.
            require(seqpar_owner(tile, 0).bytes(4096 * sizeof(std::uint16_t)) * 2 == seqpar_owner(tile, 0).bytes());
            require(seqpar_owner(tile, 0).count == seqpar_owner(tile, 1).count);
        }
    }
}

// i8b64 wire oracle (STRIX_TP2_WIRE_INT8=1, TURBO default). RS: the owner packs + widens its own term in place
// and widens the peer's packed term; the row sum is widen(pack(r0)) + widen(pack(r1)) whichever rank owns the row,
// so it equals the packed join of both images.
void i8b64_wire_roundtrip() {
    using namespace strix::xport;
    constexpr std::size_t kElems = 64;
    std::array<float, kElems> a{}, b{};
    for (std::size_t i = 0; i < kElems; ++i) {
        a[i] = std::sin(static_cast<float>(i) * 0.17F) * 2.5F;
        b[i] = std::cos(static_cast<float>(i) * 0.23F) * 1.75F;
    }
    const std::size_t wire_bytes = exchange_payload_bytes(ExchangeFormat::i8b64, 1, kElems);
    require(wire_bytes == 68U);
    std::vector<std::byte> wa(wire_bytes), wb(wire_bytes);
    std::array<float, kElems> joined{}, a_local{}, b_local{}, a_image{}, b_image{};
    require(pack_exchange(ExchangeFormat::i8b64, a, wa));
    require(pack_exchange(ExchangeFormat::i8b64, b, wb));
    exchange_peer_sum(ExchangeFormat::i8b64, wa, wb, joined);
    widen_exchange(ExchangeFormat::i8b64, wa, a_local);
    widen_exchange(ExchangeFormat::i8b64, wb, b_local);
    widen_exchange(ExchangeFormat::i8b64, wa, a_image);
    widen_exchange(ExchangeFormat::i8b64, wb, b_image);
    for (std::size_t i = 0; i < kElems; ++i) {
        volatile float owner0 = a_local[i], peer0 = b_image[i], owner1 = b_local[i], peer1 = a_image[i];
        const float sum0 = owner0 + peer0;
        const float sum1 = peer1 + owner1;
        require(std::bit_cast<std::uint32_t>(sum0) == std::bit_cast<std::uint32_t>(joined[i]));
        require(std::bit_cast<std::uint32_t>(sum1) == std::bit_cast<std::uint32_t>(joined[i]));
    }
    for (unsigned rows : {4U, 8192U})
        require(exchange_payload_bytes(ExchangeFormat::i8b64, rows, 4096) <= GlmSchedule::row_bytes(rows) / 2);
}

// Exercise the exact planar wire layout used by the device adapter, with
// distinctive ordered lists, variable causal counts and poisoned peer rows.
void selected_lists(unsigned rows) {
    constexpr unsigned width = 2051;
    const auto a = strix::pair::selected_row_split(rows, 0, width);
    const auto b = strix::pair::selected_row_split(rows, 1, width);
    require(a.first == 0 && a.count == rows / 2 && b.first == rows / 2);
    require(a.count + b.count == rows && a.peer_first == b.first && a.peer_count == b.count);
    require(a.wire_elements() == b.wire_elements());
    require(a.count_offset() == std::size_t{rows - rows / 2} * width);
    require(b.list_offset() == std::size_t{rows / 2} * width);
    std::vector<std::uint32_t> reference(std::size_t{rows} * width), counts(rows);
    for (unsigned r = 0; r < rows; ++r) {
        counts[r] = 1U + r % width;
        for (unsigned j = 0; j < width; ++j) reference[std::size_t{r} * width + j] = r * width + width - j;
    }
    std::array<std::vector<std::uint32_t>, 2> lists, sizes, wire;
    for (unsigned rank = 0; rank < 2; ++rank) {
        const auto plan = strix::pair::selected_row_split(rows, rank, width);
        lists[rank].assign(reference.size(), ~0U);
        sizes[rank].assign(rows, ~0U);
        wire[rank].assign(plan.wire_elements(), 0);
        std::copy_n(reference.begin() + plan.list_offset(), std::size_t{plan.count} * width,
                    lists[rank].begin() + plan.list_offset());
        std::copy_n(counts.begin() + plan.first, plan.count, sizes[rank].begin() + plan.first);
        std::copy_n(lists[rank].begin() + plan.list_offset(), std::size_t{plan.count} * width, wire[rank].begin());
        std::copy_n(sizes[rank].begin() + plan.first, plan.count, wire[rank].begin() + plan.count_offset());
        if (plan.count < plan.wire_rows) require(wire[rank].back() == 0);
    }
    for (unsigned rank = 0; rank < 2; ++rank) {
        const auto plan = strix::pair::selected_row_split(rows, rank, width);
        const auto& peer = wire[1U-rank];
        std::copy_n(peer.begin(), std::size_t{plan.peer_count} * width, lists[rank].begin() + plan.peer_list_offset());
        std::copy_n(peer.begin() + plan.count_offset(), plan.peer_count, sizes[rank].begin() + plan.peer_first);
        require(lists[rank] == reference && sizes[rank] == counts);
        // Negative control: row/list order is part of the identity.
        lists[rank][0] ^= 1U;
        require(lists[rank] != reference);
    }
}

int main() {
    bf16_wire_roundtrip();
    constexpr strix::sparse_select::Geometry geometry{4, 512, false};
    for (unsigned end : {1U, 1024U, 2048U, 2049U, 2051U})
        require(!strix::pair::selected_row_split_admitted(true, strix::sparse_select::selection_is_identity(geometry, end - 1U), 1));
    require(strix::pair::selected_row_split_admitted(true, strix::sparse_select::selection_is_identity(geometry, 2051U), 1));
    static_assert(!strix::glm::pf::index_split_same_selector_schedule(13000, 4096));
    static_assert(!strix::glm::pf::index_split_same_selector_schedule(29384, 4096));
    static_assert(strix::glm::pf::index_split_same_selector_schedule(12288, 4096));
    static_assert(strix::glm::pf::index_split_same_selector_schedule(16384, 4096));
    // Default ON in every tier; either master baseline switch restores replicated selection when the switch is unset.
    require(strix::glm::pf::index_split_default(nullptr, nullptr) && strix::glm::pf::index_split_default("0", ""));
    require(!strix::glm::pf::index_split_default("1", nullptr) && !strix::glm::pf::index_split_default(nullptr, "1"));
    require(strix::glm::pf::index_split_requested() ==
            strix::envcfg::parse_flag(std::getenv("STRIX_GLM_PF_IDX_SPLIT"),
                                      strix::glm::pf::index_split_default(std::getenv("STRIX_GLM_BASELINE"),
                                                                          std::getenv("STRIX_BASELINE"))));
    for (unsigned rows : {1U, 2U, 7U, 8U, 4096U}) selected_lists(rows);
    rejects([] { (void)strix::pair::selected_row_split(7, 2, 2051); });
    rejects([] { (void)strix::pair::selected_row_split(7, 0, 0); });
    even_pieces();
    group_pieces_match_solo();
    static_assert(seqpar_compute_streams() == 2);
    static_assert(seqpar_compute_streams("1") == 1);
    static_assert(seqpar_compute_streams("2") == 2);
    for (const char* value : {"", "0", "3", "auto", "01", "1 "})
        rejects([=] { (void)seqpar_compute_streams(value); });
    rejects([] { (void)seqpar_moe_piece(0, 0); });
    rejects([] { (void)seqpar_moe_piece(8192, 8192); });
    rejects([] { strix::pair::run_row_shard_layer(0, [](strix::pair::RowShardStep, unsigned) {}); });
    rejects([] { strix::pair::run_row_shard_layer(3, [](strix::pair::RowShardStep, unsigned) {}); });
    single_stream_schedule(1);
    single_stream_schedule(2);
    for (unsigned rows : {2U, 6U, 4096U, 8192U, 8194U, 16384U, 32768U, 65536U}) moe_pieces(rows);
    static_assert(GlmSeqparTraits::kPlan != GlmTraits::kPlan);
    static_assert(seqpar_rows(8192, 1).first == 4096);
    static_assert(seqpar_rows(8192, 0).bytes() == 64U * 1024U * 1024U);
    for (unsigned rows : {2U, 4U, 4096U, 8192U, 65536U}) split(rows);
    for (unsigned rows : {0U, 1U, 3U, 8191U}) {
        require(!seqpar_admits(rows));
        rejects([=] { (void)seqpar_rows(rows, 0); });
    }
    rejects([] { (void)seqpar_rows(8192, 2); });
    rejects([] { (void)seqpar_tile(3, 2, 0); });
    rejects([] { (void)seqpar_owner({0, 4}, 2); });
    for (unsigned rows : {2U, 6U, 128U}) roundtrip(rows);
    for (unsigned rows = 2; rows <= 256; rows += 2) {
        tiled_plan(rows, 1);
        tiled_plan(rows, 2);
        roundtrip(rows, 2);
    }
    for (unsigned rows : {1024U, 8192U, 65536U}) tiled_plan(rows, 2);
    bf16_wire_roundtrip();
    i8b64_wire_roundtrip();
    direct_wire();
    bandwidth_bound();
    std::puts("glm seqpar host ownership/tile/payload/bitwise roundtrip/direct-wire/bandwidth/single-stream tests: PASS");
}
