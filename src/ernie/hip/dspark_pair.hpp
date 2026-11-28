#pragma once
// ERNIE pair speculative decode with the DSpark drafter (opt-in --draft dspark of apps/ernie_rank_main.hip).
//
// Who drives. The drafter needs the taps of layers 40/41/42 and the lm_head, so it lives on rank 1; the shared
// spec::BlockSpeculator runs there too and rank 1 is the request leader. Its VerifyTarget (PairTarget below) sends the
// verify tokens to rank 0, which embeds them, runs layers [0, 22) and returns the FP32 seam rows; rank 1 runs layers
// [22, 43) and the head on ALL rows, picks the greedy token of every row (the first maximum, the plain decode's rule) and the
// shared loop accepts the longest prefix of the proposals equal to those picks. The emitted ids are therefore the plain
// greedy ids by construction (given the device rows are independent of the row count: the ticket compares them).
//
// Embeddings. The target embedding lives in the rank-0 copy only. Rank 0 embeds every verify token itself; the draft block
// needs the anchor's row on rank 1 and asks rank 0 for it (one 16 KiB row, one round trip per drafted block, ~0.2 ms); the
// constant noise-token row is asked once. No tensor is copied into the rank-1 model directory.
//
// Wire (rank 1 -> rank 0): Request {kind, rows/token, position, rewind}; verify tokens follow as rows x u32.
//   verify: rank 0 rewinds its attention caches to `rewind` when set, runs [rows] tokens at `position`, replies with
//           rows x 4 x 4096 FP32 (the seam of the plain runner). position == 0 starts a chat (caches reset).
//   embed : rank 0 replies with 4096 FP32 (the BF16 embedding row of the token in Request::rows).
//   done  : both ranks leave.
// Rewind: after a verify of R rows of which k were accepted, both ranks drop the rows k..R-1: rank 1 immediately, rank 0 at
// the next request (its caches only matter when the next rows arrive; the cache slots are rewritten).
#include "ernie/hip/dspark_device.hpp"
#include "strix/ernie/draft.hpp"
#include "strix/ernie/dspark_forward.hpp"
#include "strix/spec/block_drafter.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::ernie::device::dspark_pair {

inline constexpr std::uint32_t kVerify = 1U, kEmbed = 2U, kDone = 3U, kNoRewind = ~std::uint32_t{0};
inline constexpr unsigned kMaxVerifyRows = 8U;  // anchor + 7 proposals
struct Request {
    std::uint32_t kind = 0, rows = 0, position = 0, rewind = kNoRewind;
};
static_assert(sizeof(Request) == 16U);

template <class T> std::span<const std::byte> bytes_of(const T& v) { return std::as_bytes(std::span(&v, 1)); }

// Rank 0: serve requests until kDone. Forward: the rank's RankForward (streams(), layers(), reset(), rewind()).
template <class Forward, class Link, class WeightsT>
void follow(Forward& forward, WeightsT& w, Link& link, hipStream_t s) {
    std::vector<float> rows_host(std::size_t{128U} * kFlat), embed_row(kHidden);
    std::vector<std::uint32_t> tokens(128U);
    const auto embed = [&](std::uint32_t id, std::span<float> row) {
        w.host().read("model.embed_tokens.weight", row.first(kHidden), std::size_t{id} * kHidden);
    };
    for (;;) {
        Request q;
        link.receive(std::as_writable_bytes(std::span(&q, 1)));
        if (q.kind == kDone) return;
        if (q.kind == kEmbed) {
            embed(q.rows, embed_row);
            link.send(std::as_bytes(std::span(embed_row)));
            continue;
        }
        if (q.kind != kVerify || q.rows == 0U || q.rows > tokens.size()) throw std::runtime_error("dspark pair: bad request");
        link.receive(std::as_writable_bytes(std::span(tokens).first(q.rows)));
        if (q.position == 0U) forward.reset();
        else if (q.rewind != kNoRewind) forward.rewind(q.rewind);
        for (unsigned r = 0; r < q.rows; ++r) {
            const auto row = std::span(rows_host).subspan(std::size_t{r} * kFlat, kFlat);
            embed(tokens[r], row.first(kHidden));
            for (unsigned st = 1; st < kStreams; ++st)
                std::memcpy(row.data() + std::size_t{st} * kHidden, row.data(), kHidden * sizeof(float));
        }
        const std::size_t bytes = std::size_t{q.rows} * kFlat * sizeof(float);
        check(hipMemcpyAsync(forward.streams(), rows_host.data(), bytes, hipMemcpyHostToDevice, s), "dspark embed upload");
        forward.layers(q.rows, q.position, s);
        check(hipMemcpyAsync(rows_host.data(), forward.streams(), bytes, hipMemcpyDeviceToHost, s), "dspark seam download");
        check(hipStreamSynchronize(s), "dspark seam sync");
        link.send(std::as_bytes(std::span(rows_host).first(std::size_t{q.rows} * kFlat)));
    }
}

struct ChatInput {
    std::vector<std::uint32_t> prompt, expect;
};

// The drafter weights and scratch, built before the link opens (its load time must not sit inside the peer's handshake wait);
// the embedding round trip is bound by lead() once the link exists.
struct Drafter {
    std::function<void(std::uint32_t, std::span<float>)> embed;
    std::unique_ptr<DsparkDevice> device;
    Drafter(Weights& w, unsigned max_positions, hipStream_t s)
        : device(std::make_unique<DsparkDevice>(
              w, [this](std::uint32_t id, std::span<float> row) { embed(id, row); }, max_positions,
              static_cast<std::uint32_t>(strix::ernie::dspark_declaration.noise_token), s)) {
        check(hipStreamSynchronize(s), "dspark load sync");
    }
};

// Rank 1: the speculative leader. Forward: RankForward of layers [22, 43); head: the target Head (all rows).
template <class Forward, class HeadT, class Link>
int lead(Forward& forward, HeadT& head, Link& link, hipStream_t s, Drafter& parts, const std::vector<ChatInput>& chats,
         unsigned generate, unsigned max_positions) {
    using clock = std::chrono::steady_clock;
    const auto since = [](clock::time_point t) { return std::chrono::duration<double, std::milli>(clock::now() - t).count(); };
    const auto& policy = strix::ernie::dspark_block_policy;

    // The embedding of a token on rank 1: one round trip to rank 0.
    parts.embed = [&](std::uint32_t id, std::span<float> row) {
        const Request q{kEmbed, id, 0U, kNoRewind};
        link.send(bytes_of(q));
        link.receive(std::as_writable_bytes(row.first(kHidden)));
    };
    DsparkDevice& device = *parts.device;
    std::printf("ernie dspark drafter ready device GiB=%.2f vocab=%u\n", double(device.device_bytes()) / 1073741824.0,
                device.vocab());
    std::fflush(stdout);
    strix::ernie::dspark::BlockForwardBinding<DsparkDevice> binding(device, policy, max_positions);

    // The VerifyTarget: both ranks run the rows, rank 1 picks per row and keeps the taps of the rows for commit().
    struct PairTarget final : strix::spec::VerifyTarget {
        Forward& forward;
        HeadT& head;
        Link& link;
        hipStream_t s;
        strix::ernie::dspark::BlockForwardBinding<DsparkDevice>& binding;
        std::uint32_t position = 0, rewind = kNoRewind, last_rows = 0;
        std::vector<float> seam, stream_rows, taps, logits;
        double verify_ms[kMaxVerifyRows + 1U] = {};  // wall of verify() (both ranks, head and picks included) by row count
        unsigned verify_n[kMaxVerifyRows + 1U] = {};
        PairTarget(Forward& f, HeadT& h, Link& l, hipStream_t st, strix::ernie::dspark::BlockForwardBinding<DsparkDevice>& b)
            : forward(f), head(h), link(l), s(st), binding(b), seam(std::size_t{128U} * kFlat),
              stream_rows(std::size_t{128U} * kFlat), taps(std::size_t{128U} * strix::ernie::dspark::kTapWidth) {}
        void begin() {
            forward.reset();
            position = 0;
            rewind = kNoRewind;
            last_rows = 0;
        }
        void verify(std::span<const std::uint32_t> tokens, std::vector<std::uint32_t>& greedy) override {
            const auto started = std::chrono::steady_clock::now();
            const auto rows = static_cast<unsigned>(tokens.size());
            if (rows == 0U || rows > 128U) throw std::invalid_argument("dspark verify rows");
            const Request q{kVerify, rows, position, rewind};
            link.send(bytes_of(q));
            link.send(std::as_bytes(tokens));
            rewind = kNoRewind;
            link.receive(std::as_writable_bytes(std::span(seam).first(std::size_t{rows} * kFlat)));
            check(hipMemcpyAsync(forward.streams(), seam.data(), std::size_t{rows} * kFlat * sizeof(float), hipMemcpyHostToDevice, s),
                  "dspark seam upload");
            // taps: a_j = B(mean of the four streams) of the rows after layers 40, 41, 42 (the layer's block output)
            const auto tap = [&](unsigned layer, const float*, const float* block, unsigned n) {
                constexpr auto first_tap = static_cast<unsigned>(strix::ernie::dspark_taps[0]);
                constexpr auto last_tap = static_cast<unsigned>(strix::ernie::dspark_taps[2]);
                if (layer < first_tap || layer > last_tap) return;
                const unsigned t = layer - first_tap;
                check(hipMemcpyAsync(stream_rows.data(), block, std::size_t{n} * kFlat * sizeof(float), hipMemcpyDeviceToHost, s),
                      "dspark tap download");
                check(hipStreamSynchronize(s), "dspark tap sync");
                for (unsigned r = 0; r < n; ++r)
                    strix::ernie::dspark::tap_mean_bf16(
                        std::span<const float>(stream_rows).subspan(std::size_t{r} * kFlat, kFlat),
                        std::span<float>(taps).subspan(std::size_t{r} * strix::ernie::dspark::kTapWidth + std::size_t{t} * kHidden, kHidden));
            };
            forward.layers(rows, position, s, tap);
            check(head.rows(forward.streams(), rows, s), "dspark head");
            logits.resize(std::size_t{rows} * head.vocab());
            check(hipMemcpyAsync(logits.data(), head.logits(), logits.size() * sizeof(float), hipMemcpyDeviceToHost, s),
                  "dspark logits download");
            check(hipStreamSynchronize(s), "dspark head sync");
            greedy.resize(rows);
            for (unsigned r = 0; r < rows; ++r) {
                const float* row = logits.data() + std::size_t{r} * head.vocab();
                std::size_t best = 0;
                for (std::size_t i = 1; i < head.vocab(); ++i)
                    if (row[i] > row[best]) best = i;  // the first maximum: the plain decode's rule
                greedy[r] = static_cast<std::uint32_t>(best);
            }
            last_rows = rows;
            if (rows <= kMaxVerifyRows) {
                verify_ms[rows] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
                ++verify_n[rows];
            }
        }
        void commit(std::uint32_t k) override {
            if (k == 0U || k > last_rows) throw std::logic_error("dspark commit");
            forward.rewind(position + k);
            if (k < last_rows) rewind = position + k;
            binding.committed(std::span<const float>(taps).first(std::size_t{k} * strix::ernie::dspark::kTapWidth), k, position);
            position += k;
        }
    } target(forward, head, link, s, binding);

    unsigned all_equal = 0;
    for (std::size_t c = 0; c < chats.size(); ++c) {
        const auto& chat = chats[c];
        target.begin();
        binding.reset();
        const auto t0 = clock::now();
        std::vector<std::uint32_t> greedy;
        target.verify(chat.prompt, greedy);  // the prefill pass: the last row's pick is the first anchor
        target.commit(static_cast<std::uint32_t>(chat.prompt.size()));
        std::vector<std::uint32_t> ids{greedy.back()};
        const double ttft = since(t0);

        strix::ernie::dspark::GuardedChain<DsparkDevice> chain(policy, binding);
        strix::spec::BlockConfig base;
        base.max_block = kMaxVerifyRows;
        base.arbiter.windows.clear();
        for (std::uint32_t r = 1; r <= kMaxVerifyRows; ++r) base.arbiter.windows.push_back(r);
        strix::spec::BlockDrafter block_drafter(strix::spec::parallel_block_config(policy, 25.0, base), &chain);
        // priors from the work arithmetic (draft-REPORT): verify(R rows) ms on the pair; measured walls rescale them
        constexpr double kVerifyMs[kMaxVerifyRows] = {52.0, 72.0, 88.0, 102.0, 114.0, 125.0, 135.0, 145.0};
        for (std::uint32_t r = 1; r <= kMaxVerifyRows; ++r) block_drafter.seed_verify_ms(r, kVerifyMs[r - 1U]);
        block_drafter.commit(chat.prompt);
        block_drafter.commit(std::span<const std::uint32_t>(ids.data(), 1U));
        chain.start(ids[0], chat.prompt.size());
        strix::spec::BlockSpeculator speculator(block_drafter, target);
        speculator.start(ids[0]);
        std::uint64_t rounds = 0, proposed = 0, accepted = 0, plain_rows = 0;
        while (ids.size() < generate) {
            strix::spec::StepParams params;
            params.remaining = generate - static_cast<unsigned>(ids.size());
            params.max_rows = std::min<std::uint32_t>(kMaxVerifyRows, max_positions - target.position);
            params.context = target.position;
            if (params.max_rows == 0U) break;
            const auto record = speculator.step(ids, params);
            if (record.emitted == 0U) throw std::runtime_error("dspark: no progress");
            ++rounds;
            proposed += record.proposed;
            accepted += record.accepted;
            plain_rows += record.proposed == 0U;
        }
        ids.resize(generate);
        const double total = since(t0);
        unsigned equal = 0;
        for (std::size_t i = 0; i < ids.size() && i < chat.expect.size(); ++i) equal += ids[i] == chat.expect[i];
        const bool same = !chat.expect.empty() && equal == ids.size();
        all_equal += same;
        std::printf("chat %zu (dspark) prompt=%zu ttft_ms=%.1f decode_tok_s=%.3f rounds=%llu plain_rounds=%llu proposed=%llu "
                    "accepted=%llu tok_per_round=%.3f ids_equal=%u/%zu %s\nids", c, chat.prompt.size(), ttft,
                    generate > 1U ? double(generate - 1U) / ((total - ttft) / 1000.0) : 0.0,
                    static_cast<unsigned long long>(rounds), static_cast<unsigned long long>(plain_rows),
                    static_cast<unsigned long long>(proposed), static_cast<unsigned long long>(accepted),
                    rounds != 0U ? double(generate - 1U) / double(rounds) : 0.0, equal, ids.size(),
                    chat.expect.empty() ? "NO-EXPECT" : same ? "EQUAL" : "DIFFER");
        for (const auto id : ids) std::printf(" %u", id);
        std::printf("\n");
        std::printf("chat %zu verify_ms_by_rows", c);
        for (unsigned r = 1; r <= kMaxVerifyRows; ++r)
            if (target.verify_n[r] != 0U) std::printf(" R%u=%.1f(n=%u)", r, target.verify_ms[r] / target.verify_n[r], target.verify_n[r]);
        const auto chain_wall = block_drafter.measured_chain_ms(static_cast<std::uint32_t>(kMaxVerifyRows - 1U));
        std::printf(" draft_block_ms=%.1f(n=%u)\n", chain_wall.ms, chain_wall.samples);
        std::fill(std::begin(target.verify_ms), std::end(target.verify_ms), 0.0);
        std::fill(std::begin(target.verify_n), std::end(target.verify_n), 0U);
        std::fflush(stdout);
    }
    const Request done{kDone, 0U, 0U, kNoRewind};
    link.send(bytes_of(done));
    std::printf("RESULT dspark chats=%zu ids_equal_chats=%u\n", chats.size(), all_equal);
    return 0;
}

} // namespace strix::ernie::device::dspark_pair
