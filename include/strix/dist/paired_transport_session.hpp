#pragma once

#include "strix/dist/paired_decode_wire.hpp"
#include "strix/dist/usb4_double_slot.hpp"
#include "strix/pair/bf16_wire.hpp"

#include <optional>
#include <vector>

namespace strix::dist::paired_decode {

// CPU model of one TP2 channel. Counters accumulate across steps. A fallback
// is one asymmetric INT8 advertisement resolved to BF16 at negotiation.
class PairedTransportSession {
public:
    struct Stats {
        std::size_t bytes_sent{}, joins_executed{}, fallbacks{}, checksum_aborts{};
    };

    explicit PairedTransportSession(Capabilities mine, bool single_flight = false)
        : mine_(mine), single_(single_flight) {}

    [[nodiscard]] const Stats& stats() const noexcept { return stats_; }

    // Fill both rank contributions, then consume their decoded FP32 sum.
    // Spans expire on callback return. Independent joins may be prepared one
    // ahead of consumption. The simulation groups hidden joins before fused.
    template<class Fill, class Consume>
    WireFormat step(const Batch& local, const Batch& peer, Capabilities theirs,
                    Fill&& fill, Consume&& consume) {
        if (local.layout() != Layout::tp2 || peer.layout() != Layout::tp2)
            throw std::invalid_argument("transport session requires TP2");
        const auto a = local.rows(), b = peer.rows();
        for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
            if (a[i].route_checksum != b[i].route_checksum) {
                ++stats_.checksum_aborts;
                throw std::invalid_argument("paired route checksum mismatch");
            }
        }
        const auto format = negotiate(local, mine_, peer, theirs);
        if (format == WireFormat::int8_g256) {
            run<std::uint32_t>(local, fill, consume);
        } else {
            if ((local.profile_flags() & fast_flag) && (mine_.direct_int8 || theirs.direct_int8))
                ++stats_.fallbacks;
            run<std::uint16_t>(local, fill, consume);
        }
        return format;
    }

private:
    using Piece = Usb4DoubleSlot::Piece;
    static constexpr std::size_t hidden_count = 44, fused_count = 28;

    template<class Word, class Fill, class Consume>
    void run(const Batch& batch, Fill& fill, Consume& consume) {
        const Join hidden(batch, 3072), fused(batch, 3840);
        const auto shape = [&](std::size_t i) -> const Join& {
            return i < hidden_count ? hidden : fused;
        };
        constexpr bool compact = sizeof(Word) == 4;
        const auto words = [](const Join& j) { return compact ? j.words() : j.elements(); };
        const auto capacity = words(fused);
        std::vector<Word> storage(capacity * (single_ ? 2 : 4));
        auto scratch = std::as_writable_bytes(std::span(storage));
        Usb4DoubleSlot slots(scratch.data(), scratch.size(), capacity * sizeof(Word), single_);
        std::vector<float> left(fused.elements()), right(fused.elements());

        const auto pack = [](const Join& j, std::span<float> values, std::span<Word> wire) {
            if constexpr (compact) {
                j.pack(values, wire);
            } else {
                for (std::size_t k = 0; k < j.elements(); ++k)
                    wire[k] = weight::scalar_float::bf16_encode(values[k]);
            }
        };
        const auto finish = [&](const Piece& p) {
            slots.begin_sum(p, p.sequence);
            const auto& j = shape(p.sequence);
            auto sum = std::span(left).first(j.elements());
            const auto* tx = reinterpret_cast<const Word*>(p.tx);
            const auto* rx = reinterpret_cast<const Word*>(p.rx);
            if constexpr (compact) {
                j.unpack({tx, j.words()}, sum);
                j.unpack({rx, j.words()}, std::span(right).first(j.elements()));
                for (std::size_t k = 0; k < sum.size(); ++k) sum[k] += right[k];
            } else {
                for (std::size_t k = 0; k < sum.size(); ++k)
                    sum[k] = pair::bf16_wire::decode(tx[k]) + pair::bf16_wire::decode(rx[k]);
            }
            consume(p.sequence, std::span<const float>(sum));
            slots.complete(p, p.sequence + 1);
            ++stats_.joins_executed;
        };

        std::optional<Piece> pending;
        for (std::size_t i = 0; i < hidden_count + fused_count; ++i) {
            const auto& j = shape(i);
            const auto p = slots.begin_pack(i, words(j) * sizeof(Word));
            auto a = std::span(left).first(j.elements());
            auto b = std::span(right).first(j.elements());
            fill(i, a, b);
            pack(j, a, {reinterpret_cast<Word*>(p.tx), words(j)});
            pack(j, b, {reinterpret_cast<Word*>(p.rx), words(j)});
            slots.sent(p);
            stats_.bytes_sent += p.bytes;
            if (pending) finish(*pending);
            if (single_) finish(p);
            else pending = p;
        }
        if (pending) finish(*pending);
    }

    Capabilities mine_;
    bool single_;
    Stats stats_;
};

} // namespace strix::dist::paired_decode
