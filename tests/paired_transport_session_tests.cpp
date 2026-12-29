#include "strix/dist/paired_transport_session.hpp"

#include <iostream>

using namespace strix::dist::paired_decode;

static void check(bool ok) {
    if (!ok) throw std::runtime_error("paired transport session check failed");
}

static void parity(const Batch& batch, bool compact) {
    const Batch peer(batch.layout(), batch.rows(), decode_profile(batch.profile_flags()));
    const auto rows = batch.rows().size();
    std::vector<float> reference;
    reference.reserve(242688 * rows);
    for (bool single : {true, false}) {
        PairedTransportSession session({true}, single);
        std::size_t sent = 0, done = 0, offset = 0;
        auto fill = [&](std::size_t i, std::span<float> a, std::span<float> b) {
            check(i == sent++ && a.size() == rows * (i < 44 ? 3072 : 3840));
            check(a.size() == b.size());
            for (std::size_t k = 0; k < a.size(); ++k) {
                a[k] = static_cast<float>((k + i) % 97) - 48.0F;
                b[k] = static_cast<float>((k + 3 * i) % 31) - 15.0F;
            }
        };
        auto consume = [&](std::size_t i, std::span<const float> sum) {
            check(i == done++ && sent == std::min<std::size_t>(72, i + (single ? 1 : 2)));
            check(sum.size() == rows * (i < 44 ? 3072 : 3840));
            if (single) {
                for (std::size_t k = 0; k < sum.size(); ++k) {
                    const float expected = static_cast<float>((k + i) % 97 + (k + 3 * i) % 31) - 63.0F;
                    check(std::fabs(sum[k] - expected) <= (compact ? 0.3F : 0.0F));
                }
                reference.insert(reference.end(), sum.begin(), sum.end());
            } else {
                check(std::equal(sum.begin(), sum.end(), reference.data() + offset));
            }
            offset += sum.size();
        };
        check(session.step(batch, peer, {compact}, fill, consume) ==
              (compact ? WireFormat::int8_g256 : WireFormat::bf16));
        const auto& s = session.stats();
        check(done == 72 && sent == 72 && s.joins_executed == 72);
        check(s.bytes_sent == rows * (compact ? 244640 : 485376));
        check(s.fallbacks == (compact ? 0U : 1U) && s.checksum_aborts == 0);
    }
}

int main() {
    using strix::profile::Name;
    std::array<Row, max_rows> rows{};
    for (std::size_t c = 1; c <= max_rows; ++c) {
        rows[c - 1] = {c, 100 + c, 700 + c};
        const Batch local(Layout::tp2, std::span(rows).first(c));
        parity(local, true);
        parity(local, false);
        const Batch turbo(Layout::tp2, local.rows(), Name::turbo);
        check(local.profile_flags() == fast_flag && turbo.profile_flags() == 3);
        check(decode_profile(turbo.profile_flags()) == Name::turbo);
        parity(turbo, true);
        parity(turbo, false);
        auto bad = rows;
        bad[c - 1].route_checksum ^= 1;
        const Batch peer(Layout::tp2, std::span(bad).first(c));
        PairedTransportSession session({true});
        bool called = false;
        auto unexpected = [&](auto...) { called = true; };
        try {
            session.step(turbo, local, {true}, unexpected, unexpected);
            check(false);
        } catch (const std::invalid_argument&) {
            const auto& s = session.stats();
            check(!called && !s.checksum_aborts && !s.bytes_sent && !s.joins_executed && !s.fallbacks);
        }
        try {
            session.step(local, peer, {true}, unexpected, unexpected);
            check(false);
        } catch (const std::invalid_argument&) {
            const auto& s = session.stats();
            check(!called && s.checksum_aborts == 1 && !s.bytes_sent && !s.joins_executed && !s.fallbacks);
        }
    }
    std::cout << "Paired transport session passed FAST and TURBO C=1..32\n";
}
