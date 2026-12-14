// Host replay of the persistent global pack. Use distinct payloads so a
// correct position tag with a rejected row's bytes cannot pass.
#include "test.hpp"
#include "strix/attn/derived_prefix.hpp"
#include "strix/attn/live_kv.hpp"
#include "strix/device/transfer_arena.hpp"
#include <vector>
#include <algorithm>
#include <array>
#include <cstdint>

namespace {
using strix::attn::DerivedPrefix;
using Rows = std::array<std::uint32_t, 128>;

void replace_tile(unsigned retained, bool discard) {
    DerivedPrefix pack;
    Rows authoritative{}, physical{};
    {
        DerivedPrefix::Update evaluation;
        CHECK(evaluation.extend(pack, 0, 64) == 0);
        std::fill_n(physical.begin(), 64, 0xaaaaU);
        CHECK(pack.valid() == 0); // forward alone cannot publish
        if (!discard) {
            std::fill_n(authoritative.begin(), retained, 0xaaaaU);
            evaluation.publish(retained);
        }
    }
    CHECK(pack.valid() == retained);
    // Native decode overwrites at least one full, aligned tile and never
    // touches the flash pack. The old high-water mark was still 64.
    const auto frontier = retained + 32U;
    for (unsigned i = retained; i < frontier; ++i) authoritative[i] = 0xbb00U + i;
    auto reference = authoritative;
    for (unsigned i = frontier; i < frontier + 8; ++i) reference[i] = 0xcc00U + i;
    auto stale = physical;
    std::copy_n(reference.begin() + frontier, 8, stale.begin() + frontier);
    CHECK(!std::equal(reference.begin(), reference.begin() + frontier + 8, stale.begin()));
    DerivedPrefix::Update next;
    const auto from = next.extend(pack, frontier, frontier + 8);
    CHECK(from == retained);
    std::copy(reference.begin() + retained, reference.begin() + frontier + 8, physical.begin() + retained);
    CHECK(std::equal(reference.begin(), reference.begin() + frontier + 8, physical.begin()));
    next.publish(frontier + 3);
    CHECK(pack.valid() == frontier + 3);
}

void aliases_and_generation() {
    // At cut 24 the first local global read may be layer 29. The FP32 seam
    // provides producer 23, but no local layer has converted it to FP16 yet.
    DerivedPrefix pack;
    DerivedPrefix::Update alias;
    CHECK(alias.extend(pack, 512, 1024) == 0);
    CHECK(alias.extend(pack, 512, 1536) == 1024);
    CHECK(alias.extend(pack, 512, 1024) == 1024); // earlier piece reused
    CHECK(alias.extend(pack, 512, 1536) == 1536);
    CHECK(pack.valid() == 0);
    alias.publish(1033);
    CHECK(pack.valid() == 1033);
    DerivedPrefix forked;
    DerivedPrefix::Update pending;
    CHECK(pending.extend(forked, 1033, 1040) == 0);
    refuses([&] { (void)pending.extend(pack, 1033, 1040); });
    forked.invalidate();
    pending.publish(1040);
    CHECK(forked.valid() == 0);
    DerivedPrefix::Update after;
    CHECK(after.extend(pack, 1033, 1100) == 1033);
    pack.invalidate();
    after.publish(1100);
    CHECK(pack.valid() == 0);
}
void transfer_arena() {
    using strix::device::TransferArena;
    std::array<std::byte, 3 * TransferArena::alignment + 64> buffer{};
    const auto pass = [&](unsigned id) {
        TransferArena space(buffer.data() + 1U, buffer.size() - 1U);
        auto tokens = space.take<unsigned>(7U);
        std::fill(tokens.begin(), tokens.end(), id);
        auto positions = space.take<std::uint64_t>(5U);
        std::fill(positions.begin(), positions.end(), id + 1U);
        auto status = space.take<unsigned>(4U);
        std::fill(status.begin(), status.end(), id + 2U);
        CHECK(tokens.back() == id && positions.front() == id + 1U && status.back() == id + 2U);
        CHECK(reinterpret_cast<std::uintptr_t>(positions.data()) % TransferArena::alignment == 0U);
        refuses([&] { (void)space.take<unsigned>(buffer.size()); });
        refuses([&] { (void)space.take<std::uint64_t>(SIZE_MAX); });
        return tokens.data();
    };
    const auto first = pass(100);
    CHECK(pass(200) == first);
    TransferArena small(buffer.data(), 3U);
    refuses([&] { (void)small.take<float>(1); });
}

struct Bytes {
    std::vector<std::byte> data;
    void update(std::span<const std::byte> bytes) { data.insert(data.end(), bytes.begin(), bytes.end()); }
};

void live_digest() {
    // Independent scalar oracle. Include -0 and a nontrivial payload so an
    // inadvertent numeric conversion cannot masquerade as identity.
    for (const unsigned ring : {0U, 8U}) for (std::uint64_t end = 0; end <= 25; ++end) {
        const strix::attn::LiveKvRows live{{2U, ring}, end};
        const auto first = ring && end > ring ? end - ring : 0U;
        CHECK(live.slots() == end - first);
        std::vector<std::uint64_t> tags(live.slots());
        std::vector<float> k(2 * tags.size()), v(k.size());
        Bytes reference, actual;
        for (auto* sink : {&reference, &actual}) sink->update(std::as_bytes(std::span(&end, 1U)));
        for (auto p = first; p < end; ++p) {
            const auto slot = ring ? p % ring : p;
            tags[slot] = p;
            k[slot * 2] = -0.0F;
            k[slot * 2 + 1U] = static_cast<float>(p + 3);
            v[slot * 2] = static_cast<float>(p + 11);
            v[slot * 2 + 1U] = -static_cast<float>(p);
            reference.update(std::as_bytes(std::span(&p, 1U)));
            reference.update(std::as_bytes(std::span(k.data() + slot * 2, 2U)));
            reference.update(std::as_bytes(std::span(v.data() + slot * 2, 2U)));
        }
        live.hash(actual, tags, k, v);
        CHECK(actual.data == reference.data);
        if (!tags.empty()) {
            tags.back() = UINT64_MAX;
            refuses([&] { live.hash(actual, tags, k, v); });
            refuses([&] { live.hash(actual, tags, k, std::span(v).subspan(1)); });
        }
    }
}
} // namespace

int main() {
    try {
        replace_tile(0, true);
        for (auto retained : {0U, 1U, 15U, 16U, 17U, 31U}) replace_tile(retained, false);
        aliases_and_generation();
        live_digest();
        transfer_arena();
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
    return 0;
}
