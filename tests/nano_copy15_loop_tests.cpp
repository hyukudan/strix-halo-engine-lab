#include "strix/env_flags.hpp"
#include "strix/models/nemochonk/nano_copy15_loop.hpp"

#include <numeric>
#include <source_location>
#include <vector>

namespace {
using strix::nemochonk::NanoCopy15Loop;
using Id = std::uint32_t;

void check(bool ok, std::source_location at = std::source_location::current()) {
    if (!ok) throw std::runtime_error("Nano loop line " + std::to_string(at.line()));
}

// Serial oracle emits successive IDs. Place disjoint source fragments in
// the prompt, with a stale final candidate on the last short edit.
void trace(bool code, Id prompt, Id acceptance) {
    std::vector<Id> seed;
    constexpr Id first = 100000;
    Id cursor = first;
    if (code) {
        for (Id i = 0; i < 96; ++i) {
            const Id k = i < 48 ? 15 : 3;
            for (Id id = cursor - k; id <= cursor + k; ++id) seed.push_back(id);
            if (i == 95) seed.back() = 0;
            seed.push_back(0);
            cursor += k + 1;
        }
    }
    seed.resize(prompt - 15, 0);
    for (Id id = first - 15; id < first; ++id) seed.push_back(id);
    NanoCopy15Loop loop(seed);
    Id pos = prompt, pending = first, launches = 0, hits = 0, accepted = 0;
    std::vector<Id> emitted;
    for (Id i = 0; i < 100; ++i) {
        const Id k = code && i < 96 ? (i < 48 ? 15U : 3U) : 1U;
        const auto before = pos;
        const auto prior = launches;
        Id restores = 0;
        const auto r = loop.round(pending, pos, prompt + 2000, 2000, {},
            [&](std::span<const Id> rows, std::uint64_t mask, std::span<Id> target) {
                check(rows.size() == k + 1 && rows.front() == pending);
                check(mask == (std::uint64_t{1} << k) - 1);
                std::iota(target.begin(), target.end(), first + before - prompt + 1);
            }, [&](Id row) {
                ++restores;
                check(row == k - 1);
            }, [&](Id id) {
                ++launches;
                return (i * 37) % 100 < acceptance ? id + 1 : 0U;
            });
        check(r.proposed == k && r.skip_drafter == (k > 1));
        check(launches - prior == unsigned(k == 1));
        check(restores == unsigned(r.accepted < k));
        check(pos == before + r.accepted + 1 && loop.history().tokens() == pos);
        check(loop.history().at(before) == pending);
        if (r.matched) ++hits;
        else accepted += r.accepted;
        for (auto j = before + 1; j < pos; ++j) emitted.push_back(loop.history().at(j));
        pending = r.pending.value();
        emitted.push_back(pending);
    }
    check(hits == (code ? 96U : 0U) && launches == 100 - hits);
    if (!code) check(accepted == acceptance);
    check(emitted.size() == (code ? 48 * 20 - 1 + 8 : 100 + acceptance));
    for (Id j = 0; j < emitted.size(); ++j) check(emitted[j] == first + j + 1);
}
} // namespace

struct ByteTokenizer {
    bool is_special(Id id) const { return id == 0; }
    std::vector<Id> encode(std::string_view text) const { return {text.begin(), text.end()}; }
    std::string decode(std::span<const Id> ids) const { return {ids.begin(), ids.end()}; }
};

void view_round(std::string_view source, std::string_view anchor, std::string_view expected) {
    ByteTokenizer tok;
    auto seed = tok.encode(source);
    seed.push_back(0);
    seed.insert(seed.end(), anchor.begin(), anchor.end() - 1);
    NanoCopy15Loop loop(seed, tok);
    Id pos = static_cast<Id>(seed.size()), restored = 99;
    const auto result = loop.try_copy(static_cast<Id>(anchor.back()), pos, pos + 8, 7, {},
        [&](std::span<const Id> rows, std::uint64_t mask, std::span<Id> target) {
            check(tok.decode(rows.subspan(1)) == expected);
            check(mask == (1ULL << expected.size()) - 1);
            target[0] = rows[1];
            target[1] = 999;
        }, [&](Id row) { restored = row; }, [](Id) { check(false); });
    check(result.matched == 4 && result.accepted == 1 && restored == 1 && result.pending == 999);
    check(pos == seed.size() + 2 && loop.history().tokens() == pos);
}

int main() {
    view_round("1: alpha\n2: beta\n3: gamma", "pha\n", "beta\nga");
    view_round("1: alpha\n2: beta\n3: gamma", "a\nbe", "ta\ngamm");
    view_round("1: alpha\n2: beta\n3: gamma", "ha\\n", "beta\\ng");
    view_round(R"({"name":"file"})", R"({\"n)", R"(ame\":\)");
    for (const char* value : {"", "0", "1"}) {
        for (const char* name : {"STRIX_NANO_COPY15", "STRIX_NANO_COPY15_GRAPH", "STRIX_NANO_COPY15_POOL", "STRIX_NANO_COPY_VIEWS"}) {
#ifdef _WIN32
            check(_putenv_s(name, value) == 0);
#else
            check((*value ? setenv(name, value, 1) : unsetenv(name)) == 0);
#endif
        }
        check(strix::envcfg::nano_copy_views() == (*value == '1'));
        check(strix::envcfg::nano_copy15_graph() == (*value == '1'));
        check(strix::envcfg::nano_copy15_pool() == (*value == '1'));
        check(strix::envcfg::nano_copy15() == (*value == '1'));
        if (!strix::envcfg::nano_copy15()) continue;
        std::vector<Id> seed(31);
        std::iota(seed.begin(), seed.end(), 1U);
        for (Id i = 1; i < 16; ++i) seed.push_back(i);
        NanoCopy15Loop loop(seed);
        Id pos = Id(seed.size()), launches = 0, restored = 99;
        const auto hit = loop.try_copy(16, pos, 100, 30, {},
            [](std::span<const Id> rows, std::uint64_t mask, std::span<Id> target) {
                check(rows.size() == 16 && mask == 0x7fff);
                std::iota(target.begin(), target.end(), 17U);
                target[9] = 77;
            }, [&](Id row) { restored = row; }, [&](Id) { ++launches; });
        check(hit.skip_drafter && !launches && hit.proposed == 15);
        check(hit.accepted == 9 && restored == 9 && hit.pending == 77);
        check(pos == seed.size() + 10 && loop.history().tokens() == pos && loop.history().at(pos - 1) == 25);
    }
    trace(true, 4096, 100);
    trace(false, 128, 63);
    trace(false, 16384, 64);
}
