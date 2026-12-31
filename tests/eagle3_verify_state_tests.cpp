#include "strix/spec/eagle3_verify_state.hpp"

#include <cstdio>
#include <limits>

namespace {
using State = strix::spec::Eagle3VerifyState;
using Token = State::Token;
constexpr Token eos = 99;
constexpr Token drafts[]{1, 2, 3, 4, 5};

#define CHECK(expr) do { if (!(expr)) return __LINE__; } while (false)

constexpr int sweep(std::size_t k) {
    constexpr auto cap = (std::numeric_limits<std::size_t>::max)();
    for (std::size_t room = 0; room <= k + 2; ++room) {
        for (std::size_t match = 0; match <= k; ++match) {
            for (std::size_t stop = 0; stop <= k + 1; ++stop) {
                State s(cap - room, cap, eos);
                Token target[]{1, 2, 3, 4, 5, 6};
                target[match] = 77;
                if (stop <= k) target[stop] = eos;
                CHECK(s.begin(drafts, k) == (room != 0));
                if (!room) {
                    CHECK(s.stopped() && !s.active() && !s.verify(target, 1).ok);
                    continue;
                }
                CHECK(s.active() && s.committed_cursor() == cap - room);
                CHECK(s.overlay_size() == (room > k ? k : room - 1));
                auto n = match < stop ? match : stop;
                if (n >= room) n = room - 1;
                const auto r = s.verify(target, k + 1);
                CHECK(r.ok && r.accept_len == n && r.target == target[n]);
                CHECK(r.target_slot == cap - room + n);
                CHECK(s.committed_cursor() == r.target_slot + 1 && s.valid());
                CHECK(!s.active() && !s.overlay_size());
                CHECK(s.ended() == (n == stop));
                CHECK(s.stopped() == (n == stop || n + 1 == room));
                CHECK(!s.verify(target, k + 1).ok);
                CHECK(s.begin(drafts, k) == !s.stopped());
            }
        }
    }
    for (std::size_t pos = 0; pos < k; ++pos) {
        Token chain[]{1, 2, 3, 4, 5};
        chain[pos] = eos;
        State s(7, 40, eos);
        CHECK(s.begin(chain, k) && s.overlay_size() == pos + 1);
        const auto r = s.verify(chain, pos + 1);
        CHECK(r.ok && r.accept_len == pos && r.target == eos);
        CHECK(s.committed_cursor() == 8 + pos && s.ended() && !s.active());
        s.discard();
        CHECK(!s.begin(chain, k));
        State retry(7, 40, eos);
        CHECK(retry.begin(chain, k));
        const auto correction = retry.verify(drafts, pos + 1);
        CHECK(correction.ok && correction.accept_len == pos && !retry.stopped());
        CHECK(correction.target == drafts[pos] && retry.overlay_size() == 0);
    }
    return 0;
}

constexpr int invalid() {
    State bad(9, 8, eos);
    CHECK(!bad.valid() && !bad.begin(drafts, 1));
    State s(3, 20, eos);
    CHECK(!s.verify(drafts, 1).ok);
    CHECK(!s.begin(nullptr, 1) && !s.begin(drafts, 0) && !s.begin(drafts, 6));
    CHECK(s.begin(drafts, 5) && !s.begin(drafts + 1, 2));
    CHECK(!s.verify(nullptr, 1).ok && !s.verify(drafts, 0).ok);
    CHECK(!s.verify(drafts, 7).ok && !s.verify(drafts, 5).ok);
    CHECK(s.active() && s.overlay_size() == 5 && s.committed_cursor() == 3);
    s.discard();
    CHECK(!s.active() && !s.overlay_size() && s.committed_cursor() == 3);
    CHECK(s.begin(drafts, 2) && !s.verify(drafts, 2).ok);
    const auto r = s.verify(drafts, 3);
    CHECK(r.ok && r.accept_len == 2 && s.committed_cursor() == 6);
    return 0;
}

constexpr int repeated() {
    State s(0, 1000, eos);
    std::size_t cursor = 0;
    for (std::size_t round = 0; cursor < 1000; ++round) {
        const auto k = round % 5 + 1;
        auto n = (round / 5) % (k + 1);
        if (n >= 1000 - cursor) n = 999 - cursor;
        Token target[]{1, 2, 3, 4, 5, 6};
        target[n] = 42;
        CHECK(s.begin(drafts, k));
        const auto r = s.verify(target, n + 1);
        CHECK(r.ok && r.accept_len == n && r.target_slot == cursor + n && r.target == 42);
        cursor += n + 1;
        CHECK(s.committed_cursor() == cursor && !s.overlay_size() && !s.active());
    }
    CHECK(s.stopped() && !s.ended());
    return 0;
}
static_assert(invalid() == 0 && sweep(1) == 0);
}  // namespace

int main() {
    int line = invalid();
    for (std::size_t k = 1; !line && k <= 5; ++k) line = sweep(k);
    if (!line) line = repeated();
    if (line) {
        std::printf("FAIL at line %d\n", line);
        return 1;
    }
    std::puts("PASS Eagle3VerifyState K=1..5");
}
