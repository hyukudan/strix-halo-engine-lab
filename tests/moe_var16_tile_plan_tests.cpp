#include "strix/moe/var16_tile_plan.hpp"

#include <cstdlib>
#include <vector>

namespace {
using namespace strix::moe::var16;

void check(bool ok) {
    if (!ok) std::abort();
}

void verify(const std::vector<unsigned>& counts, bool uniform80 = false) {
    std::vector<unsigned> offsets{0};
    for (unsigned count : counts) offsets.push_back(offsets.back() + count);
    std::vector<unsigned> visits(offsets.back());
    unsigned tiles = 0, scheduled = 0, fixed = 0;
    for (unsigned e = 0; e < counts.size(); ++e) {
        const unsigned end = offsets[e + 1];
        fixed += (counts[e] + 63) / 64 * 64;
        unsigned issued = 0;
        for (unsigned first = offsets[e]; first < end;) {
            const Tile t = next(e, first, end);
            check(t.expert == e && t.first == first);
            check(t.rows > 0 && t.rows <= 112 && t.rows <= end - first);
            check(t.rows == 112 || t.rows == end - first);
            check(t.fragments() >= 1 && t.fragments() <= 7);
            issued += t.fragments() * 16;
            for (unsigned r = 0; r < t.fragments() * 16; ++r)
                if (r < t.rows) check(++visits[t.first + r] == 1);
            first += t.rows;
            ++tiles;
        }
        check(issued == (counts[e] + 15) / 16 * 16);
        scheduled += issued;
    }
    for (unsigned hits : visits) check(hits == 1);
    check(tiles <= capacity(static_cast<unsigned>(counts.size()), offsets.back()));
    if (uniform80) {
        check(offsets.back() == 40960 && scheduled == 40960 && fixed == 65536);
        check((fixed - scheduled) * 8 == fixed * 3);
        check(tiles == 512);
    }
}
} // namespace

int main() {
    std::vector<unsigned> tails;
    for (unsigned n = 0; n <= 120; ++n) tails.push_back(n);
    verify(tails);
    verify({0, 0, 0});
    verify({1, 0, 224, 225, 32768, 0, 15});
    verify(std::vector<unsigned>(512, 80), true);
}
