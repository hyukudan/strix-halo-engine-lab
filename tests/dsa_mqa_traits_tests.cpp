#include "strix/attn/dsa_mqa_traits.hpp"
#include "strix/attn/selected_mqa_reference.hpp"
#include <string>
using namespace strix::attn;
static_assert(DsaMqaTraits{32, 1, 256, 8, 128, 2048, true, true, true}.valid());
static_assert(!DsaMqaTraits{32, 2, 256, 8, 128, 2048, true, true, true}.valid());
int main() {
    MqaHistory history;
    DsaMqaTraits g{1, 1, 1, 1, 1, 1, true, false, false};
    history.step(g, {1}, {{1}, {3}, {2}}, {1}, {1});
    // Index relevance wins even when the newer attention key is larger.
    if (history.step(g, {1}, {{9}, {7}, {1}}, {1}, {1})[0] != 3)
        return 3;
    auto ledger = IndexerSharing::parse("off,full,off,off,off,full", "-E-E-E");
    if (ledger.full != 2 || ledger.shared != 1 || ledger.owner[3] != 1 ||
        ledger.owner[2] != IndexerSharing::inactive || ledger.owner[5] != 5)
        return 1;
    for (auto csv : {"off,off", "full", "full,off,", "full,bad", "off,full"}) {
        try {
            (void)IndexerSharing::parse(csv, "E-");
            return 2;
        } catch (const std::invalid_argument &) {
        }
    }
}
