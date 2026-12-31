#include "hy4/exl3_pack.hpp"

using namespace strix::hy4::exl3;

constexpr bool check_pack(Pack pack) {
    const bool small = pack == Pack::bpw365;
    const auto words = [pack](Role role, unsigned layer) {
        const auto desc = linear(pack, role, layer);
        return desc ? desc->tile_words_i16() : 0U;
    };
    for (unsigned i = 1; i <= 41; ++i) {
        const bool changed = i == 1 || i == 2 || i == 21 || i == 25 || i == 36 || i == 41;
        const unsigned base = small ? 56U : 64U;
        if (words(Role::expert_gate, i) != base || words(Role::expert_up, i) != base ||
            words(Role::expert_down, i) != (changed ? (small ? 64U : 80U) : base)) return false;
    }
    for (auto role : {Role::q_a, Role::kv_a_with_mqa, Role::linear_gate, Role::draft, Role::vision})
        if (words(role, 0) != 96) return false;
    for (auto role : {Role::q_b, Role::kv_b, Role::indexer_query, Role::dense, Role::lm_head, Role::o_proj})
        if (words(role, 0) != 128) return false;
    for (auto role : {Role::shared_expert, Role::latent_up, Role::latent_down})
        if (words(role, 1) != 128) return false;
    return words(Role::o_proj, 2) == (small ? 96U : 128U) && words(Role::o_proj, 41) == 128 &&
           !linear(pack, Role::expert_down, 0) && !linear(pack, Role::expert_gate, 42) &&
           !linear(pack, Role::dense, 1) && !linear(pack, Role::indexer_query, 2) &&
           words(Role::draft, 4) == 96 && !linear(pack, Role::draft, 5) &&
           words(Role::vision, 26) == 96 && !linear(pack, Role::vision, 27);
}

constexpr bool check_table(unsigned layer, std::uint64_t first, std::uint64_t size) {
    const auto* t = engram(layer);
    return t && t->row(0, size).value().offset == first && t->row(1, size).value().offset == first + 62 &&
           t->row(t->rows - 1, size).value().offset == size - 62 && t->row(0, size).value().bytes == 62 &&
           !t->row(t->rows, size) && !t->row(UINT64_MAX, size) && !t->row(0, size - 1) && !t->row(0, 0);
}

static_assert(Linear::mul1 == 0x83dcd12dU);
static_assert(check_pack(Pack::bpw365));
static_assert(check_pack(Pack::bpw418));
static_assert(check_table(1, 4232, 10229655792ULL));
static_assert(check_table(11, 4240, 10229942736ULL));
static_assert(check_table(21, 4240, 10230257572ULL));
static_assert(check_table(31, 4240, 10230558644ULL));
static_assert(!engram(0) && !engram(2) && !engram(41));

int main() {}
