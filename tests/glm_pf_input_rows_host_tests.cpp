#ifdef NDEBUG
#undef NDEBUG
#endif
// GLM FAST_I4 gate/up input pre-pass: the token-ordered schedule (I4TokenQuantSchedule, input_rows::dest/admit) writes
// exactly the rows the tile-ordered schedule (I4ReferenceSchedule) writes, with the same (expert, source pair, matrix)
// and the same destination kind (A4 image for routed rows, FP16 for the shared row). Each row is one InputPolicy load and
// one reference_store in both kernels (moe_i4_chain.hpp), so equal row sets give a bitwise-equal image. Negative controls
// (a wrong shared kind, the drop rule ignored, the matrix swapped) must be detected.
#include "glm/prefill/glm_pf_input_rows.hpp"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <functional>
#include <random>
#include <tuple>
#include <vector>

namespace ir = strix::glm::pf::exact_moe::input_rows;
namespace {
constexpr unsigned kE = 288, kP = ir::kSlots;
struct Tile { unsigned expert, first, count; };
// (row, expert, source pair, matrix, quantised, token of the cached x row)
using Emit = std::tuple<unsigned, unsigned, unsigned, unsigned, bool, unsigned>;
using Ids = std::vector<unsigned>;

// Host replica of the device plan contract (glm_pf_exact_moe.hip PlanPolicy): expert e's pairs r*9+k in ascending row
// order, shared pairs r*9+8 last, tiles of 16 rows per expert in expert order, invalid rows contribute no routed pair.
void plan(const Ids& ids, unsigned rows, std::vector<unsigned>& pairs, std::vector<Tile>& tiles) {
    std::vector<std::vector<unsigned>> by(kE + 1);
    for (unsigned r = 0; r < rows; ++r) {
        unsigned e[8];
        for (unsigned k = 0; k < 8; ++k) e[k] = ids[r * 8 + k];
        if (!ir::invalid(e, kE))
            for (unsigned k = 0; k < 8; ++k) by[e[k]].push_back(r * kP + k);
        by[kE].push_back(r * kP + 8);
    }
    pairs.clear(); tiles.clear();
    for (unsigned x = 0; x <= kE; ++x) {
        const unsigned start = static_cast<unsigned>(pairs.size());
        pairs.insert(pairs.end(), by[x].begin(), by[x].end());
        const unsigned n = static_cast<unsigned>(by[x].size());
        for (unsigned r = 0; r < n; r += 16) tiles.push_back({x, start + r, n - r < 16 ? n - r : 16U});
    }
}
// I4ReferenceSchedule::input: tile rows i, matrix blockIdx.z; aq unless the tile is the shared expert's.
std::vector<Emit> tile_order(const std::vector<unsigned>& pairs, const std::vector<Tile>& tiles, bool quant) {
    std::vector<Emit> out;
    for (const Tile& t : tiles)
        for (unsigned m = 0; m < 2; ++m)
            for (unsigned i = 0; i < t.count; ++i) {
                const unsigned p = pairs[t.first + i], row = 2 * p + m;
                out.emplace_back(row, t.expert, row / 2, m, quant && t.expert != kE, p / kP);
            }
    std::sort(out.begin(), out.end());
    return out;
}
using DestFn = std::function<ir::Dest(const unsigned (&)[8], unsigned, unsigned, unsigned, unsigned)>;
using AdmitFn = std::function<bool(bool, unsigned)>;
// reference_input_kernel's kInputMatrices branch over I4TokenQuantSchedule: token = blockIdx.y, slots then matrices.
std::vector<Emit> token_order(const Ids& ids, unsigned rows, bool quant, const DestFn& dest, const AdmitFn& admit) {
    std::vector<Emit> out;
    for (unsigned t = 0; t < rows; ++t) {
        unsigned e[8];
        for (unsigned k = 0; k < 8; ++k) e[k] = ids[t * 8 + k];
        const bool bad = ir::invalid(e, kE);
        for (unsigned k = 0; k < kP; ++k) {
            if (!admit(bad, k)) continue;
            for (unsigned m = 0; m < 2; ++m) {
                const ir::Dest d = dest(e, kE, t, k, m);
                out.emplace_back(d.row, d.expert, d.row / 2, m, quant && d.quant, t);
            }
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}
bool unique_rows(const std::vector<Emit>& v) {
    for (std::size_t i = 1; i < v.size(); ++i)
        if (std::get<0>(v[i]) == std::get<0>(v[i - 1])) return false;
    return true;
}
Ids routing(unsigned rows, std::mt19937& rng, unsigned bad_every) {
    Ids ids(std::size_t{rows} * 8);
    std::vector<unsigned> all(kE);
    for (unsigned e = 0; e < kE; ++e) all[e] = e;
    for (unsigned r = 0; r < rows; ++r) {
        // Skewed routing: half the rows draw from the first 32 experts (multi-tile experts, ragged last tiles).
        const unsigned pool = (r & 1U) ? 32U : kE;
        std::shuffle(all.begin(), all.begin() + pool, rng);
        std::vector<unsigned> pick(all.begin(), all.begin() + 8);
        std::sort(pick.begin(), pick.end());
        if (bad_every && r % bad_every == 3) {
            switch ((r / bad_every) % 3) {
                case 0: std::swap(pick[2], pick[5]); break;  // not ascending
                case 1: pick[4] = pick[3]; break;            // duplicate
                default: pick[7] = kE + 1; break;            // out of range
            }
        }
        for (unsigned k = 0; k < 8; ++k) ids[std::size_t{r} * 8 + k] = pick[k];
        std::sort(all.begin(), all.end());
    }
    return ids;
}
}  // namespace

int main() {
    std::mt19937 rng(20261214U);
    const DestFn dest = [](const unsigned (&e)[8], unsigned x, unsigned t, unsigned k, unsigned m) { return ir::dest(e, x, t, k, m); };
    const AdmitFn admit = [](bool bad, unsigned k) { return ir::admit(bad, k); };
    // Negative controls: each must change the emitted row set.
    const DestFn shared_quant = [](const unsigned (&e)[8], unsigned x, unsigned t, unsigned k, unsigned m) {
        ir::Dest d = ir::dest(e, x, t, k, m); d.quant = true; return d;
    };
    const DestFn swapped_m = [](const unsigned (&e)[8], unsigned x, unsigned t, unsigned k, unsigned m) { return ir::dest(e, x, t, k, 1U - m); };
    const AdmitFn no_drop = [](bool, unsigned) { return true; };
    unsigned cases = 0, rows_checked = 0;
    for (unsigned rows : {1U, 7U, 16U, 33U, 257U, 1031U}) {
        for (unsigned bad_every : {0U, 5U}) {
            const Ids ids = routing(rows, rng, bad_every);
            std::vector<unsigned> pairs;
            std::vector<Tile> tiles;
            plan(ids, rows, pairs, tiles);
            for (bool quant : {true, false}) {
                const auto ref = tile_order(pairs, tiles, quant);
                const auto tok = token_order(ids, rows, quant, dest, admit);
                assert(unique_rows(ref) && unique_rows(tok));
                assert(tok == ref);
                if (quant) assert(token_order(ids, rows, quant, shared_quant, admit) != ref);
                assert(token_order(ids, rows, quant, swapped_m, admit) != ref);
                if (bad_every && rows > 3) assert(token_order(ids, rows, quant, dest, no_drop) != ref);
                ++cases;
                rows_checked += static_cast<unsigned>(ref.size());
            }
        }
    }
    // Drop rule = PlanPolicy::load's.
    {
        const unsigned ok[8] = {0, 1, 2, 3, 4, 5, 6, kE - 1}, dup[8] = {0, 1, 1, 3, 4, 5, 6, 7},
                       desc[8] = {0, 2, 1, 3, 4, 5, 6, 7}, oob[8] = {0, 1, 2, 3, 4, 5, 6, kE};
        assert(!ir::invalid(ok, kE) && ir::invalid(dup, kE) && ir::invalid(desc, kE) && ir::invalid(oob, kE));
        assert(ir::admit(true, 8) && !ir::admit(true, 0) && ir::admit(false, 0));
        const ir::Dest s = ir::dest(ok, kE, 5, 8, 1);
        assert(s.expert == kE && s.row == 2 * (5 * 9 + 8) + 1 && !s.quant);
    }
    std::printf("glm pf input rows: %u cases, %u rows: token order == tile order; 3 negative controls detected\n", cases, rows_checked);
    return 0;
}
