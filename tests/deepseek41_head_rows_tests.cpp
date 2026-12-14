// strix/ds41_head_rows.hpp: where a DeepSeek-V4.1 head step leaves the rows of the vocabulary slices this process
// computes. The rank command line (DeviceForward) and the HTTP batch forward (BatchForward, one lane and a cohort)
// place and read the hybrid rot-lut overlay head and the trellis HEADOUT head through these functions, so the
// layouts of a one-row step, a verify window and a cohort of lanes are pinned here with no device.
#include "strix/ds41_head_rows.hpp"

#include <array>
#include <cstdio>
#include <string>
#include <vector>

namespace {

namespace ds41 = strix::ds41;

int failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL %s\n", what.c_str());
    }
}

constexpr std::uint32_t kVocab = 129280U;

// A head step as either forward runs it: every slice it owns is written through head_rows_offset (head-rows form) or
// in place in logits, then each row is read back through head_rows_at. A cell holds its (row, vocabulary id).
struct Step {
    std::vector<ds41::VocabSlice> slices;
    std::size_t row_capacity = 0;
    std::uint32_t rows = 0;
    bool valid = false;
    std::vector<std::uint64_t> head_rows, logits;

    static std::uint64_t cell(std::uint32_t row, std::uint32_t id) { return (std::uint64_t{row} << 32U) | id; }

    Step(std::vector<ds41::VocabSlice> owned, std::size_t capacity, std::uint32_t r, bool hybrid, bool headout)
        : slices(std::move(owned)), row_capacity(capacity), rows(r), valid(ds41::head_rows_form(hybrid, headout, r)),
          head_rows(slices.size() * capacity * slices.front().count, ~std::uint64_t{0}),
          logits(std::size_t{capacity} * kVocab, ~std::uint64_t{0}) {
        for (std::size_t k = 0; k < slices.size(); ++k)
            for (std::uint32_t row = 0; row < rows; ++row)
                for (std::uint32_t i = 0; i < slices[k].count; ++i) {
                    const auto id = slices[k].first + i;
                    if (valid) head_rows[ds41::head_rows_offset(k, row_capacity, slices[k].count) +
                                         std::size_t{row} * slices[k].count + i] = cell(row, id);
                    else logits[std::size_t{row} * kVocab + id] = cell(row, id);
                }
    }

    // Every row of the slice starting at `first` reads back its own cells.
    [[nodiscard]] bool reads(std::uint32_t first, std::uint32_t count, bool want_head_rows) const {
        const auto at = ds41::head_rows_at(slices, valid, first, kVocab, row_capacity);
        if (at.in_head_rows != want_head_rows) return false;
        const auto& buffer = at.in_head_rows ? head_rows : logits;
        for (std::uint32_t row = 0; row < rows; ++row)
            for (const std::uint32_t i : {0U, count / 2U, count - 1U})
                if (buffer[at.offset + std::size_t{row} * at.pitch + i] != cell(row, first + i)) return false;
        return true;
    }
};

void form() {
    for (const std::uint32_t rows : {1U, 2U, 8U, 64U}) {
        const bool many = rows > 1U;
        expect(ds41::head_rows_form(true, false, rows) == many, "the hybrid head writes head rows for more than one row");
        expect(ds41::head_rows_form(false, true, rows) == many, "the trellis HEADOUT head writes head rows likewise");
        expect(ds41::head_rows_form(true, true, rows) == many, "both set: the same form");
        expect(!ds41::head_rows_form(false, false, rows), "the model's own head always writes logits");
    }
}

void placement() {
    const ds41::VocabSlice low{0U, kVocab / 2U}, high{kVocab / 2U, kVocab - kVocab / 2U};  // the two-rank split
    expect(low.first == 0U && low.count + high.count == kVocab && high.first == low.count, "two slices tile the vocabulary");

    // World 1 (the HTTP server on one device): both slices, in rank order.
    for (const bool hybrid : {true, false})
        for (const std::uint32_t rows : {1U, 2U, 5U, 8U}) {
            const Step step({low, high}, 8U, rows, hybrid, !hybrid);
            const bool head_rows = rows > 1U;
            const std::string where = std::string(hybrid ? "hybrid" : "headout") + ", rows " + std::to_string(rows);
            expect(step.valid == head_rows && step.reads(low.first, low.count, head_rows) &&
                       step.reads(high.first, high.count, head_rows),
                   "both slices of a one-device step read back their rows (" + where + ")");
            if (head_rows) {
                const auto at = ds41::head_rows_at(step.slices, true, high.first, kVocab, 8U);
                expect(at == ds41::HeadRowsAt{true, std::size_t{8U} * high.count, high.count},
                       "slice k starts at k * row_capacity * count, whatever the step's row count (" + where + ")");
            } else {
                expect(ds41::head_rows_at(step.slices, false, high.first, kVocab, 8U) ==
                           ds41::HeadRowsAt{false, high.first, kVocab},
                       "a one-row step is read in place from logits (" + where + ")");
            }
        }

    // A rank of a pair: its own slice only; the peer's slice is exchanged into logits.
    for (const auto& [mine, peer] : {std::pair{low, high}, std::pair{high, low}}) {
        const Step step({mine}, 16U, 6U, true, false);
        expect(step.reads(mine.first, mine.count, true), "a rank reads its own slice from head rows");
        expect(ds41::head_rows_at(step.slices, step.valid, peer.first, kVocab, 16U) ==
                   ds41::HeadRowsAt{false, peer.first, kVocab},
               "the peer's slice is read from logits");
    }

    // The generic form (the forwards index their own slice list) agrees with the span form.
    const std::array owned{low, high};
    for (const bool valid : {true, false})
        for (const auto first : {low.first, high.first, 7U})
            expect(ds41::head_rows_at(owned.size(), [&](std::size_t k) { return owned[k]; }, valid, first, kVocab, 4U) ==
                       ds41::head_rows_at(owned, valid, first, kVocab, 4U),
                   "the indexed and the span forms agree");
    expect(ds41::head_rows_at(owned, true, 7U, kVocab, 4U) == ds41::HeadRowsAt{false, 7U, kVocab},
           "an id that starts no owned slice reads logits");
    expect(ds41::head_rows_at(std::span<const ds41::VocabSlice>{}, true, 0U, kVocab, 4U) == ds41::HeadRowsAt{false, 0U, kVocab},
           "no owned slice reads logits");
}

void accounting() {
    constexpr std::uint64_t kTrellisBase = 123456789ULL;
    for (const std::uint32_t world : {1U, 2U}) {
        const std::uint32_t slices = world == 2U ? 1U : 2U;
        const std::uint32_t slice_count = kVocab / 2U;
        for (const std::uint32_t cap : {8U, 16U, 64U}) {
            const std::uint64_t one_buf = std::uint64_t{slices} * cap * slice_count * sizeof(float);
            for (const bool trellis_site : {false, true}) {
                for (const bool headout_env : {false, true}) {
                    const bool headout = trellis_site && headout_env;
                    const std::uint64_t trellis_head_rows =
                        ds41::head_rows_buffer_bytes(false, headout, slices, cap, slice_count);
                    const std::uint64_t expected_trellis_total =
                        (trellis_site ? kTrellisBase : 0ULL) + trellis_head_rows;
                    for (const bool hybrid_bound : {false, true}) {
                        const std::uint64_t physical =
                            ds41::head_rows_buffer_bytes(hybrid_bound, headout, slices, cap, slice_count);
                        const std::uint64_t extra =
                            ds41::extra_hybrid_head_rows_bytes(hybrid_bound, headout, slices, cap, slice_count);
                        const std::uint64_t trellis_device = (trellis_site ? kTrellisBase : 0ULL) + physical;
                        expect(physical == ((hybrid_bound || headout) ? one_buf : 0ULL),
                               "head_rows allocates one physical buffer whenever either hybrid or HEADOUT is active");
                        expect(extra == (hybrid_bound && !headout ? one_buf : 0ULL),
                               "extra_hybrid_head_rows_bytes is zero when HEADOUT already owns head_rows");
                        expect(trellis_device - extra == expected_trellis_total,
                               "BatchForward footprint invariant holds across HEADOUT x hybrid combinations");
                    }
                }
            }
        }
    }
}

}  // namespace

int main() {
    form();
    placement();
    accounting();
    if (failures == 0) {
        std::puts("deepseek41 head rows: PASS");
        return 0;
    }
    std::fprintf(stderr, "deepseek41 head rows: %d failure(s)\n", failures);
    return 1;
}
