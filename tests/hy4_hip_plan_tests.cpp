// Hy4-flash HIP binding plan (src/hy4/hip/hy4_hip_plan.hpp): every stage names a shared entry, the layer order follows
// the oracle's residual order (Engram, attention sublayer, FFN sublayer), and the cache plan uses the shared
// cache-row layouts the readers expect. Optional argument: the first GGUF part of the pack (real layer schedule).
#include "strix/hy4/presets.hpp"
#include "hy4/hip/hy4_hip_plan.hpp"
#include "strix/ds41_moe.hpp"
#include "strix/pair/layer_pipeline.hpp"
#include "strix/pair/window_ring.hpp"
#include "strix/profiles/hy4.hpp"
#include "attn_core/declared_order_reference.hpp"
#include "attn_core/masks.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <random>
#include <filesystem>
#include <string>

namespace hb = strix::hy4::hipbind;
namespace cr = strix::attn::cache_rows;

namespace {

int failures = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                          \
        }                                                                        \
    } while (0)

bool has(const std::vector<hb::Step>& s, hb::Stage st) {
    for (const auto& x : s)
        if (x.stage == st) return true;
    return false;
}

// Pin the incumbent physical images and attention inputs before changing the cache owner.
void check_cache_images(const strix::hy4::Config& c) {
    constexpr unsigned context = 81U, chunk = 16U;
    namespace ref = strix::attn_core::declared_order;
    for (unsigned layer = 0; layer < c.layers; ++layer) {
        const auto k = hb::layer_caches(c, layer, context, chunk);
        const auto check_image = [&](cr::Rows rows, std::uint64_t slots, unsigned count, bool latent) {
            if (slots == 0) return;
            std::vector<float> source(std::size_t{count} * rows.width);
            for (std::size_t i = 0; i < source.size(); ++i)
                source[i] = (static_cast<float>(i % 67U) - 33.0F) / 73.0F;
            source.back() = -0.0F;
            std::vector<std::uint16_t> serial(slots * rows.width), batched(serial.size());
            for (unsigned p = 0; p < count; ++p) {
                const auto from = std::size_t{p} * rows.width;
                const auto to = (rows.ring == 0U ? std::uint64_t{p} : p % slots) * rows.width;
                for (unsigned col = 0; col < rows.width; ++col) serial[to + col] = cr::encode(source[from + col]);
            }
            for (unsigned p = 0; p < count; p += chunk)
                CHECK(cr::store_rows_ref(source.data() + std::size_t{p} * rows.width, rows.width,
                                         nullptr, p, std::min(chunk, count - p), rows, batched.data()));
            CHECK(std::memcmp(serial.data(), batched.data(), serial.size() * sizeof(std::uint16_t)) == 0);
            const unsigned start = count - std::min(chunk, count);
            const auto spans = cr::slot_spans(rows, start, count);
            std::uint64_t position = start;
            for (unsigned i = 0; i < spans.count; ++i) {
                for (std::uint64_t r = 0; r < spans.span[i].rows; ++r, ++position) {
                    const auto slot = rows.ring == 0U ? position : position % slots;
                    CHECK(spans.span[i].slot + r == slot);
                }
            }
            CHECK(position == count);
            if (!latent) return;
            const unsigned first = rows.ring == 0U ? 0U : count - std::min(c.window, count);
            const auto attend = [&](const auto& image, bool shared_address, std::span<float> out) {
                std::vector<float> visible(std::size_t{count - first} * rows.width);
                for (unsigned p = first; p < count; ++p) {
                    const auto from = shared_address ? cr::row_offset(rows, p)
                                      : (rows.ring == 0U ? std::uint64_t{p} : p % slots) * rows.width;
                    for (unsigned col = 0; col < rows.width; ++col)
                        visible[std::size_t{p - first} * rows.width + col] = cr::decode(image[from + col]);
                }
                const auto row = [&](std::size_t i) { return std::span(visible).subspan(i * rows.width, rows.width); };
                const auto query = row(count - first - 1U);
                const auto dot_width = ((rows.width + ref::kLanes - 1U) / ref::kLanes) * ref::kLanes;
                ref::sink_head(out, count - first, -0.125F, 0.0625F,
                    [&](std::size_t i) { return ref::lane_tree_dot(query, row(i), dot_width); }, row);
            };
            std::vector<float> expected(c.kv_lora), actual(c.kv_lora);
            attend(serial, false, expected);
            attend(batched, true, actual);
            CHECK(std::memcmp(expected.data(), actual.data(), actual.size() * sizeof(float)) == 0);
        };
        check_image(k.latent, k.latent_rows, context, true);
        check_image(k.token_keys, k.token_rows, context, false);
        check_image(k.group_keys, k.group_rows, context / c.index_ratio, false);
    }
}

void check_config(const strix::hy4::Config& c, const char* name) {
    unsigned indexed = 0;
    for (std::uint32_t l = 0; l < c.layers; ++l) {
        const auto s = hb::layer_steps(c, l);
        bool engram = false;
        for (const auto e : c.engram_layers) engram = engram || e == l;
        for (const auto& x : s) {
            CHECK(!x.entry.empty() && !x.what.empty());
        }
        // residual order: Engram first (when present), the attention HC mix before the FFN HC mix, expand last
        CHECK((s.front().stage == hb::Stage::engram_rows) == engram);
        CHECK(s.back().stage == hb::Stage::hc_expand);
        CHECK(has(s, hb::Stage::index_select) == (c.indexed[l] != 0U));
        CHECK(has(s, hb::Stage::route) == (c.dense[l] == 0U));
        indexed += c.indexed[l] != 0U ? 1U : 0U;
        // caches: decode (1 row) and a 64-row chunk
        for (const std::uint32_t rows : {1U, 64U}) {
            const auto k = hb::layer_caches(c, l, 8192U, rows);
            CHECK(k.latent.width == c.kv_lora + c.qk_rope);
            if (c.indexed[l] == 0U) {
                CHECK(cr::is_pow2(k.latent.ring) && k.latent.ring >= c.window - 1U + rows && k.latent_rows == k.latent.ring);
                CHECK(k.token_rows == 0U && k.group_rows == 0U);
            } else {
                CHECK(k.latent.ring == 0U && k.latent_rows == 8192U);
                CHECK(k.token_keys.width == c.index_dim && k.token_keys.ring == c.index_ratio - 1U + rows);
                CHECK(k.group_rows == 8192U / c.index_ratio && k.group_keys.ring == 0U);
                const auto tail = hb::layer_caches(c, l, 8193U, rows);
                CHECK(tail.group_rows == k.group_rows + 1U);
                CHECK(tail.bytes() == k.bytes() + 2ULL * (k.latent.width + k.group_keys.width));
            }
        }
    }
    const auto head = hb::edge_steps(true);
    CHECK(hb::edge_steps(false).front().stage == hb::Stage::embed && head.back().stage == hb::Stage::argmax);
    for (const auto& x : head) CHECK(!x.entry.empty() && !x.what.empty());
    const double gib = static_cast<double>(hb::cache_bytes(c, 131072U, 1U)) / 1073741824.0;
    std::printf("%s: %u layers, %u indexed; caches at 128K decode %.3f GiB\n", name, c.layers, indexed, gib);
}

// Indexer binding constants (hy4_hip_plan.hpp): the device scan's head-weight scale is the oracle's fp32, the flash list
// length the host passes equals the shared contract's expanded selection, and the token ring holds every slot a pool of
// a launch of `rows` positions reads.
// Batched prompt plan: windows start 8-aligned, are multiples of 8 and >= 16 (grouped expert prefill admission), cover
// every position exactly once with the lead / tail steps; the indexed dense / select split of a window.
// Alternate owners using only the actual cache-row transfer ranges. Unwritten
// slots are NaNs. A fresh owner has no other representation of earlier keys.
void check_expanded_windows() {
    strix::hy4::Config c;
    c.layers = 2U;
    c.indexed = {0U, 1U};
    c.heads = {64U, 32U};
    constexpr unsigned cols = 512U;
    const auto both = hb::prompt_attention_layout(c, 0U, 2U, 4096U, true);
    const auto indexed = hb::prompt_attention_layout(c, 1U, 2U, 4096U, true);
    const auto sliding = hb::prompt_attention_layout(c, 0U, 1U, 4096U, true);
    const auto absorbed = hb::prompt_attention_layout(c, 0U, 2U, 4096U, false);
    CHECK(both.absorbed_heads == 32U && both.expanded_rows != 0U);
    CHECK(indexed.absorbed_heads == 32U && indexed.expanded_rows == 0U);
    CHECK(sliding.absorbed_heads == 0U && sliding.expanded_rows == both.expanded_rows);
    CHECK(absorbed.absorbed_heads == 64U && absorbed.expanded_rows == 0U);
    CHECK(both.a8_bytes >= strix::a8_codes_bytes(32U * cols, 4096U));
    CHECK(absorbed.a8_bytes >= strix::a8_codes_bytes(64U * cols, 4096U));
    CHECK(both.a8_bytes < absorbed.a8_bytes);
    const auto run = [&](unsigned start, unsigned count, unsigned limit) {
        const auto plan = hb::prompt_plan(start, count, limit);
        const auto layout = hb::prompt_attention_layout(c, 0U, 2U, limit, true);
        const auto ring = hb::layer_caches(c, 0U, start + count, limit).latent;
        using Image = std::vector<std::uint16_t>;
        Image owners[2];
        for (auto& owner : owners) owner.assign(std::size_t{ring.ring} * ring.width, 0x7fc0U);
        const auto bits = [](unsigned p, unsigned col) {
            return static_cast<std::uint16_t>(0x3000U + (p * 73U + col) % 4093U);
        };
        const auto store = [&](Image& cache, unsigned p0, unsigned end) {
            for (unsigned p = p0; p < end; ++p)
                for (unsigned j = 0; j < ring.width; ++j) cache[cr::row_offset(ring, p) + j] = bits(p, j);
        };
        const auto first = start + plan.lead;
        const auto restored = first - std::min(first, c.window - 1U);
        for (auto& cache : owners) store(cache, restored, first);
        unsigned rank = 0U;
        CHECK(plan.windows.size() >= 2U);
        for (const auto& w : plan.windows) {
            const auto end = w.p0 + w.rows;
            auto& cache = owners[rank];
            store(cache, w.p0, end);
            const auto keys = cr::aligned_window<hb::kMhaKeyTile>(strix::attn_core::mask::window_lo(w.p0, c.window), end);
            const cr::WindowPrefix<cols> input{cache.data(), ring, keys};
            CHECK(input.valid() && keys.rows() <= layout.expanded_rows);
            CHECK(strix::a8_codes_bytes(cols, keys.rows()) <= layout.a8_bytes);
            for (unsigned p = keys.begin; p < end; ++p) {
                for (unsigned j : {0U, 31U, cols - 1U}) {
                    const auto value = input(std::size_t{p - keys.begin} * cols + j);
                    CHECK(cr::encode(value) == (p < keys.live ? 0U : bits(p, j)));
                }
                const unsigned key = keys.readable(p);
                CHECK(cache[cr::row_offset(ring, key) + cols] == bits(key, cols));
            }
            rank ^= 1U;
            const auto spans = cr::slot_spans(ring, w.p0, end);
            for (unsigned i = 0; i < spans.count; ++i) {
                const auto at = spans.span[i].slot * ring.width;
                std::copy_n(cache.data() + at, spans.span[i].rows * ring.width, owners[rank].data() + at);
            }
        }
    };
    run(0U, 8192U, 4096U);
    run(0U, 3U * 4096U + 24U, 4096U);
    run(513U, 2080U, 24U);  // restored prefix, seven scalar lead rows, repeated ring wraps
    run(8192U, 1032U, 16U);
}

void check_prompt_plan() {
    // Ring starts follow the selected width, which can differ from the prompt capacity.
    constexpr auto cap = 4096U;
    for (const auto count : {2048U, 4096U, 6144U, 8192U, 10240U, 12288U, 12384U, 20480U, 24272U, 32768U}) {
        const auto width = strix::pair::ring::pair_width(count, cap, hb::kPromptRule.align, 256U);
        for (const auto& w : strix::pair::layers::windows(count, width)) {
            const auto p = hb::prompt_plan(w.start, w.rows, cap);
            CHECK(p.lead == 0U && p.tail == 0U && p.windows.size() == 1U &&
                  p.windows.front().p0 == w.start && p.windows.front().rows == w.rows);
        }
    }

    for (const std::uint32_t rmax : {16U, 24U, 512U, 2048U, 4096U}) {
        for (const std::uint32_t pos : {0U, 3U, 8U, 2045U}) {
            for (const std::uint32_t count : {1U, 7U, 15U, 16U, 17U, 31U, 2048U, 4096U, 4100U, 4111U}) {
                const auto p = hb::prompt_plan(pos, count, rmax);
                std::uint32_t at = pos + p.lead, covered = p.lead + p.tail;
                CHECK(p.lead < 8U || p.lead == count);
                for (const auto& w : p.windows) {
                    CHECK(w.p0 == at && w.p0 % 8U == 0U && hb::prompt_window_ok(w.rows) && w.rows <= rmax);
                    at += w.rows;
                    covered += w.rows;
                }
                CHECK(covered == count && p.tail < 16U);
            }
        }
    }
    const auto off = hb::prompt_plan(0U, 100U, 12U);  // inadmissible window: every position is a step
    CHECK(off.lead == 100U && off.windows.empty() && off.tail == 0U);
    CHECK(hb::index_dense_rows(0U, 2048U) == 2048U && hb::index_dense_rows(2040U, 16U) == 8U && hb::index_dense_rows(2048U, 16U) == 0U);
    for (std::uint32_t t = 2040U; t < 2056U; ++t)
        CHECK((t < 2040U + hb::index_dense_rows(2040U, 16U)) == strix::attn::group_indexer::dense(strix::hy4::preset::indexer, t));
    // Verify rows flash split: window layers batch every row; indexed layers batch the causal-prefix rows, which come first
    // (dense is a prefix property), and row r of the batch attends iota[p0 + 1 + r] = p0 + r + 1 keys = its own launch's
    // index_list_tokens(p0 + r); the selecting rows follow one launch each.
    for (const std::uint32_t p0 : {0U, 100U, 2040U, 2044U, 2047U, 2048U, 3000U})
        for (std::uint32_t rows = 1U; rows <= 8U; ++rows) {
            const auto w = hb::vrows_flash_split(false, p0, rows);
            CHECK(w.batched == rows && w.per_row == 0U);
            const auto d = hb::vrows_flash_split(true, p0, rows);
            CHECK(d.batched + d.per_row == rows);
            for (std::uint32_t r = 0; r < rows; ++r) {
                const bool dense = strix::attn::group_indexer::dense(strix::hy4::preset::indexer, p0 + r);
                CHECK(dense == (r < d.batched));
                if (dense) {
                    CHECK(p0 + 1U + r == hb::index_list_tokens(p0 + r));
                }
            }
        }
    CHECK(hb::vrows_flash_split(true, 2044U, 8U).batched == 4U && hb::vrows_flash_split(true, 2044U, 8U).per_row == 4U);
    static_assert(hb::kKbPadInput % 128U == 0U && hb::kKbPadInput >= 192U);
    // Selecting rows share flash launches (shared list_run_end over the Hy4 slots): every row of a run is read by the core at the run's
    // list + i * kIndexListStride and count + i, which must be the row's own slot (its own launch's list and count).
    // Slots: the window's row slots (consecutive), a DFly2 capture ring (wraps), and the two mixed.
    namespace gix = strix::attn::group_indexer;
    constexpr std::uint32_t kSlots = 5U, kRows = 8U;
    std::vector<std::uint32_t> window(kRows * hb::kIndexListStride), wcount(kRows), ring(kSlots * hb::kIndexListStride), rcount(kSlots);
    const auto slot = [](std::uint32_t* list, std::uint32_t* count) {
        return gix::ListSlot{reinterpret_cast<std::uintptr_t>(list), reinterpret_cast<std::uintptr_t>(count)};
    };
    const auto runs_ok = [&](const std::vector<gix::ListSlot>& s, std::uint32_t begin, std::uint32_t expect_runs) {
        std::uint32_t runs = 0;
        for (std::uint32_t r = begin; r < s.size();) {
            const std::uint32_t e = gix::list_run_end(s.data(), r, static_cast<std::uint32_t>(s.size()), hb::kIndexListStride);
            CHECK(e > r && e <= s.size());
            for (std::uint32_t i = 0; r + i < e; ++i) {
                CHECK(s[r].list + std::uintptr_t{i} * hb::kIndexListStride * sizeof(std::uint32_t) == s[r + i].list);
                CHECK(s[r].count + std::uintptr_t{i} * sizeof(std::uint32_t) == s[r + i].count);
            }
            ++runs;
            r = e;
        }
        CHECK(runs == expect_runs);
    };
    for (std::uint32_t begin = 0; begin < kRows; ++begin) {  // window slots: one launch for all selecting rows
        std::vector<gix::ListSlot> s(kRows);
        for (std::uint32_t r = 0; r < kRows; ++r) s[r] = slot(window.data() + std::size_t{r} * hb::kIndexListStride, wcount.data() + r);
        runs_ok(s, begin, 1U);
    }
    for (std::uint32_t p0 = 0; p0 < kSlots; ++p0) {  // capture ring slot = position % slots: two runs when it wraps
        std::vector<gix::ListSlot> s(4U);
        for (std::uint32_t r = 0; r < 4U; ++r) {
            const std::uint32_t q = (p0 + r) % kSlots;
            s[r] = slot(ring.data() + std::size_t{q} * hb::kIndexListStride, rcount.data() + q);
        }
        runs_ok(s, 0U, p0 + 4U > kSlots ? 2U : 1U);
    }
    {  // a captured layer row between window rows, and a count slot off its stride, each end a run
        std::vector<gix::ListSlot> s(4U);
        for (std::uint32_t r = 0; r < 4U; ++r) s[r] = slot(window.data() + std::size_t{r} * hb::kIndexListStride, wcount.data() + r);
        s[2] = slot(ring.data(), rcount.data());
        runs_ok(s, 0U, 3U);
        s[2] = slot(window.data() + 2U * hb::kIndexListStride, wcount.data() + 3U);
        runs_ok(s, 0U, 3U);
    }
    // select_vrows: the selecting rows of a group score in one launch whose grid spans vrows_score_groups(p, n) groups and
    // select per run of the slots above (the select core writes row i at list + i * kIndexListStride and count + i, the
    // same run invariant). Every row's own single-row grid (its visible groups) fits in the one grid, the grid is exactly
    // the last row's, and one row is the single-row launch, across group boundaries (ratio 4) and past the dense range.
    for (std::uint32_t p = 2040U; p < 2040U + 3U * 8U; ++p)
        for (std::uint32_t n = 1U; n <= 8U; ++n) {
            const std::uint32_t grid = hb::vrows_score_groups(p, n);
            CHECK(grid == strix::attn::group_indexer::visible_groups(strix::hy4::preset::indexer, p + n - 1U));
            for (std::uint32_t r = 0; r < n; ++r) CHECK(strix::attn::group_indexer::visible_groups(strix::hy4::preset::indexer, p + r) <= grid);
        }
    CHECK(hb::vrows_score_groups(5000U, 1U) == strix::attn::group_indexer::visible_groups(strix::hy4::preset::indexer, 5000U));
    CHECK(hb::vrows_score_groups(5000U, 0U) == 0U);
}

// The pair invariant: the shared layer pipeline's windows (the same on every stage), each run as stage_window_plan,
// concatenate to the one-node prompt_plan from position 0 (same rows windows, same single steps, in order), so a stage
// of the pair executes exactly the one-node prefill's work in the same order and its bits equal it.
void check_stage_windows() {
    for (const std::uint32_t rmax : {16U, 24U, 512U, 1024U, 2048U}) {
        for (const std::uint32_t count : {1U, 7U, 15U, 16U, 17U, 31U, 32U, 1000U, 2048U, 4096U, 4100U, 4111U, 4119U, 16384U, 32768U}) {
            const auto one = hb::prompt_plan(0U, count, rmax);
            std::vector<hb::PromptWindow> wins;
            std::uint32_t steps_mid = 0, tail = 0, at = 0;
            const auto ws = strix::pair::layers::windows(count, rmax);
            for (std::size_t k = 0; k < ws.size(); ++k) {
                CHECK(ws[k].start == at);
                const auto p = hb::stage_window_plan(ws[k].start, ws[k].rows, rmax);
                CHECK(p.lead == 0U && p.windows.size() <= 1U);
                for (const auto& w : p.windows) wins.push_back(w);
                (k + 1U == ws.size() ? tail : steps_mid) += p.tail;
                at += ws[k].rows;
            }
            CHECK(at == count && steps_mid == 0U && tail == one.tail && one.lead == 0U);
            CHECK(wins.size() == one.windows.size());
            for (std::size_t k = 0; k < std::min(wins.size(), one.windows.size()); ++k)
                CHECK(wins[k].p0 == one.windows[k].p0 && wins[k].rows == one.windows[k].rows);
        }
    }
    bool refused = false;
    try {
        (void)hb::stage_window_plan(8U, 16U, 16U);  // a window off the shared grid
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    CHECK(refused);
    CHECK(hb::pair_cut(42U) == 21U);
    // The flow-shop picker over a calibration (synthetic costs: the wide window 2.3 % cheaper per row).
    const hb::PairWindowCost costs[] = {{1024U, 1000.0}, {2048U, 1954.0}};
    CHECK(hb::pair_window_rows(16U, costs) == 1024U && hb::pair_window_rows(4096U, costs) == 1024U &&
          hb::pair_window_rows(32768U, costs) == 1024U);
    CHECK(hb::pair_window_rows(65536U, costs) == 2048U);
    CHECK(hb::pair_window_rows(4096U, {}) == 0U);  // no calibration: the caller keeps its width
    const hb::PairWindowCost unusable[] = {{0U, 5.0}, {1024U, 0.0}};
    CHECK(hb::pair_window_rows(4096U, unusable) == 0U);
    // The interleaved pair plan over the measured cost (shared planner): narrower windows on short prompts, more stages
    // per rank and wider windows on long ones; an explicit width keeps it; one window keeps the two-stage cut.
    // Picks of the receipts' fit: 2K rows 1024 v 2, 4K 1024 v 4, 8K 2048 v 4, 32K 4096 v 4.
    CHECK(hb::pair_stage_plan(2048U, 42U).choice.chunk == 1024U && hb::pair_stage_plan(2048U, 42U).map.virtual_stages() == 2U);
    CHECK(hb::pair_stage_plan(4096U, 42U).choice.chunk == 1024U && hb::pair_stage_plan(4096U, 42U).map.virtual_stages() == 4U);
    CHECK(hb::pair_stage_plan(8192U, 42U).choice.chunk == 2048U && hb::pair_stage_plan(8192U, 42U).map.virtual_stages() == 4U);
    CHECK(hb::pair_stage_plan(32768U, 42U).choice.chunk == 4096U && hb::pair_stage_plan(32768U, 42U).map.virtual_stages() == 4U);
    // 8K, 2048 rows: v = 5 sends two 172 ms frames per 311 ms stage over the one link (measured seal waits 0.3-0.6 s,
    // 3.7 % slower than v = 3): the model prices it above v = 3 and v = 4.
    {
        const auto c8 = hb::kPairPipeCost.at(8192U);
        const double v3 = strix::pair::interleaved_wall_ms(8192U, 2048U, 3U, c8);
        const double v4 = strix::pair::interleaved_wall_ms(8192U, 2048U, 4U, c8);
        const double v5 = strix::pair::interleaved_wall_ms(8192U, 2048U, 5U, c8);
        CHECK(v5 > v3 && v4 < v3);
    }
    CHECK(hb::pair_stage_plan(8192U, 42U, 1024U).choice.chunk == 1024U);
    // G19: the picks above are proven against the declared one-node wall (2K..32K), not won by default.
    for (const std::size_t n : {2048U, 4096U, 8192U, 32768U}) {
        const auto plan = hb::pair_stage_plan(n, 42U);
        CHECK(plan.choice.mode == strix::pair::Mode::pipeline && plan.choice.alt_ms > plan.choice.pipeline_ms &&
              plan.choice.reason.find("unproven") == std::string::npos);
    }
    CHECK(hb::pair_stage_plan(1000U, 42U).choice.chunk == 0U && hb::pair_stage_plan(1000U, 42U).map.text() == "0,21,42");
}

// The tier word through the shared resolver: default leaves the plain invocation (prompt position by position); the
// batched prompt failed its gate, so fast leaves it pending (runs only with --allow-pending, stamped unqualified); an
// explicit --prompt-rows wins and stamps the run unqualified; TURBO inherits FAST until a higher cell is qualified.
void check_profile() {
    namespace sp = strix::profile;
    const auto& engine = strix::hy4::profile::engine();
    const auto rows = [&](std::vector<std::string> args, std::string* status) {
        sp::Inputs in;
        in.env = [](const char*) -> const char* { return nullptr; };
        sp::take_options(engine, args, in);
        const auto r = sp::resolve(engine, in);
        const auto* e = r.find("prompt_rows");
        if (e == nullptr) return std::string("missing");
        *status = std::string(sp::status_name(e->status)) + " / " + r.qualification();
        return e->value;
    };
    const auto is = [](sp::Status s, const char* q) { return std::string(sp::status_name(s)) + " / " + q; };
    std::string st;
    CHECK(rows({}, &st) == "0" && st == is(sp::Status::builtin, "qualified"));
    CHECK(rows({"--profile", "default"}, &st) == "0" && st == is(sp::Status::builtin, "qualified"));
    CHECK(rows({"--profile", "fast"}, &st) == "0" && st == is(sp::Status::pending, "qualified"));
    CHECK(rows({"--profile", "fast", "--allow-pending"}, &st) == "4096" &&
          st.rfind(is(sp::Status::unqualified, "unqualified: prompt_rows"), 0) == 0);
    CHECK(rows({"--profile", "fast", "--prompt-rows", "512"}, &st) == "512" &&
          st == is(sp::Status::explicit_cli, "unqualified: prompt_rows"));
    CHECK(rows({"--prompt-rows", "2048"}, &st) == "2048" && st == is(sp::Status::explicit_cli, "unqualified: prompt_rows"));
    CHECK(rows({"--prompt-rows", "0"}, &st) == "0" && st == is(sp::Status::off, "qualified"));
    CHECK(rows({"--profile", "turbo"}, &st) == "0" && st == is(sp::Status::pending, "qualified"));
    CHECK(rows({"--profile", "turbo", "--prompt-rows", "512"}, &st) == "512" &&
          st == is(sp::Status::explicit_cli, "unqualified: prompt_rows"));
}

// Per regime (strix/profiles/hy4.hpp resolve): fast applies the windows only where a gate receipt covers the device,
// the topology and the prompt length; elsewhere the cell is pending with the reason printed; an explicit qualified value
// keeps the run qualified; an unknown device and the pair stay pending (the pair passes its rows explicitly).
void check_profile_regime() {
    namespace sp = strix::profile;
    namespace hp = strix::hy4::profile;
    std::uint64_t gated = 0;
    for (const auto& q : hp::qualified)
        if (q.gate.lever == "prompt_rows" && q.device == hp::Device::gfx1151 && q.topology == hp::Topology::one_node)
            gated = std::max(gated, q.gate.max_prompt_tokens);
    CHECK(gated >= 32568U);  // the long-prompt gate (hy4_fast2): the 2K..32K scoreboard prompts are in the qualified range
    const auto run = [](hp::Device d, hp::Topology t, std::uint64_t tokens, std::vector<std::string> args, std::string* status) {
        sp::Inputs in;
        in.env = [](const char*) -> const char* { return nullptr; };
        sp::take_options(hp::engine(), args, in);
        hp::Regime r;
        r.device = d;
        r.topology = t;
        r.prompt_tokens = tokens;
        const auto res = hp::resolve(r, in);
        const auto* e = res->find("prompt_rows");
        if (e == nullptr) return std::string("missing");
        *status = std::string(sp::status_name(e->status)) + " / " + res->resolution.qualification() + (e->reason.empty() ? "" : " +reason");
        return e->value;
    };
    const auto g = hp::Device::gfx1151;
    const auto one = hp::Topology::one_node;
    std::string st;
    CHECK(run(g, one, 17, {"--profile", "fast"}, &st) == "4096" && st == "profile / qualified");
    CHECK(run(g, one, gated, {"--profile", "fast"}, &st) == "4096" && st == "profile / qualified");
    CHECK(run(g, one, 16384, {"--profile", "fast"}, &st) == "4096" && st == "profile / qualified");
    CHECK(run(g, one, gated + 1U, {"--profile", "fast"}, &st) == "0" && st == "pending / qualified +reason");
    CHECK(run(g, one, gated, {"--profile", "turbo"}, &st) == "4096" && st == "profile / qualified");
    CHECK(run(g, one, gated + 1U, {"--profile", "turbo"}, &st) == "0" && st == "pending / qualified +reason");
    CHECK(run(hp::Device::unknown, one, 17, {"--profile", "fast"}, &st) == "0" && st == "pending / qualified +reason");
    // the pair inherits each width's one-node gate by identity (same bits at the same width), over the same prompt range
    const auto pair = hp::Topology::pair;
    CHECK(run(g, pair, 17, {"--profile", "fast"}, &st) == "4096" && st == "profile / qualified");
    CHECK(run(g, pair, gated, {"--profile", "fast"}, &st) == "4096" && st == "profile / qualified");
    CHECK(run(g, pair, gated + 1U, {"--profile", "fast"}, &st) == "0" && st == "pending / qualified +reason");
    CHECK(run(hp::Device::unknown, pair, 17, {"--profile", "fast"}, &st) == "0" && st == "pending / qualified +reason");
    for (const char* w : {"1024", "2048", "4096"}) {
        CHECK(run(g, pair, 8192, {"--prompt-rows", w}, &st) == w && st == "explicit-cli / qualified");
        CHECK(run(g, one, 8192, {"--prompt-rows", w}, &st) == w && st == "explicit-cli / qualified");
        CHECK(run(g, pair, gated + 1U, {"--prompt-rows", w}, &st) == w && st == "explicit-cli / unqualified: prompt_rows");
    }
    CHECK(run(g, pair, 8192, {"--prompt-rows", "512"}, &st) == "512" && st == "explicit-cli / unqualified: prompt_rows");
    CHECK(run(g, one, 17, {}, &st) == "0" && st == "builtin / qualified");
    CHECK(run(g, one, 17, {"--prompt-rows", "4096"}, &st) == "4096" && st == "explicit-cli / qualified");
    CHECK(run(g, one, 32568, {"--prompt-rows", "4096"}, &st) == "4096" && st == "explicit-cli / qualified");
    // 2048 is in the table value's same_bits class: qualified wherever 4096 is, unqualified past the gated range
    CHECK(run(g, one, 17, {"--prompt-rows", "2048"}, &st) == "2048" && st == "explicit-cli / qualified");
    CHECK(run(g, one, gated + 1U, {"--prompt-rows", "2048"}, &st) == "2048" && st == "explicit-cli / unqualified: prompt_rows");
    CHECK(run(g, one, 17, {"--prompt-rows", "512"}, &st) == "512" && st == "explicit-cli / unqualified: prompt_rows");
    CHECK(hp::device_of("gfx1151:sramecc+:xnack-") == g && hp::device_of("gfx1100") == hp::Device::unknown);
    // head_q8: no prompt bound, one node and pair; unknown device pending
    const auto head = [](hp::Device d, hp::Topology t, std::uint64_t tokens) {
        sp::Inputs in;
        in.env = [](const char*) -> const char* { return nullptr; };
        std::vector<std::string> args{"--profile", "fast"};
        sp::take_options(hp::engine(), args, in);
        hp::Regime r;
        r.device = d;
        r.topology = t;
        r.prompt_tokens = tokens;
        const auto res = hp::resolve(r, in);
        const auto* e = res->find("head_q8");
        return e == nullptr ? std::string("missing") : e->value + "/" + sp::status_name(e->status);
    };
    CHECK(head(g, one, 1U << 20) == "1/profile");
    CHECK(head(g, hp::Topology::pair, 32768) == "1/profile");
    CHECK(head(hp::Device::unknown, one, 17) == "0/pending");
    // decode_q6: TURBO promotes kTurboDecodeQ6Set on gfx1151 one node, layer pair, and TP2; FAST/EXACT stay off; unknown device pending.
    const auto q6 = [](hp::Device d, hp::Topology t, const char* tier, bool tp = false) {
        sp::Inputs in;
        in.env = [](const char*) -> const char* { return nullptr; };
        std::vector<std::string> args{"--profile", tier};
        sp::take_options(hp::engine(), args, in);
        hp::Regime r;
        r.device = d;
        r.topology = t;
        r.prompt_tokens = 256;
        r.tensor_split = tp;
        const auto res = hp::resolve(r, in);
        const auto* e = res->find("decode_q6");
        return e == nullptr ? std::string("missing") : e->value + "/" + sp::status_name(e->status);
    };
    CHECK(q6(g, one, "fast") == "off/builtin");
    CHECK(q6(g, one, "exact") == "off/builtin");
    CHECK(q6(g, one, "turbo") == std::string(hp::kTurboDecodeQ6Set) + "/profile");
    CHECK(q6(g, hp::Topology::pair, "turbo") == std::string(hp::kTurboDecodeQ6Set) + "/profile");
    CHECK(q6(g, one, "turbo", true) == std::string(hp::kTurboDecodeQ6Set) + "/profile");
    CHECK(q6(hp::Device::unknown, one, "turbo") == "off/pending");
}

// pf_mha (environment lever STRIX_HY4_PF_MHA): fast sets it, and strix::profile::apply exports it, exactly where a
// `qualified` row covers the regime; elsewhere it stays pending and nothing is exported; an explicit value wins.
// The one-slot server resolves the prompt-window cells at the longest prompt of their gate band (it picks the prompt
// route per request), instead of the longest prompt of its context, which declined them for every request.
void check_profile_serve_band() {
    namespace sp = strix::profile;
    namespace hp = strix::hy4::profile;
    const auto g = hp::Device::gfx1151;
    const auto band = hp::prompt_window_band(g, hp::Topology::one_node);
    CHECK(band == 32568U && hp::prompt_window_band(g, hp::Topology::pair) == 32568U);
    CHECK(hp::prompt_window_band(hp::Device::unknown, hp::Topology::one_node) == 0U);  // no gate row: nothing to band
    CHECK(hp::prompt_window_cell("prompt_rows") && hp::prompt_window_cell("pf_mha") && !hp::prompt_window_cell("head_q8"));
    const auto resolve = [&](const char* tier, std::uint64_t tokens, std::uint32_t slots = 1U, bool head_off = false) {
        sp::Inputs in;
        in.env = [](const char*) -> const char* { return nullptr; };
        std::vector<std::string> args{"--profile", tier};
        if (head_off) args.insert(args.end(), {"--head-q8", "0"});
        sp::take_options(hp::engine(), args, in);
        hp::Regime r;
        r.device = g;
        r.topology = hp::Topology::one_node;
        r.prompt_tokens = tokens;
        r.slots = slots;
        return hp::resolve(r, in);
    };
    for (const char* tier : {"fast", "turbo"}) {
        const auto longest = resolve(tier, 262143U);  // a pack context beyond the band: every window cell pending
        const auto banded = resolve(tier, band);
        CHECK(longest->find("prompt_rows")->value == "0" && longest->find("pf_mha")->value != "1");
        CHECK(banded->find("prompt_rows")->value == "4096" && banded->find("pf_mha")->value == "1");
        CHECK(hp::differs_only_in_prompt_windows(*longest, *banded));
        // multi-slot, TP2, and layer-pair also qualify under prompt_window_band when ctx > 32568
        const auto multi_longest = resolve(tier, 262143U, 8U);
        const auto multi_banded = resolve(tier, band, 8U);
        CHECK(multi_banded->find("prompt_rows")->value == "4096" && multi_banded->find("pf_mha")->value == "1");
        CHECK(hp::differs_only_in_prompt_windows(*multi_longest, *multi_banded));
        // every other cell is the same decision at both prompt lengths (head_q8 has no prompt bound)
        CHECK(longest->find("head_q8")->value == banded->find("head_q8")->value);
        CHECK(!hp::differs_only_in_prompt_windows(*banded, *banded));  // nothing differs: the resolution stands
        CHECK(!hp::differs_only_in_prompt_windows(*longest, *resolve(tier, band, 1U, true)));  // another cell differs
    }
    // EXACT resolves no window cell at either length: the band never replaces its resolution.
    CHECK(!hp::differs_only_in_prompt_windows(*resolve("exact", 262143U), *resolve("exact", band)));
    // Inside the band both lengths agree: a context within the band keeps the one resolution.
    CHECK(!hp::differs_only_in_prompt_windows(*resolve("fast", 4095U), *resolve("fast", band)));
}

void check_profile_pf_mha() {
    namespace sp = strix::profile;
    namespace hp = strix::hy4::profile;
    const auto run = [](hp::Device d, hp::Topology t, std::uint64_t tokens, const char* env, std::string* exported) {
        sp::Inputs in;
        in.env = [env](const char* k) -> const char* { return std::strcmp(k, "STRIX_HY4_PF_MHA") == 0 ? env : nullptr; };
        std::vector<std::string> args{"--profile", "fast"};
        sp::take_options(hp::engine(), args, in);
        hp::Regime r;
        r.device = d;
        r.topology = t;
        r.prompt_tokens = tokens;
        const auto res = hp::resolve(r, in);
        exported->clear();
        sp::apply(res->resolution, [exported](const char* k, const char* v) {
            if (std::strcmp(k, "STRIX_HY4_PF_MHA") == 0) *exported = v;
            return true;
        });
        const auto* e = res->find("pf_mha");
        return e == nullptr ? std::string("missing") : e->value + "/" + sp::status_name(e->status);
    };
    const auto g = hp::Device::gfx1151;
    const auto one = hp::Topology::one_node;
    const auto pair = hp::Topology::pair;
    for (const auto t : {one, pair})
        for (const std::uint64_t tokens : {std::uint64_t{17}, std::uint64_t{8192}, std::uint64_t{32568}, std::uint64_t{1} << 20}) {
            hp::Regime r;
            r.device = g;
            r.topology = t;
            r.prompt_tokens = tokens;
            const bool gated = hp::qualification("pf_mha", "1", r, hp::qualified) != nullptr;
            std::string ex;
            const auto got = run(g, t, tokens, nullptr, &ex);
            CHECK(gated ? (got == "1/profile" && ex == "1") : (got == "0/pending" && ex.empty()));
            CHECK(run(g, t, tokens, "0", &ex) == "0/off" && ex.empty());
            CHECK(run(g, t, tokens, "1", &ex) == "1/explicit-env" && ex.empty());
        }
    std::string ex;
    CHECK(run(hp::Device::unknown, one, 17, nullptr, &ex) == "0/pending" && ex.empty());
    // Slots (the server's --slots): multi-slot forwards read pf_mha directly from each bound slot's latent ring,
    // so pf_mha=1 is enabled across slots 1..N with the same fingerprint as one slot.
    const auto slots_run = [](std::uint32_t slots, const char* tier, const char* env, std::string* exported, std::string* reason,
                              std::uint64_t* fingerprint, std::string* width) {
        sp::Inputs in;
        in.env = [env](const char* k) -> const char* { return std::strcmp(k, "STRIX_HY4_PF_MHA") == 0 ? env : nullptr; };
        std::vector<std::string> args{"--profile", tier};
        sp::take_options(hp::engine(), args, in);
        hp::Regime r;
        r.device = hp::Device::gfx1151;
        r.topology = hp::Topology::one_node;
        r.prompt_tokens = 4095;
        r.slots = slots;
        const auto res = hp::resolve(r, in);
        exported->clear();
        sp::apply(res->resolution, [exported](const char* k, const char* v) {
            if (std::strcmp(k, "STRIX_HY4_PF_MHA") == 0) *exported = v;
            return true;
        });
        const auto* e = res->find("pf_mha");
        *reason = e->reason;
        *fingerprint = res->resolution.fingerprint();
        *width = res->find("prompt_rows")->value + "/" + res->find("head_q8")->value;
        return e->value + "/" + sp::status_name(e->status);
    };
    std::string reason, width;
    std::uint64_t lone = 0, wide = 0;
    CHECK(slots_run(1U, "fast", nullptr, &ex, &reason, &lone, &width) == "1/profile" && ex == "1" && width == "4096/1");
    for (const std::uint32_t slots : {2U, 8U, 32U}) {
        CHECK(slots_run(slots, "fast", nullptr, &ex, &reason, &wide, &width) == "1/profile" && ex == "1");
        CHECK(width == "4096/1");  // the window and the head copy keep their FAST cells
        CHECK(wide == lone);       // same FAST composition across slots
        CHECK(slots_run(slots, "fast", "0", &ex, &reason, &wide, &width) == "0/off" && ex.empty());
        CHECK(slots_run(slots, "fast", "1", &ex, &reason, &wide, &width) == "1/explicit-env" && ex.empty());
    }
    CHECK(slots_run(1U, "exact", nullptr, &ex, &reason, &lone, &width) == "0/builtin" && ex.empty());
    CHECK(slots_run(8U, "exact", nullptr, &ex, &reason, &wide, &width) == "0/builtin" && ex.empty() && wide == lone);
}

void check_indexer_binding() {
    namespace gi = strix::attn::group_indexer;
    float scale = 0.0F;
    const float oracle = (1.0F / strix::ds41::declared_sqrt(16.0F)) * (1.0F / strix::ds41::declared_sqrt(128.0F));
    std::memcpy(&scale, &hb::kIndexHeadScaleBits, sizeof scale);
    CHECK(scale == oracle);
    CHECK(scale == gi::head_weight_scale(strix::hy4::preset::indexer));
    static_assert(hb::kIndexListStride == 2048U);
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(-1.0F, 4.0F);
    const std::uint32_t ts[] = {0U, 1U, 3U, 2043U, 2046U, 2047U, 2048U, 2049U, 2050U, 2051U, 2052U, 2055U, 3001U, 4095U, 4096U, 16383U, 32767U};
    for (const auto t : ts) {
        const unsigned P = gi::visible_groups(strix::hy4::preset::indexer, t);
        std::vector<float> scores(P);
        for (auto& x : scores) x = std::round(u(rng) * 8.0F) / 8.0F;  // coarse values: ties at the cut are exercised
        const auto list = gi::expand_tokens(strix::hy4::preset::indexer, gi::select_groups(strix::hy4::preset::indexer, scores.data(), P), t);
        CHECK(list.size() == hb::index_list_tokens(t));
        CHECK(list.size() <= hb::kIndexListStride);
        CHECK(!list.empty() && list.back() == t);
        if (gi::dense(strix::hy4::preset::indexer, t)) CHECK(list.size() == t + 1U);
    }
    // Token ring (layer_caches: ratio - 1 + rows slots): a launch of rows positions ending at e pools every group whose
    // 4th slot lies in the launch; the earliest such group starts at e - rows - 2, so ring >= rows + 3 keeps its keys.
    for (unsigned rows : {1U, 2U, 7U, 64U, 512U}) {
        const unsigned ring = gi::token_ring_slots(strix::hy4::preset::indexer, rows);
        for (std::uint32_t e = rows + 8U; e < rows + 24U; ++e) {
            const std::uint32_t lo = e + 1U - rows;
            for (std::uint32_t g = lo / 4U; g * 4U + 3U <= e; ++g) {
                if (g * 4U + 3U < lo) continue;
                CHECK(e - g * 4U < ring);  // slot 4g is not yet overwritten by slot e
            }
        }
    }
}

void check_world3_stage_plan() {
    // 3x Strix prefill stage-map planning on Hy4's 42 layers (world=3; TP3 remains disallowed).
    const auto p2 = hb::pair_stage_plan(8192U, 42U, 2048U);
    CHECK(p2.map.world == 2U && p2.map.layers() == 42U && p2.map.stages() == 2U * p2.map.virtual_stages());
    for (const std::size_t prompt : {std::size_t{8192U}, std::size_t{32768U}}) {
        for (const std::uint32_t width : {0U, 2048U}) {
            const auto p3 = hb::pair_stage_plan(prompt, 42U, width, 3U);
            CHECK(p3.map.world == 3U);
            CHECK(p3.map.layers() == 42U);
            CHECK(p3.map.cuts.front() == strix::pair::StageCut(0U));
            CHECK(p3.map.cuts.back() == strix::pair::StageCut(42U));
            CHECK(p3.map.stages() == 3U * p3.map.virtual_stages());
            CHECK(p3.map.virtual_stages() >= 1U && p3.map.virtual_stages() <= 3U);
            for (std::uint32_t s = 0; s < p3.map.stages(); ++s)
                CHECK(p3.map.cuts[s + 1U].layer - p3.map.cuts[s].layer >= 4U);
        }
    }
    const auto line3 = strix::pair::StageMap::parse("0,14,28,42", 42U, 3U);
    CHECK(line3.world == 3U && line3.stages() == 3U && line3.virtual_stages() == 1U &&
          line3.owns(0U, 0U) && line3.owns(1U, 14U) && line3.owns(2U, 28U));
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const auto tiny = strix::hy4::Config::tiny();
        check_config(tiny, "tiny");
        check_cache_images(tiny);
        check_expanded_windows();
        check_indexer_binding();
        check_prompt_plan();
        check_stage_windows();
        check_world3_stage_plan();
        check_profile();
        check_profile_regime();
        check_profile_pf_mha();
    check_profile_serve_band();
        if (argc > 1 && std::filesystem::exists(argv[1])) {
            const auto real = strix::hy4::Config::from_gguf(argv[1]);
            check_config(real, "pack");
            unsigned indexed = 0;
            for (const auto x : real.indexed) indexed += x != 0U ? 1U : 0U;
            CHECK(real.layers == 42U && indexed == 12U);
            // 12 indexed layers x (1152 B latent + 64 B pooled key per token) + 30 sliding rings of 512 x 1152 B + 12
            // token rings of 4 x 256 B (decode)
            const std::uint64_t want = 12ULL * 131072ULL * 1152ULL + 12ULL * (131072ULL / 4ULL) * 256ULL + 30ULL * 512ULL * 1152ULL +
                                       12ULL * 4ULL * 256ULL;
            CHECK(hb::cache_bytes(real, 131072U, 1U) == want);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL exception: %s\n", e.what());
        return 1;
    }
    if (failures != 0) {
        std::fprintf(stderr, "hy4 hip plan: %d failures\n", failures);
        return 1;
    }
    std::printf("hy4 hip plan: PASS\n");
    return 0;
}
