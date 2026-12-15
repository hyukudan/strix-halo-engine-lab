// Host test of the shared MoE route tap (include/strix/moe/route_file.hpp), the engine side of the FAST gate v2:
// record -> replay round trip, local flip bookkeeping, mismatch refusals, exhaustion, the one-ulp null, the statistics
// with call views (live rows, union per visit / image / route state and its format-exact bytes).
#include "strix/moe/route_file.hpp"
#include "strix/weight/formats/microscaled.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}
template <typename F> bool throws(F&& f) {
    try {
        f();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}
std::string temp_file(const char* name) {
    return (std::filesystem::temp_directory_path() / (std::string("strix-route-") + name)).string();
}
}  // namespace

int main() {
    using strix::moe::RouteTap;
    using strix::moe::RouteTapConfig;
    const auto path = temp_file("ref.rte");
    // Reference arm: two calls (layer 0 two rows, layer 1 one row), top-2.
    std::vector<std::uint32_t> ids0 = {3, 7, 1, 2}, ids1 = {9, 4};
    std::vector<float> w0 = {0.75F, 0.25F, 0.5F, 0.5F}, w1 = {0.6F, 0.4F};
    {
        RouteTapConfig c;
        c.out_path = path;
        RouteTap tap(c);
        check(!tap.on_call(0, 2, 2, ids0.data(), w0.data()), "record only does not change the routes");
        check(!tap.on_call(1, 1, 2, ids1.data(), w1.data()), "record only does not change the routes (2)");
        check(tap.receipt().find("\"records\":2") != std::string::npos, "out receipt counts records");
    }
    // Replay arm: its own routes differ in one id of row 1 (layer 0) and in order only (layer 1).
    {
        RouteTapConfig c;
        c.in_path = path;
        RouteTap tap(c);
        std::vector<std::uint32_t> a0 = {7, 3, 1, 5}, a1 = {4, 9};
        std::vector<float> v0 = {0.1F, 0.2F, 0.3F, 0.4F}, v1 = {0.9F, 0.1F};
        check(tap.on_call(0, 2, 2, a0.data(), v0.data()), "replay changes the routes");
        check(a0 == ids0 && v0 == w0, "replay restores the recorded ids and weights");
        const auto mid = tap.receipt();
        check(mid.find("\"complete\":false") != std::string::npos, "receipt flags an incomplete replay");
        check(tap.on_call(1, 1, 2, a1.data(), v1.data()), "replay changes the routes (2)");
        const auto r = tap.receipt();
        check(r.find("\"consumed\":2") != std::string::npos && r.find("\"complete\":true") != std::string::npos,
              "receipt: all records consumed");
        // Order-only differences are not flips; one replaced id in layer 0 row 1 is one flip in 6 slots.
        check(r.find("\"local_flips\":{\"slots\":6,\"ids\":1,\"rows_changed\":1") != std::string::npos, "local flip count");
        check(r.find("[0,4,1]") != std::string::npos && r.find("[1,2,0]") != std::string::npos, "per-layer flips");
        std::vector<std::uint32_t> extra = {1, 2};
        std::vector<float> ew = {0.5F, 0.5F};
        check(throws([&] { tap.on_call(2, 1, 2, extra.data(), ew.data()); }), "replay past the end refuses");
    }
    // Shape mismatch refuses (layer, rows, top-k all checked).
    {
        RouteTapConfig c;
        c.in_path = path;
        RouteTap tap(c);
        std::vector<std::uint32_t> a = {1, 2, 3};
        std::vector<float> v = {1, 1, 1};
        check(throws([&] { tap.on_call(0, 1, 3, a.data(), v.data()); }), "replay with another top-k refuses");
    }
    {
        RouteTapConfig c;
        c.in_path = path;
        RouteTap tap(c);
        std::vector<std::uint32_t> a = {1, 2, 3, 4};
        std::vector<float> v = {1, 1, 1, 1};
        check(throws([&] { tap.on_call(5, 2, 2, a.data(), v.data()); }), "replay at another layer refuses");
    }
    // Row-sequence replay: the arm splits the same token rows of each layer into other calls (another prompt tile).
    {
        const auto chunked = temp_file("chunked.rte");
        // Reference: rows 0-1 then row 2 of layers 0 and 1 (two prompt chunks), top-2; row r of layer l has ids {10l+r, 50}.
        const auto row_ids = [](std::uint32_t l, std::uint32_t first, std::uint32_t rows) {
            std::vector<std::uint32_t> v;
            for (std::uint32_t r = first; r < first + rows; ++r) { v.push_back(10U * l + r); v.push_back(50U); }
            return v;
        };
        const auto row_w = [](std::uint32_t l, std::uint32_t first, std::uint32_t rows) {
            std::vector<float> v;
            for (std::uint32_t r = first; r < first + rows; ++r) {
                v.push_back(0.5F + 0.0625F * static_cast<float>(r + l));
                v.push_back(0.25F);
            }
            return v;
        };
        {
            RouteTapConfig c;
            c.out_path = chunked;
            RouteTap tap(c);
            const std::array<std::array<std::uint32_t, 3>, 4> calls{{{0, 0, 2}, {1, 0, 2}, {0, 2, 1}, {1, 2, 1}}};
            for (const auto& [l, first, rows] : calls) {
                auto i = row_ids(l, first, rows);
                auto w = row_w(l, first, rows);
                check(!tap.on_call(l, rows, 2, i.data(), w.data()), "chunked reference records");
            }
        }
        const auto replay = [&](std::initializer_list<std::array<std::uint32_t, 3>> calls, const char* what) {
            RouteTapConfig c;
            c.in_path = chunked;
            RouteTap tap(c);
            bool same = true;
            for (const auto& [l, first, rows] : calls) {
                std::vector<std::uint32_t> i(std::size_t{rows} * 2U, 7U);
                std::vector<float> w(i.size(), 0.0F);
                check(tap.on_call(l, rows, 2, i.data(), w.data()), what);
                same = same && i == row_ids(l, first, rows) && w == row_w(l, first, rows);
            }
            check(same, what);
            return tap.receipt();
        };
        const auto whole = replay({{0, 0, 3}, {1, 0, 3}}, "one call per layer replays both reference chunks in row order");
        check(whole.find("\"consumed\":4") != std::string::npos && whole.find("\"complete\":true") != std::string::npos &&
                  whole.find("\"rows\":6") != std::string::npos && whole.find("\"rechunked_calls\":2") != std::string::npos,
              "coarser split: every record consumed, every row replayed, receipt names the row-sequence calls");
        const auto fine = replay({{0, 0, 1}, {1, 0, 1}, {0, 1, 2}, {1, 1, 2}}, "a finer split replays the same rows");
        check(fine.find("\"complete\":true") != std::string::npos && fine.find("\"rows\":6") != std::string::npos,
              "finer split: complete");
        const auto partial = replay({{0, 0, 3}}, "a partial arm replays what it asked for");
        check(partial.find("\"complete\":false") != std::string::npos, "rows left in a layer stream keep the replay incomplete");
        RouteTapConfig c;
        c.in_path = chunked;
        RouteTap tap(c);
        std::vector<std::uint32_t> i(8U);
        std::vector<float> w(8U);
        check(throws([&] { tap.on_call(0, 4, 2, i.data(), w.data()); }), "more rows than the reference refuses");
        std::remove(chunked.c_str());
    }
    // A trimmed layer (the last one routes only the prompt tail the logits read): the reference tail is aligned on the
    // END of the arm's first call of that layer; then decode rows replay one by one.
    {
        const auto ref_path = temp_file("trim.rte");
        using Call = std::array<std::uint32_t, 3>;  // layer, first position, rows; ids of position p at layer l: {100l+p, 7}
        const auto ids_at = [](std::uint32_t l, std::uint32_t first, std::uint32_t rows) {
            std::vector<std::uint32_t> v;
            for (std::uint32_t p = first; p < first + rows; ++p) { v.push_back(100U * l + p); v.push_back(7U); }
            return v;
        };
        const auto write_ref = [&](std::initializer_list<Call> calls) {
            RouteTapConfig c;
            c.out_path = ref_path;
            RouteTap tap(c);
            for (const auto& [l, first, rows] : calls) {
                auto i = ids_at(l, first, rows);
                std::vector<float> w(i.size(), 0.5F);
                static_cast<void>(tap.on_call(l, rows, 2, i.data(), w.data()));
            }
        };
        // Prompt positions 0-3, decode position 4. Layer 1 is trimmed in the reference to the last prompt row.
        write_ref({{0, 0, 2}, {0, 2, 2}, {1, 3, 1}, {0, 4, 1}, {1, 4, 1}});
        RouteTapConfig c;
        c.in_path = ref_path;
        {   // the arm routes 4 prompt rows of layer 0 in one call and a 3-row tail of layer 1 (positions 1-3)
            RouteTap tap(c);
            std::vector<std::uint32_t> a = ids_at(0, 0, 4), t(6U, 55U), d0 = ids_at(0, 4, 1), d1 = ids_at(1, 4, 1);
            std::vector<float> wa(a.size(), 0.25F), wt(t.size(), 0.25F), wd0(2U, 0.25F), wd1(2U, 0.25F);
            static_cast<void>(tap.on_call(0, 4, 2, a.data(), wa.data()));
            static_cast<void>(tap.on_call(1, 3, 2, t.data(), wt.data()));
            check(t == std::vector<std::uint32_t>({55, 55, 55, 55, 103, 7}) && wt[4] == 0.5F && wt[0] == 0.25F,
                  "the reference tail replays onto the last row; the arm's dead leading rows keep their routes");
            static_cast<void>(tap.on_call(0, 1, 2, d0.data(), wd0.data()));
            static_cast<void>(tap.on_call(1, 1, 2, d1.data(), wd1.data()));
            check(d1 == ids_at(1, 4, 1), "the trimmed layer's decode row follows its tail");
            const auto r = tap.receipt();
            check(r.find("\"complete\":true") != std::string::npos && r.find("\"rows\":7") != std::string::npos &&
                      r.find("\"tail_unreferenced_rows\":2") != std::string::npos &&
                      r.find("\"tail_dropped_rows\":0") != std::string::npos,
                  "a longer arm tail: complete, every reference row replayed, the dead rows counted");
        }
        write_ref({{0, 0, 2}, {0, 2, 2}, {1, 2, 2}, {0, 4, 1}, {1, 4, 1}});
        {   // the reference tail is 2 rows (positions 2-3), the arm's tail is the last row only
            RouteTap tap(c);
            std::vector<std::uint32_t> a = ids_at(0, 0, 4), t(2U, 55U), d0(2U), d1(2U);
            std::vector<float> wa(a.size()), wt(2U), wd0(2U), wd1(2U);
            static_cast<void>(tap.on_call(0, 4, 2, a.data(), wa.data()));
            static_cast<void>(tap.on_call(1, 1, 2, t.data(), wt.data()));
            check(t == ids_at(1, 3, 1), "a shorter arm tail replays the reference's last tail row");
            static_cast<void>(tap.on_call(0, 1, 2, d0.data(), wd0.data()));
            static_cast<void>(tap.on_call(1, 1, 2, d1.data(), wd1.data()));
            const auto r = tap.receipt();
            check(d1 == ids_at(1, 4, 1) && r.find("\"complete\":true") != std::string::npos &&
                      r.find("\"tail_dropped_rows\":1") != std::string::npos && r.find("\"rows\":8") != std::string::npos,
                  "a shorter arm tail: the skipped reference row is counted and the replay completes");
        }
        {   // an arm that does not trim routes the whole prompt of layer 1: it runs out of reference rows (loud)
            RouteTap tap(c);
            std::vector<std::uint32_t> a = ids_at(0, 0, 4), b(8U);
            std::vector<float> wa(a.size()), wb(8U);
            static_cast<void>(tap.on_call(0, 4, 2, a.data(), wa.data()));
            static_cast<void>(tap.on_call(1, 2, 2, b.data(), wb.data()));
            check(throws([&] { tap.on_call(1, 2, 2, b.data(), wb.data()); }), "an untrimmed arm on a trimmed reference refuses");
        }
        {   // a call of another layer than the record's is another call order, not a split: it refuses
            RouteTap tap(c);
            std::vector<std::uint32_t> b(4U);
            std::vector<float> wb(4U);
            check(throws([&] { tap.on_call(1, 2, 2, b.data(), wb.data()); }),
                  "a layer mismatch with the record's top-k refuses instead of entering row-sequence replay");
        }
        // Uneven chunks on both sides with a trimmed final layer: reference prompt 0-4 as 3 + 2 rows, tail positions 3-4.
        write_ref({{0, 0, 3}, {0, 3, 2}, {1, 3, 2}, {0, 5, 1}, {1, 5, 1}});
        {   // the arm splits the prompt 2 + 3 and routes a 4-row tail of layer 1 (positions 1-4)
            RouteTap tap(c);
            std::vector<std::uint32_t> a0(4U), a1(6U), t(8U, 55U), d0(2U), d1(2U);
            std::vector<float> wa0(4U), wa1(6U), wt(8U, 0.25F), wd0(2U), wd1(2U);
            static_cast<void>(tap.on_call(0, 2, 2, a0.data(), wa0.data()));
            static_cast<void>(tap.on_call(0, 3, 2, a1.data(), wa1.data()));
            static_cast<void>(tap.on_call(1, 4, 2, t.data(), wt.data()));
            static_cast<void>(tap.on_call(0, 1, 2, d0.data(), wd0.data()));
            static_cast<void>(tap.on_call(1, 1, 2, d1.data(), wd1.data()));
            const auto r = tap.receipt();
            check(a0 == ids_at(0, 0, 2) && a1 == ids_at(0, 2, 3) &&
                      t == std::vector<std::uint32_t>({55, 55, 55, 55, 103, 7, 104, 7}) && d1 == ids_at(1, 5, 1) &&
                      r.find("\"complete\":true") != std::string::npos && r.find("\"rows\":9") != std::string::npos &&
                      r.find("\"tail_unreferenced_rows\":2") != std::string::npos &&
                      r.find("\"tail_dropped_rows\":0") != std::string::npos,
                  "uneven split with a trimmed final layer: the tail aligns on the end and every reference row replays");
        }
        // Only the FINAL layer may be a trimmed tail. Layer 1 has fewer reference rows than layers 0 and 2 here (a
        // skipped or partly visited middle layer): it keeps the strict row stream.
        write_ref({{0, 0, 2}, {0, 2, 2}, {1, 3, 1}, {2, 0, 2}, {2, 2, 2}});
        {   // an arm that asks the short middle layer for exactly its reference rows replays them
            RouteTap tap(c);
            std::vector<std::uint32_t> a(8U), m(2U, 55U), z(8U);
            std::vector<float> wa(8U), wm(2U), wz(8U);
            static_cast<void>(tap.on_call(0, 4, 2, a.data(), wa.data()));
            static_cast<void>(tap.on_call(1, 1, 2, m.data(), wm.data()));
            static_cast<void>(tap.on_call(2, 4, 2, z.data(), wz.data()));
            const auto r = tap.receipt();
            check(m == ids_at(1, 3, 1) && z == ids_at(2, 0, 4) && r.find("\"complete\":true") != std::string::npos &&
                      r.find("\"tail_unreferenced_rows\":0") != std::string::npos &&
                      r.find("\"tail_dropped_rows\":0") != std::string::npos,
                  "a short middle layer replays its row stream with no tail alignment");
        }
        {   // an arm that routes more rows of the short middle layer is refused, not tail-aligned in silence
            RouteTap tap(c);
            std::vector<std::uint32_t> a(8U), m(6U, 55U);
            std::vector<float> wa(8U), wm(6U);
            static_cast<void>(tap.on_call(0, 4, 2, a.data(), wa.data()));
            check(throws([&] { tap.on_call(1, 3, 2, m.data(), wm.data()); }),
                  "a middle layer with fewer reference rows is not a trimmed tail: extra arm rows refuse");
        }
        std::remove(ref_path.c_str());
    }
    // The exact path stays per call: its receipt has no row-sequence field.
    {
        RouteTapConfig c;
        c.in_path = path;
        RouteTap tap(c);
        std::vector<std::uint32_t> a0(4U), a1(2U);
        std::vector<float> v0(4U), v1(2U);
        static_cast<void>(tap.on_call(0, 2, 2, a0.data(), v0.data()));
        static_cast<void>(tap.on_call(1, 1, 2, a1.data(), v1.data()));
        check(tap.receipt().find("rechunked") == std::string::npos, "matching calls never engage row-sequence replay");
    }
    // One-ulp null: only the named layer moves, every weight by exactly one ulp, deterministic per seed.
    {
        RouteTapConfig c;
        strix::moe::parse_route_null("1:7", c);
        check(c.null_on && c.null_layer == 1 && c.null_seed == 7, "null parse");
        RouteTap tap(c);
        std::vector<std::uint32_t> a = {3, 7, 1, 2};
        std::vector<float> v = w0, before = w0;
        check(!tap.on_call(0, 2, 2, a.data(), v.data()) && v == before, "null leaves other layers untouched");
        std::vector<std::uint32_t> b = {9, 4};
        std::vector<float> u = w1;
        check(tap.on_call(1, 1, 2, b.data(), u.data()), "null changes the named layer");
        bool one_ulp = true;
        for (std::size_t i = 0; i < u.size(); ++i)
            one_ulp = one_ulp && u[i] != w1[i] &&
                      (u[i] == std::nextafter(w1[i], 2.0F) || u[i] == std::nextafter(w1[i], -2.0F));
        check(one_ulp, "null moves every selected weight by one ulp");
        check(b == std::vector<std::uint32_t>({9, 4}), "null never changes ids");
        check(tap.receipt().find("\"nudged\":2") != std::string::npos, "null receipt counts nudges");
        RouteTap again(c);
        std::vector<float> u2 = w1;
        std::vector<std::uint32_t> b2 = {9, 4};
        again.on_call(1, 1, 2, b2.data(), u2.data());
        check(u2 == u, "null is deterministic per seed");
    }
    {
        const auto null_path = temp_file("free-null.rte");
        std::vector<std::uint32_t> ids = ids1;
        std::vector<float> weights = w1;
        {
            RouteTapConfig c;
            c.out_path = null_path;
            strix::moe::parse_route_null("1:7", c);
            RouteTap tap(c);
            check(tap.on_call(1, 1, 2, ids.data(), weights.data()), "free null changes the recorded call");
        }
        {
            RouteTapConfig c;
            c.in_path = null_path;
            RouteTap tap(c);
            auto replayed_ids = ids1;
            auto replayed_weights = w1;
            tap.on_call(1, 1, 2, replayed_ids.data(), replayed_weights.data());
            check(replayed_ids == ids && replayed_weights == weights,
                  "a free null records the weights actually consumed by experts");
        }
        std::filesystem::remove(null_path);
    }
    check(throws([] { RouteTapConfig c; strix::moe::parse_route_null("x:1", c); }), "bad null text refuses");
    check(strix::moe::route_set_diff(ids0.data(), ids0.data(), 2) == 0, "set diff of equal sets");
    {
        RouteTapConfig c;
        check(!c.active(), "no switch, inactive");
        RouteTap tap(c);
        std::vector<std::uint32_t> a = {1, 2};
        std::vector<float> v = {1, 1};
        check(!tap.on_call(0, 1, 2, a.data(), v.data()), "inactive tap is a no-op");
    }
    // Replaying a malformed route file must fail at open, not only when a later router call reads its body.
    // In particular, seekg() past EOF is permitted by iostreams, so a truncated payload needs a size check.
    const auto corrupt = temp_file("truncated.rte");
    std::filesystem::copy_file(path, corrupt, std::filesystem::copy_options::overwrite_existing);
    std::filesystem::resize_file(corrupt, std::filesystem::file_size(corrupt) - 1);
    check(throws([&] { RouteTapConfig c; c.in_path = corrupt; RouteTap tap(c); }),
          "truncated final route payload refused at open");
    std::filesystem::remove(corrupt);
    const auto trailing = temp_file("partial-header.rte");
    std::filesystem::copy_file(path, trailing, std::filesystem::copy_options::overwrite_existing);
    {
        std::ofstream f(trailing, std::ios::binary | std::ios::app);
        f.put('X');
    }
    check(throws([&] { RouteTapConfig c; c.in_path = trailing; RouteTap tap(c); }),
          "partial trailing route header refused at open");
    std::filesystem::remove(trailing);
    std::filesystem::remove(path);
    // Statistics mode. Call A: rows 3, top-4, ids {1,2,3,4 | 1,2,5,6 | 1,7,8,9}: counts 1:3 2:2 3,4,5,6,7,8,9:1 -> U 9;
    // pad16 = 13 + 14 + 7 * 15 = 132; pad64 = 61 + 62 + 7 * 63 = 564.
    {
        const std::vector<std::uint32_t> a = {1, 2, 3, 4, 1, 2, 5, 6, 1, 7, 8, 9};
        const auto r = strix::moe::route_call_stats(a.data(), 3, 4);
        check(r.assignments == 12 && r.u == 9, "call stats: assignments and distinct experts by hand");
        check(r.pad16 == 132, "call stats: pad16 by hand");
        check(r.pad64 == 564, "call stats: pad64 by hand");
        // 20 rows of top-1 on one expert: counts 20 -> pad16 12, pad64 44.
        const std::vector<std::uint32_t> one(20, 5);
        const auto q = strix::moe::route_call_stats(one.data(), 20, 1);
        check(q.u == 1 && q.pad16 == 12 && q.pad64 == 44, "call stats: single expert over a tile");
        RouteTapConfig c;
        c.stats_on = true;
        check(c.active(), "stats-only config is active");
        RouteTap tap(c);
        std::vector<std::uint32_t> ids = a, ids2 = {4, 4, 9, 9};
        std::vector<float> w(12, 0.25F), w2(4, 0.5F);
        const auto idc = ids, ids2c = ids2;
        const auto wc = w, w2c = w2;
        check(!tap.on_call(0, 3, 4, ids.data(), w.data()), "stats only returns false");
        check(!tap.on_call(0, 2, 2, ids2.data(), w2.data()), "stats only returns false (2)");
        check(ids == idc && w == wc && ids2 == ids2c && w2 == w2c, "stats never changes ids or weights");
        // Call B: rows 2, top-2, ids {4,4 | 9,9}: U 2, counts 2 and 2 -> pad16 28, pad64 124.
        const auto& l = tap.stats().layers.at(0);
        check(l.calls == 2 && l.rows == 5 && l.assignments == 16 && l.u_sum == 11, "layer sums by hand");
        check(l.pad16 == 160 && l.pad64 == 688, "layer padding sums by hand");
        const auto& w3 = tap.stats().widths;
        check(w3.size() == 2 && w3.at(3).calls == 1 && w3.at(3).u_sum == 9 && w3.at(3).assignments == 12 &&
                  w3.at(2).calls == 1 && w3.at(2).u_sum == 2 && w3.at(2).assignments == 4,
              "per-width sums by hand");
        check(tap.stats().other.calls == 0, "no overflow bucket use");
        const auto js = tap.receipt();
        check(js.find("\"stats\":{\"layers\":[{\"layer\":0,\"calls\":2,\"rows\":5,\"assignments\":16,\"u_sum\":11,"
                      "\"pad16\":160,\"pad64\":688}]") != std::string::npos,
              "receipt carries the stats object");
        // Width table cap: widths beyond the cap fold into other.
        RouteTap cap(c);
        std::vector<std::uint32_t> big(strix::moe::kRouteStatsMaxWidths + 3);
        std::vector<float> bw(big.size(), 1.0F);
        for (std::uint32_t m = 1; m <= big.size(); ++m) cap.on_call(1, m, 1, big.data(), bw.data());
        check(cap.stats().widths.size() == strix::moe::kRouteStatsMaxWidths && cap.stats().other.calls == 3, "width table cap folds the rest");
        check(js.find("padding_rows") == std::string::npos && js.find("visits") == std::string::npos,
              "no call view: the incumbent stats object (no union fields)");
    }
    {  // Call views (RouteViewScope): live rows only, union per visit / image / route state, bytes per format.
        using strix::moe::RouteCallView;
        using strix::moe::RouteViewScope;
        RouteTapConfig c;
        c.stats_on = true;
        check(c.stats_only(), "stats alone is stats only");
        RouteTap tap(c);
        check(RouteViewScope::current() == nullptr, "no scope: no view");
        RouteCallView view;
        view.keyed = true;
        view.visit = 3;
        view.image = 1;
        view.expert_bytes = 1000;
        view.format = "nvfp4";
        view.phase = "verify";
        view.route = "grouped";
        // Repeated routes: 4 live rows, top-2, all rows pick {7, 9} (u = 2); 2 padding rows (empty / not admitted slots)
        // carry other ids that must not count.
        std::vector<std::uint32_t> ids{7, 9, 9, 7, 7, 9, 9, 7, 1, 2, 3, 4};
        std::vector<float> w(ids.size(), 0.5F);
        view.live_rows = 4;
        {
            const RouteViewScope scope(view);
            check(RouteViewScope::current() != nullptr && RouteViewScope::current()->visit == 3, "scope publishes the view");
            check(!tap.on_call(5, 6, 2, ids.data(), w.data()), "a viewed stats call changes nothing");
            RouteCallView inner = view;
            inner.visit = 4;  // the second visit of the same physical layer
            inner.live_rows = 6;
            const RouteViewScope nested(inner);
            check(!tap.on_call(5, 6, 2, ids.data(), w.data()), "nested view call");
        }
        check(RouteViewScope::current() == nullptr, "scope restores the outer view");
        {   // Every slot empty: the call counts with no rows and no union.
            RouteCallView empty = view;
            empty.live_rows = 0;
            const RouteViewScope scope(empty);
            tap.on_call(5, 6, 2, ids.data(), w.data());
        }
        {   // Live rows above the physical rows clamp to the call.
            RouteCallView wide = view;
            wide.live_rows = 99;
            wide.route = "packed";
            const RouteViewScope scope(wide);
            tap.on_call(5, 2, 2, ids.data(), w.data());
        }
        const auto& s = tap.stats();
        const auto& layer = s.layers.at(5);
        check(layer.calls == 4 && layer.rows == 4 + 6 + 0 + 2 && layer.u_sum == 2 + 6 + 0 + 2,
              "layer sums count live rows only (repeated routes give u = 2)");
        check(s.padding_rows == 2 + 0 + 6 + 0, "padding rows counted apart, never in the union");
        check(s.widths.at(4).calls == 1 && s.widths.at(4).u_sum == 2 && s.widths.at(0).calls == 1 &&
              s.widths.at(0).u_sum == 0 && s.widths.at(2).calls == 1 && s.widths.count(6) == 1,
              "widths keyed by live rows");
        const auto& v3 = s.visits.at({3, 1, "verify", "grouped"});
        check(v3.sums.calls == 2 && v3.sums.rows == 4 && v3.sums.u_sum == 2 && v3.union_bytes == 2000 &&
              v3.expert_bytes == 1000 && v3.format == "nvfp4", "visit 3: live union and its bytes (empty call adds 0)");
        const auto& v4 = s.visits.at({4, 1, "verify", "grouped"});
        check(v4.sums.calls == 1 && v4.sums.u_sum == 6 && v4.union_bytes == 6000, "visit 4: all six rows live");
        const auto& p = s.visits.at({3, 1, "verify", "packed"});
        check(p.sums.calls == 1 && p.sums.rows == 2 && p.sums.u_sum == 2, "route state is part of the key");
        check(s.union_bytes == 2000 + 6000 + 2000 && s.other_visits.sums.calls == 0, "total union bytes");
        const auto js = tap.receipt();
        check(js.find("\"padding_rows\":8,\"union_bytes\":10000,\"visits\":[{\"visit\":3,\"image\":1,\"phase\":\"verify\","
                      "\"route\":\"grouped\",\"format\":\"nvfp4\",\"expert_bytes\":1000,\"calls\":2,\"rows\":4,") !=
                  std::string::npos, "receipt publishes the union per visit with format and route state");
        // An unkeyed view only removes padding (no visit rows).
        RouteTap plain(c);
        RouteCallView live_only;
        live_only.live_rows = 1;
        {
            const RouteViewScope scope(live_only);
            plain.on_call(0, 6, 2, ids.data(), w.data());
        }
        check(plain.stats().visits.empty() && plain.stats().layers.at(0).u_sum == 2 && plain.stats().padding_rows == 5,
              "unkeyed view: live rows only, no visit table");
        // OFF: an inactive tap with a view in scope counts nothing.
        RouteTap off{RouteTapConfig{}};
        {
            const RouteViewScope scope(view);
            check(!off.on_call(0, 6, 2, ids.data(), w.data()), "inactive tap: nothing");
        }
        check(off.stats().layers.empty() && !off.stats().viewed, "inactive tap keeps no stats");
        // Record / replay / null always see every row (the view is statistics only); not stats only.
        RouteTapConfig rec;
        rec.stats_on = true;
        rec.null_on = true;
        check(!rec.stats_only(), "null + stats is not stats only");
    }
    {  // Format-exact expert bytes (the union receipt prices a visit with them).
        namespace ms = strix::weight::microscaled;
        ms::PackedMatrix m;
        m.rows = 4;
        m.columns = 32;
        check(ms::packed_matrix_bytes(ms::MatrixFormat::nvfp4, m) == 4U * (16U + 2U), "nvfp4 bytes: codes + E4M3 scales / 16");
        check(ms::packed_matrix_bytes(ms::MatrixFormat::mxfp8, m) == 4U * (32U + 1U), "mxfp8 bytes: codes + E8M0 scales / 32");
        check(ms::packed_matrix_bytes(ms::MatrixFormat::affine4, m) == 4U * (16U + 2U + 2U), "affine4 bytes: + row multiplier");
        check(ms::packed_matrix_bytes(ms::MatrixFormat::nvfp4, ms::PackedMatrix{}) == 0U, "empty matrix: 0 bytes");
        check(std::string(ms::matrix_format_name(ms::MatrixFormat::sp3)) == "sp3", "format name");
    }
    {
        RouteTapConfig c = strix::moe::route_tap_config_from_env();
        check(!c.stats_on && !c.active(), "env off: stats off and tap inactive");
    }
    {  // Sequence segments: one process with two sequences == two processes with one sequence each (files, receipts,
       // replayed routes, null nudges and flips), so a gate can run a prompt list in one load.
        struct Call { std::uint32_t layer, rows; std::vector<std::uint32_t> ids; std::vector<float> w; };
        const std::vector<std::vector<Call>> seqs = {
            {{0, 2, {3, 7, 1, 2}, {0.75F, 0.25F, 0.5F, 0.5F}}, {1, 1, {9, 4}, {0.6F, 0.4F}}},
            {{0, 1, {5, 6}, {0.3F, 0.7F}}, {1, 2, {1, 2, 3, 4}, {0.1F, 0.9F, 0.2F, 0.8F}}}};
        const auto pattern = temp_file("seq-{seq}.rte");
        const std::string resolved[2] = {temp_file("seq-0.rte"), temp_file("seq-1.rte")};
        const auto bytes = [](const std::string& p) {
            std::ifstream f(p, std::ios::binary);
            return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        };
        // Each arm returns the receipts and every call's routes as the experts would read them.
        struct Arm { std::vector<std::string> receipts; std::vector<std::uint32_t> ids; std::vector<float> w; };
        const auto feed = [&](RouteTap& tap, const std::vector<Call>& calls, bool own, Arm& arm) {
            for (const auto& call : calls) {
                auto ids = call.ids;
                auto w = call.w;
                if (own) { std::swap(ids[0], ids[1]); ids[ids.size() - 1] += 10; w[0] += 0.01F; }  // the arm's own routes
                tap.on_call(call.layer, call.rows, 2, ids.data(), w.data());
                arm.ids.insert(arm.ids.end(), ids.begin(), ids.end());
                arm.w.insert(arm.w.end(), w.begin(), w.end());
            }
        };
        const auto one_process = [&](RouteTapConfig c, bool own) {
            Arm arm;
            RouteTap tap(c);
            check(tap.segmented(), "a {seq} path is segmented");
            tap.sequence(0, [&](const std::string& r) { arm.receipts.push_back(r); });  // the current sequence: no-op
            check(arm.receipts.empty(), "sequence(current) prints nothing");
            for (std::uint64_t s = 0; s < seqs.size(); ++s) {
                tap.sequence(s, [&](const std::string& r) { arm.receipts.push_back(r); });
                feed(tap, seqs[s], own, arm);
            }
            arm.receipts.push_back(tap.receipt());
            return arm;
        };
        const auto per_process = [&](RouteTapConfig c, bool own) {
            Arm arm;
            for (std::size_t s = 0; s < seqs.size(); ++s) {
                RouteTapConfig one = c;
                if (!one.out_path.empty()) one.out_path = resolved[s];
                if (!one.in_path.empty()) one.in_path = resolved[s];
                RouteTap tap(one);
                check(!tap.segmented(), "a written-out path is not segmented");
                feed(tap, seqs[s], own, arm);
                arm.receipts.push_back(tap.receipt());
            }
            return arm;
        };
        RouteTapConfig rec;
        rec.out_path = pattern;
        rec.stats_on = true;
        const Arm a = one_process(rec, false);
        const std::string fa[2] = {bytes(resolved[0]), bytes(resolved[1])};
        const Arm b = per_process(rec, false);
        check(fa[0] == bytes(resolved[0]) && fa[1] == bytes(resolved[1]) && !fa[0].empty() && fa[0] != fa[1],
              "segmented record files == one process per sequence");
        check(a.receipts == b.receipts && a.receipts.size() == 2, "segmented record receipts == one process per sequence");
        check(a.receipts[1].find("\"records\":2") != std::string::npos && a.receipts[1].find("seq-1.rte") != std::string::npos,
              "segment 1 counts its own records under its own path");
        RouteTapConfig rep;
        rep.in_path = pattern;
        rep.null_on = true;
        rep.null_layer = 0;
        rep.null_seed = 5;
        const Arm ra = one_process(rep, true);
        const Arm rb = per_process(rep, true);
        check(ra.ids == rb.ids && ra.w == rb.w, "segmented replay + null routes == one process per sequence");
        check(ra.receipts == rb.receipts, "segmented replay receipts (flips, nudges, complete) == one process per sequence");
        check(ra.receipts[0].find("\"complete\":true") != std::string::npos &&
              ra.receipts[0].find("\"nudged\":4") != std::string::npos, "segment 0 replay complete, its own null count");
        RouteTapConfig flat;
        flat.out_path = temp_file("flat.rte");
        {
            RouteTap tap(flat);
            int sunk = 0;
            Arm sink_arm;
            check(!tap.segmented(), "a plain path is not segmented");
            feed(tap, seqs[0], false, sink_arm);
            tap.sequence(1, [&](const std::string&) { ++sunk; });
            feed(tap, seqs[1], false, sink_arm);
            check(sunk == 0 && tap.receipt().find("\"records\":4") != std::string::npos,
                  "without {seq} sequence() changes nothing: one file, one receipt");
            RouteTap off{RouteTapConfig{}};
            off.sequence(3, [&](const std::string&) { ++sunk; });
            check(sunk == 0 && !off.active(), "an inactive tap ignores sequence()");
        }
        for (const auto& p : resolved) std::filesystem::remove(p);
        std::filesystem::remove(flat.out_path);
    }
    // Route / mass histogram (STRIX_MOE_ROUTE_HIST): per (layer, expert) rows, sum of weights and of their squares,
    // never changing a route; the live histogram equals the one read back from the recorded file.
    {
        RouteTapConfig c;
        c.out_path = temp_file("hist.rte");
        c.hist_path = temp_file("hist.json");
        check(!c.stats_only(), "a histogram reads the weights (not ids only)");
        std::vector<std::uint32_t> h0 = {3, 7, 3, 2}, h1 = {9, 3};
        std::vector<float> g0 = {0.75F, 0.25F, 0.5F, 0.5F}, g1 = {0.6F, 0.4F};
        const auto i0 = h0, i1 = h1;
        const auto v0 = g0, v1 = g1;
        strix::moe::RouteHistogram live;
        {
            RouteTap tap(c);
            check(!tap.on_call(0, 2, 2, h0.data(), g0.data()), "a histogram does not change the routes");
            check(!tap.on_call(1, 1, 2, h1.data(), g1.data()), "a histogram does not change the routes (2)");
            check(h0 == i0 && h1 == i1 && g0 == v0 && g1 == v1, "ids and weights untouched");
            live = tap.histogram();
            check(tap.receipt().find("\"hist\":{\"path\":") != std::string::npos && tap.receipt().find("\"cells\":5}") != std::string::npos,
                  "receipt names the histogram and its cells");
            tap.write_histogram();
        }
        const auto cell = [&](std::uint32_t l, std::uint32_t e) { return live.cells.at({l, e}); };
        check(live.calls == 2 && live.rows == 3 && live.cells.size() == 5, "histogram totals");
        check(cell(0, 3).rows == 2 && cell(0, 3).mass == 1.25 && cell(0, 3).mass2 == 0.8125, "layer 0 expert 3: two rows, mass 1.25");
        check(cell(0, 7).rows == 1 && cell(0, 2).rows == 1 && cell(1, 9).rows == 1 && cell(1, 3).rows == 1, "one row per other cell");
        check(strix::moe::RouteTap::histogram_of_file(c.out_path) == live, "offline histogram of the record == live histogram");
        std::ifstream f(c.hist_path);
        std::string text;
        std::getline(f, text);
        check(text == live.json() && text.rfind("{\"format\":\"strix-route-hist/v1\",\"calls\":2,\"rows\":3,\"cells\":[[0,2,1,", 0) == 0,
              "the written histogram is the JSON, in (layer, expert) order");
        std::filesystem::remove(c.out_path);
        std::filesystem::remove(c.hist_path);
    }
    if (failures) return 1;
    std::printf("moe_route_file_tests: all passed\n");
    return 0;
}
