// Host tests of the cooperative import cut (strix/handoff_split.hpp): the chosen q is a checkpoint position below the
// import position, never predicts worse than the incumbent (q = 0), equals the exhaustive minimum, and reproduces the
// measured RTX PRO + node receipts of docs/models/qwen3.8/README.md within the stated calibration error.
#include "strix/handoff_split.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
int failures = 0;
#define CHECK(c)                                                                     \
    do {                                                                             \
        if (!(c)) {                                                                  \
            std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c);         \
            ++failures;                                                              \
        }                                                                            \
    } while (0)

using namespace strix::handoff;

// Qwen3.8 Flash-Next facts: ~30.3 KB per state row (7.7 GB at 253,952 positions, docs/rtx-state-import.md),
// ~116 MB fixed (GDN recurrent + conv state), 1 GbE measured 117.7 MB/s, identity chunks (the 70b93af3 receipt
// build). Local one-node curve: current main 8K 1,883 / 32K 1,851 tok/s.
SplitModel qwen_flash(std::uint64_t unit) {
    SplitModel m;
    m.local = {{8192, 1883.0}, {32768, 1851.0}};
    m.row_bytes = 30300.0;
    m.fixed_bytes = 116.0e6;
    m.goodput_MBps = 117.7;
    m.unit = unit;
    return m;
}

bool throws(const auto& f) {
    try { f(); } catch (const std::invalid_argument&) { return true; }
    return false;
}

void calibration() {
    const auto m = qwen_flash(4096);
    // Measured RTX PRO + 1 node TTFT: 8K 2.94 s, 32K 8.99 s. The byte model is within 6 % (pessimistic).
    const double r8 = split_remote_s(m, 8191, 0), r32 = split_remote_s(m, 32767, 0);
    CHECK(r8 > 2.94 && r8 < 2.94 * 1.06);
    CHECK(r32 > 8.99 && r32 < 8.99 * 1.06);
    std::printf("calibration: remote-only 8K %.2f s (measured 2.94), 32K %.2f s (measured 8.99)\n", r8, r32);
}

void qwen_prediction() {
    for (const std::uint64_t unit : {std::uint64_t{4096}, std::uint64_t{256}}) {
        for (const std::uint64_t p : {std::uint64_t{8191}, std::uint64_t{32767}}) {
            const auto plan = choose_split(qwen_flash(unit), p, false);
            CHECK(plan.kind == SplitKind::cooperative);
            CHECK(plan.local_rows % unit == 0 && plan.local_rows > 0 && plan.local_rows < p);
            CHECK(plan.predicted_s < 0.80 * plan.remote_only_s);  // >= 20 % below the incumbent at both lengths
            std::printf("unit %5llu P %5llu: q %5llu  T %.2f s (local %.2f, remote %.2f)  remote-only %.2f  local-only %.2f\n",
                        static_cast<unsigned long long>(unit), static_cast<unsigned long long>(p),
                        static_cast<unsigned long long>(plan.local_rows), plan.predicted_s, plan.local_s, plan.remote_s,
                        plan.remote_only_s, plan.local_only_s);
        }
    }
    const auto plan = choose_split(qwen_flash(4096), 32767, false);
    CHECK(plan.local_rows == 12288);
    // Short prompt: the node alone is faster than any import; a producer already asked must still choose q < P.
    const auto shortp = choose_split(qwen_flash(256), 1023, true);
    CHECK(shortp.kind == SplitKind::local_only && shortp.local_rows == 1023);
    const auto asked = choose_split(qwen_flash(256), 1023, false);
    CHECK(asked.kind != SplitKind::local_only && asked.local_rows < 1023);
}

void edges() {
    auto m = qwen_flash(4096);
    m.local.clear();  // no local curve: the incumbent, whatever the length
    auto plan = choose_split(m, 32767, true);
    CHECK(plan.kind == SplitKind::remote_only && plan.local_rows == 0 && plan.local_only_s == 0.0);
    // Producer compute-bound (slower than the link): cutting rows off the wire cannot help, q stays 0.
    m = qwen_flash(4096);
    m.rate_remote_tok_s = 1000.0;
    plan = choose_split(m, 32767, false);
    CHECK(plan.kind == SplitKind::remote_only);
    // Prompt shorter than one unit: no cooperative candidate exists.
    plan = choose_split(qwen_flash(4096), 4000, false);
    CHECK(plan.kind == SplitKind::remote_only);
    // Codec ratio shortens the wire, so the cut moves toward the producer.
    auto c = qwen_flash(256);
    c.ratio_rows = 1.468;
    c.ratio_fixed = 1.171;
    CHECK(choose_split(c, 32767, false).local_rows < choose_split(qwen_flash(256), 32767, false).local_rows);
    // Invalid models refuse.
    m = qwen_flash(0);
    CHECK(throws([&] { (void)choose_split(m, 10, false); }));
    m = qwen_flash(8);
    m.goodput_MBps = 0.0;
    CHECK(throws([&] { (void)choose_split(m, 10, false); }));
    m = qwen_flash(8);
    m.ratio_rows = 0.5;
    CHECK(throws([&] { (void)choose_split(m, 10, false); }));
    CHECK(throws([&] { (void)choose_split(qwen_flash(8), 0, false); }));
    const double inf = std::numeric_limits<double>::infinity();
    for (double SplitModel::* field : {&SplitModel::goodput_MBps, &SplitModel::row_bytes, &SplitModel::fixed_bytes,
                                      &SplitModel::ratio_rows, &SplitModel::ratio_fixed, &SplitModel::remote_fixed_s,
                                      &SplitModel::rate_remote_tok_s}) {
        m = qwen_flash(8);
        m.*field = inf;
        CHECK(throws([&] { (void)choose_split(m, 10, false); }));
    }
    m = qwen_flash(8);
    m.local.front().tok_s = inf;
    CHECK(throws([&] { (void)choose_split(m, 10, false); }));
    // The second checkpoint would wrap to zero without a subtraction-based termination guard.
    const auto max_rows = std::numeric_limits<std::uint64_t>::max();
    m = qwen_flash(max_rows / 2 + 1);
    plan = choose_split(m, max_rows, false);
    CHECK(plan.local_rows == 0 || plan.local_rows == m.unit);
    CHECK(plan.predicted_s <= plan.remote_only_s);
}

// The chosen T equals the exhaustive minimum over every admissible cut, for random models.
void exhaustive() {
    std::uint64_t s = 0x9e3779b97f4a7c15ULL;
    auto rnd = [&] { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; };
    for (int it = 0; it < 400; ++it) {
        SplitModel m;
        m.local = {{512 + rnd() % 512, 200.0 + static_cast<double>(rnd() % 3000)},
                   {4096 + rnd() % 4096, 200.0 + static_cast<double>(rnd() % 3000)},
                   {65536, 200.0 + static_cast<double>(rnd() % 3000)}};
        m.row_bytes = static_cast<double>(rnd() % 200000);
        m.fixed_bytes = static_cast<double>(rnd() % 400000000);
        m.goodput_MBps = 50.0 + static_cast<double>(rnd() % 5000);
        m.ratio_rows = 1.0 + static_cast<double>(rnd() % 100) / 100.0;
        m.remote_fixed_s = static_cast<double>(rnd() % 100) / 100.0;
        m.rate_remote_tok_s = (rnd() & 1) ? 0.0 : 500.0 + static_cast<double>(rnd() % 20000);
        m.unit = 1 + rnd() % 2048;
        const std::uint64_t p = 1 + rnd() % 40000;
        const bool allow = (rnd() & 1) != 0;
        const auto plan = choose_split(m, p, allow);
        double best = split_remote_s(m, p, 0);
        for (std::uint64_t q = m.unit; q < p; q += m.unit) best = std::min(best, std::max(split_local_s(m, q), split_remote_s(m, p, q)));
        if (allow) best = std::min(best, split_local_s(m, p));
        CHECK(std::fabs(plan.predicted_s - best) <= 1e-12 * std::max(1.0, best));
        CHECK(plan.predicted_s <= plan.remote_only_s);
        CHECK(plan.kind == SplitKind::local_only ? plan.local_rows == p : plan.local_rows < p && plan.local_rows % m.unit == 0);
        CHECK(allow || plan.kind != SplitKind::local_only);
    }
}

void parse() {
    const auto v = parse_rate_points("8192:1883,32768:1851.5", "--coop-local-rate");
    CHECK(v.size() == 2 && v[0].rows == 8192 && v[1].tok_s == 1851.5);
    for (const char* bad : {"", "8192", "8192:", ":1", "8192:0", "8192:-1", "4096:1,2048:1", "1:1,", "x:1", "1:1x", "0:5", "-1:5", " -1:5", "+1:5", "1:inf", "1:nan"})
        CHECK(throws([&] { (void)parse_rate_points(bad, "--coop-local-rate"); }));
    CHECK(split_rate_at(v, 1000) == 1883.0 && split_rate_at(v, 1e6) == 1851.5);
    CHECK(std::fabs(split_rate_at(v, 16384) - (1883.0 + 1851.5) / 2) < 1e-9);  // log2 midpoint
}
}  // namespace

int main() {
    calibration();
    qwen_prediction();
    edges();
    exhaustive();
    parse();
    if (failures) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("strix-handoff-split-tests: PASS\n");
    return 0;
}
