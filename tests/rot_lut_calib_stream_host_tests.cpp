// Host tests: strix/weight/host_rot_lut_calib.hpp routed-bank moments in bounded memory (expert windows, packed
// moments, stream_routed_bank, the budget arithmetic) and the dispatched element-wise kernel (bit-identical to the plain
// loop at every length and alignment).
#include "strix/weight/host_rot_lut_calib.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

namespace calib = strix::weight::rot_lut::calib;

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}
template <class F> bool throws(const F& f) {
    try {
        f();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}
bool same_bits(const std::vector<double>& a, const std::vector<double>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
}

// The 256-expert, K = 2048 bank under a 1 GiB budget, by arithmetic only (nothing of that size is allocated).
constexpr std::uint64_t kGiB = 1ULL << 30;
constexpr auto kBig = calib::plan_bank_window(256U, 2048U, kGiB);
static_assert(calib::packed_moment_bytes(2048U) == 16785408ULL, "K(K+1)/2 doubles");
static_assert(calib::whole_bank_bytes(256U, 2048U) == 257ULL * 33554432ULL, "the previous layout: 257 full matrices");
static_assert(calib::whole_bank_bytes(256U, 2048U) > 8ULL * kGiB, "previous layout > 8 GiB");
// The inverse factor of the consumer is reserved: three more K x K doubles and a few rows (one thread).
static_assert(calib::inverse_factor_bytes(2048U) == (3ULL * 2048U * 2048U + 2ULL * 2048U) * 8U, "3 K^2 + 2 K doubles");
static_assert(calib::inverse_factor_bytes(2048U, 8U) == calib::inverse_factor_bytes(2048U) + 7ULL * 2048U * 8U, "one row per thread");
static_assert(calib::bank_fixed_bytes(2048U) == 151052288ULL, "pool + shrunk matrix + row + inverse factor");
static_assert(kBig.window == 54U && kBig.passes == 5U, "54 experts per pass, 5 passes");
static_assert(kBig.peak_bytes == 1057464320ULL && kBig.peak_bytes <= kGiB, "peak within the budget");
static_assert(calib::plan_bank_window(256U, 2048U, kGiB, 16U).window == 54U, "16 factor threads still fit 54");
static_assert(calib::plan_bank_window(256U, 2048U, calib::min_bank_budget(2048U) - 1U).window == 0U, "one byte short");
static_assert(calib::plan_bank_window(256U, 2048U, calib::min_bank_budget(2048U)).window == 1U, "exact fit: one expert");
static_assert(calib::plan_bank_window(4U, 256U, 1ULL << 40).window == 4U && calib::plan_bank_window(4U, 256U, 1ULL << 40).passes == 1U,
              "a large budget takes the whole bank in one pass");

struct Stream {
    std::size_t k = 0, rows = 0;
    std::vector<float> x;
    struct Route {
        std::size_t row, expert;
        double gate;
    };
    std::vector<Route> routes;  // ascending row, as a router would emit them
};

// Correlated rows; expert e < 3 gets most rows (two experts per row), expert 3 a handful, experts 4 and up none.
Stream make_stream(std::size_t k, std::size_t rows, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0F, 1.0F);
    std::uniform_real_distribution<double> gate(0.05, 0.9);
    Stream s;
    s.k = k;
    s.rows = rows;
    s.x.resize(rows * k);
    std::vector<float> mix(8U * k);
    for (auto& v : mix) v = nd(rng);
    for (std::size_t r = 0; r < rows; ++r) {
        float z[8];
        for (auto& v : z) v = nd(rng);
        for (std::size_t j = 0; j < k; ++j) {
            float v = 0.3F * nd(rng);
            for (std::size_t c = 0; c < 8U; ++c) v += z[c] * mix[c * k + j];
            s.x[r * k + j] = (r % 17U == 3U && j % 5U == 0U) ? 0.0F : v;  // exact zeros exercise the skip path
        }
        s.routes.push_back({r, r % 3U, gate(rng)});
        s.routes.push_back({r, (r + 1U) % 3U, gate(rng)});
        if (r % 50U == 7U) s.routes.push_back({r, 3U, gate(rng)});
    }
    return s;
}

void replay(const Stream& s, calib::BankRowSink& sink) {
    std::size_t at = 0;
    for (std::size_t r = 0; r < s.rows; ++r) {
        sink.pooled(s.x.data() + r * s.k);
        for (; at < s.routes.size() && s.routes[at].row == r; ++at) sink.routed(s.routes[at].expert, s.routes[at].gate, s.x.data() + r * s.k);
    }
}

void windows_and_streaming() {
    constexpr std::size_t k = 256, experts = 7;
    const Stream s = make_stream(k, 360U, 7U);
    const double tau = calib::cone_tau(k);

    calib::RoutedConeMoments whole(experts, k);
    calib::BankRowSink whole_sink(whole);
    replay(s, whole_sink);
    check(whole.window_first() == 0U && whole.window_count() == experts, "default window is the whole bank");

    // A budget for the pool plus two experts: 4 passes of 2, 2, 2, 1.
    const std::uint64_t budget = calib::min_bank_budget(k) + calib::packed_moment_bytes(k);
    const auto plan = calib::plan_bank_window(experts, k, budget);
    check(plan.window == 2U && plan.passes == 4U && plan.peak_bytes == budget, "plan of a two-expert window");
    std::size_t replays = 0, next = 0;
    bool ascending = true, identical = true;
    const auto stats = calib::stream_routed_bank(
        experts, k, budget, [&](calib::BankRowSink& sink) { ++replays; replay(s, sink); },
        [&](std::size_t e, std::vector<double>&& h) {
            ascending = ascending && e == next;
            ++next;
            identical = identical && same_bits(h, whole.shrunk(e, tau, calib::kDefaultDamp));
        },
        tau);
    check(next == experts && ascending, "consume called once per expert in ascending order");
    check(identical, "streamed shrunk moments are bit-identical to the all-at-once object, window 2");
    check(stats.passes == 4U && stats.window == 2U && stats.peak_bytes == plan.peak_bytes && replays == 4U, "stats and replay count");
    check(stats.replay_rows == s.rows + s.routes.size() && stats.replay_checksum != 0U, "every pass pushed the whole stream");

    // A replay that is not the same stream on a later pass is refused before its experts are consumed: one row fewer,
    // and the same count with one gate changed.
    for (const int change : {0, 1}) {
        std::size_t pass = 0, consumed = 0;
        const bool refused = throws([&] {
            (void)calib::stream_routed_bank(
                experts, k, budget,
                [&](calib::BankRowSink& sink) {
                    if (pass++ != 2U) return replay(s, sink);
                    Stream t = s;
                    if (change == 0) {
                        t.rows -= 1U;
                        while (!t.routes.empty() && t.routes.back().row >= t.rows) t.routes.pop_back();
                    } else {
                        t.routes[3].gate *= 0.5;
                    }
                    replay(t, sink);
                },
                [&](std::size_t, std::vector<double>&&) { ++consumed; }, tau);
        });
        check(refused && consumed == 4U, change == 0 ? "a shorter replay is refused" : "a replay with a changed gate is refused");
    }

    // The smallest legal budget: one expert per pass, still the same bits; and an oversized budget: one pass.
    identical = true;
    next = 0;
    replays = 0;
    const auto tight = calib::stream_routed_bank(
        experts, k, calib::min_bank_budget(k), [&](calib::BankRowSink& sink) { ++replays; replay(s, sink); },
        [&](std::size_t e, std::vector<double>&& h) { identical = identical && e == next++ && same_bits(h, whole.shrunk(e, tau)); }, tau);
    check(identical && tight.window == 1U && tight.passes == experts && replays == experts, "window 1: identical, 7 passes");
    replays = 0;
    const auto roomy = calib::stream_routed_bank(
        experts, k, 1ULL << 40, [&](calib::BankRowSink& sink) { ++replays; replay(s, sink); },
        [&](std::size_t e, std::vector<double>&& h) { identical = identical && same_bits(h, whole.shrunk(e, tau)); }, tau);
    check(identical && roomy.window == experts && roomy.passes == 1U && replays == 1U, "oversized budget: one pass");

    // Unseen experts take the pooled moments: the same bits as a bank that never routed anything.
    calib::RoutedConeMoments pool_only(1U, k);
    for (std::size_t r = 0; r < s.rows; ++r) pool_only.add_pooled(s.x.data() + r * s.k);
    const auto pool = pool_only.shrunk(0U, tau);
    check(same_bits(whole.shrunk(5U, tau), pool) && whole.rows(5U) == 0U, "unseen expert equals the pool (all-at-once)");
    std::vector<std::vector<double>> got(experts);
    (void)calib::stream_routed_bank(
        experts, k, budget, [&](calib::BankRowSink& sink) { replay(s, sink); },
        [&](std::size_t e, std::vector<double>&& h) { got[e] = std::move(h); }, tau);
    check(same_bits(got[4], pool) && same_bits(got[5], pool) && same_bits(got[6], pool), "unseen experts equal the pool (streamed)");
    check(!same_bits(got[0], pool) && !same_bits(got[3], pool), "seen experts differ from the pool");

    // Too small a budget, and bad shapes.
    const auto noop_replay = [](calib::BankRowSink&) {};
    const auto noop_consume = [](std::size_t, std::vector<double>&&) {};
    check(throws([&] { (void)calib::stream_routed_bank(experts, k, calib::min_bank_budget(k) - 1U, noop_replay, noop_consume, tau); }),
          "a budget below pool + one expert is refused");
    check(throws([&] { (void)calib::stream_routed_bank(experts, k, 0U, noop_replay, noop_consume, tau); }), "a zero budget is refused");
    check(throws([&] { (void)calib::stream_routed_bank(0U, k, 1ULL << 30, noop_replay, noop_consume, tau); }), "an empty bank is refused");
    check(throws([&] { (void)calib::stream_routed_bank(experts, k, 1ULL << 30, noop_replay, noop_consume, tau); }),
          "an empty replay (no pooled rows) is refused by shrunk");
}

void window_semantics() {
    constexpr std::size_t k = 256, experts = 5;
    const Stream s = make_stream(k, 40U, 11U);
    calib::RoutedConeMoments b(experts, k, 1U, 2U);  // window = experts 1, 2
    calib::BankRowSink sink(b);
    replay(s, sink);
    check(b.window_first() == 1U && b.window_count() == 2U, "window bounds");
    check(b.rows(0U) == 0U && b.rows(3U) == 0U && b.rows(1U) > 0U && b.rows(2U) > 0U, "outside the window nothing is counted");
    check(throws([&] { (void)b.shrunk(0U, 1.0); }) && throws([&] { (void)b.shrunk(3U, 1.0); }), "shrunk outside the window throws");
    check(throws([&] { b.add_routed(experts, 0.5, s.x.data()); }), "an expert beyond the bank throws");
    check(b.pooled_rows() == s.rows && !b.pooled_sealed(), "pool counted once, not sealed in the first window");
    const auto before = b.shrunk(1U, 1.0);
    b.release(1U);
    check(throws([&] { (void)b.shrunk(1U, 1.0); }) && throws([&] { b.release(0U); }), "released / outside expert is refused");
    b.set_window(3U, 2U);
    check(b.pooled_sealed() && b.rows(1U) == 0U && b.rows(3U) == 0U, "a new window seals the pool and starts empty");
    replay(s, sink);
    check(b.pooled_rows() == s.rows, "a replay after sealing does not count the pool again");
    check(b.rows(3U) > 0U && b.rows(4U) == 0U, "routed rows counted in the new window");
    check(throws([&] { b.set_window(4U, 2U); }) && throws([&] { b.set_window(0U, 0U); }), "bad windows are refused");
    // The pooled moments survive the window change: expert 1 again, in a second object, matches the first window's result.
    calib::RoutedConeMoments c(experts, k);
    calib::BankRowSink csink(c);
    replay(s, csink);
    check(same_bits(before, c.shrunk(1U, 1.0)), "windowed and whole-bank shrunk agree");
}

void packed_accumulation() {
    constexpr std::size_t k = 64;
    const Stream s = make_stream(k, 12U, 3U);
    std::vector<double> full, packed, plain(k * k, 0.0);
    for (std::size_t r = 0; r < s.rows; ++r) {
        const float* x = s.x.data() + r * k;
        const double w = 0.25 + 0.01 * static_cast<double>(r);
        calib::accumulate_weighted(x, k, w, full);
        calib::accumulate_weighted_packed(x, k, w, packed);
        for (std::size_t i = 0; i < k; ++i) {
            const double a = w * static_cast<double>(x[i]);
            if (a == 0.0) continue;
            for (std::size_t j = 0; j <= i; ++j) plain[i * k + j] += a * static_cast<double>(x[j]);
        }
    }
    bool ok = packed.size() == k * (k + 1U) / 2U && same_bits(full, plain);
    for (std::size_t i = 0; i < k; ++i)
        for (std::size_t j = 0; j <= i; ++j) ok = ok && std::memcmp(&packed[i * (i + 1U) / 2U + j], &plain[i * k + j], sizeof(double)) == 0;
    check(ok, "full and packed accumulation equal the plain loop bit for bit");
}

void kernel() {
    std::mt19937 rng(99U);
    std::uniform_real_distribution<double> ud(-3.0, 3.0);
    constexpr std::size_t kMax = 520, kPad = 8;
    const std::size_t lengths[] = {0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 513};
    bool ok = true;
    for (const std::size_t n : lengths)
        for (std::size_t ox = 0; ox < 4U; ++ox)
            for (std::size_t oy = 0; oy < 4U; ++oy) {
                std::vector<double> x(kMax + kPad), y(kMax + kPad), want;
                for (auto& v : x) v = ud(rng);
                for (auto& v : y) v = ud(rng);
                if (n > 3U) {
                    x[ox + 1U] = 0.0;
                    y[oy + 2U] = std::numeric_limits<double>::denorm_min();
                    x[ox + 3U] = 1e300;  // overflows to inf against a large multiplier
                }
                want = y;
                const double a = (n % 2U == 0U) ? 0.7310585786300049 : -1e10;
                for (std::size_t j = 0; j < n; ++j) want[oy + j] += a * x[ox + j];
                calib::detail::axpy(a, x.data() + ox, y.data() + oy, n);
                ok = ok && std::memcmp(want.data(), y.data(), y.size() * sizeof(double)) == 0;  // incl. untouched neighbours
            }
    check(ok, "dispatched axpy equals the plain loop bit for bit (lengths, alignments, zeros, denormals, overflow)");
}

void packed_f32_shrink_and_kish_accessors() {
    constexpr std::size_t k = 64, experts = 3;
    const Stream s = make_stream(k, 48U, 19U);
    calib::RoutedConeMoments bank(experts, k);
    for (std::size_t r = 0; r < s.rows; ++r) {
        const float* x = s.x.data() + r * k;
        bank.add_pooled(x);
        // Expert 0 gets heavily skewed gates so Kish n_eff << rows.
        const double g0 = (r == 0U) ? 0.95 : 0.05;
        bank.add_routed(0U, g0, x);
        // Expert 1 gets uniform gates so Kish n_eff == rows.
        bank.add_routed(1U, 0.5, x);
    }
    check(bank.rows(0U) == s.rows && bank.effective_rows(0U) < 2.0 && bank.effective_rows(0U) > 1.0,
          "skewed gates yield Kish n_eff << rows");
    check(std::abs(bank.effective_rows(1U) - static_cast<double>(s.rows)) < 1e-12, "uniform gates yield Kish n_eff == rows");
    check(bank.sum_w(0U) > 0.0 && bank.sum_w2(0U) > 0.0 &&
              std::abs((bank.sum_w(0U) * bank.sum_w(0U)) / bank.sum_w2(0U) - bank.effective_rows(0U)) < 1e-12,
          "sum_w and sum_w2 accessors match effective_rows");

    const std::size_t packed_len = k * (k + 1U) / 2U;
    std::vector<float> own_f32(packed_len), pool_f32(packed_len);
    std::vector<double> own_full(k * k, 0.0), pool_full(k * k, 0.0);
    const auto raw0 = bank.raw_packed(0U);
    const auto pool = bank.pooled_packed();
    check(raw0.size() == packed_len && pool.size() == packed_len, "packed spans have K*(K+1)/2 entries");
    for (std::size_t i = 0; i < k; ++i) {
        const std::size_t base = i * (i + 1U) / 2U;
        for (std::size_t j = 0; j <= i; ++j) {
            own_f32[base + j] = static_cast<float>(raw0[base + j]);
            pool_f32[base + j] = static_cast<float>(pool[base + j]);
            own_full[i * k + j] = static_cast<double>(own_f32[base + j]);
            pool_full[i * k + j] = static_cast<double>(pool_f32[base + j]);
        }
    }
    const double tau = calib::cone_tau(k);
    for (const auto target : {calib::ConeTarget::pooled, calib::ConeTarget::own_diagonal}) {
        const auto h_packed = calib::shrink_cone_moments_packed(own_f32, bank.effective_rows(0U), pool_f32, k, tau,
                                                                calib::kDefaultDamp, target);
        const auto h_full = calib::shrink_cone_moments_effective(own_full, bank.effective_rows(0U), pool_full, k, tau,
                                                                 calib::kDefaultDamp, target);
        const auto h_raw_rows = calib::shrink_cone_moments(own_full, bank.rows(0U), pool_full, k, tau, calib::kDefaultDamp, target);
        check(same_bits(h_packed, h_full), "shrink_cone_moments_packed == shrink_cone_moments_effective bit for bit");
        check(!same_bits(h_packed, h_raw_rows), "Kish n_eff shrinkage differs from raw-row shrinkage under skewed gates");
    }
}

}  // namespace

int main() {
    try {
        windows_and_streaming();
        window_semantics();
        packed_accumulation();
        kernel();
        packed_f32_shrink_and_kish_accessors();
    } catch (const std::exception& e) {
        std::printf("FAIL exception: %s\n", e.what());
        return 1;
    }
    std::printf("bank plan 256 x 2048 @ 1 GiB: window %zu, passes %zu, peak %llu B; previous layout %llu B; kernel: %s\n", kBig.window,
                kBig.passes, static_cast<unsigned long long>(kBig.peak_bytes),
                static_cast<unsigned long long>(calib::whole_bank_bytes(256U, 2048U)), calib::kernel_variant());
    if (failures != 0) return 1;
    std::printf("rot_lut_calib_stream_host_tests: all passed\n");
    return 0;
}
