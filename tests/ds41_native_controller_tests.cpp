#include "strix/deepseek41/dspark/ds41_dspark_driver.hpp"
#include "strix/ds41_landing.hpp"
#include <array>
#include <cmath>
#include <stdexcept>

int main() {
    using namespace strix::ds41::dspark;
    using strix::ds41::default_landing_readers;
    static_assert(default_landing_readers(0) == 4 && default_landing_readers(1) == 4 &&
                  default_landing_readers(3) == 12 && default_landing_readers(6) == 16);
    if (strix::ds41::read_location_count("dir1;;dir2;") != 3) throw std::runtime_error("stripe count");
    WindowController c;
    WindowController::Table table{};
    for (unsigned j = 0; j < block_size; ++j) {
        table.seen[j].fill(100);
        table.hits[j].fill(72);
    }
    c.set_table(table);
    c.skip_sweep();
    WindowController::Costs seed{};
    seed.verify = {0, .0148F, .0187F, .0266F, .0289F, .0332F, .0373F};
    seed.samples.fill(1);
    seed.draft = .0016F;
    c.set_costs(seed);
    Draft d{};
    if (!c.draft_next() || c.choose(d) < 3) throw std::runtime_error("warm window");
    c.observe_verify(5, .192, true);
    const auto prices = c.hybrid_prices(d, 1);
    if (c.costs().samples[5] != 1 || prices.seconds[4] != seed.verify[5] ||
        prices.neural_draft_seconds != seed.draft) throw std::runtime_error("capture or draft charge");
    c.observe_verify(1, .130);
    if (c.costs().samples[1] != 2 || c.verify_cost(1) < .037 || c.verify_cost(1) > .039)
        throw std::runtime_error("verify EWMA");
    std::array<double, 40> hits{};
    hits.fill(1. - 10. / 240.);
    c.observe_native_io(hits, 82000000, 0, 10000000);
    if (c.verify_cost(2) < .059 || !c.draft_next()) throw std::runtime_error("disk price");
    const auto rows = c.choose(d) + 1;
    if (rows < 2 || rows > 3) throw std::runtime_error("cold window");
    c.observe_native_io(hits, 0, 0, 0);
    if (c.verify_cost(2) != seed.verify[2]) throw std::runtime_error("stale disk price");

    // Context-aware verify cost bins: short and long contexts keep separate moving averages
    // and choose the higher-throughput window for each regime.
    if (WindowController::context_bin(0) != 0 || WindowController::context_bin(2047) != 0 ||
        WindowController::context_bin(2048) != 1 || WindowController::context_bin(8192) != 2 ||
        WindowController::context_bin(32768) != 3 || WindowController::context_bin(131072) != 4)
        throw std::runtime_error("context bin edges");

    WindowController ctx;
    ctx.set_table(table);
    ctx.skip_sweep();
    ctx.set_explore_every(0);
    WindowController::Costs base{};
    base.draft = 0.002F;
    ctx.set_costs(base);

    // Short context (bin 0): flat per-row cost -> wide window (k = 5) maximizes E[tokens]/time.
    constexpr std::uint64_t kShortCtx = 512;
    constexpr std::uint64_t kLongCtx = 32768;
    const std::array<double, 7> short_s{0.0, 0.020, 0.021, 0.022, 0.023, 0.024, 0.025};
    // Long context (bin 3): steep KV-cache per-row slope -> narrow window (k = 1) beats wide windows.
    const std::array<double, 7> long_s{0.0, 0.025, 0.042, 0.068, 0.098, 0.130, 0.165};
    ctx.set_context(kShortCtx);
    for (unsigned r = 1; r <= WindowController::max_rows; ++r) ctx.observe_verify(r, short_s[r]);
    // Unmeasured long-context bin falls back to bin 0 until observed.
    if (ctx.verify_samples(6, kLongCtx) != 0 || std::abs(ctx.verify_cost(6, kLongCtx) - short_s[6]) > 1e-6)
        throw std::runtime_error("unmeasured long-context fallback");

    // Observe long-context latencies explicitly without smearing short-context bin 0.
    for (unsigned r = 1; r <= WindowController::max_rows; ++r) ctx.observe_verify(r, long_s[r], false, kLongCtx);
    if (ctx.verify_samples(6, kShortCtx) != 1 || ctx.verify_samples(6, kLongCtx) != 1)
        throw std::runtime_error("context sample isolation");
    if (std::abs(ctx.verify_cost(6, kShortCtx) - short_s[6]) > 1e-6 ||
        std::abs(ctx.verify_cost(6, kLongCtx) - long_s[6]) > 1e-6)
        throw std::runtime_error("context latency separation");

    // Short context chooses a wide window; long context chooses a narrower, higher-throughput window.
    ctx.set_context(kShortCtx);
    const auto short_k = ctx.choose(d);
    ctx.set_context(kLongCtx);
    const auto long_k = ctx.choose(d);
    if (short_k < 4U) throw std::runtime_error("short context should pick wide window");
    if (long_k >= short_k || long_k > 2U) throw std::runtime_error("long context should pick narrow window");

    // Verify each chosen window achieves at least the throughput of the other regime's pick.
    std::array<double, block_size> surv{};
    for (unsigned j = 0; j < block_size; ++j) surv[j] = ctx.probability(j, d.confidence[j]);
    ctx.set_context(kShortCtx);
    if (ctx.window_rate(short_k, surv) <= ctx.window_rate(long_k, surv))
        throw std::runtime_error("short context rate ordering");
    ctx.set_context(kLongCtx);
    if (ctx.window_rate(long_k, surv) <= ctx.window_rate(short_k, surv))
        throw std::runtime_error("long context rate ordering");

    // set_costs resets context-bin observations cleanly.
    ctx.set_costs(seed);
    if (ctx.verify_samples(6, kLongCtx) != 0 || std::abs(ctx.verify_cost(6, kLongCtx) - seed.verify[6]) > 1e-6)
        throw std::runtime_error("set_costs resets context bins");
}
