#include "strix/deepseek41/dspark/ds41_dspark_driver.hpp"
#include "strix/ds41_landing.hpp"
#include <array>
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
}
