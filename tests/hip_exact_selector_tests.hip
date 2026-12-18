#include <hip/hip_runtime.h>
#include "strix/spec/dflash/block_proposal.hpp"
#include <iostream>

using namespace strix;
using namespace strix::spec;
using namespace strix::spec::dflash;

constexpr unsigned draws = 131072;

__global__ void paths(ExactSelectorRow* replies, double temperature) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned ids[] = {1, 0, 0, 1};
    const float edges[] = {1, 0, 0, 0, 0, -1000, -1000, 0};
    auto* out = replies + 2 * i;
    if (!sample_selector_path(edges, ids, 2, 2, 2, temperature,
                              speculation_rng_detail::identity_key({i}), 17, out))
        out->count = 0;
}

__global__ void full_support(ExactSelectorRow* out) {
    unsigned ids[16];
    float logits[16]{};
    for (unsigned j = 0; j < 16; ++j) ids[j] = 15 - j;
    if (!sample_selector_path(logits, ids, 1, 16, 16, 1, 0, 0, out)) out->count = 0;
}

void check(bool ok) {
    if (!ok) throw std::runtime_error("exact selector gate failed");
}

struct SelectorFixture {
    std::span<const ExactSelectorRow> rows;
    ExactBlockWindow planner;
    unsigned max_depth() const { return 2; }
    bool commit_through(std::uint64_t) { return true; }
    std::string closed() const { return {}; }
    void restart(unsigned, std::uint64_t) {}
    void accept(std::span<const unsigned>) {}
    BlockProposal draft_exact(unsigned count, std::uint64_t first) {
        return planner.plan(rows.first(count), first, 1, 0);
    }
    void round(const BlockCycle& cycle, double) {
        planner.observe(cycle.verified, cycle.accepted);
    }
};

int main() {
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || !devices) return 77;
    std::vector<ExactSelectorRow> rows(2 * draws);
    ExactSelectorRow* device = nullptr;
    const auto bytes = rows.size() * sizeof(rows.front());
    check(hipMalloc(&device, bytes) == hipSuccess);
    constexpr auto den = ExactDistribution::denominator;
    const ExactDistribution p({{0, 3 * den / 4}, {1, den / 4}});
    const ExactDistribution target[] = {p, p, p};
    for (double temperature : {0.6, 1.0}) {
        paths<<<draws / 128, 128>>>(device, temperature);
        check(hipGetLastError() == hipSuccess);
        check(hipMemcpy(rows.data(), device, bytes, hipMemcpyDeviceToHost) == hipSuccess);
        unsigned hits = 0, plain = 0;
        ExactBlockWindow planner(temperature);
        for (unsigned i = 0; i < draws; ++i) {
            const auto pair = std::span(rows).subspan(2 * i, 2);
            const auto proposal = planner.plan(pair, 17, 1, 0);
            check(proposal.tokens.size() == 2 && proposal.tokens[1] == 1 - proposal.tokens[0]);
            ExactCounter counter(SpeculationRngIdentity{i});
            check(counter(17, SpeculationRandomDrawClass::draft_proposal, proposal.q[0].support(), den)
                  == proposal.tokens[0]);
            const auto emitted = verify_round_exact(proposal.proposal(), target, p, 17, counter);
            hits += emitted.front();
            plain += counter(17, SpeculationRandomDrawClass::serial_target, p.support(), den);
        }
        const auto chi = [](double n) {
            const double delta = n - draws / 4.0;
            return delta * delta / (draws * 0.1875);
        };
        std::cout << temperature << " rejection chi2 " << chi(hits) << " plain chi2 " << chi(plain) << '\n';
        check(chi(hits) < 20 && chi(plain) < 20);
        BlockProposalController controller(SelectorFixture{rows, ExactBlockWindow(temperature)});
        BlockProposal exported;
        controller.propose(1, 16, 2, exported);
        check(exported.q.size() == 2 && exported.tokens[0] == rows[0].token);
        const double prior = exported.acceptance[0];
        const unsigned miss[] = {1 - exported.tokens[0]};
        controller.committed({1, 16, miss, 2, 0, true});
        controller.propose(miss[0], 17, 1, exported);
        check(exported.q.size() == 1 && exported.acceptance[0] < prior);
        planner.observe(2, 0);
        check(planner.plan(std::span(rows).first(2), 17, 1, 2).tokens.empty());
    }
    full_support<<<1, 1>>>(device);
    check(hipGetLastError() == hipSuccess);
    check(hipMemcpy(rows.data(), device, sizeof(rows.front()), hipMemcpyDeviceToHost) == hipSuccess);
    const auto full = rows.front().law();
    for (unsigned i = 0; i < 16; ++i) check(full.mass(i) == den / 16);
    ExactSelectorRow greedy[] = {{{{7, den}}, 1, 7}, {{{2, den}}, 1, 2}};
    ExactBlockWindow zero(0);
    const auto greedy_block = zero.plan(greedy, 17, 1, 0);
    const ExactDistribution point[] = {ExactDistribution(7), ExactDistribution(3), ExactDistribution(5)};
    check(verify_round_exact(greedy_block.proposal(), point, point[2], 17, ExactCounter({42})) ==
          std::vector<unsigned>({7, 3}));
    check(hipFree(device) == hipSuccess);
}
