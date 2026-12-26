#include "strix/moe/ready_subsets.hpp"
#include <atomic>
#include <cstring>

namespace {
void require(bool ok) {
    if (!ok) throw std::runtime_error("subset invariant failed");
}
using Stage = ts::SubsetStage;
constexpr auto gu = Stage::GU_READY, full = Stage::FULL_READY;

void generations() {
    ts::SubsetSlot slot(3);
    ts::SubsetLease a{}, b{};
    const auto read = [](std::uint64_t n) { return n; };
    auto g = slot.begin(3, 2);
    require(g && slot.load(g, gu, read));
    require(!slot.acquire(g+1, gu, a) && slot.acquire(g, gu, a));
    require(!slot.acquire(g, full, b) && !slot.acquire(g, gu, b));
    require(slot.load(g, full, read) && slot.acquire(g, full, b));
    require(slot.release(b) && !slot.retire(g) && slot.release(a) && slot.retire(g));
    auto next = slot.begin(3);
    require(next != g && !slot.load(g, full, read));
    require(slot.load(next, full, read));
    ts::SubsetLease hit{};
    require(slot.acquire(next, gu, hit) && !slot.release(a) && slot.release(hit));
    require(slot.acquire(next, full, hit) && !slot.release(b) && slot.release(hit) && slot.retire(next));
}

void reorder() {
    strix::moe::ReadySubsets runner;
    std::atomic<bool> later_done{false};
    const float values[] = {1.e20f, -1.e20f, 3.f, 4.f};
    float partials[4]{};
    bool activated[4]{};
    std::vector<unsigned> order;
    runner.run({0,1,2,3}, 3, 2, [&](unsigned, unsigned group, Stage stage, std::uint64_t n) {
        if (!group && stage == full) while (!later_done.load()) std::this_thread::yield();
        return n;
    }, [&](unsigned group, ts::SubsetLease lease) {
        if (lease.stage == gu) {
            require(!activated[group]);
            activated[group] = true;
        } else {
            require(activated[group]);
            partials[group] = values[group];
            order.push_back(group);
            if (group == 1) later_done = true;
        }
    }, [](unsigned) { return true; }, [] {});
    require(order.size() == 4 && order.front() == 1);
    float baseline = 0, reduced = 0;
    for (unsigned i = 0; i < 4; ++i) {
        baseline += values[i];
        reduced += partials[i];
    }
    require(!std::memcmp(&baseline, &reduced, sizeof(float)));
    unsigned launches = 0, hits = 0;
    for (const auto& jobs : {std::vector<unsigned>{0,1}, std::vector<unsigned>{}}) {
        runner.run(jobs, 3, 0, [](unsigned, unsigned, Stage, std::uint64_t n) { return n; },
                   [&](unsigned, ts::SubsetLease) { ++launches; }, [](unsigned) { return true; }, [&] { ++hits; });
    }
    require(launches == 4 && hits == 2);
}
}
int main() {
    generations();
    reorder();
}
