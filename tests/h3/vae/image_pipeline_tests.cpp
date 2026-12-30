#include "h3/vae/image_pipeline.hpp"

#include <algorithm>
#include <string>

namespace {
void require(bool ok) {
    if (!ok) throw std::logic_error("unexpected tile pipeline state");
}

struct Failure {};
struct Fake final : strix::h3::vae::ImageTilePipeline {
    unsigned slots_n = 2;
    std::vector<int> tiles = {-1, -1};
    std::string trace;
    int cancellations = 0;
    int fail_submit = -1, fail_collect = -1;

    explicit Fake(unsigned n = 2) : slots_n(n), tiles(n, -1) {}
    unsigned depth() const noexcept override { return slots_n; }
    void enqueue(unsigned slot, const std::vector<float>& input, int, int) override {
        require(slot < slots_n && tiles[slot] == -1);
        trace += char('A' + slot);
        tiles[slot] = int(input.at(0));
        if (tiles[slot] == fail_submit) throw Failure{};
    }
    std::vector<float> collect(unsigned slot) override {
        require(slot < slots_n && tiles[slot] >= 0);
        trace += char('a' + slot);
        const int tile = tiles[slot];
        if (tile == fail_collect) throw Failure{};
        tiles[slot] = -1;
        return {float(tile)};
    }
    void cancel() noexcept override {
        ++cancellations;
        std::fill(tiles.begin(), tiles.end(), -1);
    }
    bool empty() const {
        for (int t : tiles) if (t != -1) return false;
        return true;
    }
};

void run(Fake& pipe, std::size_t first, std::size_t end) {
    strix::h3::vae::ImageTileCursor cursor(pipe);
    for (auto i = first; i < end; ++i) {
        auto result = cursor.pull(i, end, [&](std::size_t j, unsigned slot) {
            require(j < end);
            pipe.enqueue(slot, {float(j)}, 1, 1);
        });
        require(result.at(0) == float(i));
    }
    require(pipe.empty());
}
}

int main() {
    Fake pipe;
    run(pipe, 0, 0);
    run(pipe, 0, 5);
    require(pipe.trace == "ABaAbBaAba" && !pipe.cancellations);
    pipe.trace.clear();
    run(pipe, 3, 5);
    run(pipe, 5, 6);
    require(pipe.trace == "BAbaBb" && !pipe.cancellations);
    // Multi-slot ring (depth 4): fills all 4 slots before collecting slot 0, then slides in order.
    Fake ring4(4);
    run(ring4, 0, 6);
    require(ring4.trace == "ABCDaAbBcdab" && !ring4.cancellations);
    // Multi-slot ring (depth 4) starting at an odd index: wraps cleanly across slot boundaries.
    ring4.trace.clear();
    run(ring4, 3, 7);
    require(ring4.trace == "DABCdabc" && !ring4.cancellations);
    for (bool submit : {true, false}) {
        Fake failing;
        if (submit) failing.fail_submit = 2;
        else failing.fail_collect = 1;
        try {
            run(failing, 0, 4);
            return 1;
        } catch (Failure&) {
            require(failing.empty() && failing.cancellations == 1);
        }
        failing.fail_submit = failing.fail_collect = -1;
        run(failing, 0, 4);
        require(failing.cancellations == 1);
    }
}
