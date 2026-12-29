#include "h3/vae/image_pipeline.hpp"

#include <string>

namespace {
void require(bool ok) {
    if (!ok) throw std::logic_error("unexpected tile pipeline state");
}

struct Failure {};
struct Fake final : strix::h3::vae::ImageTilePipeline {
    int tiles[2] = {-1, -1};
    std::string trace;
    int cancellations = 0;
    int fail_submit = -1, fail_collect = -1;

    void enqueue(unsigned slot, const std::vector<float>& input, int, int) override {
        require(slot < 2 && tiles[slot] == -1);
        trace += slot ? 'B' : 'A';
        tiles[slot] = int(input.at(0));
        if (tiles[slot] == fail_submit) throw Failure{};
    }
    std::vector<float> collect(unsigned slot) override {
        require(slot < 2 && tiles[slot] >= 0);
        trace += slot ? 'b' : 'a';
        const int tile = tiles[slot];
        if (tile == fail_collect) throw Failure{};
        tiles[slot] = -1;
        return {float(tile)};
    }
    void cancel() noexcept override {
        ++cancellations;
        tiles[0] = tiles[1] = -1;
    }
    bool empty() const { return tiles[0] == -1 && tiles[1] == -1; }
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
