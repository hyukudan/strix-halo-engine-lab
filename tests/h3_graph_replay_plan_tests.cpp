#include <strix/h3/h3_graph_replay_plan.hpp>

#include <stdexcept>

using namespace strix::h3::graph;

static void check(bool ok) {
    if (!ok) throw std::runtime_error("graph replay contract failed");
}

static Request video() {
    return {{Backend::cuda, Mode::video, 768, 512, 33, 20, 9, 64, 128,
             "model1", "none", "int8-v1", "none", "euler-v1"},
            {{4096, 1024, 1}, {8192, 2048, 2}}, true};
}

static void keys() {
    ReplayPlan plan(1);
    const auto a = video();
    check(plan.lookup(a) == Action::capture);
    plan.captured(a);
    check(plan.lookup(video()) == Action::replay);
    auto distinct = [&](auto field, auto value) {
        auto b = a;
        b.key.*field = value;
        check(plan.lookup(b) == Action::capture);
    };
    distinct(&Key::backend, Backend::hip);
    distinct(&Key::width, 512u);
    distinct(&Key::height, 768u);
    distinct(&Key::frames, 32u);
    distinct(&Key::steps, 21u);
    distinct(&Key::latent_frames, 8u);
    distinct(&Key::audio_rows, 63u);
    distinct(&Key::text_rows, 129u);
    distinct(&Key::model, "model2");
    distinct(&Key::lora, "adapter@1");
    distinct(&Key::quant, "int8-v2");
    distinct(&Key::conditioning, "ref1");
    distinct(&Key::forward_plan, "euler-v2");
    auto image = a;
    image.key.backend = Backend::hip;
    image.key.mode = Mode::image;
    check(plan.lookup(image) == Action::eager);
    image.key.frames = image.key.latent_frames = 1;
    image.key.audio_rows = 0;
    image.key.steps = 6;
    check(plan.captured(image) == a.key);
    check(plan.lookup(image) == Action::replay);
    image.key.mode = Mode::video;
    check(plan.lookup(image) == Action::capture);
}

static void bindings() {
    ReplayPlan plan(2);
    const auto a = video();
    plan.captured(a);
    auto b = a;
    b.buffers[1].address++;
    check(plan.lookup(b) == Action::capture);
    b = a;
    b.buffers[0].bytes--;
    check(plan.lookup(b) == Action::capture);
    b = a;
    b.buffers.pop_back();
    check(plan.lookup(b) == Action::capture);
    b = a;
    b.buffers[1].generation++;
    check(plan.lookup(b) == Action::capture);
    check(plan.lookup(a) == Action::replay);
    check(plan.captured(b) == a.key && plan.size() == 1);
    check(plan.lookup(a) == Action::capture && plan.lookup(b) == Action::replay);
    auto eager = [&](Request r) {
        check(plan.lookup(r) == Action::eager);
        check(!plan.captured(r) && plan.size() == 1);
        check(plan.lookup(b) == Action::replay);
    };
    auto r = b;
    r.static_shape = false;
    eager(r);
    r = b;
    r.key.quant.clear();
    eager(r);
    r = b;
    r.key.steps = 0;
    eager(r);
    r = b;
    r.buffers[0].address = 0;
    eager(r);
    r.buffers.clear();
    eager(r);
    ReplayPlan disabled(0);
    check(disabled.lookup(a) == Action::eager);
    check(!disabled.captured(a) && disabled.size() == 0);
}

static Key eviction() {
    ReplayPlan plan(2);
    auto a = video(), b = a, c = a;
    b.key.steps++;
    c.key.steps += 2;
    plan.captured(a);
    plan.captured(b);
    check(plan.lookup(a) == Action::replay);
    auto dynamic = b;
    dynamic.static_shape = false;
    check(plan.lookup(dynamic) == Action::eager);
    check(plan.lookup(c) == Action::capture && plan.size() == 2);
    auto retired = plan.captured(c);
    check(retired == b.key && plan.size() == 2);
    check(plan.lookup(b) == Action::capture);
    check(plan.lookup(a) == Action::replay && plan.lookup(c) == Action::replay);
    plan.clear();
    check(plan.lookup(a) == Action::capture);
    return retired.value();
}

int main() {
    keys();
    bindings();
    check(eviction() == eviction());
}
