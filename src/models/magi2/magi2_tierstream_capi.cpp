#define MAGI2_BUILD_DLL
#include "strix/models/magi2/magi2_tierstream_capi.h"
#include "strix/models/magi2/magi2_runtime_plan.hpp"
#include "strix/models/magi2/magi2_st_index.hpp"
#include "strix/models/magi2/magi2_win_async_reader.hpp"

#include <memory>

namespace m = strix::magi2;

namespace {
using Cache = strix::exec::ExpertTierCache;

m::DenseShapes fixture_shapes() {
    m::DenseShapes shapes{};
    shapes.fill({128, 128});
    return shapes;
}

struct Planned {
    m::RuntimePlan plan;
    Cache device, ram;
    m::WinAsyncReader reader;
    std::string stats;

    Planned(const magi2_budget& b, size_t tensors)
        : plan({b.free_vram, b.free_ram, b.workspace, b.host_reserve, b.pinned_limit},
               b.top_k, {4096, 512}, {512, 2048}, fixture_shapes()),
          device(plan.make_cache(Cache::Tier::device)),
          ram(plan.make_cache(Cache::Tier::ram)),
          stats(R"({"mode":"cpu_plan","synthetic_shapes":true,"indexed_tensors":)" +
                std::to_string(tensors) + R"(,"plan":)" + plan.summary_json(b.ssd_misses) + "}") {}
};
} // namespace

struct magi2_stream {
    m::Index index;
    std::unique_ptr<Planned> current;
};

magi2_stream* magi2_create(const wchar_t* path) {
    try {
        auto stream = std::make_unique<magi2_stream>();
        if (path && *path) stream->index = m::index(path);
        return stream.release();
    } catch (...) {
        return nullptr;
    }
}

int magi2_plan(magi2_stream* stream, const magi2_budget* budget) {
    if (!stream) return 1;
    stream->current.reset();
    if (!budget) return 1;
    try {
        stream->current = std::make_unique<Planned>(*budget, stream->index.weight_map.size());
        return 0;
    } catch (...) {
        return 1;
    }
}

const char* magi2_stats(const magi2_stream* stream) {
    return stream && stream->current ? stream->current->stats.c_str() : nullptr;
}

void magi2_destroy(magi2_stream* stream) {
    delete stream;
}
