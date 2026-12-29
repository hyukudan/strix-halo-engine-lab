#pragma once

#include "strix/models/magi2/magi2_prefetch_schedule.hpp"
#include "strix/models/magi2/magi2_runtime_plan.hpp"
#include "strix/models/magi2/magi2_st_index.hpp"

#include <chrono>
#include <functional>
#include <future>
#include <iomanip>
#include <numeric>

namespace strix::magi2 {
using Hidden = std::array<float, 512>;

struct TopEight {
    PrefetchSchedule::Route ids{};
    std::array<float, 8> weights{};
};

using SplitHidden = std::array<Hidden, router_heads>;
using HeadRoutes = std::array<TopEight, router_heads>;

inline HeadRoutes route_heads(std::span<const float> logits, std::span<const float> bias,
                              float scale = default_route_scale) {
    if (logits.size() != experts_per_layer || bias.size() != experts_per_layer ||
        !std::isfinite(scale) || scale <= 0)
        throw std::invalid_argument("invalid MAGI-2 router inputs");
    HeadRoutes routes{};
    for (std::size_t h = 0; h < router_heads; ++h) {
        const auto base = h * experts_per_head;
        std::array<float, experts_per_head> scores{}, ranks{};
        std::array<std::size_t, experts_per_head> order{};
        std::iota(order.begin(), order.end(), base);
        for (std::size_t i = 0; i < order.size(); ++i) {
            const float x = logits[base + i], b = bias[base + i];
            if (!std::isfinite(x) || !std::isfinite(b))
                throw std::invalid_argument("nonfinite MAGI-2 router input");
            scores[i] = 1.f / (1.f + std::exp(-x));
            ranks[i] = scores[i] + b;
        }
        auto& [ids, weights] = routes[h];
        std::partial_sort_copy(order.begin(), order.end(), ids.begin(), ids.end(), [&](auto a, auto b) {
            const float x = ranks[a - base], y = ranks[b - base];
            return x == y ? a < b : x > y;
        });
        float total = 0;
        for (auto id : ids) total += scores[id - base];
        for (std::size_t i = 0; i < ids.size(); ++i)
            weights[i] = scores[ids[i] - base] / std::max(total, 1e-12f) * scale;
    }
    return routes;
}

inline float clamped_swiglu(float gate, float up) {
    const float g = std::min(gate, 7.f);
    return g * (1.f / (1.f + std::exp(-1.702f * g))) * (std::clamp(up, -7.f, 7.f) + 1.f);
}

struct MoeStepResult {
    SplitHidden output{};
    std::array<HeadRoutes, moe_layers> routes{};
    std::size_t hits{}, misses{};
    std::int64_t route_ns{}, lookup_ns{}, read_ns{}, combine_ns{}, total_ns{};

    std::string json() const {
        std::ostringstream s;
        s.imbue(std::locale::classic());
        s << std::setprecision(17) << R"({"layers":)" << moe_layers
          << R"(,"heads":16,"top_k":8,"requests":)" << hits + misses
          << R"(,"hits":)" << hits << R"(,"misses":)" << misses
          << R"(,"hit_rate":)" << (hits ? double(hits) / double(hits + misses) : 0.)
          << R"(,"read_batches":)" << misses << R"(,"read_bytes":)" << misses * slot_bytes
          << R"(,"route_ns":)" << route_ns << R"(,"lookup_ns":)" << lookup_ns
          << R"(,"read_ns":)" << read_ns << R"(,"combine_ns":)" << combine_ns
          << R"(,"total_ns":)" << total_ns << '}';
        return s.str();
    }
};

// Resolve each plane against its shard header, including the byte displacement
// of the expert within a stacked tensor. The reader must fill or throw and
// support concurrent reads. Header and resident tables outlive the runner.
struct ExpertPlane {
    const Header& shard;
    std::string name;
    Bytes displacement{};
};

class MoeStep {
    using Cache = exec::ExpertTierCache;
    using Clock = std::chrono::steady_clock;
    using Tickets = std::array<Cache::Ticket, 8>;
    using Resolve = std::function<ExpertPlane(Bytes, std::size_t)>;
    using Read = std::function<void(const Header&, Bytes, std::span<std::byte>)>;
    Cache cache_;
    std::vector<std::vector<std::byte>> slots_;
    std::span<const float> gate_, down_;
    Resolve resolve_;
    Read read_;

    static auto elapsed(Clock::time_point start) {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
    }

    void load(Bytes key, Cache::Ticket ticket) {
        auto& slot = slots_.at(ticket.slot);
        slot.resize(slot_bytes);
        // Futures join on unwinding too, before any failed slot is retired.
        std::array<std::future<void>, prefetch_queue_depth> batch;
        for (std::size_t p = 0; p < batch.size(); ++p) {
            const auto plane = resolve_(key, p);
            const auto& h = plane.shard;
            const auto& t = h.tensors.at(plane.name);
            if (h.base > h.size || t.end > h.size - h.base || t.begin > t.end ||
                plane.displacement > t.end - t.begin ||
                span_bytes[p] > t.end - t.begin - plane.displacement)
                throw std::out_of_range("MAGI-2 plane outside indexed tensor");
            batch[p] = std::async(std::launch::async, std::cref(read_), std::cref(h),
                h.base + t.begin + plane.displacement,
                std::span(slot).subspan(slot_offsets[p], span_bytes[p]));
        }
        for (auto& f : batch) f.get();
    }

    // CPU probe convention: gate rows, then up rows, SwiGLU, down.
    static Hidden expert(const ExpertViews& v, const Hidden& x) {
        const auto project = [](const auto& matrix, const auto& input, auto& output) {
            for (std::size_t k = 0; k < input.size(); ++k) {
                if (input[k] == 0) continue;
                for (std::size_t n = 0; n < output.size(); ++n)
                    output[n] += matrix.at(0, n, k) * input[k];
            }
        };
        std::array<float, 4096> pair{};
        std::array<float, 2048> mid{};
        Hidden y{};
        project(v.gate, x, pair);
        for (std::size_t i = 0; i < mid.size(); ++i)
            mid[i] = clamped_swiglu(pair[i], pair[mid.size() + i]);
        project(v.down, mid, y);
        return y;
    }

    static void require(bool ok) {
        if (!ok) throw std::logic_error("MAGI-2 cache or scheduler transition");
    }

public:
    MoeStep(std::size_t capacity, std::span<const float> gate, std::span<const float> down,
            Resolve resolve, Read read)
        : cache_(Cache::Tier::ram, capacity), slots_(capacity), gate_(gate), down_(down),
          resolve_(std::move(resolve)), read_(std::move(read)) {
        if (capacity < 8 || gate.size() != expert_instances || down.size() != expert_instances)
            throw std::invalid_argument("MAGI-2 needs eight slots and resident scales");
    }

    bool drain() {
        cache_.begin_drain();
        return cache_.drained();
    }

    // One dispatcher. Router receives the preceding layer's combined output.
    template<class Router>
    MoeStepResult run(SplitHidden input, Router&& router, float scale = default_route_scale) {
        const auto start = Clock::now();
        MoeStepResult result;
        std::array<PrefetchSchedule, router_heads> schedules{};
        for (std::size_t l = 0; l < moe_layers; ++l) {
            const LayerDescriptor layer{l * experts_per_layer, {4096, 512}, {512, 2048}};
            auto mark = Clock::now();
            const auto& [logits, bias] = router(l, std::as_const(input));
            result.routes[l] = route_heads(logits, bias, scale);
            result.route_ns += elapsed(mark);
            // Serial head batches retain the eight-slot staging bound.
            for (std::size_t h = 0; h < router_heads; ++h) {
                auto& schedule = schedules[h];
                const auto& route = result.routes[l][h];
                mark = Clock::now();
                Tickets tickets{};
                PrefetchSchedule::Hits hits{};
                try {
                    for (std::size_t i = 0; i < tickets.size(); ++i) {
                        const auto req = cache_.request(layer.key(route.ids[i]));
                        hits[i] = req.result == Cache::Result::hit;
                        require(hits[i] || req.result == Cache::Result::miss);
                        tickets[i] = req.ticket;
                        if (hits[i]) {
                            require(cache_.lease(req.ticket));
                            ++result.hits;
                        } else ++result.misses;
                    }
                    require(schedule.demand(l, route.ids, hits));
                    result.lookup_ns += elapsed(mark);
                    mark = Clock::now();
                    while (auto job = schedule.issue()) {
                        const auto pos = std::find(route.ids.begin(), route.ids.end(), job->expert);
                        const auto ticket = tickets.at(static_cast<std::size_t>(pos - route.ids.begin()));
                        require(cache_.state(ticket) == Cache::State::reading);
                        load(layer.key(job->expert), ticket);
                        require(cache_.complete(ticket, Cache::State::reading, true));
                        require(cache_.lease(ticket));
                        require(schedule.complete(*job, true));
                    }
                    require(schedule.acquire(l));
                    result.read_ns += elapsed(mark);
                    mark = Clock::now();
                    Hidden sum{};
                    for (std::size_t i = 0; i < tickets.size(); ++i) {
                        require(cache_.state(tickets[i]) == Cache::State::leased);
                        const auto y = expert(layer.bind(route.ids[i], slots_[tickets[i].slot], gate_, down_), input[h]);
                        for (std::size_t j = 0; j < sum.size(); ++j)
                            sum[j] += route.weights[i] * y[j];
                    }
                    for (std::size_t j = 0; j < sum.size(); ++j) {
                        input[h][j] = sum[j];
                        if (!std::isfinite(input[h][j])) throw std::overflow_error("MAGI-2 nonfinite combine");
                    }
                    require(schedule.release(l));
                    result.combine_ns += elapsed(mark);
                } catch (...) {
                    for (auto t : tickets) {
                        if (cache_.state(t) == Cache::State::reading)
                            cache_.complete(t, Cache::State::reading, false);
                        else if (cache_.state(t) == Cache::State::leased)
                            cache_.release(t);
                        else if (cache_.state(t) == Cache::State::ready)
                            cache_.cancel(t);
                    }
                    throw;
                }
                for (auto t : tickets) require(cache_.release(t));
            }
        }
        result.output = input;
        result.total_ns = elapsed(start);
        return result;
    }
};
} // namespace strix::magi2
