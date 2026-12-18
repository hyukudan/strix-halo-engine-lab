#include "vulkan/core/runtime.hpp"

#include <iostream>

namespace {
namespace vk = strix::vulkan;
namespace rt = vk::detail;
using vk::Access;
using vk::RmsStep;
using vk::Tensor;

void check(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

template<class Error, class Apply>
void rejects(Apply apply) {
    try { apply(); } catch (const Error&) { return; }
    throw std::runtime_error("expected a refusal");
}

void admission() {
    constexpr rt::Limits limits{3, 60};
    constexpr std::array tensors{Tensor{15, Access::input}, Tensor{5, Access::input},
                                 Tensor{15, Access::intermediate}, Tensor{15, Access::output},
                                 Tensor{15, Access::output}, Tensor{15, Access::output}};
    constexpr std::array ops{RmsStep{0, 2, 5, 0.1F, 1}, RmsStep{0, 3, 5, 0.2F},
                             RmsStep{2, 4, 5, 0.3F}, RmsStep{3, 5, 5, 0.4F, 1}};
    const auto plan = rt::plan(tensors, ops, limits);
    check(plan.size() == 4 && plan[0].params.use_scale && plan[0].params.rows == 3 &&
          plan[0].params.width == 5 && plan[1].scale == 0 && !plan[1].params.use_scale &&
          plan[3].params.epsilon == 0.4F, "RMS shape or optional scale");
    check(!plan[0].dependency && !plan[1].dependency && plan[2].dependency && !plan[3].dependency,
          "compute barrier must cover both earlier producers");
    constexpr std::array scaled{Tensor{5, Access::input}, Tensor{5, Access::intermediate},
                                Tensor{15, Access::input}, Tensor{15, Access::output}};
    constexpr std::array uses_scale{RmsStep{0, 1, 5, 1.0F}, RmsStep{2, 3, 5, 1.0F, 1}};
    check(rt::plan(scaled, uses_scale, limits)[1].dependency, "produced scale needs a barrier");

    rejects<std::invalid_argument>([&] { (void)rt::plan(tensors, {}, limits); });
    rejects<strix::session::UnsupportedOperation>([&] { (void)rt::plan(tensors, ops, {2, 60}); });
    rejects<strix::session::UnsupportedOperation>([&] { (void)rt::plan(tensors, ops, {3, 59}); });
    for (const auto& bad : {RmsStep{2, 2, 5, 1.0F}, {0, 0, 5, 1.0F}, {9, 2, 5, 1.0F},
                            {0, 9, 5, 1.0F}, {0, 2, 4, 1.0F}, {0, 2, 0, 1.0F}, {0, 2, 5, 0.0F},
                            {0, 2, 5, -0.5F}, {0, 2, 5, std::numeric_limits<float>::quiet_NaN()},
                            {0, 2, 5, std::numeric_limits<float>::infinity()}, {0, 2, 5, 1.0F, 3},
                            {0, 2, 5, 1.0F, 0}, {0, 2, 5, 1.0F, 9}}) {
        auto wrong = ops;
        wrong[0] = bad;
        rejects<std::invalid_argument>([&] { (void)rt::plan(tensors, wrong, limits); });
    }
    auto wrong = ops;
    wrong.back().output = 4;
    rejects<std::invalid_argument>([&] { (void)rt::plan(tensors, wrong, limits); });
    rejects<std::invalid_argument>([&] { (void)rt::plan(tensors, std::span(ops).first(3), limits); });
    auto too_large = tensors;
    too_large[0].elements = SIZE_MAX;
    rejects<strix::session::UnsupportedOperation>([&] { (void)rt::plan(too_large, ops, limits); });
    too_large[0].elements = 0;
    rejects<std::invalid_argument>([&] { (void)rt::plan(too_large, ops, limits); });
}

void memory() {
    using rt::MemoryType;
    using rt::Role;
    constexpr std::array types{MemoryType{100, false, true, true, true}, MemoryType{100, true, false, false, false},
                               MemoryType{64, true, true, false, false}, MemoryType{100, false, false, false, false}};
    check(rt::memory_type(types, 15, 64, Role::automatic) == 2U, "prefer visible local memory");
    check(rt::memory_type(types, 15, 65, Role::automatic) == 1U, "local backing with a staging buffer");
    check(rt::memory_type(types, 15, 64, Role::mapped) == 2U, "a noncoherent type can be mapped");
    check(rt::memory_type(types, 15, 65, Role::mapped) == 0U, "mapped fallback");
    check(rt::memory_type(types, 15, 64, Role::staging) == 0U, "cached staging memory");
    check(rt::memory_type(types, 15, 64, Role::local) == 1U, "device-only temporary");
    check(!rt::memory_type(types, 1, 64, Role::local) && !rt::memory_type(types, 2, 64, Role::staging) &&
          !rt::memory_type(types, 15, 101, Role::automatic) && !rt::memory_type(types, 0, 1, Role::mapped),
          "type mask, heap fit and required flags");
    std::vector<std::uint32_t> tried;
    const auto type = rt::try_memory(types, 7, 64, Role::automatic, [&](std::uint32_t i) {
        tried.push_back(i);
        return i == 1U;
    });
    check(type == 1U && tried == std::vector<std::uint32_t>{2U, 1U}, "retry compatible backing under pressure");
    tried.clear();
    check(!rt::try_memory(types, 7, 64, Role::mapped, [&](std::uint32_t i) {
              tried.push_back(i);
              return false;
          }) && tried == std::vector<std::uint32_t>{2U, 0U}, "bounded retry honors the mapped requirement");
}

struct Block {
    std::size_t capacity;
    bool host;
    std::vector<std::byte> data;
    std::byte* mapped() { return data.data(); }
};

struct Executor {
    using Storage = Block;
    rt::BufferPool<Block> pool;
    vk::Statistics counters;
    std::vector<std::size_t> writes;
    bool fail = false;

    rt::Limits limits() const { return {64U, 1024U}; }
    void check() const {}
    vk::Statistics& stats() { return counters; }
    std::shared_ptr<Block> acquire(std::size_t size, bool host) {
        return pool.acquire(size, host, counters, [&](std::size_t bytes, bool visible) {
            ++counters.allocations;
            return std::make_shared<Block>(Block{bytes, visible, std::vector<std::byte>(bytes)});
        });
    }
    void execute(std::span<const rt::Binding<Block>> bindings, std::span<const rt::Dispatch> commands) {
        writes.clear();
        for (std::size_t i = 0; i < bindings.size(); ++i)
            if (bindings[i].dirty) writes.push_back(i);
        if (fail) throw std::runtime_error("injected failure");
        // Transport only. Arithmetic is checked against the compiled shader
        // in the native fixture.
        for (const auto& op : commands) {
            const auto& from = bindings[op.input];
            const auto& to = bindings[op.output];
            std::memcpy(to.block->mapped(), from.block->mapped(), from.bytes);
        }
        ++counters.submissions;
        counters.dispatches += commands.size();
    }
};

void pool_and_batch() {
    auto owner = std::make_shared<Executor>();
    auto small = owner->acquire(64, true);
    auto large = owner->acquire(128, true);
    const auto a = small.get(), b = large.get();
    check(a != b, "live leases must not alias");
    std::weak_ptr<Block> old = small;
    small.reset();
    large.reset();
    auto best = owner->acquire(32, true);
    auto next = owner->acquire(32, true);
    check(best.get() == a && next.get() == b && owner->stats().pool_hits == 2, "best fit or exclusive lease");
    best.reset();
    next.reset();
    auto grown = owner->acquire(256, true);
    check(old.expired() && grown->capacity == 256, "evict undersized idle storage");
    owner->pool.trim();
    check(grown.use_count() == 2, "eviction took a live lease");
    grown.reset();
    rejects<std::invalid_argument>([&] { (void)owner->acquire(0, true); });
    constexpr std::array tensors{Tensor{6, Access::input}, Tensor{3, Access::input},
                                 Tensor{6, Access::intermediate}, Tensor{6, Access::output}};
    constexpr std::array steps{RmsStep{0, 2, 3, 1.0F, 1}, RmsStep{2, 3, 3, 2.0F}};
    std::array x{1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F};
    std::array<float, 6> out{};
    auto scale = std::span(x).first(3);
    const auto before = owner->stats().allocations;
    rejects<std::invalid_argument>([&] { rt::Batch<Executor> bad(owner, tensors, std::span(steps).first(1)); });
    check(before == owner->stats().allocations, "mutating resources before admission");
    {
        rt::Batch<Executor> batch(owner, tensors, steps);
        rejects<std::logic_error>([&] { batch.read(3, out); });
        rejects<std::invalid_argument>([&] { batch.write(2, x); });
        rejects<std::invalid_argument>([&] { batch.write(1, x); });
        rejects<std::invalid_argument>([&] { batch.read(2, out); });
        batch.write(0, x);
        rejects<std::logic_error>([&] { batch.execute(); });
        check(!owner->stats().submissions, "uninitialized input reached submission");
        batch.write(1, scale);
        const auto first = x;
        x.front() = -99.0F;
        batch.execute();
        batch.read(3, out);
        check(out == first && owner->writes == std::vector<std::size_t>{0, 1}, "plan did not own input bytes");
        batch.execute();
        check(owner->writes.empty(), "unchanged inputs re-uploaded");
        batch.write(0, x);
        rejects<std::logic_error>([&] { batch.read(3, out); });
        batch.execute();
        batch.read(3, out);
        check(out == x && owner->writes == std::vector<std::size_t>{0} && owner->stats().submissions == 3 &&
              owner->stats().dispatches == 6 && owner->stats().host_writes == 60 &&
              owner->stats().host_reads == 48, "dirty ranges or batch accounting");
        owner->fail = true;
        rejects<std::runtime_error>([&] { batch.execute(); });
        rejects<std::logic_error>([&] { batch.read(3, out); });
    }
    owner->fail = false;
    const auto allocations = owner->stats().allocations;
    rt::Batch<Executor> recycled(owner, tensors, steps);
    rejects<std::logic_error>([&] { recycled.execute(); });
    check(owner->stats().allocations == allocations, "recycled blocks lost capacity or changed roles");
}

struct Slot {
    rt::Completion result{0, true};
    std::shared_ptr<unsigned> lease;
    unsigned waits = 0, retired = 0;
    rt::Completion wait() noexcept { ++waits; return result; }
    void retire() noexcept { ++retired; lease.reset(); }
};

void completion() {
    unsigned published = 0;
    const auto publish = [&] { ++published; };
    const auto submit = [](Slot& s) { s.lease = std::make_shared<unsigned>(42U); };
    {
        auto slot = std::make_unique<Slot>();
        auto* raw = slot.get();
        rt::FencedSlot<Slot> queue(std::move(slot));
        queue.run(submit, publish);
        queue.run(submit, publish);
        check(raw->waits == 2 && raw->retired == 2 && !raw->lease && published == 2, "normal fence reuse");
        rejects<std::runtime_error>([&] {
            queue.run([&](Slot& s) { submit(s); throw std::runtime_error("submit"); }, publish);
        });
        check(!raw->lease && raw->waits == 2 && raw->retired == 3, "rejected submission waited or leaked");
        rejects<std::logic_error>([&] { queue.run(submit, publish); });
    }
    {
        auto slot = std::make_unique<Slot>();
        auto* raw = slot.get();
        raw->result = {2, false};
        rt::FencedSlot<Slot> queue(std::move(slot));
        rejects<std::runtime_error>([&] { queue.run(submit, publish); });
        check(raw->lease && raw->retired == 0, "timeout lost an in-flight allocation");
        rejects<std::logic_error>([&] { queue.run(submit, publish); });
        raw->result = {0, true};
        queue.drain();
        queue.drain();
        check(!raw->lease && raw->waits == 2 && raw->retired == 1, "late completion did not retire once");
        rejects<std::logic_error>([&] { queue.check(); });
    }
    {
        auto slot = std::make_unique<Slot>();
        auto* raw = slot.get();
        raw->result = {-4, true};  // device lost
        rt::FencedSlot<Slot> queue(std::move(slot));
        rejects<std::runtime_error>([&] { queue.run(submit, publish); });
        check(!raw->lease && raw->retired == 1, "device loss retained the submission");
        rejects<std::logic_error>([&] { queue.check(); });
    }
    {
        rt::FencedSlot<Slot> queue(std::make_unique<Slot>());
        rejects<std::runtime_error>([&] {
            queue.run(submit, [] { throw std::runtime_error("invalidate"); });
        });
        rejects<std::logic_error>([&] { queue.check(); });
    }
    check(published == 2, "failed work published a result");
}
} // namespace

int main() try {
    admission();
    memory();
    pool_and_batch();
    completion();
    std::cout << "Vulkan host runtime contracts PASS\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
