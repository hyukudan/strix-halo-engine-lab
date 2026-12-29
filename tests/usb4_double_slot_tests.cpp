#include "strix/dist/usb4_double_slot.hpp"

#include <array>
#include <cstdio>
#include <stdexcept>

namespace {
using Pipe = strix::dist::Usb4DoubleSlot;

void check(bool ok) {
    if (!ok) throw std::runtime_error("USB4 test failed");
}

template<class F>
void rejects(F action) {
    try {
        action();
    } catch (const std::logic_error&) {
        return;
    }
    throw std::runtime_error("USB4 accepted invalid operation");
}

constexpr std::size_t capacity = 13;
using Output = std::array<unsigned, 257>;

Output simulate(bool single) {
    std::array<std::byte, 4 * capacity> scratch{};
    Pipe pipe(scratch.data(), single ? 2 * capacity : scratch.size(), capacity, single);
    Output output{};
    Pipe::Piece pending{};
    auto finish = [&](const Pipe::Piece& p) {
        const auto offset = p.sequence * capacity;
        for (std::size_t j = 0; j < p.bytes; ++j)
            output[offset + j] = std::to_integer<unsigned>(p.tx[j]) + std::to_integer<unsigned>(p.rx[j]);
        pipe.complete(p, p.sequence + 1);
    };

    for (std::size_t offset = 0; offset < output.size(); offset += capacity) {
        const auto seq = offset / capacity;
        const auto left = output.size() - offset;
        const auto p = pipe.begin_pack(seq, left < capacity ? left : capacity);
        check(p.slot == (single ? 0 : seq % 2));
        check(p.tx == scratch.data() + 2 * capacity * p.slot && p.rx == p.tx + capacity);
        for (std::size_t j = 0; j < p.bytes; ++j)
            p.tx[j] = static_cast<std::byte>((offset + j) % 127);
        pipe.sent(p);
        if (!single && seq) {
            check(!pipe.can_pack() && pipe.completed() == seq - 1);
            finish(pending);
        }
        for (std::size_t j = 0; j < p.bytes; ++j)
            p.rx[j] = static_cast<std::byte>((offset + j) % 71);
        pipe.begin_sum(p, seq);
        if (single) {
            check(!pipe.can_pack());
            finish(p);
        } else {
            pending = p;
        }
    }
    if (!single) finish(pending);
    check(pipe.drained() && pipe.completed() == (output.size() + capacity - 1) / capacity);
    for (std::size_t i = 0; i < output.size(); ++i) check(output[i] == i % 127 + i % 71);
    return output;
}

void invalid_transitions() {
    std::byte storage[16]{};
    rejects([&] { Pipe(nullptr, 16, 4); });
    rejects([&] { Pipe(storage, 15, 4); });
    rejects([&] { Pipe(storage, 7, 4, true); });
    rejects([&] { Pipe(storage, 16, 0); });
    rejects([&] { Pipe(storage, 16, static_cast<std::size_t>(-1)); });
    Pipe pipe(storage, 16, 4);
    rejects([&] { (void)pipe.begin_pack(1, 4); });
    rejects([&] { (void)pipe.begin_pack(0, 0); });
    rejects([&] { (void)pipe.begin_pack(0, 5); });
    const auto a = pipe.begin_pack(0, 4);
    const auto b = pipe.begin_pack(1, 4);
    rejects([&] { (void)pipe.begin_pack(2, 4); });
    rejects([&] { pipe.sent(b); });
    rejects([&] { pipe.begin_sum(a, 0); });
    auto bad = a;
    bad.rx = b.tx;
    rejects([&] { pipe.sent(bad); });
    pipe.sent(a);
    rejects([&] { pipe.sent(a); });
    pipe.sent(b);
    rejects([&] { pipe.begin_sum(b, 1); });
    rejects([&] { pipe.begin_sum(a, 1); });
    rejects([&] { pipe.complete(a, 1); });
    pipe.begin_sum(a, 0);
    pipe.begin_sum(b, 1);
    rejects([&] { pipe.complete(b, 2); });
    rejects([&] { pipe.complete(a, 0); });
    rejects([&] { pipe.complete(a, 2); });
    check(!pipe.can_pack() && pipe.completed() == 0);
    pipe.complete(a, 1);
    const auto c = pipe.begin_pack(2, 4);
    check(c.tx == a.tx && c.rx == a.rx);
    rejects([&] { pipe.sent(a); });
    pipe.sent(c);
    pipe.begin_sum(c, 2);
    pipe.complete(b, 2);
    rejects([&] { pipe.complete(a, 1); });
    pipe.complete(c, 3);
    check(pipe.drained());
}
}  // namespace

int main() {
    invalid_transitions();
    check(simulate(false) == simulate(true));
    std::puts("USB4 double-slot tests passed");
}
