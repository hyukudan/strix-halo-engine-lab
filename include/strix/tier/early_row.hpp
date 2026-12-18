#pragma once
#include "early_gate_up.hpp"

namespace strix::tier {
// Single-row routes have distinct experts and one contribution per group.
// Snapshot the original IDs before export. The resident route builder can
// then replace experts with arena slots without losing the callback key.
template<class Slot>
class EarlyRow {
    using Runtime = typename Slot::Api;
    using Stream = typename Runtime::Stream;
    using Dispatcher = EarlyGateUpDispatcher<Slot>;
    Dispatcher* dispatcher = nullptr;
    Stream stream{};
    std::vector<unsigned> ids;
    static void check(int status) {
        if (status) throw std::runtime_error("early route transfer");
    }
public:
    EarlyRow() = default;
    EarlyRow(const EarlyRow&) = delete;
    ~EarlyRow() { if (dispatcher) dispatcher->finish(); }

    template<class Launch>
    void begin(Dispatcher& d, int layer, Stream q, const unsigned* original, unsigned k, Launch fn) {
        ids.resize(k);
        stream = q;
        check(Runtime::read(ids.data(), original, k*sizeof(unsigned), q));
        check(Runtime::sync(q));
        d.begin(layer, [this, fn](Slot& s, int unit) {
            for (auto id : ids)
                if (id == unsigned(unit)) {
                    fn(s);
                    return true;
                }
            return false;
        });
        dispatcher = &d;
    }

    // The usual publication barrier and resident routing must precede this.
    // Fall back as a whole when no verified result can be used.
    template<class Project>
    bool project(const unsigned* counts, const unsigned* outputs, Project fn) {
        if (!dispatcher) return false;
        unsigned groups = 0;
        std::vector<unsigned> slots(ids.size());
        check(Runtime::read(&groups, counts, sizeof(groups), stream));
        check(Runtime::read(slots.data(), outputs, slots.size()*sizeof(unsigned), stream));
        check(Runtime::sync(stream));
        if (groups != ids.size()) return false;
        std::vector<Slot*> results(groups);
        bool any = false;
        for (unsigned j = 0; j < groups; ++j) {
            if (slots[j] >= ids.size()) return false;
            results[j] = dispatcher->verified(int(ids[slots[j]]));
            any |= results[j] != nullptr;
        }
        if (!any) return false;
        for (unsigned j = 0; j < groups; ++j) fn(j, slots[j], results[j]);
        // Complete D2D publication before recycling provisional storage.
        check(Runtime::sync(stream));
        return true;
    }

    void publish_a8(Slot& s, unsigned slot, unsigned width, int8_t* codes, float* deltas, int32_t* sums) {
        auto* p = s.payload();
        const auto offset = size_t(slot)*width;
        check(Runtime::publish(codes + offset, p, width, stream));
        check(Runtime::publish(deltas + offset/32, p + width, width/8, stream));
        if (sums) check(Runtime::publish(sums + offset/32, p + width + width/8, width/8, stream));
    }
};
} // namespace strix::tier
