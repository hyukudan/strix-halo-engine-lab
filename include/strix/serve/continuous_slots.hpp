#pragma once
#include <optional>
#include <vector>

namespace strix::serve {
// Poll only for vacant slots. A completed request releases its state before
// the next admission pass, independent of all other requests.
template<class Request, class Admit, class Step, class Finish>
void continuous_slots(unsigned count, Admit admit, Step step, Finish finish) {
    std::vector<std::optional<Request>> slots(count);
    for (;;) {
        unsigned active = 0;
        for (auto& request : slots) active += request.has_value();
        for (unsigned i = 0; i < count; ++i) {
            if (slots[i]) continue;
            slots[i] = admit(i, active);
            if (!slots[i]) break;
            ++active;
        }
        if (!active) return;
        step(slots, active);
        for (unsigned i = 0; i < count; ++i) {
            if (slots[i] && finish(i, *slots[i])) slots[i].reset();
        }
    }
}
}  // namespace strix::serve
