#include <strix/exec/verify_state.hpp>
#include <initializer_list>
#include <stdexcept>

static void check(bool ok) {
    if (!ok) throw std::runtime_error("verify state bank mismatch");
}

int main() {
    using strix::exec::VerifyState;
    // Simulate each possible graph entry bank and compare with copying the
    // retained prefix. Memory and convolution history have unequal strides.
    for (unsigned capacity = 2; capacity <= 4; ++capacity) {
        for (unsigned live = 0; live < capacity; ++live) {
            for (unsigned total = 1; total <= capacity; ++total) {
                for (unsigned kept = 1; kept <= total; ++kept) {
                    VerifyState state{live};
                    unsigned memory[4 * 3]{}, history[4 * 2]{};
                    bool written[4]{};
                    for (unsigned row = 0; row < total; ++row) {
                        const unsigned dest = row + 1 == total ? live : state.snapshot(row);
                        check(dest < capacity && !written[dest]);
                        written[dest] = true;
                        memory[3 * dest + 2] = 100 + row;
                        history[2 * dest + 1] = 200 + row;
                    }
                    state.commit(kept, total);
                    check(state.live < capacity && (state.live == live) == (kept == total));
                    check(state.current(memory, 3)[2] == 99 + kept);
                    check(state.current(history, 2)[1] == 199 + kept);
                }
            }
        }
    }

    VerifyState state;
    unsigned banks[2]{};
    for (unsigned kept : {1U, 1U, 2U, 1U, 2U}) {
        unsigned* before = state.current(banks, 1);
        unsigned* alternate = banks + state.snapshot(0);
        state.commit(kept, 2);
        check(state.current(banks, 1) == (kept == 2 ? before : alternate));
        check(state.current(banks, 1) != banks + state.snapshot(0));
    }
    // Multi-slot scratch uses contiguous rows with no live bank in the array.
    static_assert(VerifyState{~0U}.snapshot(2) == 2);
}
