#include <strix/moe/w2_nz_dispatch.hpp>

#include <bit>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace {
using namespace strix::moe;
constexpr unsigned mid = 4096, words = mid / 32;

void set_switch(const char* value) {
    constexpr auto key = "STRIX_NANO_W2_NZ_LIST";
#ifdef _WIN32
    const int rc = _putenv_s(key, value ? value : "");
#else
    const int rc = value ? setenv(key, value, 1) : unsetenv(key);
#endif
    if (rc) throw std::runtime_error("cannot set test environment");
}

void check(unsigned m, unsigned u, bool enabled, bool list) {
    std::vector<unsigned> map(m, 0);
    std::vector<std::uint32_t> masks(m * words);
    std::vector<float> x(m * mid);
    for (unsigned i = 0; i < u; ++i) {
        const unsigned slot = i % m;
        const unsigned j = (i * 997 + 31) % mid;
        masks[slot * words + j / 32] |= 1U << (j % 32);
        x[slot * mid + j] = static_cast<float>(i + 1) / 17.0F;
    }
    std::vector<std::uint16_t> idx(mid, 65535);
    std::uint16_t count = 65535;
    const auto view = dispatch_w2_nz_list(
        {masks.data(), map.data(), m, 1, mid, idx.data(), &count, mid});
    if (!enabled && (view.idx || view.count || count != 65535 || idx.front() != 65535))
        throw std::runtime_error("disabled dispatch built a list");

    for (unsigned slot = 0; slot < m; ++slot) {
        auto cursor = W2NzCursor::begin<true>(view, slot, mid);
        if ((cursor.next != nullptr) != list || (list && cursor.remaining != u))
            throw std::runtime_error("wrong W2 route or union size");
        const auto product = [&](unsigned j) {
            const float weight = static_cast<float>(static_cast<int>(j % 23) - 11);
            return weight * x[slot * mid + j];
        };
        float full = 0, actual = 0;
        for (unsigned j = 0; j < mid; ++j) full += product(j);
        for (unsigned k = 0; k < mid; k += 32) {
            unsigned bits = cursor.mask(k);
            if (!list && bits != ~0U) throw std::runtime_error("incomplete fallback");
            if ((bits & masks[slot * words + k / 32]) != masks[slot * words + k / 32])
                throw std::runtime_error("missing activation");
            while (bits) {
                actual += product(k + static_cast<unsigned>(std::countr_zero(bits)));
                bits &= bits - 1;
            }
        }

        if (std::bit_cast<std::uint32_t>(full) != std::bit_cast<std::uint32_t>(actual))
            throw std::runtime_error("W2 dot product bits differ");
    }
}
} // namespace

int main() {
    set_switch(nullptr);
    check(2, 100, false, false);
    set_switch("1");
    check(1, 0, true, true);
    check(32, 2643, true, true);
    check(2, 2644, true, false);
    check(2, 2645, true, false);
    check(33, 100, true, false);
    set_switch("0");
    check(2, 100, false, false);
}
