#include "deepseek41/serve/decode_wire.hpp"
#include "deepseek41/window_drain.hpp"

#include <cstdlib>
#include <stdexcept>

namespace {
using F = strix::xport::ExchangeFormat;
using strix::deepseek41::window_policy;
using strix::xport::plan_pair_join;

constexpr bool check_vector(F format, std::size_t bytes) {
    const auto fit = plan_pair_join(format, 1, 5120, bytes);
    const auto short_slot = plan_pair_join(format, 1, 5120, bytes - 1);
    return fit.format == format && fit.bytes == bytes && !fit.fallback &&
           short_slot.format == F::f32 && short_slot.bytes == 20480 && short_slot.fallback;
}

static_assert(check_vector(F::bf16, 10240));
static_assert(check_vector(F::i8b64, 80 * (64 + 4)));
static_assert(plan_pair_join(F::bf16, 1, 65, 256).format == F::f32);
static_assert(plan_pair_join(F::i8b64, 1, 65, 256).bytes == 136);

void set_mask(const char* value) {
    constexpr auto key = "STRIX_DS41_PREFILL_WINDOW_DRAIN";
#ifdef _WIN32
    const int rc = _putenv_s(key, value ? value : "");
#else
    const int rc = value ? setenv(key, value, 1) : unsetenv(key);
#endif
    if (rc != 0) throw std::runtime_error("cannot set window drain test environment");
}

void check_masks(bool timing, unsigned lane, unsigned slab) {
    const auto a = window_policy(63, timing);
    const auto b = window_policy(64, timing);
    if (a.slab_stream || !b.slab_stream || a.drain_mask != lane || b.drain_mask != slab)
        throw std::runtime_error("incorrect window stream or drain mask");
}
} // namespace

int main() {
    set_mask(nullptr);
    check_masks(false, 1, 0);
    for (unsigned mask = 0; mask <= 3; ++mask) {
        set_mask(std::to_string(mask).c_str());
        check_masks(false, mask, mask);
        check_masks(true, 0, 0);
    }
    for (const char* bad : {"-1", "4", "1x"}) {
        set_mask(bad);
        check_masks(true, 0, 0);
        try {
            (void)window_policy(63, false);
        } catch (const std::invalid_argument&) {
            continue;
        }
        throw std::runtime_error("invalid window drain accepted");
    }
}
