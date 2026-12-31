#include "strix/core/lm_head_plan.hpp"
#include "strix/core/screen_head_rot.hpp"
#include "strix/models/nemochonk/flash_screen_head_bind.hpp"
#include "strix/models/nemochonk/nano_screen_head_bind.hpp"

namespace {
using namespace strix::core::lm_head;
using enum Backend;
using enum Quant;

template<class Binding>
constexpr bool matches_binding() {
    constexpr auto p = plan({Binding::vocab, Binding::width, iu4_g64_soa, hip});
    return p.dense && p.iu4 && !p.q8 && p.primary_bytes == Binding::code_bytes &&
           p.scale_bytes == Binding::scale_count * 2 && p.row_stride_bytes == Binding::width / 2 &&
           p.scale_stride_bytes == Binding::width / 32 && p.primary_bytes % p.base_alignment == 0 &&
           p.weight_bytes == p.primary_bytes + p.scale_bytes;
}
static_assert(matches_binding<strix::nemochonk::NanoScreenHead>());
static_assert(matches_binding<strix::nemochonk::FlashScreenHead>());

namespace rot = strix::core::screen_head_rot;
constexpr auto nano = plan({rot::rows, rot::width, iu4_g64_soa, hip});
static_assert(nano.rotation(0) && nano.rotation(1) && !nano.rotation(2));
constexpr auto other = plan({262144, 3072, iu4_g64_soa, cuda});
static_assert(other.iu4 && !other.rot && !other.rot_pair);
constexpr auto flash = plan({262144, 5632, iu4_g64_soa, hip});
static_assert(!flash.rot && flash.rotation(1).refusal.find("3072") != std::string_view::npos);

constexpr auto qwen = plan({248320, 4096, q8_0, hip});
constexpr auto ds41 = plan({129280, 5120, q8_0, hip});
static_assert(qwen.q8 && qwen.row_stride_bytes == 4352 && qwen.weight_bytes == 248320U * 4352);
static_assert(ds41.q8 && ds41.base_alignment == 16 && ds41.row_stride_bytes == 5440 &&
              ds41.weight_bytes == 129280U * 5440 && !ds41.iu4 && !ds41.rot_pair);
static_assert(plan({163840, 4096, q8_0, cuda}).q8);
constexpr auto generic = plan({163840, 4096, iu4_g64_soa, hip});
static_assert(generic.dense && !generic.iu4 && !generic.rot && generic.weight_bytes == 163840U * 2176);
constexpr auto full = plan({163840, 4096, bf16, cuda});
static_assert(full.dense && !full.q8 && full.weight_bytes == 163840U * 8192);
static_assert(plan({1, 8192, q8_0, hip}).q8);
constexpr auto wide = plan({1, 8224, q8_0, hip});
static_assert(wide.dense && !wide.q8);
static_assert(!plan({1U << 30, 32, q8_0, hip}).q8);

constexpr bool rejected(Key key) {
    const auto p = plan(key);
    return !p.dense && !p.q8 && !p.iu4 && !p.rot && !p.rot_pair && !p.weight_bytes;
}
static_assert(rejected({0, 64, f16, hip}));
static_assert(rejected({1, 0, q8_0, hip}));
static_assert(rejected({1, 33, q8_0, cuda}));
static_assert(rejected({1, 96, iu4_g64_soa, hip}));
static_assert(rejected({1, 64, static_cast<Quant>(99), hip}));
static_assert(rejected({1, 64, f32, static_cast<Backend>(99)}));
constexpr auto limit = (std::numeric_limits<std::size_t>::max)();
static_assert(rejected({1, limit, f32, hip}));
static_assert(rejected({limit / 32, 64, iu4_g64_soa, hip}));
static_assert(rejected({limit, 32, q8_0, cuda}));
} // namespace

int main() {}
