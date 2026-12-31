#include "strix/attn/dsa_mqa_traits.hpp"
#include "strix/attn/gdp_linear_attention.hpp"

using namespace strix::attn;
namespace {
constexpr DsaMqaTraits nano{16, 1, 256, 4, 128, 2048, true, true, true};
constexpr DsaMqaTraits flash{32, 1, 256, 8, 128, 2048, true, true, true};
constexpr DsaMqaTraits custom{48, 1, 192, 12, 96, 512, true, true, false};
constexpr DsaCapabilities small{nano, 16, 16, 16384, 2 * 16385 * 4, 0.044194174f};
constexpr DsaCapabilities large{flash, 16, 16, 16384, 8192, 0.03125f};
constexpr DsaCapabilities other{custom, 16, 16, 0, 4096, 0.125f};
constexpr auto boundary = plan_dsa(nano, small, 2047, 14338, 16385, 16, small.index_scale);
static_assert(boundary.supported() && boundary.chunk_rows == 2 && boundary.workspace_bytes == 131080);
static_assert(boundary.dense_rows == 1 && boundary.cached_rows == 14336 && boundary.general_rows == 1);
static_assert(plan_dsa(flash, large, 0, 1, 2048, 16, large.index_scale).supported());
static_assert(plan_dsa(custom, other, 512, 2, 1024, 16, other.index_scale).general_rows == 2);
static_assert(!plan_dsa(custom, other, 0, 1, 1025, 16, other.index_scale).supported());
static_assert(!plan_dsa(custom, other, 0, 1, 512, 8, other.index_scale).supported());
static_assert(!plan_dsa(custom, other, 0, 1, 512, 16, small.index_scale).supported());
static_assert(!plan_dsa(flash, small, 0, 1, 512, 16, small.index_scale).supported());
constexpr unsigned umax = std::numeric_limits<unsigned>::max();
static_assert(!plan_dsa(nano, small, umax, 1, umax, 16, small.index_scale).supported());
constexpr bool refused(DsaMqaTraits g) {
    return !plan_dsa(g, small, 0, 1, 128, 16, small.index_scale).refusal.empty();
}
static_assert(refused({16, 2, 256, 4, 128, 2048, true, true, true}));
static_assert(refused({16, 1, 256, 4, 128, 1024, true, true, true}));

using namespace gdp;
constexpr auto fp32 = StateDtype::fp32;
constexpr auto bf16 = StateDtype::bf16;
constexpr Geometry geom{24, 128, 64, 4, 3, -20, 1e-6f, true};
constexpr Capabilities cap{24, 128, 64, 4, 3, 32, true, fp32, 1056768};
constexpr auto sizes = plan(geom, fp32, cap);
static_assert(sizes.supported() && sizes.channels_per_head == 704 && sizes.workspace_bytes == 1056768);
static_assert(sizes.history_bytes == 270336 && sizes.recurrent_bytes == 786432);
static_assert(!plan(geom, bf16, cap).supported());
static_assert(!plan({24, 128, 64, 4, 1, -20, 1e-6f, true}, fp32, cap).supported());
static_assert(!plan({24, 128, 64, 5, 3, -20, 1e-6f, true}, fp32, cap).supported());
constexpr Geometry flash_geom{40, 128, 64, 4, 3, -20, 1e-6f, true};
static_assert(plan(flash_geom, fp32, {40, 128, 64, 4, 3, 32, true, fp32, 1761280}).workspace_bytes ==
              1761280);
static_assert(!plan(flash_geom, fp32, cap).supported());
static_assert(!plan(geom, fp32, {24, 128, 64, 4, 3, 32, false, fp32, 1056768}).supported());
constexpr Geometry alt{12, 96, 48, 3, 2, -10, 1e-5f};
constexpr Capabilities alt_cap{12, 96, 48, 3, 2, 16, false, bf16, 145152};
static_assert(plan(alt, bf16, alt_cap).workspace_bytes == 145152);
static_assert(!plan(alt, bf16, {12, 96, 48, 3, 2, 32, false, bf16, 145152}).supported());
static_assert(!plan(alt, bf16, {12, 96, 48, 3, 2, 16, false, bf16, 145151}).supported());
static_assert(!state_sizes({1, umax, umax, 1, umax, -1, 1, true}, fp32).supported());
static_assert(!state_sizes({1, 1U << 31, 1U << 30, 1U << 29, 1, -1, 1}, fp32).supported());
} // namespace

int main() {
    return gdp::State(geom).recurrent().size_bytes() == sizes.recurrent_bytes ? 0 : 1;
}
