#include "strix/device/runtime.hpp"
#include "strix/exec/catalog.hpp"
#include "strix/hip/cdna4.hpp"

#include <array>

namespace {
using namespace strix;
namespace arch = hip::arch;
constexpr auto gpu = arch::kGfx950;
static_assert(gpu.target == arch::Target::Gfx950 && gpu.family == arch::Family::Cdna4 && !gpu.qualified);
static_assert(gpu.wave_size == 64U && gpu.mfma() && gpu.lds_bytes == 160U * 1024U);
static_assert(gpu.matrix_m == 16U && gpu.matrix_n == 16U && gpu.matrix_k == 32U);
static_assert(arch::launch_refusal("gfx950", 64, arch::LaunchRequirement::Wave32).find("wave32") !=
              std::string_view::npos);
static_assert(!arch::launch_refusal("gfx950", 32, arch::LaunchRequirement::Rdna3Layout).empty());
constexpr auto caps = lowprec::capabilities(lowprec::device_for_gfx("gfx950"));
using enum lowprec::MatrixClass;
static_assert(caps.device == lowprec::Device::cdna4 && caps.family == lowprec::InstructionFamily::cdna_mfma);
static_assert(caps.supports(fp8_e4m3) && caps.supports(fp8_e5m2) && !caps.supports(fp8_e4m3_fnuz));
static_assert(caps.supports(fp4) && caps.supports(mxfp4) && caps.supports(fp6));
static_assert(caps.instruction_tile(bf16) == lowprec::InstructionTile{16, 16, 32});
static_assert(arch::waves_per_block(gpu.target, 256) == 4);
using arch::cdna4_tile_fits;
static_assert(cdna4_tile_fits(fp16, 128, 192, 128, 256, 2));
static_assert(!cdna4_tile_fits(fp16, 128, 192, 128, 256, 2, 1));
static_assert(!cdna4_tile_fits(fp16, 128, 192, 128, 256, 2, 0, 65536));
static_assert(cdna4_tile_fits(fp8_e4m3, 32, 32, 32, 256, 1));
static_assert(cdna4_tile_fits(mxfp4, 32, 32, 128, 256, 1));
static_assert(!cdna4_tile_fits(mxfp4, 32, 32, 32, 256, 1));
static_assert(!cdna4_tile_fits(bf16, 32, 32, 16, 256, 1));
static_assert(!cdna4_tile_fits(bf16, 31, 32, 32, 256, 1));
static_assert(!cdna4_tile_fits(bf16, 32, 32, 32, 96, 1));
static_assert(!cdna4_tile_fits(bf16, 32, 32, 32, 256, 0));
static_assert(!cdna4_tile_fits(bf16, 0xfffffff0U, 32, 32, 256, 1));
}  // namespace

int main() {
    using namespace strix;
    if (device::arch_mask("gfx950") != device::ArchMask::gfx950) return 1;
    // Synthetic entry tests matching without registering a production binding.
    std::array entries{exec::Catalog::builtin_entries(exec::Backend::hip).front()};
    entries.front().arch = device::ArchMask::gfx950;
    exec::Catalog catalog;
    catalog.add(entries);
    device::Capabilities observed{};
    observed.hip_arch = "gfx950:xnack-";
    observed.wave_size = 64;
    if (catalog.find(entries.front().key, observed).size() != 1U) return 2;
    observed.wave_size = 32;
    return catalog.find(entries.front().key, observed).empty() ? 0 : 3;
}
