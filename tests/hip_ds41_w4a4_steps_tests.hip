// DS41 W4A4 streamed image on the device against the host build it replaces, bit for bit: banks of the DS41 storage
// (IQ2_XXS gate / up, Q2_K down; random blocks with finite scales), the resident step table searched on the device
// (grouped_iu4a4_csr::hip::enqueue_stream_gguf_steps, the policy's mse_clip rule; amax; and the 16-level mse_s16 rule of
// STRIX_DS41_W4A4_WEIGHT, signed steps and codes in [-8, 7]) against the host build of
// the earlier binding (strix::ds41::decode_* rows + grouped_iu4a4_csr::build_matrix), then the codes the pass encodes at
// those steps (enqueue_stream_gguf) against the host build's codes. Skip = 77 without a HIP device.
#include "strix/hip/legacy_intrinsics.hpp"  // STRIX_HIP_WMMA_IU4 of core/iu4a4_dense.hpp (included by the CSR binding)
#include "moe_core/grouped_iu4a4_csr.hpp"
#include "strix/ds41_formats.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <span>
#include <vector>

namespace {
namespace csr = strix::moe_core::grouped_iu4a4_csr;
namespace ds41 = strix::ds41;
namespace i4 = strix::moe_core::grouped_iu4_g64;

constexpr unsigned kExperts = 3U, kHidden = 1024U, kInter = 512U;

void ok(hipError_t e, const char* what) {
    if (e == hipSuccess) return;
    std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(e));
    std::exit(1);
}
template <class T>
T* upload(const std::vector<T>& v) {
    void* p = nullptr;
    ok(hipMalloc(&p, std::max<std::size_t>(v.size(), 1U) * sizeof(T)), "hipMalloc");
    ok(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice), "upload");
    return static_cast<T*>(p);
}
template <class T>
std::vector<T> download(const T* p, std::size_t n) {
    std::vector<T> v(n);
    ok(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost), "download");
    return v;
}
void store_half(std::uint8_t* at, float v) {
    const _Float16 h = static_cast<_Float16>(v);
    std::memcpy(at, &h, 2U);
}
// rows x width elements of `block_bytes` blocks (256 elements each), random bytes with finite positive scales.
std::vector<std::uint8_t> bank(std::size_t rows, unsigned width, bool iq2, std::mt19937& rng) {
    const std::size_t block_bytes = iq2 ? ds41::iq2_xxs_block_bytes : ds41::q2_k_block_bytes;
    std::vector<std::uint8_t> b(rows * (width / ds41::super_block_elements) * block_bytes);
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> scale(0.0005F, 0.002F);
    for (auto& v : b) v = static_cast<std::uint8_t>(byte(rng));
    for (std::size_t at = 0; at < b.size(); at += block_bytes) {
        if (iq2) {
            store_half(b.data() + at, scale(rng));
        } else {
            store_half(b.data() + at + 80U, scale(rng));
            store_half(b.data() + at + 82U, scale(rng));
        }
    }
    return b;
}
void decode_row(const std::uint8_t* row, unsigned width, bool iq2, float* out) {
    for (std::size_t blk = 0; blk < width / ds41::super_block_elements; ++blk) {
        const std::span<float, ds41::super_block_elements> o(out + blk * ds41::super_block_elements, ds41::super_block_elements);
        if (iq2)
            ds41::decode_iq2_xxs(std::span<const std::uint8_t, ds41::iq2_xxs_block_bytes>(row + blk * ds41::iq2_xxs_block_bytes,
                                                                                         ds41::iq2_xxs_block_bytes), o);
        else
            ds41::decode_q2_k(std::span<const std::uint8_t, ds41::q2_k_block_bytes>(row + blk * ds41::q2_k_block_bytes, ds41::q2_k_block_bytes),
                              o);
    }
}
}  // namespace

int main() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count == 0) return 77;
    static_assert(csr::supported(kHidden, kInter));
    std::mt19937 rng(20261211U);
    const std::size_t gate_row = (kHidden / ds41::super_block_elements) * ds41::iq2_xxs_block_bytes;
    const std::size_t down_row = (kInter / ds41::super_block_elements) * ds41::q2_k_block_bytes;
    const auto gate = bank(std::size_t{kExperts} * kInter, kHidden, true, rng), up = bank(std::size_t{kExperts} * kInter, kHidden, true, rng),
               down = bank(std::size_t{kExperts} * kHidden, kInter, false, rng);
    csr::hip::StoredExperts w{};
    w.gate = {upload(gate), std::size_t{kInter} * gate_row, gate_row};
    w.up = {upload(up), std::size_t{kInter} * gate_row, gate_row};
    w.down = {upload(down), std::size_t{kHidden} * down_row, down_row};
    w.gate_up_type = strix::hip_ggml::type_iq2_xxs;
    w.down_type = strix::hip_ggml::type_q2_k;
    const std::size_t gcb = i4::code_bytes(kHidden, 2U * kInter), gsc = i4::rot_step_count(kHidden, 2U * kInter);
    const std::size_t dcb = i4::code_bytes(kInter, kHidden), dsc = i4::rot_step_count(kInter, kHidden);
    const auto layout = csr::stream_layout(kExperts, kHidden, kInter, true);
    void* raw = nullptr;
    ok(hipMalloc(&raw, layout.bytes + 256U), "scratch");
    auto* scratch = static_cast<std::uint8_t*>(raw);
    int failures = 0;
    for (const auto rule : {csr::rot::WeightRule::mse_clip, csr::rot::WeightRule::amax, csr::rot::WeightRule::mse_s16}) {
        // Host build of the earlier binding: DS41's decoders, build_matrix (codes and steps).
        std::vector<std::uint8_t> gc(std::size_t{kExperts} * gcb, 0U), dc(std::size_t{kExperts} * dcb, 0U);
        std::vector<float> table(csr::step_table_floats(kExperts, kHidden, kInter, true));
        for (unsigned e = 0; e < kExperts; ++e) {
            csr::build_matrix([&](unsigned r, float* out) {
                const bool is_up = r >= kInter;
                const std::size_t row = std::size_t{e} * kInter + (is_up ? r - kInter : r);
                decode_row((is_up ? up : gate).data() + row * gate_row, kHidden, true, out);
            }, kHidden, 2U * kInter, kInter, rule, gc.data() + e * gcb, table.data() + e * gsc);
            csr::build_matrix([&](unsigned r, float* out) {
                decode_row(down.data() + (std::size_t{e} * kHidden + r) * down_row, kInter, false, out);
            }, kInter, kHidden, 0U, rule, dc.data() + e * dcb, table.data() + kExperts * gsc + e * dsc);
        }
        // Device: the step table, then the codes at those steps.
        void* sp = nullptr;
        ok(hipMalloc(&sp, table.size() * sizeof(float)), "steps");
        auto* steps = static_cast<float*>(sp);
        ok(csr::hip::enqueue_stream_gguf_steps(w, kExperts, kHidden, kInter, true, rule, rule, steps, nullptr), "device steps");
        ok(csr::hip::enqueue_stream_gguf(w, kExperts, kHidden, kInter, true, steps, scratch, nullptr, rule, rule), "device codes");
        ok(hipDeviceSynchronize(), "sync");
        const auto got_steps = download(steps, table.size());
        const auto got_codes = download(scratch, layout.bytes);
        std::size_t step_diff = 0;
        for (std::size_t i = 0; i < table.size(); ++i) step_diff += std::memcmp(&table[i], &got_steps[i], 4U) != 0 ? 1U : 0U;
        const bool codes_same = std::memcmp(got_codes.data() + layout.gate_up_codes, gc.data(), gc.size()) == 0 &&
                                std::memcmp(got_codes.data() + layout.down_codes, dc.data(), dc.size()) == 0;
        std::printf("ds41 w4a4 streamed image (IQ2_XXS / Q2_K, %s): %zu of %zu steps differ, codes %s the host build\n",
                    csr::rot::identity(rule), step_diff, table.size(), codes_same ? "equal" : "DIFFER from");
        failures += step_diff != 0U || !codes_same ? 1 : 0;
        ok(hipFree(sp), "free");
    }
    if (failures != 0) return 1;
    std::puts("ds41 w4a4 device step table: ok");
    return 0;
}
