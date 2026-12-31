#include "hip_prompt_projection.hpp"

#include "../hip_q8_rows_sites.hpp"
#include "../hip_dense_f16_tiled.hpp"
#include "strix/hip_check.hpp"

namespace strix::core::prompt_projection {
namespace {

struct PromptLinearF32 {
    using Input = float;
    q8_rows::Segments segments;
    const unsigned char* input0;
    std::uint64_t input_stride;
    std::uint32_t width, outputs, out_stride;
    float* out;
    const float* bias;
    bool round;

    __device__ void store(unsigned column, unsigned row, float value) const {
        out[std::size_t{row} * out_stride + column] =
            round ? ops::glu::epilogue<ops::glu::Round::bf16>(value, bias, column) : value;
    }
};

PromptLinearF32 site(const Q8Rows& v) {
    return {q8_rows::segments({{v.weights, v.outputs}}), reinterpret_cast<const unsigned char*>(v.input),
            std::uint64_t{v.input_stride} * sizeof(float), v.width, v.outputs, v.output_stride,
            v.output, v.bias, v.round_bf16};
}

}  // namespace

static_assert(kMinRows == q8_rows::tiled::kBM, "the published admission threshold follows kBM");

bool supports_q8_f16(const Q8Rows& v, std::uint32_t min_rows) {
    namespace tile = q8_rows::tiled;
    return v.rows != 0U && v.rows >= min_rows && view_contract(v) && tile::supported(site(v), v.rows, tile::kF32) &&
           hip::arch::detail::current_device_caps().rdna3_refusal.empty();
}

bool try_q8_f16(const Q8Rows& v, void* stream, std::uint32_t min_rows) {
    if (!supports_q8_f16(v, min_rows)) return false;
    namespace tile = q8_rows::tiled;
    // launch(site, rows, stream, any_order = false, mode = kF32, raster_m = 0, form_id = 0):
    // queued after the previous kernel; FP32 rows converted to FP16 inline (no scratch image);
    // raster 0 = the mode's default raster; form 0 = project_kernel with 128 x 128 blocks (8 waves
    // of 32 x 64) instead of the inline-A default form 3 (128 x 256). The explicit form also keeps
    // the STRIX_QPF2K_DENSE_FORM override off this route. Forms 0 and 3 share the K16 order and
    // the site's store (hip_dense_f16_tiled.hpp: same bits); form 0 is the pinned identity here.
    tile::launch(site(v), v.rows, static_cast<hipStream_t>(stream), false, tile::kF32, 0U, 0U);
    hip_check(hipGetLastError(), "Q8 FP16 prompt projection");
    return true;
}

}  // namespace strix::core::prompt_projection
