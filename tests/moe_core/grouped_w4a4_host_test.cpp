// Host test of the grouped W4A4 expert tile (moe_core/grouped_w4a4.hpp, sm_120 maps in arch/sm120/grouped_w4a4_layout.hpp).
// 1. Admission: the Inkling-class shapes are admitted, misaligned / oversize / ragged ones refused.
// 2. Fragment simulation: the kernel's stage copy plan, fragment register reads and accumulator map, fed through the PTX ISA
//    semantics of mma.sync m16n8k64 kind::mxf4nvf4 scale_vec::4X (A row-major: a_i = row g + 8 (i & 1), k 8 t + 32 (i >> 1) + j;
//    B: b_i = column g, k 8 t + 32 i + j; scale of A row m from lane 4 (m % 8) + m / 8, of B column n from lane 4 n; byte b of
//    a scale word = inputs 16 b ..), give every live (row, output) exactly once, equal (double, same k order) to the scalar
//    product of the canonical operands; padding rows are zero and never stored.
#include "moe_core/grouped_calibration.hpp"
#include "moe_core/grouped_dispatch.hpp"
#include "moe_core/grouped_w4a4.hpp"
#include "strix/core/dense_prefill.hpp"
#include "moe_core/grouped_mxfp8.hpp"
#include "cuda/core/arch/sm120/grouped_w4a4_layout.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <string_view>
#include <vector>

// The host build declares the BF16 row combine without a body (its launch is device code); the small-M dispatch fixture
// below completes it with a recording launch.
namespace strix::moe_core::grouped_dispatch {
struct Bf16Combine {
    static int launch(const grouped_rows::CombineArgs& args, int stream);
};
}  // namespace strix::moe_core::grouped_dispatch

namespace {

namespace gw = strix::moe_core::grouped_w4a4;
namespace lay = strix::cuda::core::grouped_w4a4::sm120;
namespace packed = strix::weight::microscaled;

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what);
    }
}

// Fused small-M body admission: the shared form rule (expert_small_m::fused_decline) and the dispatch's fallback to the
// split body, decided before anything is enqueued; after the fused body was entered a refusal stays a step error.
namespace fused_fixture {
namespace gd = strix::moe_core::grouped_dispatch;
namespace sm = strix::moe_core::expert_small_m;
namespace act = strix::moe_core::expert_activation;
namespace gemm = strix::moe_core::expert_gemm;

struct Args {
    bool mxfp8{};
    const unsigned* ids{};
    unsigned rows{}, top_k{}, experts{}, hidden{}, intermediate{};
    const std::uint32_t* csr_combine_rows{};
    const float* csr_weights{};
    const unsigned* failure{};
    const packed::PackedMatrix* matrices{};
    std::uint8_t* arena{};
    const float* input{};
    std::uint8_t* token_image{};
    gw::ScaleRule rule{gw::ScaleRule::nearest};
    float gate_cap{}, up_cap{};
};
bool same(const Args& a, const Args& b) {
    return a.mxfp8 == b.mxfp8 && a.rows == b.rows && a.top_k == b.top_k && a.experts == b.experts && a.hidden == b.hidden &&
           a.intermediate == b.intermediate && a.failure == b.failure && a.rule == b.rule && a.gate_cap == b.gate_cap &&
           a.up_cap == b.up_cap && (a.token_image == nullptr) == (b.token_image == nullptr);
}

struct Calls {
    std::vector<std::string> order;
    Args last{};
    int fused_status = 0;
} calls;

struct Backend {
    using Status = int;
    using Stream = int;
    using SmallMArgs = Args;
    static constexpr Status success = 0, invalid_value = 1, launch_failure = 2;
    static Status small_m_gate(const Args& a, bool* fused, Stream) {
        calls.order.emplace_back("gate");
        calls.last = a;
        *fused = false;
        return success;
    }
    static Status small_m_down(const Args&, Stream) {
        calls.order.emplace_back("down");
        return success;
    }
    static Status small_m_fused(const Args& a, float*, Stream) {
        calls.order.emplace_back("fused");
        calls.last = a;
        return calls.fused_status;
    }
};
struct SplitOnlyBackend {
    using Status = int;
    using Stream = int;
    using SmallMArgs = Args;
    static constexpr Status success = 0, invalid_value = 1;
    static constexpr auto small_m_gate = Backend::small_m_gate;
    static constexpr auto small_m_down = Backend::small_m_down;
};

struct ActivationArgs {
    float* fp32;
    std::uint16_t* bf16;
    unsigned rows, width, stride, out_stride;
    const unsigned* failure;
};
struct OtherCombine {
    static int launch(const strix::moe_core::grouped_rows::CombineArgs&, int) {
        calls.order.emplace_back("combine");
        return 0;
    }
};

template <class CombineT, packed::MatrixFormat Format, act::Form ActForm, float Gate, float Up>
struct Config {
    static constexpr unsigned top_k = 2U, experts = 8U, hidden = 256U, intermediate = 128U;
    static constexpr packed::MatrixFormat format(unsigned) { return Format; }
    struct Activation {
        static constexpr act::Form form = ActForm;
        static constexpr float gate_cap = Gate, up_cap = Up;
        static int launch(const ActivationArgs&, int) {
            calls.order.emplace_back("activation");
            return 0;
        }
    };
    using Combine = CombineT;
};
constexpr auto nv = packed::MatrixFormat::nvfp4;
constexpr auto mx = packed::MatrixFormat::mxfp8;
constexpr auto swiglu = act::Form::softcapped_swiglu;
using NvFused = Config<gd::Bf16Combine, nv, swiglu, 10.0F, 12.0F>;
using MxFused = Config<gd::Bf16Combine, mx, swiglu, 10.0F, 12.0F>;
using NvOtherCombine = Config<OtherCombine, nv, swiglu, 10.0F, 12.0F>;
using MxGelu = Config<gd::Bf16Combine, mx, act::Form::gelu_tanh, 0.0F, 0.0F>;
using NvHugeCaps = Config<gd::Bf16Combine, nv, swiglu, 1.0e30F, 1.0e30F>;

struct Launch {
    unsigned rows = 5U;
    gw::Activations activations = gw::Activations::nvfp4;
    std::size_t arena_bytes = 0U;  // 0: the fused layout of `rows`
    gemm::Body body = gemm::Body::grouped_fused;
};

template <class C, class B = Backend>
int run(const Launch& l) {
    calls.order.clear();
    calls.last = {};
    const unsigned rows = l.rows;
    std::vector<unsigned> ids(std::size_t{rows} * C::top_k, 0U);
    std::vector<std::uint32_t> combine_rows(ids.size(), 0U);
    std::vector<float> weights(ids.size(), 0.5F), input(std::size_t{rows} * C::hidden, 1.0F), output(input.size(), 0.0F);
    std::vector<gd::ExpertWeights> matrices(C::experts);
    const std::size_t bytes = l.arena_bytes != 0U
        ? l.arena_bytes
        : sm::layout(rows, C::top_k, C::experts, C::hidden, C::intermediate, true).bytes;
    std::vector<std::uint8_t> arena(bytes, 0U), image(4096U, 0U);
    unsigned failure = 0U;
    gd::DevicePlan plan{};
    plan.physical_layer = 0U;
    plan.rows = rows;
    plan.combine_rows = combine_rows;
    plan.assignment_weights = weights;
    plan.failure = &failure;
    plan.activations = l.activations;
    gd::Workspace ws{};
    ws.small_m.arena = arena;
    ws.nvfp4 = image;
    const auto status = gd::detail::enqueue_small_m<C, B>(plan, input, output, ws, ids, matrices, l.body, 0);
    // Nothing a test above reads may outlive the vectors.
    calls.last.ids = nullptr;
    calls.last.arena = nullptr;
    calls.last.input = nullptr;
    calls.last.failure = nullptr;
    return status;
}

const std::vector<std::string> kSplitActivated{"gate", "activation", "down", "combine"};
const std::vector<std::string> kFused{"fused"};

std::size_t decline_rows(std::string_view reason) {
    std::size_t n = 0U;
    for (const auto& d : strix::profile::process_declines().snapshot())
        if (d.lever == gemm::kOverrideEnv && d.requested == "fused" && d.reason == reason) ++n;
    return n;
}

void run_all() {
    using D = sm::FusedDecline;
    const auto nearest = gw::ScaleRule::nearest, mse = gw::ScaleRule::mse;
    // 1. The shared form rule.
    check(sm::fused_decline({true, true, false, 10.0F, 12.0F, nearest, true}) == D::none, "fused: NVFP4 softcapped admitted");
    check(sm::fused_decline({true, true, true, 10.0F, 12.0F, mse, true}) == D::none,
          "fused: MXFP8 ignores the NVFP4 scale rule");
    check(sm::fused_decline({false, true, false, 10.0F, 12.0F, nearest, true}) == D::backend, "fused: no backend body");
    check(sm::fused_decline({true, false, true, 10.0F, 12.0F, nearest, true}) == D::combine, "fused: other combine");
    check(sm::fused_decline({true, true, true, 0.0F, 0.0F, nearest, true}) == D::activation, "fused: not softcapped");
    check(sm::fused_decline({true, true, false, std::numeric_limits<float>::infinity(), 12.0F, nearest, true}) ==
              D::activation, "fused: infinite cap");
    check(sm::fused_decline({true, true, false, -1.0F, 12.0F, nearest, true}) == D::activation, "fused: negative cap");
    check(sm::fused_decline({true, true, false, 10.0F, 12.0F, mse, true}) == D::scale_rule, "fused: NVFP4 mse rule");
    check(sm::fused_decline({true, true, false, 1.0e30F, 1.0e30F, nearest, true}) == D::row_scale,
          "fused: NVFP4 row scale overflows");
    check(sm::fused_decline({true, true, true, 1.0e30F, 1.0e30F, nearest, true}) == D::none,
          "fused: MXFP8 keeps its per-32 scales (no common row scale)");
    check(sm::fused_decline({true, true, true, 10.0F, 12.0F, nearest, false}) == D::arena, "fused: arena too small");
    check(sm::fused_row_scale(10.0F, 12.0F) == (10.0F * 12.0F) / gw::kRowScaleDiv, "fused: row scale expression");

    // 2. Dispatch: admitted forms enter only the fused body, with the caps and the rule.
    calls.fused_status = Backend::success;
    check(run<NvFused>({}) == Backend::success && calls.order == kFused && calls.last.gate_cap == 10.0F &&
              calls.last.up_cap == 12.0F && calls.last.rule == nearest && calls.last.token_image != nullptr,
          "dispatch: NVFP4 fused admitted");
    check(run<MxFused>({5U, gw::Activations::mxfp8}) == Backend::success && calls.order == kFused &&
              calls.last.mxfp8 && calls.last.gate_cap == 10.0F, "dispatch: MXFP8 fused admitted");

    // 3. Declined forms run the split body with the arguments a direct split launch gets (no fused call first).
    const auto split_matches = [](auto direct, auto fallback, const char* what) {
        const int ds = direct();
        const auto order = calls.order;
        const auto args = calls.last;
        const int fs = fallback();
        check(ds == Backend::success && fs == Backend::success && order == calls.order && same(args, calls.last) &&
                  std::find(calls.order.begin(), calls.order.end(), "fused") == calls.order.end(), what);
    };
    const auto mse_reason = sm::fused_decline_reason(D::scale_rule);
    const std::size_t mse_rows = decline_rows(mse_reason);
    split_matches([] { return run<NvFused>({5U, gw::Activations::nvfp4_mse, 0U, gemm::Body::grouped_w4a4}); },
                  [] { return run<NvFused>({5U, gw::Activations::nvfp4_mse}); }, "dispatch: NVFP4 mse falls back to split");
    check(calls.order == kSplitActivated && calls.last.rule == mse, "dispatch: mse split keeps its rule");
    check(decline_rows(mse_reason) == 1U && mse_rows <= 1U, "dispatch: mse decline recorded once");
    split_matches([] { return run<NvOtherCombine>({5U, gw::Activations::nvfp4, 0U, gemm::Body::grouped_w4a4}); },
                  [] { return run<NvOtherCombine>({}); }, "dispatch: other combine falls back to split");
    split_matches([] { return run<MxGelu>({5U, gw::Activations::mxfp8, 0U, gemm::Body::grouped_mxfp8}); },
                  [] { return run<MxGelu>({5U, gw::Activations::mxfp8}); }, "dispatch: MXFP8 non-swiglu falls back");
    check(calls.last.gate_cap == 0.0F && calls.last.up_cap == 0.0F, "dispatch: MXFP8 non-SwiGLU has no epilogue caps");
    split_matches([] { return run<MxFused>({5U, gw::Activations::mxfp8, 0U, gemm::Body::grouped_mxfp8}); },
                  [] { return run<MxFused, SplitOnlyBackend>({5U, gw::Activations::mxfp8}); },
                  "dispatch: backend without fused body falls back");
    check(calls.last.gate_cap == 10.0F && calls.last.up_cap == 12.0F, "dispatch: MXFP8 split receives the SwiGLU caps");
    split_matches([] { return run<NvHugeCaps>({5U, gw::Activations::nvfp4, 0U, gemm::Body::grouped_w4a4}); },
                  [] { return run<NvHugeCaps>({}); }, "dispatch: NVFP4 overflowing row scale falls back");
    const auto split_bytes = sm::layout(5U, NvFused::top_k, NvFused::experts, NvFused::hidden, NvFused::intermediate).bytes;
    check(split_bytes < sm::layout(5U, 2U, 8U, 256U, 128U, true).bytes, "fixture: the fused layout is larger");
    split_matches([&] { return run<NvFused>({5U, gw::Activations::nvfp4, split_bytes, gemm::Body::grouped_w4a4}); },
                  [&] { return run<NvFused>({5U, gw::Activations::nvfp4, split_bytes}); },
                  "dispatch: split-sized arena falls back");
    check(decline_rows(sm::fused_decline_reason(D::arena)) == 1U, "dispatch: arena decline recorded");
    check(run<NvFused>({5U, gw::Activations::nvfp4, split_bytes - 256U}) == Backend::invalid_value && calls.order.empty(),
          "dispatch: an arena too small for either body is refused before any launch");

    // 4. A refusal after the fused body was entered is the step's error: no split launch over its arena.
    calls.fused_status = Backend::launch_failure;
    check(run<NvFused>({}) == Backend::launch_failure && calls.order == kFused, "dispatch: fused failure is fatal");
    calls.fused_status = Backend::invalid_value;
    check(run<MxFused>({5U, gw::Activations::mxfp8}) == Backend::invalid_value && calls.order == kFused,
          "dispatch: fused refusal after entry is not retried");
    calls.fused_status = Backend::success;

    // 5. Non-fused bodies record no fused decline.
    const auto before = strix::profile::process_declines().snapshot().size();
    check(run<NvFused>({5U, gw::Activations::nvfp4, 0U, gemm::Body::grouped_w4a4}) == Backend::success &&
              calls.order == kSplitActivated && strix::profile::process_declines().snapshot().size() == before,
          "dispatch: split body records no decline");
}
}  // namespace fused_fixture

void expert_calibration() {
    namespace cal = strix::weight::calib;
    cal::MomentSet moments(1U, cal::MomentLayout::diagonal);
    constexpr std::array ids{1U, 2U};
    const strix::moe_core::grouped_dispatch::ExpertCalibration capture{moments, moments.add_window(ids), "expert."};
    constexpr std::array offsets{0U, 2U, 2U, 3U};
    constexpr std::array gather{1U, 0U, 1U};
    using strix::weight::scalar_float::bf16_encode;
    const std::array gate{bf16_encode(1.0F), bf16_encode(2.0F), bf16_encode(3.0F), bf16_encode(4.0F)};
    const std::array down{bf16_encode(5.0F), bf16_encode(6.0F), bf16_encode(7.0F)};
    capture.record(false, 2U, offsets, gather, gate);
    capture.record(true, 1U, offsets, {}, down);
    const auto& inputs = moments.inputs();
    check(inputs.size() == 4U, "only nonempty expert inputs captured");
    if (inputs.size() != 4U) return;
    check(inputs[0].consumers == std::vector<std::string>{"expert.0.gate.weight", "expert.0.up.weight"} &&
          inputs[0].rows == 2U && inputs[0].diagonal(0) == 10.0 && inputs[0].diagonal(1) == 20.0 &&
          inputs[1].name == "expert.2.gate.weight" && inputs[1].rows == 1U &&
          inputs[1].diagonal(0) == 9.0 && inputs[1].diagonal(1) == 16.0,
          "gate operand gathered by expert and attributed to both consumers");
    check(inputs[2].name == "expert.0.down.weight" && inputs[2].window_rows[0] == 2U &&
          inputs[2].diagonal(0) == 61.0 && inputs[3].diagonal(0) == 49.0,
          "down operand already arranged in expert order");
}

double e2m1(unsigned nibble) {
    static constexpr double mag[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    return (nibble & 8U) ? -mag[nibble & 7U] : mag[nibble & 7U];
}
double e4m3(std::uint8_t code) { return static_cast<double>(strix::weight::scalar_float::e4m3(code)); }
unsigned nibble(const std::uint8_t* row, unsigned k) { return (row[k / 2U] >> (4U * (k & 1U))) & 15U; }
// Bytes [offset, offset + n) of the simulated stage; an out-of-stage offset is a map defect.
std::uint8_t* slot(std::vector<std::uint8_t>& stage, std::size_t offset, std::size_t n) {
    if (offset > stage.size() || n > stage.size() - offset) {
        std::printf("FAIL stage offset %zu + %zu outside %zu bytes\n", offset, n, stage.size());
        std::exit(1);
    }
    return stage.data() + offset;
}

void admission() {
    alignas(16) static std::uint8_t codes[2304 * 1152];
    alignas(16) static std::uint8_t scales[2304 * 144];
    alignas(16) static std::uint16_t input[64 * 2304];
    alignas(16) static float output[64 * 2304];
    const packed::PackedMatrix w{codes, scales, 2304, 2304, 0.5F, packed::RowOrder::contiguous};
    gw::TileRows tile{w, input, output, 2304, 2304, 64};
    check(gw::fits_tile(tile, 2304, 2304), "gate-up 2304 -> 2304 admitted");
    const packed::PackedMatrix down_w{codes, scales, 2304, 1152, 0.5F, packed::RowOrder::contiguous};
    gw::TileRows down{down_w, input, output, 1152, 2304, 64};
    check(gw::fits_tile(down, 1152, 2304), "down 1152 -> 2304 admitted");
    gw::TileRows big = tile;
    big.rows = 128;
    check(gw::fits_tile(big, 2304, 2304), "128 rows admitted (one CTA)");
    big.rows = 129;
    check(!gw::fits_tile(big, 2304, 2304), "129 rows refused");
    gw::TileRows ragged = tile;
    ragged.weights.columns = 2320;
    ragged.input_row = 2320;
    check(!gw::fits_tile(ragged, 2320, 2304), "inputs % 128 != 0 refused");
    gw::TileRows misaligned = tile;
    misaligned.weights.block_scales = scales + 4;
    check(!gw::fits_tile(misaligned, 2304, 2304), "scale rows off 8 bytes refused");
    check(!gw::fits_tile(tile, 2304, 2304 + 64), "outputs % 128 != 0 refused");

    alignas(256) static std::uint8_t image_bytes[gw::image_layout(512, 2304).bytes];
    const auto image = gw::make_image(image_bytes, 512, 2304);
    check(gw::fits_image(image, 2304) && gw::fits_image(gw::make_image(image_bytes, 512, 1152), 1152), "image admitted");
    check(image.code_row == 1152 && image.scale_row == 144, "image strides");
    gw::Args args{{&tile, 1, 2304, 2304, nullptr, nullptr, 64}, input, image};
    check(gw::fits(args), "args admitted");
    args.tiles.max_tile_rows = 128;
    check(gw::fits(args), "max_tile_rows of a 128-row plan admitted");
    args.tiles.max_tile_rows = 129;
    check(!gw::fits(args), "max_tile_rows above the plan tile refused");
    args.tiles.max_tile_rows = 64U;
    args.store_bf16_activation = true;
    args.tiles.gate_cap = args.tiles.up_cap = 5.0F;
    check(!gw::fits(args), "fused gate-up requires a BF16 destination");
    args.tiles.rebase_to = input;
    check(gw::fits(args), "fused gate-up accepts the shared activation plane");
    args.tile.stages = 2U;
    check(!gw::fits(args), "fused gate-up refuses a stage count it does not implement");
}

struct DecodeBanks {
    static constexpr unsigned hidden = 256U, intermediate = 128U, experts = 1U;
    static constexpr unsigned top_k = 1U, layers = 3U, max_rows = 128U;
    static constexpr auto format(unsigned layer) {
        return layer == 0U ? packed::MatrixFormat::nvfp4 : packed::MatrixFormat::mxfp8;
    }
};

void decode_binding() {
    namespace dispatch = strix::moe_core::grouped_dispatch;
    namespace lp = strix::lowprec;
    using A = gw::Activations;
    alignas(16) const std::uint8_t code[16]{}, scale[16]{};
    const dispatch::ExpertWeights weights{
        {code, scale, 256U, 256U, 1.F, packed::RowOrder::contiguous},
        {code, scale, 256U, 128U, 1.F, packed::RowOrder::contiguous}};
    auto rejected = weights;
    rejected.down.block_scales = scale + 1U;
    const auto bank = [&](unsigned layer) {
        return std::span<const dispatch::ExpertWeights>(layer == 1U ? &rejected : &weights, 1U);
    };
    const auto format = [](unsigned layer) {
        return layer == 2U ? packed::MatrixFormat::affine4 : DecodeBanks::format(layer);
    };
    const auto caps = lp::block_scaled_decode_capability(lp::capabilities(lp::Device::sm_120));
    const auto nvfp4 = dispatch::bind_block_scaled_decode<DecodeBanks>(caps, 1U, bank, format);
    check(nvfp4.operands == std::array{A::nvfp4, A::bf16, A::bf16} && nvfp4.nvfp4_layers == 1U &&
              nvfp4.mxfp8_layers == 0U && nvfp4.workspace_bytes != 0U,
          "one-row decode binds matching banks and rejects misaligned or substituted storage");
    const auto aligned_bank = [&](unsigned) { return std::span(&weights, 1U); };
    const auto both = dispatch::bind_block_scaled_decode<DecodeBanks>(caps, 64U, aligned_bank, format);
    check(both.operands == std::array{A::nvfp4, A::mxfp8, A::bf16} && both.mxfp8_layers == 1U &&
              both.workspace_bytes >= gw::mxfp8_image_bytes(64U, 64U, DecodeBanks::hidden, DecodeBanks::intermediate),
          "wide decode shares a workspace sized for both native images");
    const auto unavailable = dispatch::bind_block_scaled_decode<DecodeBanks>({}, 64U, aligned_bank, format);
    check(unavailable.workspace_bytes == 0U && unavailable.operands == std::array{A::bf16, A::bf16, A::bf16},
          "an unavailable device leaves the incumbent projection selected");
}

void decode_descriptor_geometry() {
    using strix::moe_core::device_grouped::tile_bound;
    using strix::moe_core::grouped_dispatch::block_scaled_descriptor_rows;
    static_assert(gw::narrow_decode_tile(1U, true) == gw::Tile{16U, 64U, 3U, 2U});
    static_assert(gw::narrow_decode_tile(16U, false) == gw::Tile{16U, 32U, 3U, 2U});
    static_assert(gw::narrow_decode_tile(17U, false) == gw::Tile{64U, 64U, 3U, 2U});
    static_assert(gw::narrow_decode_tile(65U, true) == gw::Tile{128U, 64U, 3U, 2U});
    static_assert(gw::valid_tile(gw::narrow_decode_tile(1U, false)));
    static_assert(gw::fused_gate_tile(gw::narrow_decode_tile(1U, true)));
    static_assert(!gw::fused_gate_tile(gw::narrow_decode_tile(1U, false)));
    static_assert(gw::select_decode_tile({}, 1U, true) == gw::Tile{16U, 128U, 2U});
    static_assert(gw::select_decode_tile({}, 17U, true) == gw::Tile{64U, 128U, 3U});
    static_assert(gw::select_decode_tile({}, 64U, true) == gw::Tile{64U, 128U, 3U});
    static_assert(gw::select_decode_tile({}, 65U, true) == gw::Tile{});
    static_assert(gw::select_decode_tile({}, 2U, false) == gw::Tile{});
    static_assert(gw::select_decode_tile({32U, 128U, 2U}, 1U, true) == gw::Tile{32U, 128U, 2U});
    static_assert(gw::select_decode_tile({64U, 64U, 3U}, 2U, true) == gw::Tile{64U, 64U, 3U});
    constexpr unsigned top_k = 8U, experts = 128U, incumbent = 128U;
    constexpr unsigned capacity = tile_bound(4096U, top_k, experts, incumbent);
    for (const unsigned rows : {1U, 8U, 32U, 64U, 256U})
        check(block_scaled_descriptor_rows(rows, top_k, experts, capacity, incumbent) == 16U,
              "sparse decode or verify fits a short descriptor");
    check(block_scaled_descriptor_rows(512U, top_k, experts, capacity, incumbent) == 64U,
          "512-row verify uses one 64-row slice for each descriptor");
    check(block_scaled_descriptor_rows(1024U, top_k, experts, capacity, incumbent) == 64U,
          "denser routing uses a larger panel");
    const unsigned medium_capacity = tile_bound(256U, top_k, experts, 32U);
    check(block_scaled_descriptor_rows(256U, top_k, experts, medium_capacity, incumbent) == 64U,
          "capacity fallback skips the explicit-only 32-row tile");
    for (const unsigned rows : {32U, 64U, 256U, 512U}) {
        const unsigned tight = tile_bound(rows, top_k, experts, incumbent);
        const auto panel = block_scaled_descriptor_rows(rows, top_k, experts, tight, incumbent);
        check(panel <= incumbent && tile_bound(rows, top_k, experts, panel) <= tight,
              "skewed routing fits the reserved descriptors without allocations");
    }
}

// BF16 tile panel: the block-scaled rule with 4x the mean (Inkling2 mini geometry: top-8 over 128 experts).
void bf16_panel_geometry() {
    using strix::moe_core::device_grouped::tile_bound;
    namespace d = strix::moe_core::grouped_dispatch;
    constexpr unsigned top_k = 8U, experts = 128U, incumbent = 128U;
    constexpr unsigned capacity = tile_bound(4096U, top_k, experts, incumbent);
    // the block-scaled rule is the headroom-1 case of the shared rule
    for (const unsigned rows : {1U, 8U, 64U, 256U, 512U, 1024U, 4096U})
        check(d::block_scaled_descriptor_rows(rows, top_k, experts, capacity, incumbent) ==
              d::panel_descriptor_rows(rows, top_k, experts, capacity, incumbent, 1U),
              "block-scaled panel is the shared rule at headroom 1");
    // 1..64 rows (spec C1..C8 verify, plain C1..C64): the 16-row decode body; 65..256: r64; above: unchanged 128
    for (unsigned rows = 1U; rows <= 64U; ++rows)
        check(d::bf16_panel_descriptor_rows(rows, top_k, experts, capacity, incumbent) == 16U,
              "1..64 routed rows take the 16-row panel");
    for (const unsigned rows : {65U, 128U, 256U})
        check(d::bf16_panel_descriptor_rows(rows, top_k, experts, capacity, incumbent) == 64U,
              "65..256 routed rows take the 64-row panel");
    for (const unsigned rows : {257U, 512U, 4096U})
        check(d::bf16_panel_descriptor_rows(rows, top_k, experts, capacity, incumbent) == 128U,
              "above 256 routed rows the incumbent cut stays");
    // a tight reservation lifts the panel (never more descriptors than reserved); never above the incumbent
    for (const unsigned rows : {8U, 64U, 128U, 256U, 512U}) {
        const unsigned tight = tile_bound(rows, top_k, experts, incumbent);
        const auto panel = d::bf16_panel_descriptor_rows(rows, top_k, experts, tight, incumbent);
        check(panel <= incumbent && tile_bound(rows, top_k, experts, panel) <= tight,
              "tight BF16 reservation keeps the descriptor bound");
        check(d::bf16_panel_descriptor_rows(rows, top_k, experts, capacity, 16U) <= 16U, "never above the incumbent");
    }
    check(d::panel_descriptor_rows(64U, top_k, experts, capacity, incumbent, 0U) == incumbent &&
          d::panel_descriptor_rows(0U, top_k, experts, capacity, incumbent, 4U) == incumbent,
          "degenerate inputs keep the incumbent");
    static_assert(d::bf16_panel_requested("1") && !d::bf16_panel_requested("0") && !d::bf16_panel_requested("") &&
                  !d::bf16_panel_requested("10") && !d::bf16_panel_requested("on") && !d::bf16_panel_requested(nullptr));
}

namespace moe = strix::moe_core;
namespace dispatch = moe::grouped_dispatch;

struct ResidentPlanProbe {
    moe::device_grouped::Args plan{};
    unsigned submissions = 0U;
    unsigned fail_at = 0U;
    std::array<gw::Args, 2U> projections{};
    unsigned next_projection = 0U;

    int submit() { return ++submissions == fail_at ? 2 : 0; }
};

struct ResidentPlanBackend : dispatch::CudaBackend {
    using Status = int;
    using Stream = ResidentPlanProbe*;
    static constexpr int success = 0, invalid_value = 1;
    static const char* status_message(int status) { return status == 2 ? "fixture launch error" : "invalid value"; }

    template<unsigned, unsigned>
    struct Planner {
        static constexpr std::size_t scratch_bytes(unsigned) { return sizeof(unsigned); }
    };
    template<unsigned, unsigned>
    static int materialize(const moe::device_grouped::Args& plan, std::span<unsigned>, Stream probe) {
        probe->plan = plan;
        return probe->submit();
    }

    template<class T>
    static int quantize_w4a4(const gw::QuantizeArgs<T>& args, Stream probe, gw::ScaleRule) {
        return gw::fits_quantize(args.output, args.width, args.terms) ? probe->submit() : invalid_value;
    }
    static int quantize_mxfp8(const gw::QuantizeArgs<float>& args, Stream probe) {
        return gw::fits_mxfp8_image(args.output, args.width) ? probe->submit() : invalid_value;
    }
    static int launch_w4a4(const gw::Args& args, Stream probe) {
        if (!args.adaptive_decode_rows || !gw::fits(args)) return invalid_value;
        probe->projections.at(probe->next_projection++) = args;
        return probe->submit();
    }
    static int launch_mxfp8_image(const gw::Args& args, Stream probe) {
        if (!args.adaptive_decode_rows || !gw::fits_mxfp8(args)) return invalid_value;
        probe->projections.at(probe->next_projection++) = args;
        return probe->submit();
    }
    static int gather(const moe::grouped_rows::GatherArgs&, Stream) { return invalid_value; }
    template<packed::MatrixFormat>
    static int launch_projection(const moe::grouped_microscaled::Args&, Stream) { return invalid_value; }
};

struct ResidentPlanConfig {
    static constexpr unsigned hidden = 2304U, intermediate = 1152U, experts = 128U;
    static constexpr unsigned top_k = 8U, layers = 2U, max_rows = 512U;
    static constexpr auto format(unsigned layer) {
        return layer == 0U ? packed::MatrixFormat::nvfp4 : packed::MatrixFormat::mxfp8;
    }
    struct Activation {
        static constexpr auto form = moe::expert_activation::Form::softcapped_swiglu;
        static constexpr float gate_cap = 5.0F, up_cap = 5.0F;
        static int launch(const moe::expert_activation::Args&, ResidentPlanProbe*) { return 1; }
    };
    struct Combine {
        static int launch(const moe::grouped_rows::CombineArgs&, ResidentPlanProbe* probe) { return probe->submit(); }
    };
};

void resident_decode_plan() {
    namespace csr = moe::device_grouped;
    namespace lp = strix::lowprec;
    using Config = ResidentPlanConfig;
    using Backend = ResidentPlanBackend;
    constexpr unsigned max_rows = Config::max_rows, hidden = Config::hidden, inner = Config::intermediate;
    constexpr unsigned top_k = Config::top_k, experts = Config::experts, assignments = max_rows * top_k;
    constexpr unsigned capacity = csr::tile_bound(4096U, top_k, experts, Backend::rows_per_tile);
    constexpr auto extent = dispatch::workspace_requirement<Config>(max_rows, gw::Activations::mxfp8);
    alignas(256) static std::array<std::uint8_t, extent.nvfp4> image{};
    alignas(16) const std::uint8_t codes[16]{}, scales[16]{};
    std::array<dispatch::ExpertWeights, experts> host_bank;
    host_bank.fill({{codes, scales, 2U * inner, hidden, 1.F, packed::RowOrder::interleaved_halves},
                    {codes, scales, hidden, inner, 1.F, packed::RowOrder::contiguous}});
    const auto caps = lp::block_scaled_decode_capability(lp::capabilities(lp::Device::sm_120));
    const auto binding = dispatch::bind_block_scaled_decode<Config>(caps, max_rows,
        [&](unsigned) { return std::span(host_bank); }, Config::format);
    check(binding.operands == std::array{gw::Activations::nvfp4, gw::Activations::mxfp8} &&
          binding.workspace_bytes == image.size(), "resident decode binds both stored formats");

    // The device bank's contents are inaccessible to host admission in production.
    // An empty shadow catches an accidental rescan of device descriptors here.
    const std::array<dispatch::ExpertWeights, experts> device_bank{};
    std::vector<std::uint16_t> bf16(extent.bf16);
    std::vector<float> fp32(extent.fp32), input(std::size_t{max_rows} * hidden), output(input.size());
    std::vector<float> logits(std::size_t{max_rows} * experts);
    std::array<float, experts> bias{};
    std::array<float, assignments> route_weights{}, sorted_weights{};
    std::array<unsigned, assignments> ids{}, assignment_rows{}, route_slots{}, combine{};
    std::array<unsigned, max_rows> status{};
    std::array<unsigned, 1> scratch{};
    std::array<unsigned, experts + 1U> offsets{};
    std::array<unsigned, experts> touched{};
    std::array<unsigned, capacity> by_tile{};
    std::array<unsigned, capacity + 1U> begins{};
    std::array<gw::TileRows, capacity> gate_up{}, down{};
    unsigned tile_count = 0U, failure = 0U;
    const csr::CsrTables tables{offsets.data(), touched.data(), by_tile.data(), begins.data(),
                               assignment_rows.data(), route_slots.data()};
    const csr::Output planned{sorted_weights.data(), combine.data(), gate_up.data(), down.data(),
                              &tile_count, &failure, capacity};
    const dispatch::RouteBuffers route{ids, status, scratch, route_weights};
    const auto select = [](auto, auto, auto, unsigned, ResidentPlanProbe* probe) { return probe->submit(); };
    const auto run = [&](unsigned layer, unsigned rows, std::span<std::uint8_t> bytes,
                         ResidentPlanProbe& probe, unsigned reserved_tiles = 0U) {
        auto output_plan = planned;
        if (reserved_tiles != 0U) output_plan.tile_capacity = reserved_tiles;
        return dispatch::enqueue_resident<Config, Backend>(layer, rows, input, logits, bias, output, route,
            device_bank, tables, output_plan, {bf16, fp32, {}, bytes}, &probe, dispatch::LogitExtent::at_least,
            select, moe::grouped_microscaled::Decode::reference, binding.operands[layer],
            moe::grouped_microscaled::Schedule::automatic, {}, moe::grouped_microscaled::Form::bf16_tile,
            false, nullptr, true);
    };
    for (unsigned rows = 1U; rows <= max_rows; ++rows) {
        const auto panel = gw::adaptive_decode_rows_enabled()
            ? dispatch::block_scaled_descriptor_rows(rows, top_k, experts, capacity, Backend::rows_per_tile)
            : Backend::rows_per_tile;
        for (unsigned layer = 0U; layer < Config::layers; ++layer) {
            ResidentPlanProbe probe;
            const auto need = dispatch::workspace_requirement<Config>(rows, binding.operands[layer]);
            check(run(layer, rows, std::span(image).first(need.nvfp4), probe) == Backend::success,
                  "block-scaled resident launch fits its exact workspace");
            check(probe.plan.matrices == device_bank.data() && probe.plan.rows == rows &&
                  probe.plan.rows_per_tile == panel &&
                  probe.plan.out.tile_capacity == csr::tile_bound(rows, top_k, experts, panel) &&
                  probe.submissions == (layer == 0U ? 7U : 6U),
                  "resident plan forwards device metadata and complete dispatch");
        }
    }
    // Match the warm-up transition from NVFP4 to MXFP8 with the exact two-row
    // descriptor reservation and the same resident arena for both visits.
    constexpr unsigned warm_rows = 2U, warm_tiles = warm_rows * top_k;
    ResidentPlanProbe nvfp4_warm, mxfp8_warm;
    check(run(0U, warm_rows, image, nvfp4_warm, warm_tiles) == Backend::success &&
          run(1U, warm_rows, image, mxfp8_warm, warm_tiles) == Backend::success,
          "two-row warm-up transitions between admitted banks without reading device descriptors");
    const auto& [gate, down_projection] = mxfp8_warm.projections;
    check(mxfp8_warm.plan.out.tile_capacity == warm_tiles && mxfp8_warm.next_projection == 2U &&
          gate.tiles.max_tile_rows == warm_rows && down_projection.tiles.max_tile_rows == warm_rows &&
          gate.activated.codes == image.data() + gw::mxfp8_layout(warm_rows, hidden).bytes &&
          down_projection.input.codes == gate.activated.codes && down_projection.input.scales == gate.activated.scales,
          "two-row MXFP8 gate and down share the disjoint assignment image");
    auto& declines = strix::profile::process_declines();
    declines.clear();
    ResidentPlanProbe short_image;
    const auto two_rows = dispatch::workspace_requirement<Config>(2U, binding.operands[1U]);
    check(run(1U, 2U, std::span(image).first(two_rows.nvfp4 - 1U), short_image) == Backend::invalid_value &&
          short_image.submissions == 0U, "short image declines before any work is queued");
    ResidentPlanProbe failed_launch{.fail_at = 4U};
    check(run(1U, 2U, image, failed_launch) == 2 && failed_launch.submissions == 4U,
          "launch failure stops the remaining projections and combine");
    const auto receipts = declines.snapshot();
    check(receipts.size() == 2U && receipts[0].reason.find("workspace") != std::string::npos &&
          receipts[1].reason == "MXFP8 gate-up projection: fixture launch error" &&
          receipts[1].regime == "layer=1 rows=2", "early and backend declines record the failing stage");
    declines.clear();

    // BF16 tile panel through enqueue_resident: the plan the device CSR receives (materialize) carries the re-cut with the
    // whole reservation, the incumbent cut without the bind, and no re-cut for a block-scaled call or a staged schedule.
    const auto run_bf16 = [&](unsigned rows, bool panel, ResidentPlanProbe& probe,
                              moe::grouped_microscaled::Schedule schedule = moe::grouped_microscaled::Schedule::automatic) {
        return dispatch::enqueue_resident<Config, Backend>(0U, rows, input, logits, bias, output, route,
            device_bank, tables, planned, {bf16, fp32, {}, {}}, &probe, dispatch::LogitExtent::at_least,
            select, moe::grouped_microscaled::Decode::reference, gw::Activations::bf16, schedule, {},
            moe::grouped_microscaled::Form::bf16_tile, false, nullptr, false, {}, false, panel);
    };
    for (const unsigned rows : {1U, 8U, 64U, 128U, 256U, 512U}) {
        ResidentPlanProbe off, on, staged;
        (void)run_bf16(rows, false, off);
        (void)run_bf16(rows, true, on);
        (void)run_bf16(rows, true, staged, moe::grouped_microscaled::Schedule::staged);
        const auto want = dispatch::bf16_panel_descriptor_rows(rows, top_k, experts, capacity, Backend::rows_per_tile);
        check(off.plan.rows == rows && off.plan.rows_per_tile == Backend::rows_per_tile &&
              off.plan.out.tile_capacity == capacity, "BF16 tile without the bind keeps the incumbent cut");
        check(on.plan.rows == rows && on.plan.rows_per_tile == want &&
              on.plan.out.tile_capacity == csr::tile_bound(rows, top_k, experts, want),
              "BF16 tile panel re-cuts the CSR inside the reservation");
        check(staged.plan.rows_per_tile == Backend::rows_per_tile, "a staged schedule keeps the incumbent cut");
    }
    declines.clear();
}

struct Case {
    unsigned outputs, inputs, rows, first;
    packed::RowOrder order;
};

template <unsigned Rows = lay::kRows>
void simulate(const Case& c, std::mt19937& rng) {
    using Layout = lay::TileLayout<lay::kOutputs, Rows>;
    constexpr unsigned threads = Layout::threads;
    constexpr unsigned fragments = Layout::row_fragments;
    constexpr unsigned stage_rows = lay::kOutputs + Rows;
    constexpr unsigned stage_bytes = (lay::kOutputs + Rows) * lay::kRowBytes;
    const unsigned out_total = c.outputs, k_total = c.inputs, image_rows = c.first + c.rows + 3U;
    std::vector<std::uint8_t> w_codes(std::size_t{out_total} * k_total / 2U), w_scales(std::size_t{out_total} * k_total / 16U);
    std::vector<std::uint8_t> x_codes(std::size_t{image_rows} * k_total / 2U), x_scales(std::size_t{image_rows} * k_total / 16U);
    std::uniform_int_distribution<int> byte(0, 255), scale(0x20, 0x50);  // positive finite E4M3 scales
    for (auto& b : w_codes) b = static_cast<std::uint8_t>(byte(rng));
    for (auto& b : x_codes) b = static_cast<std::uint8_t>(byte(rng));
    for (auto& b : w_scales) b = static_cast<std::uint8_t>(scale(rng));
    for (auto& b : x_scales) b = static_cast<std::uint8_t>(scale(rng));
    const unsigned w_code_row = k_total / 2U, w_scale_row = k_total / 16U;
    std::vector<int> seen(std::size_t{c.rows} * out_total, 0);
    const unsigned rows = std::min(c.rows, Rows), rows8 = lay::scale_copy_rows(rows),
                   rows16 = lay::code_copy_rows(rows);
    constexpr unsigned kAcc = 4U * fragments * 4U;  // acc[mt][nt][z] per lane
    for (unsigned block = 0; block < out_total / lay::kOutputs; ++block) {
        const unsigned first_output = block * lay::kOutputs;
        std::vector<double> acc(std::size_t{threads} * kAcc, 0.0);  // [warp][lane][mt nt z]
        std::vector<int> touched(acc.size(), 0);
        std::vector<std::uint8_t> smem(stage_bytes, 0xA5);  // one stage slot; bytes never copied are flagged when read
        std::vector<std::uint8_t> written(stage_bytes, 0);
        for (unsigned stage = 0; stage < k_total / lay::kStageInputs; ++stage) {
            for (unsigned thread = 0; thread < threads; ++thread) {
                for (unsigned j = 0; j < 4U * stage_rows / threads; ++j) {
                    const auto ch = lay::code_chunk<lay::kOutputs, Rows>(thread, j);
                    if (ch.activation && ch.row >= rows16) continue;  // not issued: never read
                    const std::size_t off = lay::stage_offset(ch.activation, ch.row, 16U * ch.part);
                    std::uint8_t* dst = slot(smem, off, 16);
                    std::memset(written.data() + off, 1, 16);
                    if (ch.activation) {
                        if (ch.row < rows)
                            std::memcpy(dst, x_codes.data() + (c.first + ch.row) * std::size_t{w_code_row} +
                                                 lay::kCodeBytes * stage + 16U * ch.part, 16);
                        else std::memset(dst, 0, 16);
                    } else {
                        const auto row = packed::physical_row(c.order, out_total, first_output + ch.row);
                        std::memcpy(dst, w_codes.data() + row * w_code_row + lay::kCodeBytes * stage + 16U * ch.part, 16);
                    }
                }
                for (unsigned j = 0; thread + j * threads < stage_rows; ++j) {
                    const auto ch = lay::scale_chunk<lay::kOutputs, Rows>(thread, j);
                    if (ch.activation && ch.row >= rows8) continue;
                    const std::size_t off = lay::stage_offset(ch.activation, ch.row, lay::kScaleOffset);
                    std::uint8_t* dst = slot(smem, off, 8);
                    std::memset(written.data() + off, 1, 8);
                    if (ch.activation) {
                        if (ch.row < rows)
                            std::memcpy(dst, x_scales.data() + (c.first + ch.row) * std::size_t{w_scale_row} +
                                                 lay::kScaleBytes * stage, 8);
                        else std::memset(dst, 0, 8);
                    } else {
                        const auto row = packed::physical_row(c.order, out_total, first_output + ch.row);
                        std::memcpy(dst, w_scales.data() + row * w_scale_row + lay::kScaleBytes * stage, 8);
                    }
                }
            }
            bool stale = false;
            const auto word = [&](unsigned offset) {
                std::uint32_t v;
                std::memcpy(&v, slot(smem, offset, 4), 4);
                for (unsigned i = 0; i < 4U; ++i) stale = stale || written[offset + i] == 0;
                return v;
            };
            // ldmatrix m8n8 x4 b16: lane l receives, in register j, word l % 4 of the 16-byte row addressed by lane 8 j + l / 4.
            const auto ldsm = [&](const unsigned (&addr)[32], std::uint32_t (&r)[32][4]) {
                for (unsigned l = 0; l < 32U; ++l)
                    for (unsigned j = 0; j < 4U; ++j) {
                        const unsigned row_addr = addr[8U * j + l / 4U];
                        if (row_addr % 16U != 0U) check(false, "ldmatrix row address 16-byte aligned");
                        r[l][j] = word(row_addr + 4U * (l % 4U));
                    }
            };
            for (unsigned warp = 0; warp < threads / 32U; ++warp) {
                const unsigned live = lay::live_blocks<lay::kOutputs, Rows>(warp, rows);
                if (live == 0U) continue;
                for (unsigned kb = 0; kb < 2U; ++kb) {
                    std::uint32_t a[4][32][4], b[fragments / 2U][32][4], sa[32][4], sb[32][fragments];
                    for (unsigned mt = 0; mt < 4U; ++mt) {
                        unsigned addr[32];
                        for (unsigned l = 0; l < 32U; ++l)
                            addr[l] = lay::stage_offset(false, lay::ldsm_a_row(warp, mt, l), lay::ldsm_a_byte(kb, l));
                        ldsm(addr, a[mt]);
                    }
                    for (unsigned p = 0; p < fragments / 2U; ++p) {
                        if (2U * p >= live) continue;
                        unsigned addr[32];
                        for (unsigned l = 0; l < 32U; ++l)
                            addr[l] = lay::stage_offset(true, lay::ldsm_b_row<lay::kOutputs, Rows>(warp, p, l), lay::ldsm_b_byte(kb, l));
                        ldsm(addr, b[p]);
                    }
                    for (unsigned l = 0; l < 32U; ++l) {
                        for (unsigned mt = 0; mt < 4U; ++mt)
                            sa[l][mt] = word(lay::stage_offset(false, lay::a_scale_row(warp, mt, l), lay::scale_byte(kb)));
                        for (unsigned nt = 0; nt < live; ++nt)
                            sb[l][nt] = word(lay::stage_offset(true, lay::b_scale_row<lay::kOutputs, Rows>(warp, nt, l), lay::scale_byte(kb)));
                    }
                    // ISA semantics of one m16n8k64 per (mt, nt < live): element maps of the fragments.
                    for (unsigned mt = 0; mt < 4U; ++mt) {
                        for (unsigned nt = 0; nt < live; ++nt) {
                            const auto breg = [&](unsigned l, unsigned i) { return b[nt / 2U][l][2U * (nt % 2U) + i]; };
                            double d[16][8] = {};
                            for (unsigned m = 0; m < 16U; ++m) {
                                for (unsigned n = 0; n < 8U; ++n) {
                                    double sum = 0.0;
                                    for (unsigned k = 0; k < 64U; ++k) {
                                        const unsigned la = 4U * (m % 8U) + k % 32U / 8U, ia = (m / 8U) + 2U * (k / 32U);
                                        const unsigned lb = 4U * n + k % 32U / 8U, ib = k / 32U;
                                        const unsigned na = (a[mt][la][ia] >> (4U * (k % 8U))) & 15U;
                                        const unsigned nbits = (breg(lb, ib) >> (4U * (k % 8U))) & 15U;
                                        const double scale_a = e4m3(static_cast<std::uint8_t>(sa[4U * (m % 8U) + m / 8U][mt] >> (8U * (k / 16U))));
                                        const double scale_b = e4m3(static_cast<std::uint8_t>(sb[4U * n][nt] >> (8U * (k / 16U))));
                                        sum += e2m1(na) * scale_a * (e2m1(nbits) * scale_b);
                                    }
                                    d[m][n] = sum;
                                }
                            }
                            for (unsigned lane = 0; lane < 32U; ++lane)
                                for (unsigned z = 0; z < 4U; ++z) {
                                    const std::size_t i = (std::size_t{warp} * 32U + lane) * kAcc + (mt * fragments + nt) * 4U + z;
                                    acc[i] += d[lane / 4U + 8U * (z >> 1U)][2U * (lane % 4U) + (z & 1U)];
                                    ++touched[i];
                                }
                        }
                    }
                }
            }
            if (stale) check(false, "every fragment / scale word read was copied (or zero-filled) in a stage");
        }
        // Epilogue map vs the scalar product of the canonical operands (same k order: 64-blocks ascending, k ascending).
        for (unsigned warp = 0; warp < threads / 32U; ++warp) {
            for (unsigned lane = 0; lane < 32U; ++lane) {
                for (unsigned mt = 0; mt < 4U; ++mt) {
                    for (unsigned nt = 0; nt < fragments; ++nt) {
                        for (unsigned z = 0; z < 4U; ++z) {
                            const unsigned row = lay::acc_row<lay::kOutputs, Rows>(warp, nt, lane, z);
                            const unsigned o = first_output + lay::acc_output(warp, mt, lane, z);
                            const std::size_t i = (std::size_t{warp} * 32U + lane) * kAcc + (mt * fragments + nt) * 4U + z;
                            const double got = acc[i];
                            if (row >= rows) {
                                if (got != 0.0) check(false, "padding row accumulates zero");
                                continue;
                            }
                            if (touched[i] != static_cast<int>(2U * (k_total / lay::kStageInputs))) {
                                check(false, "a live row's accumulator receives one MMA per 64-input block");
                                return;
                            }
                            ++seen[std::size_t{row} * out_total + o];
                            const auto prow = packed::physical_row(c.order, out_total, o);
                            const std::uint8_t* wr = w_codes.data() + prow * w_code_row;
                            const std::uint8_t* xr = x_codes.data() + (c.first + row) * std::size_t{w_code_row};
                            double want = 0.0;
                            for (unsigned blk = 0; blk < k_total / 64U; ++blk) {
                                double part = 0.0;
                                for (unsigned k = 64U * blk; k < 64U * blk + 64U; ++k)
                                    part += e2m1(nibble(wr, k)) * e4m3(w_scales[prow * w_scale_row + k / 16U]) *
                                            (e2m1(nibble(xr, k)) * e4m3(x_scales[(c.first + row) * std::size_t{w_scale_row} + k / 16U]));
                                want += part;
                            }
                            if (got != want) {
                                std::printf("  row %u output %u got %.17g want %.17g\n", row, o, got, want);
                                check(false, "fragment product equals the canonical product");
                                return;
                            }
                        }
                    }
                }
            }
        }
    }
    for (int s : seen)
        if (s != 1) {
            check(false, "every live (row, output) produced exactly once");
            return;
        }
}

}  // namespace

// Copy plan of one stage with 1 or 2 activation terms: every code / scale byte of the weight block and of each term's activation
// block (stage rows 128 t .. 128 t + 127) is written by exactly one chunk, row padding never, nothing outside stage_bytes(terms);
// term t's block sits t kXBytes after term 0 (the kernel's fragment offsets).
void copy_plan_terms() {
    for (unsigned terms = 1U; terms <= 2U; ++terms) {
        std::vector<int> hits(lay::stage_bytes(terms), 0);
        bool inside = true;
        const auto mark = [&](std::size_t off, unsigned n) {
            if (off + n > hits.size()) inside = false;
            else for (unsigned i = 0; i < n; ++i) ++hits[off + i];
        };
        for (unsigned thread = 0; thread < lay::kThreads; ++thread) {
            for (unsigned j = 0; j < lay::code_chunks(terms); ++j) {
                const auto ch = lay::code_chunk(thread, j);
                if (ch.activation && ch.row >= terms * lay::kRows) inside = false;
                mark(lay::stage_offset(ch.activation, ch.row, 16U * ch.part), 16U);
            }
            for (unsigned j = 0; j < lay::scale_chunks(terms); ++j) {
                if (!lay::has_scale_chunk(thread, j, terms)) continue;
                const auto ch = lay::scale_chunk(thread, j);
                if (ch.activation && ch.row >= terms * lay::kRows) inside = false;
                mark(lay::stage_offset(ch.activation, ch.row, lay::kScaleOffset), lay::kScaleBytes);
            }
        }
        bool exact = inside;
        for (std::size_t byte = 0; byte < hits.size(); ++byte) {
            const unsigned in_row = static_cast<unsigned>(byte % lay::kRowBytes);
            exact = exact && hits[byte] == (in_row < lay::kScaleOffset + lay::kScaleBytes ? 1 : 0);
        }
        check(exact, terms == 1U ? "one-term copy plan covers the stage exactly once" : "two-term copy plan covers the stage exactly once");
        check(lay::stage_offset(true, lay::kRows + 5U, 32U) == lay::stage_offset(true, 5U, 32U) + lay::kXBytes &&
                  lay::smem_bytes(terms) <= 99U * 1024U && lay::code_chunks(1U) == lay::kCodeChunksPerThread &&
                  lay::scale_chunks(1U) == 1U && lay::has_scale_chunk(lay::kThreads - 1U),
              "term blocks at kXBytes strides, shared memory within 99 KiB, one-term plan unchanged");
    }
}

// The stage-copy extents the kernel and the simulation share: at 1, 8, 17 and 33 live rows the x4 B load reads the partner n8
// block past the last live one, so code rows run to the next multiple of 16 (rows 8..15 at one live row) while scale rows stop at
// the next multiple of 8. A code extent that stops at a multiple of 8 fails here.
void copy_extents() {
    const struct {
        unsigned rows, code, scale;
    } pinned[] = {{1U, 16U, 8U}, {8U, 16U, 8U}, {17U, 32U, 24U}, {33U, 48U, 40U}, {128U, 128U, 128U}};
    for (const auto& p : pinned) {
        check(lay::code_copy_rows(p.rows) == p.code, "code rows copied up to a multiple of 16");
        check(lay::scale_copy_rows(p.rows) == p.scale, "scale rows copied up to a multiple of 8");
    }
    for (unsigned rows = 1; rows <= lay::kRows; ++rows) {
        const unsigned code = lay::code_copy_rows(rows), scale = lay::scale_copy_rows(rows);
        check(code % 16U == 0U && code >= rows && code < rows + 16U && code <= lay::kRows, "code extent");
        check(scale % 8U == 0U && scale >= rows && scale < rows + 8U && code >= scale, "scale extent");
    }
}

void measured_tile_policy() {
    constexpr unsigned valid[] = {0U, 1U, 15U, 16U, 17U, 63U, 64U, 65U, 127U, 128U, 129U};
    constexpr auto histogram = strix::moe_core::grouped_microscaled::row_histogram(valid);
    static_assert(histogram.live_rows == 625U && histogram.panels64 == 15U &&
                  histogram.panels128 == 11U && histogram.max_rows == 129U);
    constexpr gw::TileRegime regime{histogram, 256U, 384U, 8192U, gw::Activations::nvfp4_mse_r2, gw::Leg::down};
    constexpr gw::TileReceipt receipts[] = {
        {regime, {64U, 64U, 2U}, 0U},
        {regime, {64U, 64U, 3U}, 90U},
        {regime, {128U, 64U, 3U}, 80U},
        {regime, {64U, 128U, 3U}, 80U},
    };
    constexpr gw::Tile images[] = {{64U, 64U, 3U}, {128U, 64U, 3U}, {64U, 128U, 3U}};
    static_assert(gw::resolve_tile(regime, 100U, receipts, images) == gw::Tile{128U, 64U, 3U});
    static_assert(gw::resolve_tile(regime, 80U, receipts, images) == gw::Tile{});
    static_assert(gw::resolve_tile(regime, 100U, receipts, {}) == gw::Tile{});
    auto incompatible = regime;
    incompatible.workspace_bytes /= 2U;
    check(gw::resolve_tile(incompatible, 100U, receipts, images) == gw::Tile{}, "limited workspace keeps the incumbent");
    incompatible = regime;
    incompatible.leg = gw::Leg::gate_up;
    check(gw::resolve_tile(incompatible, 100U, receipts, images) == gw::Tile{}, "projection receipts are independent");
    incompatible = regime;
    incompatible.k += 1U;
    check(gw::resolve_tile(incompatible, 100U, receipts, images) == gw::Tile{}, "K tails retain incumbent selection");
}

namespace {

namespace mx = strix::core::mxfp8_quant;

std::uint8_t reference_scale(float amax) {
    if (amax == 0.F) return 127U;
    for (int code = 0; code < 255; ++code)
        if (std::ldexp(448.0, code - 127) >= static_cast<double>(amax))
            return static_cast<std::uint8_t>(code);
    return 254U;
}

double reference_fp8(unsigned code) {
    const unsigned exponent = (code / 8U) % 16U, fraction = code % 8U;
    const double magnitude = exponent == 0U ? std::ldexp(static_cast<double>(fraction), -9)
                           : std::ldexp(1.0 + static_cast<double>(fraction) / 8.0, static_cast<int>(exponent) - 7);
    return code < 128U ? magnitude : -magnitude;
}

std::uint8_t reference_code(float value, std::uint8_t scale) {
    const double normalized = std::ldexp(static_cast<double>(std::fabs(value)), 127 - static_cast<int>(scale));
    unsigned best = 0U;
    for (unsigned code = 1U; code <= 126U; ++code) {
        const double distance = std::abs(reference_fp8(code) - normalized);
        const double incumbent = std::abs(reference_fp8(best) - normalized);
        if (distance < incumbent || (distance == incumbent && code % 2U == 0U)) best = code;
    }
    return static_cast<std::uint8_t>(best + (std::signbit(value) ? 128U : 0U));
}

void mxfp8_vectors() {
    const auto check_block = [](float amax) {
        const auto scale = mx::block_scale(amax);
        check(scale == reference_scale(amax), "UE8M0 scale agrees with exhaustive search");
        for (unsigned i = 0U; i < 32U; ++i) {
            const float magnitude = amax * (static_cast<float>(i) / 31.F);
            const float value = i % 2U == 0U ? -magnitude : magnitude;
            check(mx::encode(value, scale) == reference_code(value, scale), "E4M3 code agrees with exhaustive search");
        }
    };
    check_block(0.F);
    check_block(std::numeric_limits<float>::denorm_min());
    check_block(std::numeric_limits<float>::max());
    for (int exponent = -135; exponent < 120; ++exponent) {
        const float boundary = std::ldexp(448.F, exponent);
        check_block(std::nextafter(boundary, 0.F));
        check_block(boundary);
        check_block(std::nextafter(boundary, std::numeric_limits<float>::infinity()));
    }
    check(mx::encode(1.0625F, 127U) == 0x38U && mx::encode(1.1875F, 127U) == 0x3aU, "E4M3 half ties round to even");
    check(mx::encode(-0.F, 127U) == 0x80U, "E4M3 negative zero preserves its sign");
}

void mxfp8_layout_round_trip() {
    constexpr unsigned tokens = 3U, assignments = 11U, hidden = 384U, intermediate = 128U;
    constexpr auto offset = gw::mxfp8_layout(tokens, hidden).bytes;
    constexpr auto bytes = gw::mxfp8_image_bytes(tokens, assignments, hidden, intermediate);
    alignas(256) std::array<std::uint8_t, bytes> storage{}, serialized{};
    const auto test_image = [&](std::size_t start, unsigned rows, unsigned width) {
        const auto image = gw::make_mxfp8_image(storage.data() + start, rows, width);
        check(gw::fits_mxfp8_image(image, width) && image.code_row == width && image.scale_row == width / 32U,
              "MXFP8 image has canonical aligned strides");
        const auto scale_offset = start + gw::mxfp8_layout(rows, width).scales;
        for (unsigned row = 0U; row < rows; ++row) {
            for (unsigned col = 0U; col < width; ++col) {
                const auto scale = static_cast<std::uint8_t>(124U + (row + col / 32U) % 7U);
                const auto code = static_cast<std::uint8_t>((row * 67U + col * 3U) % 127U);
                image.scales[row * image.scale_row + col / 32U] = scale;
                image.codes[row * image.code_row + col] = code;
                serialized[scale_offset + row * (width / 32U) + col / 32U] = scale;
                serialized[start + row * width + col] = code;
            }
        }
    };
    test_image(0U, tokens, hidden);
    test_image(offset, assignments, intermediate);
    check(storage == serialized, "MXFP8 token and assignment images round trip with stable byte offsets");

    std::array<bool, 128U> seen{};
    for (unsigned byte = 0U; byte < 128U; byte += 4U) {
        const unsigned src = strix::core::dense_prefill::row_e4m3_logical_column(byte);
        for (const auto col : {src, src + 1U, src + 8U, src + 9U}) {
            check(col < seen.size() && !seen[col], "FP8 dense fragment permutation is one-to-one");
            seen[col] = true;
        }
    }
    check(std::ranges::all_of(seen, [](bool bit) { return bit; }), "FP8 dense fragment permutation covers K128");
    if (failures == 0) std::puts("MXFP8_HOST scale_vectors and byte_layout PASS");
}

namespace prefill_operand_fixture {
namespace gd = strix::moe_core::grouped_dispatch;
using F = packed::MatrixFormat;

struct NoA8Backend {};
struct A8OnlyBackend {
    static constexpr bool supports_a8 = true;
};
struct Int4OnlyBackend {
    static constexpr bool supports_int4_g128 = true;
};
struct W4A4Backend : gd::CudaBackend {
    static int launch_w4a4(const gw::Args&, int) { return 0; }
};
struct MixedConfig {
    static constexpr unsigned hidden = 256U, intermediate = 256U, experts = 4U, layers = 4U;
    static constexpr F format(unsigned layer) {
        return layer == 0U ? F::int4_g128
             : layer == 1U ? F::q4_k
             : layer == 2U ? F::nvfp4
                           : F::q8_0;
    }
};
struct NarrowInt4Config {
    static constexpr unsigned hidden = 128U, intermediate = 128U, experts = 2U, layers = 2U;
    static constexpr F format(unsigned layer) { return layer == 0U ? F::int4_g128 : F::q4_k; }
};
struct BadShapeInt4Config {
    static constexpr unsigned hidden = 192U, intermediate = 128U, experts = 2U, layers = 1U;
    static constexpr F format(unsigned) { return F::int4_g128; }
};
}  // namespace prefill_operand_fixture

void prefill_operand_binding() {
    namespace gd = strix::moe_core::grouped_dispatch;
    namespace mp = strix::profile::moe_prefill;
    using namespace prefill_operand_fixture;
    using R = packed::RowOrder;
    using O = mp::Operand;

    static_assert(gd::a8_block_columns(F::int4_g128) == 128U);
    static_assert(gd::a8_block_columns(F::q4_k) == 256U && gd::a8_block_columns(F::q6_k) == 256U &&
                  gd::a8_block_columns(F::iq4_xs) == 256U);
    static_assert(gd::a8_block_columns(F::q2_0) == 64U);
    static_assert(gd::a8_block_columns(F::q4_0) == 32U && gd::a8_block_columns(F::q5_1) == 32U &&
                  gd::a8_block_columns(F::q8_0) == 32U);
    static_assert(gd::a8_block_columns(F::nvfp4) == 0U && gd::a8_block_columns(F::mxfp8) == 0U &&
                  gd::a8_block_columns(F::bf16) == 0U);
    static_assert(gd::has_int4_g128<gd::CudaBackend> && gd::has_a8<gd::CudaBackend>);
    static_assert(gd::has_int4_g128<gd::HipBackend> && gd::has_a8<gd::HipBackend>);
    static_assert(!gd::has_int4_g128<NoA8Backend> && !gd::has_a8<NoA8Backend>);
    static_assert(!gd::has_int4_g128<A8OnlyBackend> && gd::has_a8<A8OnlyBackend>);
    static_assert(gd::has_int4_g128<Int4OnlyBackend> && !gd::has_a8<Int4OnlyBackend>);

    alignas(16) const std::uint8_t raw[32]{};
    alignas(16) const std::uint8_t scales[16]{};

    auto make_bank = [&](unsigned experts, unsigned hidden, unsigned inter, const std::uint8_t* ptr,
                         const std::uint8_t* sc, R order) {
        std::vector<gd::ExpertWeights> bank(experts);
        for (auto& e : bank) {
            e.gate_up = {ptr, sc, 2U * inter, hidden, 1.0F, order};
            e.down = {ptr, sc, hidden, inter, 1.0F, order};
        }
        return bank;
    };

    const auto int4_bank = make_bank(MixedConfig::experts, MixedConfig::hidden, MixedConfig::intermediate,
                                     raw, nullptr, R::contiguous);
    const auto misaligned_bank = make_bank(MixedConfig::experts, MixedConfig::hidden, MixedConfig::intermediate,
                                           raw + 2U, nullptr, R::contiguous);
    const auto interleaved_bank = make_bank(MixedConfig::experts, MixedConfig::hidden, MixedConfig::intermediate,
                                            raw, nullptr, R::interleaved_halves);
    const auto nvfp4_bank = make_bank(MixedConfig::experts, MixedConfig::hidden, MixedConfig::intermediate,
                                      raw, scales, R::contiguous);
    const auto narrow_bank = make_bank(NarrowInt4Config::experts, NarrowInt4Config::hidden,
                                       NarrowInt4Config::intermediate, raw, nullptr, R::contiguous);
    const auto bad_shape_bank = make_bank(BadShapeInt4Config::experts, BadShapeInt4Config::hidden,
                                          BadShapeInt4Config::intermediate, raw, nullptr, R::contiguous);

    // Direct admission checks
    check(gd::admit_int4_g128<MixedConfig>(0U, int4_bank), "admit_int4_g128 accepts valid 68B-block bank");
    check(!gd::admit_int4_g128<MixedConfig>(0U, misaligned_bank), "admit_int4_g128 refuses misaligned codes");
    check(!gd::admit_int4_g128<MixedConfig>(0U, interleaved_bank), "admit_int4_g128 refuses interleaved rows");
    check(!gd::admit_int4_g128<MixedConfig>(2U, nvfp4_bank), "admit_int4_g128 refuses non-int4_g128 layer");
    check(!gd::admit_int4_g128<MixedConfig>(99U, int4_bank), "admit_int4_g128 refuses out-of-range layer");
    check(!gd::admit_int4_g128<MixedConfig>(0U, std::span(int4_bank).first(2U)),
          "admit_int4_g128 refuses wrong expert count");
    check(!gd::admit_int4_g128<BadShapeInt4Config>(0U, bad_shape_bank),
          "admit_int4_g128 refuses non-128-multiple hidden");

    check(gd::admit_a8<MixedConfig>(0U, int4_bank), "admit_a8 accepts int4_g128 layer");
    check(gd::admit_a8<MixedConfig>(1U, int4_bank), "admit_a8 accepts q4_k layer at H=I=256");
    check(gd::admit_a8<MixedConfig>(3U, int4_bank), "admit_a8 accepts q8_0 layer");
    check(!gd::admit_a8<MixedConfig>(2U, nvfp4_bank), "admit_a8 refuses nvfp4 layer");
    check(!gd::admit_a8<MixedConfig>(1U, misaligned_bank), "admit_a8 refuses misaligned q4_k codes");
    check(gd::admit_a8<NarrowInt4Config>(0U, narrow_bank), "admit_a8 accepts int4_g128 at H=I=128");
    check(!gd::admit_a8<NarrowInt4Config>(1U, narrow_bank), "admit_a8 refuses q4_k at H=I=128 (<256 superblock)");

    // bind_prefill_operands: int4_g128 native (incumbent) and int4_g128 A8
    const auto cuda_int4_inc = gd::bind_prefill_operands<MixedConfig, gd::CudaBackend>({O::incumbent}, 0U, int4_bank);
    check(cuda_int4_inc.has_value() && cuda_int4_inc->path == gd::PrefillPath::int4_g128 &&
              cuda_int4_inc->activations == gw::Activations::bf16 &&
              gd::prefill_operand_identity(*cuda_int4_inc) == "grouped-int4-g128-f32-v1",
          "bind_prefill_operands resolves native int4_g128 on CudaBackend");

    const auto hip_int4_inc = gd::bind_prefill_operands<MixedConfig, gd::HipBackend>({O::incumbent}, 0U, int4_bank);
    check(hip_int4_inc.has_value() && hip_int4_inc->path == gd::PrefillPath::int4_g128,
          "bind_prefill_operands resolves native int4_g128 on HipBackend");

    check(!gd::bind_prefill_operands<MixedConfig, NoA8Backend>({O::incumbent}, 0U, int4_bank).has_value(),
          "bind_prefill_operands fails closed on int4_g128 without backend trait");
    check(!gd::bind_prefill_operands<MixedConfig, gd::CudaBackend>({O::incumbent}, 0U, misaligned_bank).has_value(),
          "bind_prefill_operands fails closed on misaligned int4_g128 bank");

    const auto cuda_int4_a8 = gd::bind_prefill_operands<MixedConfig, gd::CudaBackend>({O::a8}, 0U, int4_bank);
    check(cuda_int4_a8.has_value() && cuda_int4_a8->path == gd::PrefillPath::int4_g128_a8 &&
              gd::prefill_operand_identity(*cuda_int4_a8) == "moe-int4-g128-a8g32-iu8-prefill-v1",
          "bind_prefill_operands resolves int4_g128 A8 on CudaBackend");

    const auto hip_int4_a8 = gd::bind_prefill_operands<MixedConfig, gd::HipBackend>({O::a8}, 0U, int4_bank);
    check(hip_int4_a8.has_value() && hip_int4_a8->path == gd::PrefillPath::int4_g128_a8,
          "bind_prefill_operands resolves int4_g128 A8 on HipBackend");

    check(!gd::bind_prefill_operands<MixedConfig, Int4OnlyBackend>({O::a8}, 0U, int4_bank).has_value(),
          "bind_prefill_operands refuses int4_g128 A8 when backend lacks supports_a8");
    check(!gd::bind_prefill_operands<MixedConfig, A8OnlyBackend>({O::a8}, 0U, int4_bank).has_value(),
          "bind_prefill_operands refuses int4_g128 A8 when backend lacks supports_int4_g128");

    // bind_prefill_operands: K-quant / row-block A8
    const auto cuda_q4k_a8 = gd::bind_prefill_operands<MixedConfig, gd::CudaBackend>({O::a8}, 1U, int4_bank);
    check(cuda_q4k_a8.has_value() && cuda_q4k_a8->path == gd::PrefillPath::a8_row_image &&
              gd::prefill_operand_identity(*cuda_q4k_a8) == "grouped-kquant-a8g32-v1",
          "bind_prefill_operands resolves q4_k A8 on CudaBackend");

    const auto hip_q8_a8 = gd::bind_prefill_operands<MixedConfig, gd::HipBackend>({O::a8}, 3U, int4_bank);
    check(hip_q8_a8.has_value() && hip_q8_a8->path == gd::PrefillPath::a8_row_image,
          "bind_prefill_operands resolves q8_0 A8 on HipBackend");

    check(!gd::bind_prefill_operands<MixedConfig, NoA8Backend>({O::a8}, 1U, int4_bank).has_value(),
          "bind_prefill_operands refuses K-quant A8 without backend supports_a8");
    check(!gd::bind_prefill_operands<MixedConfig, gd::CudaBackend>({O::a8}, 2U, nvfp4_bank).has_value(),
          "bind_prefill_operands refuses A8 on nvfp4 layer");

    // Existing incumbent + nvfp4 microscaled binding remains intact
    const auto inc_nv = gd::bind_prefill_operands<MixedConfig, W4A4Backend>({O::incumbent}, 2U, nvfp4_bank);
    check(inc_nv.has_value() && inc_nv->path == gd::PrefillPath::microscaled &&
              inc_nv->activations == gw::Activations::bf16 && gd::prefill_operand_identity(*inc_nv) == "v1",
          "incumbent microscaled binding unchanged");
    const auto w4a4_nv = gd::bind_prefill_operands<MixedConfig, W4A4Backend>({O::nvfp4}, 2U, nvfp4_bank);
    check(w4a4_nv.has_value() && w4a4_nv->path == gd::PrefillPath::microscaled &&
              w4a4_nv->activations == gw::Activations::nvfp4 &&
              gd::prefill_operand_identity(*w4a4_nv) == "grouped-nvfp4-w4a4-f32-v1",
          "nvfp4 W4A4 binding unchanged");
}

}  // namespace

int strix::moe_core::grouped_dispatch::Bf16Combine::launch(const grouped_rows::CombineArgs&, int) {
    fused_fixture::calls.order.emplace_back("combine");
    return 0;
}

int main() {
    expert_calibration();
    mxfp8_vectors();
    mxfp8_layout_round_trip();
    admission();
    prefill_operand_binding();
    decode_binding();
    decode_descriptor_geometry();
    bf16_panel_geometry();
    resident_decode_plan();
    using strix::moe_core::grouped_mxfp8::activation_exponent;
    check(activation_exponent(0.0F) == -126 && activation_exponent(448.0F) == 0 &&
          activation_exponent(449.0F) == 1 && activation_exponent(224.0F) == -1, "MXFP8 activation scale boundaries");
    copy_plan_terms();
    copy_extents();
    measured_tile_policy();
    std::mt19937 rng(20261122U);
    const Case cases[] = {{128, 256, 64, 0, packed::RowOrder::contiguous},
                          {256, 384, 37, 5, packed::RowOrder::interleaved_halves},
                          {128, 128, 1, 11, packed::RowOrder::contiguous},
                          {256, 256, 33, 2, packed::RowOrder::contiguous},
                          {128, 256, 128, 3, packed::RowOrder::interleaved_halves},
                          {128, 128, 97, 0, packed::RowOrder::contiguous},
                          {256, 128, 72, 9, packed::RowOrder::contiguous},
                          {128, 256, 8, 4, packed::RowOrder::contiguous},
                          {256, 128, 17, 6, packed::RowOrder::interleaved_halves}};
    for (const auto& c : cases) simulate(c, rng);
    for (unsigned rows : {1U, 8U, 9U, 16U})
        simulate<16U>({128U, 256U, rows, 5U, packed::RowOrder::interleaved_halves}, rng);
    simulate<32U>({128U, 128U, 29U, 5U, packed::RowOrder::interleaved_halves}, rng);
    simulate<64U>({128U, 128U, 64U, 5U, packed::RowOrder::interleaved_halves}, rng);
    check(gw::decode_tile_rows(0U) == 128U && gw::decode_tile_rows(1U) == 16U &&
          gw::decode_tile_rows(16U) == 16U && gw::decode_tile_rows(17U) == 64U &&
          gw::decode_tile_rows(32U) == 64U && gw::decode_tile_rows(33U) == 64U &&
          gw::decode_tile_rows(64U) == 64U && gw::decode_tile_rows(65U) == 128U,
          "decode tile geometry and unknown bound");
    fused_fixture::run_all();
    if (failures != 0) {
        std::printf("grouped_w4a4_host_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("grouped_w4a4_host_test: PASS (admission + fragment simulation, %zu cases; fused small-M admission)\n", std::size(cases) + 6U);
    return 0;
}
